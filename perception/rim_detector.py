"""RGB-D 箱口测量。只依赖相机、已知架板高度和大致工作区，不读取物体清单。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from interfaces import BoxDetection
from perception.box_detector import BoxDetector
from perception.camera_utils import deproject_pixel_to_optical, optical_to_world, project_world_to_pixel


@dataclass
class RimObservation:
    rack: str
    tier: str
    color: str
    detection: BoxDetection
    debug: dict

    def evidence(self) -> dict:
        d = self.detection
        return dict(
            rack=self.rack, tier=self.tier, color=self.color, center=np.round(d.center_world, 5).tolist(),
            size_m=np.round(d.box_size, 5).tolist(), yaw=round(d.yaw_world, 5),
            confidence=round(d.confidence, 3), rim_pixels=self.debug["top_points_count"],
            coverage=self.debug["coverage"], rim_uv=self.debug["rim_uv"],
            edges_uv=self.debug["edges_uv"], center_uv=self.debug["pred_center_uv"],
            plane_rms_mm=self.debug["plane_rms_mm"],
        )


def _fit(xyz, u, v, frame, rack, tier, color, surface_z) -> RimObservation | None:
    # 远近视角均保留边缘像素，依靠上表面约束消除侧壁、把手与隔板。
    # 上分位数比最大值更不易受个别飞点影响。
    z = np.percentile(xyz[:, 2], 98.5)
    high = np.abs(xyz[:, 2] - z) <= .0025
    if high.sum() < 50:
        return None
    top = xyz[high]
    h, w = frame["depth_m"].shape
    if (min(u[high]) <= 1 or max(u[high]) >= w - 2
            or min(v[high]) <= 1 or max(v[high]) >= h - 2):
        return None
    # 单独的颜色噪点不参与定边。3x3 邻域允许斜视时的细线。
    plane_mask = np.zeros((h, w), np.uint8)
    plane_mask[v[high], u[high]] = 1
    nearby = cv2.boxFilter(plane_mask, -1, (3, 3), normalize=False)
    top = top[nearby[v[high], u[high]] >= 3]
    if len(top) < 50:
        return None
    rect = cv2.minAreaRect((top[:, :2]*1000).astype(np.float32))
    (cx, cy), (a, b), _ = rect
    span, depth = max(a, b)/1000, min(a, b)/1000
    top_z = float(np.median(top[:, 2]))
    height = top_z - surface_z
    # 宽松的几何有效性。抓取范围和观测有效性分别判定。
    if not (.18 <= span <= .55 and .13 <= depth <= .36 and span > depth + .012
            and .085 <= height <= .30):
        return None
    corners = cv2.boxPoints(rect).astype(np.float64) / 1000
    edges = np.roll(corners, -1, axis=0) - corners
    axis = min(edges[:2], key=np.linalg.norm)
    axis /= np.linalg.norm(axis)
    forward = frame.get("rack_forward_world")
    if forward is not None and np.dot(axis, np.asarray(forward)[:2]) < 0:
        axis *= -1
    elif forward is None and axis[0] < 0:
        axis *= -1
    lateral = np.array([-axis[1], axis[0]])
    center_xy = np.array([cx, cy])/1000
    local = (top[:, :2] - center_xy) @ np.stack([axis, lateral], axis=1)
    # 每条边分成 10 段，检查是否真的看到了这条边的分布。仅看到三面不能补造第四面。
    coverage = []
    for side, along, width, length in ((0, 1, depth, span), (1, 0, span, depth)):
        for sign in (1, -1):
            points = local[sign*local[:, side] > width/2 - .012, along]
            cells = np.clip(((points/length + .5)*10).astype(int), 0, 9)
            coverage.append(len(np.unique(cells))/10)
    rms = float(np.sqrt(np.mean((top[:, 2] - top_z)**2)))
    if min(coverage) < .5 or np.mean(coverage) < .72 or rms > .0018:
        return None
    yaw = math.atan2(float(axis[1]), float(axis[0]))
    center = np.r_[center_xy, surface_z + height/2]
    confidence = float(np.clip(.45*min(coverage) + .35*np.mean(coverage)
                               + .2*min(len(top)/400, 1) - 60*rms, 0, .99))
    det = BoxDetection(
        valid=True, center_world=center, yaw_world=yaw, box_size=np.array([span, depth, height]),
        confidence=confidence, source="camera_vision", frame_time_s=float(frame["frame_time_s"]),
        camera_id=frame["camera_id"],
    )

    def pixel(xyz):
        return project_world_to_pixel(
            xyz, frame["intrinsics"], frame["R_world_cam"], frame["t_world_cam"],
        )

    mask = np.zeros((h, w), np.uint8)
    mask[v, u] = 255
    debug = dict(
        mask=mask, mask_pixels=len(u), top_points_count=len(top), coverage=coverage,
        plane_rms_mm=round(rms*1000, 3), fit_dims_m=det.box_size.tolist(),
        pred_center_uv=pixel(center), rim_uv=[pixel(np.r_[p, top_z]) for p in corners],
        edges_uv=[pixel(np.r_[center_xy + sign*span/2*lateral, top_z]) for sign in (1, -1)],
        reason="ok", fit_mode="rgbd_rim", detected_color=color, rack=rack, tier=tier,
    )
    return RimObservation(rack, tier, color, det, debug)


def measure_rims(
    detector: BoxDetector, scene_cfg: dict, target_color: str | None = None,
    rack_id: str | None = None, shelf_level: str | None = None, **frame,
) -> list[RimObservation]:
    """按色彩、架位和层板分区独立测量。target_color 为 None 或 auto 时返回所有颜色。

    frame 使用 BoxDetector.detect 的相机参数。除相机标定外只读静态货架坐标、层板高度。
    任一候选都必须满足四条边的可见性要求，不用标称箱型补齐被遮挡的长度。
    """
    rgb, depth = frame["rgb"], frame["depth_m"]
    if rgb is None or depth is None or not rgb.size or rgb.shape[:2] != depth.shape:
        return []
    rack_cfg = scene_cfg.get("rack", {})
    racks = scene_cfg.get("pick_racks") or [
        dict(id="R-01", position_world=rack_cfg.get("position_world", [1.2, 0., 0.]))]
    levels = rack_cfg.get("shelf_levels") or [
        dict(id="mid", height_m=rack_cfg.get("pick_shelf_height_m", .82))]
    colors = ("red", "green", "blue")
    if target_color and target_color.lower() != "auto":
        colors = (target_color.lower(),)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    valid = np.isfinite(depth) & (depth > .1) & (depth < 6.)
    results = []
    for color in colors:
        v, u = np.nonzero(valid & (detector._raw_mask_for_color(hsv, color) > 0))
        if len(u) < detector.min_mask_pixels:
            continue
        optical = deproject_pixel_to_optical(u + .5, v + .5, depth[v, u], frame["intrinsics"])
        xyz = optical_to_world(optical, frame["R_world_cam"], frame["t_world_cam"])
        # 邻架窗口重叠时一个像素只交给最近一架。筛选架号也不能让邻架的点混入。
        nearest = np.argmin([np.sum((xyz[:, :2]-r["position_world"][:2])**2, axis=1)
                             for r in racks], axis=0)
        for i, entry in enumerate(racks):
            rack = entry["id"]
            if rack_id and rack_id != rack:
                continue
            xy = entry["position_world"]
            near = ((nearest == i) & (np.abs(xyz[:, 0]-xy[0]) <= .275)
                    & (np.abs(xyz[:, 1]-xy[1]) <= .46))
            for level in levels:
                tier, height = level["id"], float(level["height_m"])
                if shelf_level and shelf_level != tier:
                    continue
                where = near & (xyz[:, 2] > height+.04) & (xyz[:, 2] < height+.31)
                if where.sum() < detector.min_mask_pixels:
                    continue
                obs = _fit(xyz[where], u[where], v[where], frame, rack, tier, color, height)
                if obs:
                    results.append(obs)
    return sorted(results, key=lambda o: (-o.detection.confidence, -o.debug["top_points_count"], o.rack, o.tier))


def size_allowed(size) -> bool:
    """预筛超出双臂适配区间的观测，随后仍须由抓取预演检查当前站位可达性。"""
    return bool(np.all(np.asarray(size) >= [.280, .190, .135]) and
                np.all(np.asarray(size) <= [.395, .270, .215]))


def detect_rim(
    detector: BoxDetector, scene_cfg: dict, target_color: str | None = None,
    rack_id: str | None = None, shelf_level: str | None = None, **frame,
) -> BoxDetection:
    """单目标兼容接口。无合格观测时返回无效检测，绝不转用箱体名义尺寸。"""
    observations = measure_rims(detector, scene_cfg, target_color, rack_id, shelf_level, **frame)
    meta = dict(frame_time_s=float(frame["frame_time_s"]), camera_id=str(frame["camera_id"]))
    obs = next((o for o in observations if size_allowed(o.detection.box_size)), None)
    detector.last_debug_info = dict(**meta, candidates=[o.evidence() for o in observations])
    if obs is None:
        detector.last_debug_info["reason"] = "实测尺寸超限" if observations else "未完整看到目标箱沿"
        return BoxDetection(valid=False, center_world=np.zeros(3), yaw_world=0., box_size=np.zeros(3),
                            confidence=0., source="camera_vision", **meta)
    detector.last_detected_color = obs.color
    detector.last_debug_info.update(obs.debug)
    return obs.detection


def draw_rims(rgb, observations: list[RimObservation], selected: str | None = None):
    """只在独立显示副本上画四角与左右外缘，不向传感器输入叠图。"""
    view = rgb.copy()
    for obs in observations:
        d, info = obs.detection, obs.debug
        if any(p is None for p in info["rim_uv"]):
            continue
        poly = np.array(info["rim_uv"], np.int32)
        highlighted = selected == obs.rack
        ink = (255, 220, 91) if highlighted else (233, 245, 255)
        cv2.polylines(view, [poly], True, ink, 2 if highlighted else 1, cv2.LINE_AA)
        for mark, p in zip(("L", "R"), info["edges_uv"]):
            if p is not None:
                cv2.circle(view, p, 5 if highlighted else 3, ink, -1, cv2.LINE_AA)
                if highlighted and len(observations) == 1:
                    cv2.putText(view, mark, (p[0]-6, p[1]-10), 0, .55, ink, 2, cv2.LINE_AA)
        label = f"{obs.rack} {obs.tier.upper()} {obs.color.upper()}"
        if len(observations) == 1:
            label += "  " + " x ".join(str(round(s*1000)) for s in d.box_size) + " mm"
        font = .51 if len(observations) == 1 else .44
        width = cv2.getTextSize(label, 0, font, 1)[0][0]
        x = int(np.clip(poly[:, 0].mean() - width/2, 5, view.shape[1]-width-7))
        y = max(20, int(poly[:, 1].min())-13)
        cv2.rectangle(view, (x-4,y-15), (x+width+4,y+5), (11,24,39), -1)
        cv2.putText(view, label, (x, y), 0, font, ink, 1, cv2.LINE_AA)
    return view
