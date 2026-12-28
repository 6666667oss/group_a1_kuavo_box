"""M2/M3：无真值泄漏的多货架 × 三层主动视觉搜索与货架/层高纯视觉推断。

搜索分两步：先站在起点转头把所有货架扫视一遍，看到箱子就直接去那个货架正前方；
扫视没看到（太远、太斜或被挡住）时，再由近到远逐个货架走过去看。

严格数据隔离：
- 仅读取静态地图中的货架坐标列表（pick_racks）与三层标称高度（shelf_levels）；
- 绝不读取目标箱所在货架 ID、所在层高或箱体真值坐标；
- 根据视觉检出的 3D 箱体中心坐标反推目标所在货架、接近侧（西/东）与上/中/下层属性。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from interfaces import BoxDetection, StandPose
from perception.box_detector import _wrap_angle_rad, compute_head_gaze_for_world_point


@dataclass(frozen=True)
class InferredBoxLocation:
    """仅由纯视觉 3D 检出结果反推的目标箱所在货架与层高信息。"""

    rack_id: str
    rack_pos: Tuple[float, float, float]
    approach_side: str  # "west" or "east"
    rack_facing_yaw: float  # 0.0 (west->+X) or pi (east->-X)
    shelf_level: str  # "low" | "mid" | "high"
    shelf_height_m: float
    requires_squat: bool
    squat_depth_m: float
    recheck_dist_m: float


@dataclass
class SearchViewpoint:
    """单个货架巡检观察点及其三层头部俯仰扫描序列。"""

    rack_id: str
    rack_pos: Tuple[float, float, float]
    approach_side: str
    rack_facing_yaw: float
    stand_pose: StandPose
    gaze_sequence: List[Tuple[float, float]]  # [(head_yaw, head_pitch), ...]


def get_recheck_dist_for_level(shelf_level: str) -> float:
    """返回各层无层板遮挡的高精度近距复测距离（机器人中心到货架中心距离 m）。"""
    lv = str(shelf_level).lower()
    if lv == "low":
        return 0.86
    if lv == "mid":
        return 0.72
    return 0.44


def infer_rack_and_tier_from_detection(
    detection: BoxDetection,
    robot_pose: StandPose,
    scene_config: Dict[str, Any],
) -> InferredBoxLocation:
    """仅根据相机检出的 3D 箱体中心与机器人当前位姿，推断目标所在货架、接近侧与三层层号。"""
    rack_cfg = scene_config.get("rack", {})
    pick_racks = list(scene_config.get("pick_racks", []))
    if not pick_racks:
        pick_racks = [{"id": "R-01", "position_world": list(rack_cfg.get("position_world", [1.20, 0.0, 0.0]))}]

    cx, cy, cz = float(detection.center_world[0]), float(detection.center_world[1]), float(detection.center_world[2])
    box_h = float(detection.box_size[2]) if len(detection.box_size) >= 3 else 0.18
    est_shelf_z = cz - 0.5 * box_h

    # 1. 匹配最近货架
    best_rack = min(
        pick_racks,
        key=lambda r: math.hypot(cx - float(r["position_world"][0]), cy - float(r["position_world"][1])),
    )
    rx = float(best_rack["position_world"][0])
    ry = float(best_rack["position_world"][1])
    rz = float(best_rack["position_world"][2]) if len(best_rack["position_world"]) >= 3 else 0.0
    rack_id = str(best_rack.get("id", "R-01"))

    # 2. 根据机器人所处通道侧确定接近方向（西侧面向 +X，东侧面向 -X）
    approach_side = "east" if float(robot_pose.x) > rx else "west"
    rack_facing_yaw = math.pi if approach_side == "east" else 0.0

    # 3. 匹配最近物理货架层（low / mid / high）
    levels = list(rack_cfg.get("shelf_levels", []))
    if not levels:
        levels = [
            {
                "id": "mid",
                "height_m": float(rack_cfg.get("pick_shelf_height_m", 0.82)),
                "requires_squat": False,
                "squat_depth_m": 0.0,
            }
        ]
    best_lv = min(levels, key=lambda lv: abs(est_shelf_z - float(lv.get("height_m", 0.82))))
    lv_id = str(best_lv.get("id", "mid")).lower()
    lv_h = float(best_lv.get("height_m", 0.82))
    req_squat = bool(best_lv.get("requires_squat", lv_id == "low"))
    sq_depth = float(best_lv.get("squat_depth_m", 0.16 if req_squat else 0.0))

    return InferredBoxLocation(
        rack_id=rack_id,
        rack_pos=(rx, ry, rz),
        approach_side=approach_side,
        rack_facing_yaw=rack_facing_yaw,
        shelf_level=lv_id,
        shelf_height_m=lv_h,
        requires_squat=req_squat,
        squat_depth_m=sq_depth,
        recheck_dist_m=get_recheck_dist_for_level(lv_id),
    )


SCAN_VIEW_ID = "scan"          # 起点扫视这个观察点的名字，不对应任何货架
_SCAN_WIDTH_RAD = math.radians(60.0)   # 一眼按 60 度宽计（相机实际约 73 度，两边留余量）
_BOX_SPAN_HALF_M = 0.30        # 箱子可能出现的范围：货架中心左右各 0.30 m
_HEAD_TURN_RAD = 1.0           # 头左右转到这个角度以内就能看到；不够时先转身


class MultiTierRackSearcher:
    """未知货架与未知层高时的多货架 × 三层主动巡检与头部扫描规划器。"""

    def __init__(
        self,
        scene_config: Dict[str, Any],
        home_pose: StandPose,
        obs_dist_m: float = 1.18,
        base_z_nom: float = 0.87,
    ) -> None:
        self.scene_config = scene_config
        self.home_pose = home_pose
        self.obs_dist_m = float(obs_dist_m)
        self.base_z_nom = float(base_z_nom)

        rack_cfg = scene_config.get("rack", {})
        pick_racks = list(scene_config.get("pick_racks", []))
        if not pick_racks:
            pick_racks = [{"id": "R-01", "position_world": list(rack_cfg.get("position_world", [1.20, 0.0, 0.0]))}]
        self.pick_racks = pick_racks

        levels = list(rack_cfg.get("shelf_levels", []))
        self.tier_heights_m: List[float] = (
            [float(lv["height_m"]) for lv in levels]
            if levels
            else [float(rack_cfg.get("pick_shelf_height_m", 0.82))]
        )
        self.box_h = float(scene_config.get("blue_box", {}).get("size_m", [0.34, 0.24, 0.18])[2])

        self.viewpoints: List[SearchViewpoint] = self._build_patrol_plan()
        self.viewpoints.insert(0, self._scan_viewpoint(self.home_pose))
        self.vp_idx: int = 0
        self._deferred_rack_ids: set[str] = set()
        self._revisited_rack_ids: set[str] = set()
        self._other_side_rack_ids: set[str] = set()
        self._box_rack_id: Optional[str] = None
        self.gaze_idx: int = 0

    def _gaze_sequence_for_rack(
        self,
        stand_pose: StandPose,
        rack_pos: Tuple[float, float, float],
    ) -> List[Tuple[float, float]]:
        """构造对准该货架中层 → 上层 → 下层的 3 段头部扫描序列（先扫最常用中层，再扫上/下层）。"""
        rx, ry, _ = rack_pos
        # 按中 -> 上 -> 下顺序排列扫描高度，尽量减少首帧发现耗时
        ordered_h = sorted(self.tier_heights_m)
        if len(ordered_h) == 3:
            scan_hs = [ordered_h[1], ordered_h[2], ordered_h[0]]
        else:
            scan_hs = list(ordered_h)
        seq: List[Tuple[float, float]] = []
        for sh in scan_hs:
            hy, hp = compute_head_gaze_for_world_point(
                base_x=stand_pose.x,
                base_y=stand_pose.y,
                base_yaw=stand_pose.yaw,
                base_z=self.base_z_nom,
                target_world=(rx, ry, sh + 0.5 * self.box_h),
            )
            seq.append((hy, hp))
        return seq

    def front_view(self, rack_id: str, facing_yaw: float, box_z: Optional[float] = None) -> SearchViewpoint:
        """某个货架某一侧正前方的观察点。已经知道箱子高度时，先看那一层。"""
        rack = next(r for r in self.pick_racks if str(r.get("id", "R-01")) == rack_id)
        pos = [float(v) for v in rack["position_world"]]
        rack_pos = (pos[0], pos[1], pos[2] if len(pos) >= 3 else 0.0)
        stand = StandPose(
            x=pos[0] - self.obs_dist_m * math.cos(facing_yaw), y=pos[1] - self.obs_dist_m * math.sin(facing_yaw), yaw=facing_yaw
        )
        gaze = self._gaze_sequence_for_rack(stand, rack_pos)
        if box_z is not None:
            first = compute_head_gaze_for_world_point(stand.x, stand.y, stand.yaw, self.base_z_nom, (pos[0], pos[1], box_z))
            gaze.insert(0, first)
        side = "east" if math.cos(facing_yaw) < 0.0 else "west"
        return SearchViewpoint(rack_id, rack_pos, side, facing_yaw, stand, gaze)

    def _scan_viewpoint(self, pose: StandPose) -> SearchViewpoint:
        """站在原地把所有货架看一遍：相邻货架能同框就合成一眼；货架在侧后方、头转不过去时先转身。"""
        cam_z = self.base_z_nom + 0.75
        z_lo, z_hi = min(self.tier_heights_m), max(self.tier_heights_m) + self.box_h
        row = self.pick_racks
        centre = math.atan2(
            sum(float(r["position_world"][1]) for r in row) / len(row) - pose.y,
            sum(float(r["position_world"][0]) for r in row) / len(row) - pose.x,
        )
        spans = []  # 每个货架占的左右范围（相对整排中心方向）、上下范围
        for r in row:
            dx, dy = float(r["position_world"][0]) - pose.x, float(r["position_world"][1]) - pose.y
            yaws = [_wrap_angle_rad(math.atan2(dy + k * _BOX_SPAN_HALF_M, dx) - centre) for k in (-1.0, 0.0, 1.0)]
            dist = max(0.3, math.hypot(dx, dy) - 0.11)
            spans.append((min(yaws), max(yaws), math.atan2(cam_z - z_hi, dist), math.atan2(cam_z - z_lo, dist)))
        spans.sort()
        views: List[Tuple[float, float]] = []  # (朝向, 向下看的角度)，世界系
        while spans:
            group = [sp for sp in spans if sp[1] <= spans[0][0] + _SCAN_WIDTH_RAD] or spans[:1]
            spans = [sp for sp in spans if sp not in group]
            yaw = centre + 0.5 * (min(g[0] for g in group) + max(g[1] for g in group))
            views.append((yaw, 0.5 * (min(g[2] for g in group) + max(g[3] for g in group))))
        # 身体只转到每一眼都看得到为止；本来就看得到则不转
        rel = [_wrap_angle_rad(v[0] - pose.yaw) for v in views]
        if max(abs(a) for a in rel) > _HEAD_TURN_RAD:
            off = [_wrap_angle_rad(v[0] - centre) for v in views]
            lo, hi = max(off) - _HEAD_TURN_RAD, min(off) + _HEAD_TURN_RAD
            now = _wrap_angle_rad(pose.yaw - centre)
            pose = StandPose(pose.x, pose.y, _wrap_angle_rad(centre + (min(max(now, lo), hi) if lo <= hi else 0.5 * (lo + hi))))
        gazes = []
        for yaw, down in sorted(views, key=lambda v: abs(_wrap_angle_rad(v[0] - pose.yaw))):
            x, y = pose.x + 0.11 * math.cos(pose.yaw), pose.y + 0.11 * math.sin(pose.yaw)
            target = (x + math.cos(yaw), y + math.sin(yaw), cam_z - math.tan(down))
            gazes.append(compute_head_gaze_for_world_point(pose.x, pose.y, pose.yaw, self.base_z_nom, target))
        near = next(vp for vp in self.viewpoints if vp.rack_id != SCAN_VIEW_ID)
        return SearchViewpoint(SCAN_VIEW_ID, near.rack_pos, near.approach_side, near.rack_facing_yaw, pose, gazes)

    def is_scanning(self) -> bool:
        vp = self.current_viewpoint()
        return vp is not None and vp.rack_id == SCAN_VIEW_ID

    def go_to_rack(self, rack_id: str, facing_yaw: float, box_z: float) -> None:
        """扫视时看到了箱子：下一站直接去那个货架正前方，其余货架留作没看准时的后备。"""
        self._box_rack_id = rack_id
        rest = [vp for vp in self.viewpoints[self.vp_idx + 1 :] if vp.rack_id != rack_id]
        self.viewpoints = [self.front_view(rack_id, facing_yaw, box_z), *rest]
        self.vp_idx = 0
        self.gaze_idx = 0

    def _build_patrol_plan(self) -> List[SearchViewpoint]:
        """按距离起点最近优先的贪心巡检顺序生成 4 联货架的观察点队列。"""
        # 确定机器人所在通道侧（西通道面向 +X，东通道面向 -X）
        rack_x_ref = float(self.pick_racks[0]["position_world"][0])
        side = "east" if float(self.home_pose.x) > rack_x_ref else "west"
        facing_yaw = math.pi if side == "east" else 0.0
        fwd_x, fwd_y = math.cos(facing_yaw), math.sin(facing_yaw)

        remaining = list(self.pick_racks)
        ordered: List[Dict[str, Any]] = []
        cur_x, cur_y = float(self.home_pose.x), float(self.home_pose.y)
        while remaining:
            nxt = min(
                remaining,
                key=lambda r: math.hypot(
                    (float(r["position_world"][0]) - self.obs_dist_m * fwd_x) - cur_x,
                    (float(r["position_world"][1]) - self.obs_dist_m * fwd_y) - cur_y,
                ),
            )
            ordered.append(nxt)
            remaining.remove(nxt)
            cur_x = float(nxt["position_world"][0]) - self.obs_dist_m * fwd_x
            cur_y = float(nxt["position_world"][1]) - self.obs_dist_m * fwd_y

        vps: List[SearchViewpoint] = []
        for r in ordered:
            vps.append(self.front_view(str(r.get("id", "R-01")), facing_yaw))
        return vps

    def current_viewpoint(self) -> Optional[SearchViewpoint]:
        if 0 <= self.vp_idx < len(self.viewpoints):
            return self.viewpoints[self.vp_idx]
        return None

    def current_gaze(self) -> Tuple[float, float]:
        vp = self.current_viewpoint()
        if vp is None or not vp.gaze_sequence:
            return (0.0, 0.05)
        idx = min(self.gaze_idx, len(vp.gaze_sequence) - 1)
        return vp.gaze_sequence[idx]

    def update_current_stand_pose(self, new_pose: StandPose) -> None:
        """若激光雷达发现原观察点被通道障碍占据，更新当前观察点并重算三层注视序列。"""
        vp = self.current_viewpoint()
        if vp is None:
            return
        if vp.rack_id == SCAN_VIEW_ID:
            self.viewpoints[self.vp_idx] = self._scan_viewpoint(new_pose)
            return
        vp.stand_pose = new_pose
        vp.gaze_sequence = self._gaze_sequence_for_rack(new_pose, vp.rack_pos)

    def defer_current_viewpoint(self) -> bool:
        """当前观察点一时走不过去（如通道被障碍卡窄）时，把它移到队尾先去看别的货架；每个货架最多推迟一次。"""
        vp = self.current_viewpoint()
        if vp is None or vp.rack_id in self._deferred_rack_ids or self.vp_idx + 1 >= len(self.viewpoints):
            return False
        if vp.rack_id == self._box_rack_id:
            return False
        self._deferred_rack_ids.add(vp.rack_id)
        self.viewpoints.append(self.viewpoints.pop(self.vp_idx))
        self.gaze_idx = 0
        return True

    def give_way(self, current_yaw: float) -> bool:
        """当前观察点走不过去：已知箱子在这个货架上就换到它的另一侧，否则先去看别的货架。"""
        vp = self.current_viewpoint()
        if vp is not None and vp.rack_id == self._box_rack_id:
            return self.view_from_other_side(vp.rack_id, current_yaw)
        return self.defer_current_viewpoint()

    def view_from_other_side(self, rack_id: str, current_yaw: float, box_seen: bool = False) -> bool:
        """这一侧站不下或走不到时，改到同一货架的另一侧去看、去抓；每个货架最多一次。"""
        rack = next((r for r in self.pick_racks if str(r.get("id", "R-01")) == rack_id), None)
        if rack is None or rack_id in self._other_side_rack_ids:
            return False
        self._other_side_rack_ids.add(rack_id)
        if box_seen:
            self._box_rack_id = rack_id  # 已知箱子在这个货架上，不再去别的货架
        other = self.front_view(rack_id, 0.0 if abs(math.cos(current_yaw) + 1.0) < 0.5 else math.pi)
        vp = self.current_viewpoint()
        if vp is not None and vp.rack_id == rack_id:
            self.viewpoints[self.vp_idx] = other
        else:
            self.viewpoints.insert(self.vp_idx, other)
        self.gaze_idx = 0
        return True

    def jump_to_rack(self, rack_id: str) -> bool:
        """在别的货架前斜着瞥见目标箱时，把该货架的观察点提为当前目标，走到正前方再精确定位；每个货架最多一次。"""
        idx = next((i for i, vp in enumerate(self.viewpoints) if vp.rack_id == rack_id), None)
        if idx is None or idx == self.vp_idx or rack_id in self._revisited_rack_ids:
            return False
        self._revisited_rack_ids.add(rack_id)
        vp = self.viewpoints.pop(idx)
        if idx < self.vp_idx:
            self.vp_idx -= 1
        self.viewpoints.insert(self.vp_idx, vp)
        self.gaze_idx = 0
        return True

    def advance_gaze_or_viewpoint(self) -> Tuple[bool, bool]:
        """推进当前观察点的下一俯仰角；若三层均扫完则切至下一货架观察点。

        Returns:
            (moved_to_next_viewpoint, search_exhausted)
        """
        vp = self.current_viewpoint()
        if vp is None:
            return False, True
        if self.gaze_idx + 1 < len(vp.gaze_sequence):
            self.gaze_idx += 1
            return False, False
        if vp.rack_id == SCAN_VIEW_ID:
            # 扫视时没看到：漏看的多半是看得最斜的货架，先去那里
            here = vp.stand_pose
            self.viewpoints[self.vp_idx + 1 :] = sorted(
                self.viewpoints[self.vp_idx + 1 :],
                key=lambda v: abs(v.rack_pos[1] - here.y) / max(abs(v.rack_pos[0] - here.x), 0.1),
                reverse=True,
            )
        self.vp_idx += 1
        self.gaze_idx = 0
        if self.vp_idx >= len(self.viewpoints):
            return False, True
        return True, False
