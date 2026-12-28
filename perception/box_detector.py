"""M2：多色三层周转箱视觉检测、顶面+立面融合 3D 位姿估计与多帧融合滤波。"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from interfaces import BoxDetection
from perception.camera_utils import (
    CameraIntrinsics,
    deproject_pixel_to_optical,
    optical_to_world,
    project_world_to_pixel,
)


def _wrap_angle_rad(angle_rad: float) -> float:
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi else wrapped


def compute_head_gaze_for_world_point(
    base_x: float,
    base_y: float,
    base_yaw: float,
    base_z: float,
    target_world: Sequence[float],
    cam_base_pitch_deg: float = 32.0,
    yaw_limits: Tuple[float, float] = (-1.45, 1.45),
    pitch_limits: Tuple[float, float] = (-0.50, 0.50),
) -> Tuple[float, float]:
    """计算 Kuavo 2-DOF 颈部 (head_yaw, head_pitch)，使 head_cam 光轴对准任意世界 3D 目标点。

    Kuavo head_cam 安装在 zhead_2_link（基座上方约 0.75 m，前偏约 0.11 m），自带约 32° 基础下俯角：
    - head_pitch > 0 为继续低头（总俯角增大至 ~62°）；
    - head_pitch < 0 为抬头（总俯角减小至 ~2°）。
    """
    tx, ty, tz = float(target_world[0]), float(target_world[1]), float(target_world[2])
    c, s = math.cos(float(base_yaw)), math.sin(float(base_yaw))
    cam_x = float(base_x) + 0.11 * c
    cam_y = float(base_y) + 0.11 * s
    cam_z = float(base_z) + 0.75

    dx_w = tx - cam_x
    dy_w = ty - cam_y
    dz_w = tz - cam_z

    dx_b = c * dx_w + s * dy_w
    dy_b = -s * dx_w + c * dy_w
    horiz = max(0.10, math.hypot(dx_b, dy_b))

    head_yaw = _wrap_angle_rad(math.atan2(dy_b, dx_b))
    head_yaw = max(float(yaw_limits[0]), min(float(yaw_limits[1]), head_yaw))

    # 目标相对相机的俯角（向下为正）
    desired_down_rad = math.atan2(-dz_w, horiz)
    head_pitch = desired_down_rad - math.radians(float(cam_base_pitch_deg))
    head_pitch = max(float(pitch_limits[0]), min(float(pitch_limits[1]), head_pitch))
    return float(head_yaw), float(head_pitch)


class MultiFrameBoxFilter:
    """多帧 3D 箱体位姿融合滤波器（剔除离群观测并做中位数位置 + 圆均值偏航融合）。"""

    def __init__(self, max_frames: int = 3, outlier_pos_m: float = 0.05) -> None:
        self.max_frames = max(1, int(max_frames))
        self.outlier_pos_m = float(outlier_pos_m)
        self._buffer: List[BoxDetection] = []

    def reset(self) -> None:
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)

    def add(self, det: BoxDetection) -> Optional[BoxDetection]:
        if det.valid:
            self._buffer.append(det)
            if len(self._buffer) > self.max_frames:
                self._buffer.pop(0)
        return self.fused()

    def fused(self) -> Optional[BoxDetection]:
        if not self._buffer:
            return None
        if len(self._buffer) == 1:
            return self._buffer[0]

        centers = np.array([d.center_world for d in self._buffer], dtype=np.float64)
        med = np.median(centers, axis=0)
        dists = np.linalg.norm(centers - med, axis=1)
        keep = dists <= self.outlier_pos_m
        if not np.any(keep):
            keep = np.ones(len(self._buffer), dtype=bool)
        inliers = [d for d, k in zip(self._buffer, keep) if k]

        weights = np.array([max(0.1, float(d.confidence)) for d in inliers], dtype=np.float64)
        weights /= float(np.sum(weights))
        c_arr = np.array([d.center_world for d in inliers], dtype=np.float64)
        # 3 帧及以上使用中位数，2 帧使用置信度加权均值
        fused_center = np.median(c_arr, axis=0) if len(inliers) >= 3 else np.sum(c_arr * weights[:, None], axis=0)

        # 偏航角圆均值
        sin_sum = float(np.sum(weights * np.sin([d.yaw_world for d in inliers])))
        cos_sum = float(np.sum(weights * np.cos([d.yaw_world for d in inliers])))
        fused_yaw = math.atan2(sin_sum, cos_sum)

        latest = inliers[-1]
        conf = min(0.99, float(np.mean([d.confidence for d in inliers])) + 0.03 * min(len(inliers) - 1, 3))
        return BoxDetection(
            valid=True,
            center_world=fused_center.astype(np.float64),
            yaw_world=float(fused_yaw),
            box_size=latest.box_size.copy(),
            confidence=conf,
            source=latest.source,
            frame_time_s=latest.frame_time_s,
            camera_id=latest.camera_id,
        )


class BoxDetector:
    """基于阴影鲁棒多色分割、深度反投影与「顶面 + 立面」多面融合 3D 框拟合的周转箱识别器。"""

    def __init__(
        self,
        control_config: Optional[Dict[str, Any]] = None,
        scene_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = control_config or {}
        self.scene_config = scene_config or {}

        perc_cfg = self.config.get("perception", {})
        self.hsv_lower = np.array(perc_cfg.get("hsv_lower", [100, 120, 60]), dtype=np.uint8)
        self.hsv_upper = np.array(perc_cfg.get("hsv_upper", [135, 255, 255]), dtype=np.uint8)
        self.min_mask_pixels: int = int(perc_cfg.get("min_mask_pixels", 300))

        box_cfg = self.scene_config.get("blue_box", {})
        self.nominal_box_size = np.array(box_cfg.get("size_m", [0.34, 0.24, 0.18]), dtype=np.float64)
        self.target_color: str = str(perc_cfg.get("target_color", box_cfg.get("active_color", "auto"))).lower()
        self.last_detected_color: str = "blue"

        self.last_debug_info: Dict[str, Any] = {}

    def _invalid_detection(self, frame_time_s: float, camera_id: str, reason: str) -> BoxDetection:
        self.last_debug_info["reason"] = reason
        return BoxDetection(
            valid=False,
            center_world=np.zeros(3, dtype=np.float64),
            yaw_world=0.0,
            box_size=self.nominal_box_size.copy(),
            confidence=0.0,
            source="camera_vision",
            frame_time_s=float(frame_time_s),
            camera_id=str(camera_id),
        )

    def _clean_largest_blob(self, raw_mask: np.ndarray) -> tuple[np.ndarray, int]:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        if num_labels <= 1:
            return np.zeros_like(cleaned), 0

        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = int(np.argmax(areas))
        best_label = best_idx + 1
        out_mask = np.zeros_like(cleaned)
        out_mask[labels == best_label] = 255
        return out_mask, int(areas[best_idx])

    def _raw_mask_for_color(self, hsv: np.ndarray, color: str) -> np.ndarray:
        c = color.lower()
        # 放宽层板阴影下的明度下限 V_min（保持高饱和度 S_min 防中性色误检）
        if c == "blue":
            low = self.hsv_lower.copy()
            low[1] = min(int(low[1]), 105)
            low[2] = min(int(low[2]), 35)
            return cv2.inRange(hsv, low, self.hsv_upper)
        if c == "red":
            m1 = cv2.inRange(hsv, np.array([0, 115, 35], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8))
            m2 = cv2.inRange(hsv, np.array([168, 115, 35], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
            return cv2.bitwise_or(m1, m2)
        if c == "green":
            return cv2.inRange(hsv, np.array([42, 100, 32], dtype=np.uint8), np.array([86, 255, 255], dtype=np.uint8))
        raise ValueError(f"不支持的分割颜色: {color}")

    def segment_color_mask(self, rgb: np.ndarray, target_color: Optional[str] = None) -> np.ndarray:
        """RGB -> HSV 多色周转箱分割（支持 blue / red / green / auto），保留最大连通域。"""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mode = (target_color or self.target_color or "auto").lower()
        if mode in ("blue", "red", "green"):
            mask, _ = self._clean_largest_blob(self._raw_mask_for_color(hsv, mode))
            self.last_detected_color = mode
            return mask

        best_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        best_area = 0
        best_color = "blue"
        for cname in ("blue", "red", "green"):
            m, area = self._clean_largest_blob(self._raw_mask_for_color(hsv, cname))
            if area > best_area:
                best_area = area
                best_mask = m
                best_color = cname
        self.last_detected_color = best_color
        return best_mask

    def segment_blue_mask(self, rgb: np.ndarray) -> np.ndarray:
        """兼容接口：按当前目标颜色（默认 auto 支持红/蓝/绿）分割周转箱掩膜。"""
        return self.segment_color_mask(rgb, self.target_color)

    @staticmethod
    def _extract_front_contour_xy(
        pts_xy: np.ndarray,
        cam_xy: np.ndarray,
        n_bins: int = 96,
    ) -> np.ndarray:
        """从 XY 点云提取面向相机的前缘轮廓点（每个方位角分箱取距相机最近的前沿点）。"""
        rel = pts_xy - cam_xy[None, :]
        angles = np.arctan2(rel[:, 1], rel[:, 0])
        dists = np.linalg.norm(rel, axis=1)
        a_min, a_max = float(np.min(angles)), float(np.max(angles))
        if (a_max - a_min) < 1e-4:
            return pts_xy

        edges = np.linspace(a_min, a_max + 1e-6, n_bins + 1)
        bin_idx = np.searchsorted(edges, angles, side="right") - 1
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)

        frontier: List[np.ndarray] = []
        for b in range(n_bins):
            sel = np.nonzero(bin_idx == b)[0]
            if len(sel) == 0:
                continue
            d_sel = dists[sel]
            # 取每条射线分箱内最近 10% 距离点（防单像素深度噪声）
            d_thr = float(np.percentile(d_sel, 10.0)) + 0.008
            near_pts = pts_xy[sel[d_sel <= d_thr]]
            frontier.append(np.median(near_pts, axis=0))
        if len(frontier) < 6:
            return pts_xy
        return np.asarray(frontier, dtype=np.float64)

    def _fit_multiface_known_box(
        self,
        inliers: np.ndarray,
        top_pts: np.ndarray,
        cam_xy: np.ndarray,
        fwd_xy: np.ndarray,
    ) -> Optional[Tuple[float, float, float, float, float, float, str]]:
        """顶面 + 迎光立面融合的已知尺寸 (W×L×H) 3D 框拟合。

        应对上层层板遮挡箱体后半顶面（下层/中层中近距）及平视仅见正面（上层近距）工况。
        返回: (cx, cy, cz, yaw_world, est_L, est_W, fit_mode) 或 None。
        """
        nom_L = float(self.nominal_box_size[0])  # 0.34 m (+Y_box)
        nom_W = float(self.nominal_box_size[1])  # 0.24 m (+X_box)
        nom_H = float(self.nominal_box_size[2])  # 0.18 m (+Z_box)

        pts_xy = inliers[:, :2]
        # 从相机指向箱体的水平单位向量（用于区分箱体迎光前壁与背光后壁）
        med_xy = np.median(pts_xy, axis=0)
        cam_dir = med_xy - cam_xy
        cd_norm = float(np.linalg.norm(cam_dir))
        cam_dir = (cam_dir / cd_norm) if cd_norm > 1e-6 else fwd_xy.copy()

        # 优先使用前壁轮廓点做 2D 已知尺寸矩形匹配（即使顶部后半被上层层板遮挡，迎光前壁 100% 完整）
        z_hi = float(np.percentile(inliers[:, 2], 98.5))
        z_lo = float(np.percentile(inliers[:, 2], 1.5))
        wall_mask = (inliers[:, 2] <= z_hi - 0.015) & (inliers[:, 2] >= z_lo + 0.015)
        wall_xy = inliers[wall_mask, :2] if int(np.count_nonzero(wall_mask)) >= 60 else pts_xy
        contour_xy = self._extract_front_contour_xy(wall_xy, cam_xy, n_bins=84)

        # 生成候选偏航角：以 fwd_xy 方向为中心扫描 [-50°, +50°]（步长 2°），再在最优角周围 ±3° 精搜（步长 0.25°）
        base_yaw = math.atan2(float(fwd_xy[1]), float(fwd_xy[0]))

        def _eval_yaw(yaw_cand: float) -> Tuple[float, float, float, float, float]:
            c, s = math.cos(yaw_cand), math.sin(yaw_cand)
            # 将点云投影至候选箱体局部坐标 (u 沿 +X_box, v 沿 +Y_box)
            u_all = c * pts_xy[:, 0] + s * pts_xy[:, 1]
            v_all = -s * pts_xy[:, 0] + c * pts_xy[:, 1]

            u_c = c * contour_xy[:, 0] + s * contour_xy[:, 1]
            v_c = -s * contour_xy[:, 0] + c * contour_xy[:, 1]

            # 判断迎光面在 -u 还是 +u（dot(x_box, cam_dir) > 0 说明 -u 侧朝向相机）
            front_is_neg_u = (c * cam_dir[0] + s * cam_dir[1]) >= 0.0
            u_lo = float(np.percentile(u_all, 1.5))
            u_hi = float(np.percentile(u_all, 98.5))
            v_lo = float(np.percentile(v_all, 1.5))
            v_hi = float(np.percentile(v_all, 98.5))

            span_u = u_hi - u_lo
            span_v = v_hi - v_lo

            # 若长边显著偏离标称尺寸，施加平滑惩罚
            if span_v < 0.22 or span_v > 0.42 or span_u > 0.34:
                return 1e6, 0.0, 0.0, span_v, span_u

            # 迎光面锚定（后半顶面被层板遮挡时用迎光壁 + 0.5*W 精确定位深度中心）
            if front_is_neg_u:
                u_front = float(np.percentile(u_c, 8.0))
                u_center = 0.5 * (u_lo + u_hi) if span_u >= (nom_W - 0.022) else (u_front + 0.5 * nom_W)
                u_f_edge = u_center - 0.5 * nom_W
            else:
                u_front = float(np.percentile(u_c, 92.0))
                u_center = 0.5 * (u_lo + u_hi) if span_u >= (nom_W - 0.022) else (u_front - 0.5 * nom_W)
                u_f_edge = u_center + 0.5 * nom_W

            # 横向中心：若大偏航角时某侧略截断仍优先取对称包络中心
            v_center = 0.5 * (v_lo + v_hi)
            v_l_edge = v_center + 0.5 * nom_L
            v_r_edge = v_center - 0.5 * nom_L

            # 计算前轮廓点到矩形「迎光前壁 + 左右两侧壁」的最短距离（Huber-like 截断防离群）
            d_front = np.abs(u_c - u_f_edge)
            d_left = np.abs(v_c - v_l_edge)
            d_right = np.abs(v_c - v_r_edge)
            # 对前轮廓点而言，每个点必落在迎光前壁或可见侧壁之一上
            d_edge = np.minimum(d_front, np.minimum(d_left, d_right))
            edge_err = float(np.mean(np.minimum(d_edge, 0.03)))

            # 同时惩罚包络尺寸与标称 L=0.34 m 的偏差（最小外接矩形对齐时 span_v 最贴近 0.34 m 且无多余外扩）
            v_err = abs(span_v - nom_L)
            # 惩罚点云逸出已知矩形 [u_center ± W/2, v_center ± L/2] 的越界量
            out_u = np.maximum(0.0, np.abs(u_all - u_center) - (0.5 * nom_W + 0.006))
            out_v = np.maximum(0.0, np.abs(v_all - v_center) - (0.5 * nom_L + 0.006))
            out_err = float(np.mean(out_u + out_v))

            cost = 2.5 * edge_err + 0.65 * v_err + 3.0 * out_err
            return cost, u_center, v_center, span_v, span_u

        best_yaw = base_yaw
        best_res = (1e9, 0.0, 0.0, 0.0, 0.0)
        for deg in np.arange(-48.0, 48.1, 2.0):
            yc = _wrap_angle_rad(base_yaw + math.radians(float(deg)))
            res = _eval_yaw(yc)
            if res[0] < best_res[0]:
                best_res = res
                best_yaw = yc

        if best_res[0] >= 1e5:
            return None

        # 细网格精搜 (±2.5°, 步长 0.25°)
        coarse_yaw = best_yaw
        for deg in np.arange(-2.5, 2.51, 0.25):
            yc = _wrap_angle_rad(coarse_yaw + math.radians(float(deg)))
            res = _eval_yaw(yc)
            if res[0] < best_res[0]:
                best_res = res
                best_yaw = yc

        _, u_center, v_center, span_v, span_u = best_res
        c, s = math.cos(best_yaw), math.sin(best_yaw)
        cx_w = c * u_center - s * v_center
        cy_w = s * u_center + c * v_center

        # Z 高度估计：优先使用可见顶沿，若顶沿被上层层板削顶且底边完整则回退底面 + H/2
        z_span = z_hi - z_lo
        if len(top_pts) >= 40 and z_span >= (nom_H - 0.025):
            cz_w = float(np.percentile(top_pts[:, 2], 70.0)) - 0.5 * nom_H
        elif z_span >= 0.11:
            # 若仅见前壁且上沿可能被削顶，检查顶面点是否接近真实顶缘
            if len(top_pts) >= 40:
                cz_w = float(np.percentile(top_pts[:, 2], 75.0)) - 0.5 * nom_H
            else:
                cz_w = float(z_lo + 0.5 * nom_H)
        else:
            cz_w = float(z_hi - 0.5 * nom_H)

        fit_mode = "multiface_full" if span_u >= (nom_W - 0.022) else "multiface_front_anchored"
        return float(cx_w), float(cy_w), float(cz_w), float(best_yaw), float(span_v), float(span_u), fit_mode

    def detect(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: CameraIntrinsics,
        R_world_cam: np.ndarray,
        t_world_cam: np.ndarray,
        frame_time_s: float,
        camera_id: str,
        rack_forward_world: Optional[np.ndarray] = None,
    ) -> BoxDetection:
        """执行单帧多色周转箱检测（顶面完整时走顶面最小外接矩形，层板遮挡/平视时自动切换顶面+立面融合拟合）。"""
        self.last_debug_info = {"camera_id": camera_id, "frame_time_s": float(frame_time_s)}
        if rgb is None or depth_m is None or rgb.size == 0:
            return self._invalid_detection(frame_time_s, camera_id, "空图像输入")

        mask = self.segment_blue_mask(rgb)
        mask_pixels = int(np.count_nonzero(mask))
        self.last_debug_info["mask"] = mask
        self.last_debug_info["mask_pixels"] = mask_pixels
        self.last_debug_info["detected_color"] = self.last_detected_color
        if mask_pixels < self.min_mask_pixels:
            return self._invalid_detection(frame_time_s, camera_id, f"目标箱掩膜像素过少: {mask_pixels}")

        # 边缘腐蚀 2 px，避免轮廓边缘背景深度混合造成飞点
        eroded = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=2)
        if np.count_nonzero(eroded) < max(80, self.min_mask_pixels // 3):
            eroded = mask

        vs, us = np.nonzero(eroded)
        ds = depth_m[vs, us]
        valid_d = np.isfinite(ds) & (ds > 0.10) & (ds < 6.0)
        if np.count_nonzero(valid_d) < 80:
            return self._invalid_detection(frame_time_s, camera_id, "有效深度点数不足")

        us = us[valid_d].astype(np.float64) + 0.5
        vs = vs[valid_d].astype(np.float64) + 0.5
        ds = ds[valid_d].astype(np.float64)

        pts_opt = deproject_pixel_to_optical(us, vs, ds, intrinsics)
        pts_world = optical_to_world(pts_opt, R_world_cam, t_world_cam)

        # 剔除孤立极值离群点（以中位数周围 ±0.35 m 过滤背景泄露）
        med = np.median(pts_world, axis=0)
        dist_med = np.linalg.norm(pts_world - med, axis=1)
        inliers = pts_world[dist_med <= 0.35]
        if len(inliers) < 80:
            return self._invalid_detection(frame_time_s, camera_id, "过滤后 3D 点云不足")

        # 用料架正面方向消除 180° 歧义（若未提供，则使用相机->箱体水平方向）
        cam_xy = np.asarray(t_world_cam, dtype=np.float64).reshape(3)[:2]
        if rack_forward_world is None:
            cam_dir = med[:2] - cam_xy
            cn = float(np.linalg.norm(cam_dir))
            fwd_xy = (cam_dir / cn) if cn > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        else:
            fwd_arr = np.asarray(rack_forward_world, dtype=np.float64).reshape(-1)
            fwd_xy = fwd_arr[:2]
            fn = float(np.linalg.norm(fwd_xy))
            fwd_xy = fwd_xy / fn if fn > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)

        # 锁定顶面点集
        z_top = float(np.percentile(inliers[:, 2], 98.0))
        top_pts = inliers[(inliers[:, 2] >= z_top - 0.015) & (inliers[:, 2] <= z_top + 0.015)]
        used_top_only = len(top_pts) >= 80
        fit_pts = top_pts if used_top_only else inliers

        xy_mm = (fit_pts[:, :2] * 1000.0).astype(np.float32)
        rect = cv2.minAreaRect(xy_mm)
        (cx_mm, cy_mm), (w_mm, h_mm), _ = rect
        box_pts_m = cv2.boxPoints(rect).astype(np.float64) / 1000.0

        dim1_m = float(w_mm) / 1000.0
        dim2_m = float(h_mm) / 1000.0
        est_L = max(dim1_m, dim2_m)
        est_W = min(dim1_m, dim2_m)
        self.last_debug_info["fit_dims_m"] = [est_L, est_W]
        self.last_debug_info["used_top_only"] = used_top_only

        box_h = float(self.nominal_box_size[2])
        # 若顶面完整可见（L∈[0.28,0.40], W∈[0.195,0.30]），沿用高精度顶面 minAreaRect
        top_rect_full = used_top_only and (0.28 <= est_L <= 0.40) and (0.195 <= est_W <= 0.30)
        if top_rect_full:
            e0 = box_pts_m[1] - box_pts_m[0]
            e1 = box_pts_m[2] - box_pts_m[1]
            len0 = float(np.linalg.norm(e0))
            len1 = float(np.linalg.norm(e1))
            if len0 < 1e-6 or len1 < 1e-6:
                return self._invalid_detection(frame_time_s, camera_id, "拟合矩形退化")

            short_vec = (e0 / len0) if len0 <= len1 else (e1 / len1)
            if float(np.dot(short_vec, fwd_xy)) < 0.0:
                short_vec = -short_vec

            yaw_world = math.atan2(float(short_vec[1]), float(short_vec[0]))
            cx_world = float(cx_mm) / 1000.0
            cy_world = float(cy_mm) / 1000.0
            cz_world = float(np.median(top_pts[:, 2])) - 0.5 * box_h
            fit_mode = "top_rect"
            size_err = abs(est_L - float(self.nominal_box_size[0])) + abs(est_W - float(self.nominal_box_size[1]))
            conf = max(0.30, min(0.99, 1.0 - 2.5 * size_err))
        else:
            # 顶面被上层层板部分遮挡或平视仅见正面：启用顶面+迎光立面融合的已知尺寸 3D 拟合
            mf = self._fit_multiface_known_box(inliers=inliers, top_pts=top_pts, cam_xy=cam_xy, fwd_xy=fwd_xy)
            if mf is None:
                return self._invalid_detection(
                    frame_time_s,
                    camera_id,
                    f"顶面与多面拟合均异常（疑似严重遮挡或截断）: L={est_L:.3f} m, W={est_W:.3f} m",
                )
            cx_world, cy_world, cz_world, yaw_world, mf_L, mf_W, fit_mode = mf
            self.last_debug_info["fit_dims_m"] = [mf_L, mf_W]
            size_err = abs(mf_L - float(self.nominal_box_size[0]))
            conf = max(0.35, min(0.95, 0.94 - 2.0 * size_err))

        center_world = np.array([cx_world, cy_world, cz_world], dtype=np.float64)

        self.last_debug_info["fit_mode"] = fit_mode
        self.last_debug_info["pred_center_uv"] = project_world_to_pixel(
            center_world,
            intrinsics=intrinsics,
            R_world_cam=R_world_cam,
            t_world_cam=t_world_cam,
        )
        self.last_debug_info["top_points_count"] = int(len(top_pts))
        self.last_debug_info["reason"] = "ok"

        return BoxDetection(
            valid=True,
            center_world=center_world,
            yaw_world=yaw_world,
            box_size=self.nominal_box_size.copy(),
            confidence=conf,
            source="camera_vision",
            frame_time_s=float(frame_time_s),
            camera_id=str(camera_id),
        )
