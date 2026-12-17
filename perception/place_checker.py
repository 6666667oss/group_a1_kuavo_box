"""M2：工作台放置区域视觉核验与调试叠图保存。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from perception.box_detector import BoxDetector
from perception.camera_utils import (
    CameraIntrinsics,
    compute_intrinsics_from_fovy,
    deproject_pixel_to_optical,
    optical_to_world,
)
from planning.stand_planner import check_box_in_target_zone


@dataclass
class PlaceCheckResult:
    """放置核验结果。"""

    passed: bool
    tilt_deg: float
    out_of_bounds_m: float
    reason: str
    estimated_center_world: Optional[np.ndarray] = None
    estimated_yaw_rad: float = 0.0


class PlaceChecker:
    """静置 1 s 后使用机载相机检查箱体是否稳妥落在工作台目标框内。"""

    def __init__(
        self,
        scene_config: Optional[Dict[str, Any]] = None,
        control_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.scene_config = scene_config or {}
        self.control_config = control_config or {}
        self._detector = BoxDetector(control_config=self.control_config, scene_config=self.scene_config)

        wb_cfg = self.scene_config.get("workbench", {})
        self.wb_pos_xy = [float(v) for v in wb_cfg.get("position_world", [0.0, -1.50, 0.0])[:2]]
        self.wb_facing_yaw: float = float(wb_cfg.get("facing_yaw_rad", -0.5 * math.pi))
        self.wb_surface_height_m: float = float(wb_cfg.get("surface_height_m", 0.80))
        # target_zone_size_m 配置为 [长=0.46, 宽=0.36]；沿面对工作台方向 -Y 为短边 0.36、横向 +X 为长边 0.46
        tz_raw = [float(v) for v in wb_cfg.get("target_zone_size_m", [0.46, 0.36])]
        self.wb_target_size_xy = [min(tz_raw), max(tz_raw)]

        box_cfg = self.scene_config.get("blue_box", {})
        self.box_size_lwh = [float(v) for v in box_cfg.get("size_m", [0.34, 0.24, 0.18])]

        plan_cfg = self.control_config.get("planning", {})
        self.place_max_tilt_deg: float = float(plan_cfg.get("place_max_tilt_deg", 10.0))

        cam_cfg = self.scene_config.get("cameras", {}).get("head_cam", {})
        self.default_fovy_deg: float = float(cam_cfg.get("fovy_deg", 58.0))

    @staticmethod
    def _estimate_plane_tilt_deg(points_world: np.ndarray) -> float:
        """通过 SVD 平面拟合顶面法向（不借助偏航角），返回与竖直 +Z 夹角（度）。"""
        centered = points_world - np.mean(points_world, axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = vh[-1]
        if normal[2] < 0.0:
            normal = -normal
        nz = float(np.clip(normal[2], 0.0, 1.0))
        return math.degrees(math.acos(nz))

    def verify_placement(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        R_world_cam: np.ndarray,
        t_world_cam: np.ndarray,
        intrinsics: Optional[CameraIntrinsics] = None,
    ) -> PlaceCheckResult:
        """根据顶面法向（计算倾角）、顶面高度与水平投影边界（检查是否入框）评估放置稳定性。"""
        if rgb is None or depth_m is None or rgb.size == 0:
            return PlaceCheckResult(False, 90.0, 1.0, "放置复核图像为空")

        h, w = rgb.shape[:2]
        intr = intrinsics or compute_intrinsics_from_fovy(width=w, height=h, fovy_deg=self.default_fovy_deg)

        mask = self._detector.segment_blue_mask(rgb)
        if int(np.count_nonzero(mask)) < self._detector.min_mask_pixels:
            return PlaceCheckResult(False, 90.0, 1.0, "放置区未检测到足够蓝色箱体像素")

        eroded = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=2)
        if int(np.count_nonzero(eroded)) < 80:
            eroded = mask

        vs, us = np.nonzero(eroded)
        ds = depth_m[vs, us]
        valid = np.isfinite(ds) & (ds > 0.10) & (ds < 5.0)
        if int(np.count_nonzero(valid)) < 80:
            return PlaceCheckResult(False, 90.0, 1.0, "放置复核有效深度点不足")

        pts_opt = deproject_pixel_to_optical(
            us[valid].astype(np.float64) + 0.5,
            vs[valid].astype(np.float64) + 0.5,
            ds[valid].astype(np.float64),
            intr,
        )
        pts_world = optical_to_world(pts_opt, R_world_cam, t_world_cam)

        med = np.median(pts_world, axis=0)
        inliers = pts_world[np.linalg.norm(pts_world - med, axis=1) <= 0.40]
        if len(inliers) < 80:
            return PlaceCheckResult(False, 90.0, 1.0, "去噪后放置点云数量不足")

        # 1. 顶面法向倾角（严格从顶面几何拟合）
        z_top = float(np.percentile(inliers[:, 2], 98.0))
        top_pts = inliers[(inliers[:, 2] >= z_top - 0.018) & (inliers[:, 2] <= z_top + 0.018)]
        if len(top_pts) < 40:
            top_pts = inliers[inliers[:, 2] >= z_top - 0.035]
        if len(top_pts) < 20:
            return PlaceCheckResult(False, 90.0, 1.0, "无法提取箱体顶面点云")

        tilt_deg = self._estimate_plane_tilt_deg(top_pts)

        # 2. 检查箱顶实际高度是否符合正放在工作台上（排除侧翻/掉下工作台/悬空）
        box_h = float(self.box_size_lwh[2])
        expected_top_z = self.wb_surface_height_m + box_h
        top_z_med = float(np.median(top_pts[:, 2]))
        if abs(top_z_med - expected_top_z) > 0.04:
            return PlaceCheckResult(
                passed=False,
                tilt_deg=tilt_deg,
                out_of_bounds_m=0.0,
                reason=f"箱体高度异常 (实测顶高 {top_z_med:.3f} m vs 期望 {expected_top_z:.3f} m)",
            )

        # 3. 对箱体顶面拟合最小外接矩形并检查四角是否入框
        xy_mm = (top_pts[:, :2] * 1000.0).astype(np.float32)
        rect = cv2.minAreaRect(xy_mm)
        (cx_mm, cy_mm), (w_mm, h_mm), _ = rect
        box_pts_m = cv2.boxPoints(rect).astype(np.float64) / 1000.0
        e0 = box_pts_m[1] - box_pts_m[0]
        e1 = box_pts_m[2] - box_pts_m[1]
        l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
        short_vec = (e0 / l0) if l0 <= l1 else (e1 / l1)
        wb_fwd = np.array([math.cos(self.wb_facing_yaw), math.sin(self.wb_facing_yaw)], dtype=np.float64)
        if float(np.dot(short_vec, wb_fwd)) < 0.0:
            short_vec = -short_vec
        est_yaw = math.atan2(float(short_vec[1]), float(short_vec[0]))

        # 使用拟合尺寸或已知名义底面尺寸（取两者较保守大值）检查入框
        est_short = max(min(w_mm, h_mm) / 1000.0, self.box_size_lwh[1] - 0.01)
        est_long = max(max(w_mm, h_mm) / 1000.0, self.box_size_lwh[0] - 0.01)
        cx, cy = float(cx_mm) / 1000.0, float(cy_mm) / 1000.0
        est_center = np.array([cx, cy, top_z_med - 0.5 * box_h], dtype=np.float64)

        inside, over_m = check_box_in_target_zone(
            box_center_xy=[cx, cy],
            box_yaw_rad=est_yaw,
            box_size_xy=[est_short, est_long],
            target_center_xy=self.wb_pos_xy,
            target_yaw_rad=self.wb_facing_yaw,
            target_size_xy=self.wb_target_size_xy,
        )

        # 允许 5 mm 视觉投影测量容差（离线真值复核仍使用严格 0.0 m 边界）
        bounds_ok = inside or (over_m <= 0.005)
        tilt_ok = tilt_deg < self.place_max_tilt_deg
        passed = bounds_ok and tilt_ok

        if not tilt_ok:
            reason = f"顶面倾角超限 ({tilt_deg:.2f} deg >= {self.place_max_tilt_deg:.1f} deg)"
        elif not bounds_ok:
            reason = f"箱底超出工作台目标框 ({over_m:.4f} m)"
        else:
            reason = "ok"

        return PlaceCheckResult(
            passed=passed,
            tilt_deg=tilt_deg,
            out_of_bounds_m=0.0 if inside else over_m,
            reason=reason,
            estimated_center_world=est_center,
            estimated_yaw_rad=est_yaw,
        )

    @staticmethod
    def save_debug_overlay(
        rgb: np.ndarray,
        output_path: str | Path,
        pred_center_uv: Optional[Tuple[int, int]] = None,
        gt_center_uv: Optional[Tuple[int, int]] = None,
        grasp_left_uv: Optional[Tuple[int, int]] = None,
        grasp_right_uv: Optional[Tuple[int, int]] = None,
        text_lines: Optional[Sequence[str]] = None,
    ) -> None:
        """在输出副本图层绘制预测中心、左右抓点与评测真值（绝不回传给识别输入）。"""
        canvas = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)

        if pred_center_uv is not None:
            cv2.drawMarker(canvas, pred_center_uv, (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(canvas, "PRED", (pred_center_uv[0] + 6, pred_center_uv[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if gt_center_uv is not None:
            cv2.circle(canvas, gt_center_uv, 7, (0, 255, 0), 2)
            cv2.putText(canvas, "GT", (gt_center_uv[0] + 8, gt_center_uv[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if grasp_left_uv is not None:
            cv2.circle(canvas, grasp_left_uv, 6, (255, 160, 0), -1)
            cv2.putText(canvas, "L", (grasp_left_uv[0] + 5, grasp_left_uv[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 1)
        if grasp_right_uv is not None:
            cv2.circle(canvas, grasp_right_uv, 6, (0, 128, 255), -1)
            cv2.putText(canvas, "R", (grasp_right_uv[0] + 5, grasp_right_uv[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 128, 255), 1)

        if text_lines:
            y = 22
            for line in text_lines:
                cv2.putText(canvas, str(line), (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
                cv2.putText(canvas, str(line), (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1)
                y += 20

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_file), canvas)
