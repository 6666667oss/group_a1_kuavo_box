"""M2：蓝色周转箱视觉检测与三维中心/偏航估计。"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import cv2
import numpy as np

from interfaces import BoxDetection
from perception.camera_utils import (
    CameraIntrinsics,
    deproject_pixel_to_optical,
    optical_to_world,
    project_world_to_pixel,
)


class BoxDetector:
    """基于 HSV 蓝色分割、深度反投影与顶面最小外接矩形拟合的周转箱识别器。"""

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
        if c == "blue":
            return cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        if c == "red":
            m1 = cv2.inRange(hsv, np.array([0, 130, 60], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8))
            m2 = cv2.inRange(hsv, np.array([168, 130, 60], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
            return cv2.bitwise_or(m1, m2)
        if c == "green":
            return cv2.inRange(hsv, np.array([42, 120, 50], dtype=np.uint8), np.array([86, 255, 255], dtype=np.uint8))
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
        """执行单帧蓝色周转箱检测，返回 source="camera_vision" 的 BoxDetection。"""
        self.last_debug_info = {"camera_id": camera_id, "frame_time_s": float(frame_time_s)}
        if rgb is None or depth_m is None or rgb.size == 0:
            return self._invalid_detection(frame_time_s, camera_id, "空图像输入")

        mask = self.segment_blue_mask(rgb)
        mask_pixels = int(np.count_nonzero(mask))
        self.last_debug_info["mask"] = mask
        self.last_debug_info["mask_pixels"] = mask_pixels
        if mask_pixels < self.min_mask_pixels:
            return self._invalid_detection(frame_time_s, camera_id, f"蓝色掩膜像素过少: {mask_pixels}")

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

        # 锁定顶面点集（消除斜拍侧面引起的中心偏置）
        z_top = float(np.percentile(inliers[:, 2], 98.0))
        top_pts = inliers[(inliers[:, 2] >= z_top - 0.015) & (inliers[:, 2] <= z_top + 0.015)]
        used_top_only = len(top_pts) >= 80
        fit_pts = top_pts if used_top_only else inliers

        # 转至毫米尺度做 minAreaRect，避免极小浮点数精度损失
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

        # 校验顶面几何尺寸（真实 0.34 x 0.24 m），防严重遮挡时误估抓点
        if not (0.24 <= est_L <= 0.42 and 0.16 <= est_W <= 0.32):
            return self._invalid_detection(
                frame_time_s,
                camera_id,
                f"顶面尺寸异常（疑似遮挡或截断）: L={est_L:.3f} m, W={est_W:.3f} m",
            )

        # 提取短边轴（+X_box）与长边轴（+Y_box）：boxPoints 为顺时针/逆时针有序四角点
        e0 = box_pts_m[1] - box_pts_m[0]
        e1 = box_pts_m[2] - box_pts_m[1]
        len0 = float(np.linalg.norm(e0))
        len1 = float(np.linalg.norm(e1))
        if len0 < 1e-6 or len1 < 1e-6:
            return self._invalid_detection(frame_time_s, camera_id, "拟合矩形退化")

        short_vec = (e0 / len0) if len0 <= len1 else (e1 / len1)

        # 用料架正面方向消除 180° 歧义（保证 +X_box 与料架前向同向）
        if rack_forward_world is None:
            fwd_xy = np.array([1.0, 0.0], dtype=np.float64)
        else:
            fwd_arr = np.asarray(rack_forward_world, dtype=np.float64).reshape(-1)
            fwd_xy = fwd_arr[:2]
            fn = float(np.linalg.norm(fwd_xy))
            fwd_xy = fwd_xy / fn if fn > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)

        if float(np.dot(short_vec, fwd_xy)) < 0.0:
            short_vec = -short_vec

        yaw_world = math.atan2(float(short_vec[1]), float(short_vec[0]))
        cx_world = float(cx_mm) / 1000.0
        cy_world = float(cy_mm) / 1000.0
        box_h = float(self.nominal_box_size[2])
        cz_world = float(np.median(top_pts[:, 2])) - 0.5 * box_h if used_top_only else float(z_top - 0.5 * box_h)

        center_world = np.array([cx_world, cy_world, cz_world], dtype=np.float64)

        # 置信度综合考虑像素量与几何尺寸吻合度
        size_err = abs(est_L - float(self.nominal_box_size[0])) + abs(est_W - float(self.nominal_box_size[1]))
        conf = max(0.2, min(0.99, 1.0 - 2.5 * size_err - (0.0 if used_top_only else 0.15)))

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
