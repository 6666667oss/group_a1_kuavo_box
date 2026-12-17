"""M2：相机内参计算、深度反投影与 MuJoCo <-> OpenCV 坐标系转换工具。

严格遵循任务书 §3.2 数学定义：
- MuJoCo 相机默认坐标系：+X 向右，+Y 向上，-Z 朝前
- OpenCV 光学坐标系：+X 向右，+Y 向下，+Z 朝前
- 修正矩阵 R_mj_from_opt = diag(1, -1, -1)
- p_world = R_world_cam @ (R_mj_from_opt @ p_opt) + t_world_cam
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

R_MJ_FROM_OPT: np.ndarray = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class CameraIntrinsics:
    """针孔相机内参。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


def compute_intrinsics_from_fovy(width: int, height: int, fovy_deg: float) -> CameraIntrinsics:
    """由图像分辨率和垂直视场角 fovy（度）计算方形像素内参。"""
    if width <= 0 or height <= 0:
        raise ValueError(f"无效图像分辨率: {width}x{height}")
    if not (0.0 < fovy_deg < 180.0):
        raise ValueError(f"无效垂直视场角 fovy_deg: {fovy_deg}")

    fovy_rad = float(np.deg2rad(fovy_deg))
    fy = height / (2.0 * np.tan(fovy_rad / 2.0))
    fx = fy
    cx = width / 2.0
    cy = height / 2.0
    return CameraIntrinsics(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)


def deproject_pixel_to_optical(
    u: np.ndarray | float,
    v: np.ndarray | float,
    depth_m: np.ndarray | float,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """将像素坐标 (u, v) 与光轴深度 depth_m（米）反投影到 OpenCV 光学坐标系。

    Returns:
        shape 为 (3,) 或 (N, 3) 的光学坐标点 [X_opt, Y_opt, Z_opt]。
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    d_arr = np.asarray(depth_m, dtype=np.float64)

    x_opt = (u_arr - intrinsics.cx) * d_arr / intrinsics.fx
    y_opt = (v_arr - intrinsics.cy) * d_arr / intrinsics.fy
    z_opt = d_arr

    if x_opt.ndim == 0:
        return np.array([float(x_opt), float(y_opt), float(z_opt)], dtype=np.float64)
    return np.stack([x_opt, y_opt, z_opt], axis=-1)


def optical_to_world(
    points_opt: np.ndarray,
    R_world_cam: np.ndarray,
    t_world_cam: np.ndarray,
) -> np.ndarray:
    """将 OpenCV 光学坐标系下的点（(3,) 或 (N, 3)）变换到 world 坐标系。"""
    pts = np.asarray(points_opt, dtype=np.float64)
    R = np.asarray(R_world_cam, dtype=np.float64)
    t = np.asarray(t_world_cam, dtype=np.float64).reshape(3)

    if R.shape != (3, 3):
        raise ValueError(f"R_world_cam 形状须为 (3, 3)，当前为 {R.shape}")

    single_point = pts.ndim == 1
    if single_point:
        pts = pts.reshape(1, 3)

    # 先从 OpenCV 光学系转回 MuJoCo 相机局部系，再应用外参
    pts_mj_cam = pts @ R_MJ_FROM_OPT.T
    pts_world = pts_mj_cam @ R.T + t

    return pts_world[0] if single_point else pts_world


def project_world_to_pixel(
    p_world: np.ndarray,
    intrinsics: CameraIntrinsics,
    R_world_cam: np.ndarray,
    t_world_cam: np.ndarray,
) -> Optional[Tuple[int, int]]:
    """将单个世界系 3D 点投影到图像像素坐标 (u, v)，点在相机后方时返回 None。"""
    pw = np.asarray(p_world, dtype=np.float64).reshape(3)
    R = np.asarray(R_world_cam, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t_world_cam, dtype=np.float64).reshape(3)

    p_mj_cam = R.T @ (pw - t)
    p_opt = R_MJ_FROM_OPT @ p_mj_cam
    z = float(p_opt[2])
    if z <= 1e-4:
        return None
    u = float(p_opt[0]) * intrinsics.fx / z + intrinsics.cx
    v = float(p_opt[1]) * intrinsics.fy / z + intrinsics.cy
    if 0.0 <= u < intrinsics.width and 0.0 <= v < intrinsics.height:
        return int(round(u)), int(round(v))
    return None
