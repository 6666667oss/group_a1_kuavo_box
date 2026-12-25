"""MuJoCo 3D 路径可视化辅助模块（全局路径、局部预测轨迹、绕行切点与已走轨迹）。

纯视觉叠加层：通过 `mjv_initGeom` / `mjv_connector` 写入 `viewer.user_scn`（交互窗口）
或 `renderer.scene`（离屏旁观视频），完全不参与 MuJoCo 物理碰撞，也不影响 `head_cam` 视觉感知。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from interfaces import StandPose

_IDENTITY_MAT = np.eye(3, dtype=np.float64).ravel()

# 配色定义（RGBA，高对比度便于在工厂灰色地面上分辨）
COLOR_GLOBAL_PATH = np.array([0.08, 0.78, 1.00, 0.92], dtype=np.float32)       # 青蓝色：全局参考路径
COLOR_GLOBAL_GOAL = np.array([0.08, 0.85, 1.00, 0.95], dtype=np.float32)       # 青蓝色：全局目标点
COLOR_DETOUR_PATH = np.array([1.00, 0.25, 0.85, 0.92], dtype=np.float32)       # 品红色：局部绕行引导折线/切点
COLOR_LOCAL_CLEAR = np.array([0.12, 0.96, 0.30, 0.96], dtype=np.float32)       # 亮翠绿：局部最优轨迹（正常/绕行）
COLOR_LOCAL_YIELD = np.array([1.00, 0.82, 0.10, 0.96], dtype=np.float32)       # 琥珀黄：局部最优轨迹（动态让行）
COLOR_LOCAL_STOP = np.array([1.00, 0.16, 0.16, 0.96], dtype=np.float32)        # 亮红色：碰障急停（CONTACT_STOP）
COLOR_LOCAL_CAND = np.array([0.45, 0.95, 0.45, 0.32], dtype=np.float32)        # 半透明黄绿：MPPI 候选采样扇面
COLOR_TRAIL = np.array([0.90, 0.92, 0.96, 0.52], dtype=np.float32)             # 淡银白：历史实际行走轨迹


@dataclass
class PathVisData:
    """单帧 MuJoCo 路径可视化数据包（世界坐标系 2D 点列）。"""

    global_path_xy: List[Tuple[float, float]] = field(default_factory=list)
    global_goal_xy: Optional[Tuple[float, float]] = None
    detour_path_xy: List[Tuple[float, float]] = field(default_factory=list)
    detour_waypoints_xy: List[Tuple[float, float]] = field(default_factory=list)
    local_best_xy: List[Tuple[float, float]] = field(default_factory=list)
    local_candidates_xy: List[List[Tuple[float, float]]] = field(default_factory=list)
    trail_xy: List[Tuple[float, float]] = field(default_factory=list)
    avoid_mode: str = "PASSTHROUGH"
    robot_xy: Optional[Tuple[float, float]] = None


def rollout_velocity_xy(
    pose: StandPose,
    v_body: float,
    vy_body: float,
    wz: float,
    horizon_s: float = 1.4,
    steps: int = 8,
) -> List[Tuple[float, float]]:
    """根据当前期望机体速度做短时运动学前瞻，供无避障直行阶段展示局部预测轨迹。"""
    pts: List[Tuple[float, float]] = [(float(pose.x), float(pose.y))]
    if abs(v_body) < 1e-3 and abs(vy_body) < 1e-3 and abs(wz) < 1e-3:
        return pts
    dt = float(horizon_s) / max(int(steps), 1)
    x, y, yaw = float(pose.x), float(pose.y), float(pose.yaw)
    for _ in range(steps):
        c, s = math.cos(yaw), math.sin(yaw)
        x += (v_body * c - vy_body * s) * dt
        y += (v_body * s + vy_body * c) * dt
        yaw += wz * dt
        pts.append((x, y))
    return pts


def _add_sphere(scn: mujoco.MjvScene, pos_xyz: Sequence[float], radius: float, rgba: np.ndarray) -> bool:
    if scn.ngeom >= scn.maxgeom:
        return False
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        type=int(mujoco.mjtGeom.mjGEOM_SPHERE),
        size=np.array([float(radius), 0.0, 0.0], dtype=np.float64),
        pos=np.array(pos_xyz, dtype=np.float64),
        mat=_IDENTITY_MAT,
        rgba=rgba,
    )
    scn.ngeom += 1
    return True


def _add_capsule_segment(
    scn: mujoco.MjvScene,
    p0_xyz: Sequence[float],
    p1_xyz: Sequence[float],
    width: float,
    rgba: np.ndarray,
) -> bool:
    if scn.ngeom >= scn.maxgeom:
        return False
    p0 = np.array(p0_xyz, dtype=np.float64)
    p1 = np.array(p1_xyz, dtype=np.float64)
    if float(np.linalg.norm(p1 - p0)) < 1e-4:
        return True
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        type=int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        size=np.zeros(3, dtype=np.float64),
        pos=np.zeros(3, dtype=np.float64),
        mat=_IDENTITY_MAT,
        rgba=rgba,
    )
    mujoco.mjv_connector(
        geom,
        type=int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        width=float(width),
        from_=p0,
        to=p1,
    )
    scn.ngeom += 1
    return True


def _add_polyline(
    scn: mujoco.MjvScene,
    pts_xy: Sequence[Tuple[float, float]],
    z: float,
    width: float,
    rgba: np.ndarray,
    max_segments: Optional[int] = None,
) -> int:
    if len(pts_xy) < 2:
        return 0
    pts = list(pts_xy)
    if max_segments is not None and (len(pts) - 1) > max_segments:
        # 保留首尾并均匀抽稀，确保超长轨迹不耗尽 maxgeom
        idx = np.linspace(0, len(pts) - 1, max_segments + 1).round().astype(int)
        pts = [pts[int(i)] for i in idx]
    added = 0
    for i in range(len(pts) - 1):
        p0 = (float(pts[i][0]), float(pts[i][1]), float(z))
        p1 = (float(pts[i + 1][0]), float(pts[i + 1][1]), float(z))
        if not _add_capsule_segment(scn, p0, p1, width=width, rgba=rgba):
            break
        added += 1
    return added


def draw_paths_to_mjv_scene(
    scn: mujoco.MjvScene,
    vis: PathVisData,
    reset_scene: bool = False,
) -> int:
    """将全局路径、局部绕行切点、局部 MPPI 预测轨迹与已走轨迹写入 MuJoCo MjvScene。

    Returns:
        本次成功添加的几何体数量。
    """
    if reset_scene:
        scn.ngeom = 0
    start_n = int(scn.ngeom)

    # 1. 全局参考路径（青蓝色折线 + 终点目标球）
    _add_polyline(scn, vis.global_path_xy, z=0.026, width=0.013, rgba=COLOR_GLOBAL_PATH, max_segments=12)
    if vis.global_goal_xy is not None:
        _add_sphere(scn, (vis.global_goal_xy[0], vis.global_goal_xy[1], 0.045), radius=0.045, rgba=COLOR_GLOBAL_GOAL)

    # 2. 局部绕行引导折线与锁存切点（品红色，直观标示 wp1/wp2 等绕行子目标）
    if len(vis.detour_path_xy) >= 2:
        _add_polyline(scn, vis.detour_path_xy, z=0.036, width=0.010, rgba=COLOR_DETOUR_PATH, max_segments=8)
    for wx, wy in vis.detour_waypoints_xy[:4]:
        _add_sphere(scn, (wx, wy, 0.042), radius=0.036, rgba=COLOR_DETOUR_PATH)

    # 3. 局部最优预测路径（按避障状态自动变色：绿/黄/红）
    if vis.avoid_mode == "CONTACT_STOP":
        local_rgba = COLOR_LOCAL_STOP
    elif vis.avoid_mode == "MPPI_YIELD":
        local_rgba = COLOR_LOCAL_YIELD
    else:
        local_rgba = COLOR_LOCAL_CLEAR

    if len(vis.local_best_xy) >= 2:
        _add_polyline(scn, vis.local_best_xy, z=0.048, width=0.016, rgba=local_rgba, max_segments=12)
        end_x, end_y = vis.local_best_xy[-1]
        _add_sphere(scn, (end_x, end_y, 0.050), radius=0.028, rgba=local_rgba)
    elif vis.avoid_mode == "CONTACT_STOP" and vis.robot_xy is not None:
        # 原地碰障急停时在脚下绘制醒目红色停让标记
        _add_sphere(scn, (vis.robot_xy[0], vis.robot_xy[1], 0.060), radius=0.060, rgba=COLOR_LOCAL_STOP)

    # 4. 历史实际行走轨迹（淡银白色细带，便于与青蓝色全局路径直接对比偏差）
    if len(vis.trail_xy) >= 2:
        _add_polyline(scn, vis.trail_xy, z=0.014, width=0.008, rgba=COLOR_TRAIL, max_segments=32)

    # 5. MPPI 候选采样轨迹扇面（仅在场景几何体额度充裕时绘制）
    if vis.local_candidates_xy and (int(scn.maxgeom) - int(scn.ngeom)) > 20:
        for cand in vis.local_candidates_xy[:5]:
            if (int(scn.maxgeom) - int(scn.ngeom)) <= 6:
                break
            _add_polyline(scn, cand, z=0.020, width=0.005, rgba=COLOR_LOCAL_CAND, max_segments=6)

    return int(scn.ngeom) - start_n
