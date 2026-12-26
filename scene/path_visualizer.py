"""MuJoCo 3D 路径可视化辅助模块（规整对称常曲率 MPPI 弧线扇面 + RoboCup 3D 标准配色）。

视觉设计参考 Nav2 / DWA / Autoware / Isaac Sim 与 RoboCup `gz_view_bridge.cpp` / `trajectory_overlay.py`：
1. 全局参考路径：RoboCup 皇家亮蓝 (0.17, 0.48, 1.00) 贴地平滑带 + 紫红同心圆目标靶盘 (0.65, 0.17, 0.59)；
2. 局部规划扇面：19 条等角间距、互不交叉的平滑常曲率圆弧均匀展开，安全弧线按优劣与距离平滑渐隐（蓝→青→翠绿），
   碰障弧线在撞击处自然截断并呈半透明珊瑚红（带微小撞击警示点），使扇面清晰贴合障碍物轮廓；
3. 局部最优预测路径：RoboCup 金黄色 (1.00, 0.80, 0.00) 高亮贴地带 + 精致方向箭头（让行亮橙、急停警示红光圈）；
4. 绕行切点：仅保留极简扁平天青地面标盘，去掉杂乱折线与历史轨迹，地面保持干净利落。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from interfaces import StandPose

_IDENTITY_MAT = np.eye(3, dtype=np.float64).ravel()

# RoboCup 3D 标准配色（RGBA）
COLOR_GLOBAL_PATH = np.array([0.17, 0.48, 1.00, 0.86], dtype=np.float32)       # 皇家亮蓝：全局参考路径
COLOR_GOAL_HALO = np.array([0.65, 0.17, 0.59, 0.22], dtype=np.float32)         # 紫红目标靶盘外晕
COLOR_GOAL_MID = np.array([0.65, 0.17, 0.59, 0.48], dtype=np.float32)          # 紫红目标靶盘中圈
COLOR_GOAL_CORE = np.array([0.65, 0.17, 0.59, 0.94], dtype=np.float32)         # 紫红目标核心点

COLOR_DETOUR_HALO = np.array([0.10, 0.72, 1.00, 0.22], dtype=np.float32)       # 天青绕行切点外晕
COLOR_DETOUR_CORE = np.array([0.10, 0.76, 1.00, 0.90], dtype=np.float32)       # 天青绕行切点核心

COLOR_LOCAL_OPTIMAL = np.array([1.00, 0.82, 0.04, 0.98], dtype=np.float32)     # 金黄色：局部最优预测路径
COLOR_LOCAL_YIELD = np.array([1.00, 0.52, 0.02, 0.98], dtype=np.float32)       # 亮橙色：动态让行轨迹
COLOR_LOCAL_STOP = np.array([0.95, 0.18, 0.18, 0.96], dtype=np.float32)        # 警示红：碰障急停 (CONTACT_STOP)
COLOR_LOCAL_STOP_HALO = np.array([0.95, 0.18, 0.18, 0.22], dtype=np.float32)


@dataclass
class PathVisData:
    """单帧 MuJoCo 路径可视化数据包（世界坐标系 2D 点列）。"""

    global_path_xy: List[Tuple[float, float]] = field(default_factory=list)
    global_goal_xy: Optional[Tuple[float, float]] = None
    detour_path_xy: List[Tuple[float, float]] = field(default_factory=list)
    detour_waypoints_xy: List[Tuple[float, float]] = field(default_factory=list)
    local_best_xy: List[Tuple[float, float]] = field(default_factory=list)
    local_candidates_xy: List[List[Tuple[float, float]]] = field(default_factory=list)
    local_candidates_colliding: List[bool] = field(default_factory=list)
    local_candidates_scores: List[float] = field(default_factory=list)
    lidar_points_xyz: List[Tuple[float, float, float]] = field(default_factory=list)
    lidar_tracked_obstacles: List[Tuple[float, float, float, float, float, bool]] = field(default_factory=list)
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


def _rot_z_mat9(yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _fan_safe_rgba(step_frac: float, quality_score: float) -> np.ndarray:
    """规整扇面安全弧线配色：优质弧线更清亮偏翠青、外缘弧线偏冷蓝并柔和渐隐。"""
    u = max(0.0, min(1.0, float(step_frac)))
    q = max(0.0, min(1.0, float(quality_score)))  # 0=最优中心，1=外缘较高代价
    # 沿弧长从蓝青过渡到薄荷绿；外缘弧线透明度降低形成丝滑渐变光晕
    r = 0.05 + 0.05 * (1.0 - q)
    g = 0.56 + 0.34 * u - 0.14 * q
    b = 0.94 - 0.34 * u + 0.04 * q
    base_alpha = 0.62 - 0.32 * q
    alpha = base_alpha * (1.0 - 0.48 * u)
    return np.array([r, g, b, max(0.10, alpha)], dtype=np.float32)


def _fan_colliding_rgba(step_frac: float) -> np.ndarray:
    """碰障被裁切弧线配色：柔和半透明珊瑚红，越靠近撞击点越清晰。"""
    u = max(0.0, min(1.0, float(step_frac)))
    return np.array([0.95, 0.24, 0.20, 0.26 + 0.28 * u], dtype=np.float32)


def _add_flat_disc(
    scn: mujoco.MjvScene,
    x: float,
    y: float,
    z: float,
    radius: float,
    half_height: float,
    rgba: np.ndarray,
    emission: float = 0.32,
) -> bool:
    if scn.ngeom >= scn.maxgeom:
        return False
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        type=int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        size=np.array([float(radius), float(half_height), 0.0], dtype=np.float64),
        pos=np.array([float(x), float(y), float(z)], dtype=np.float64),
        mat=_IDENTITY_MAT,
        rgba=rgba,
    )
    geom.emission = float(emission)
    geom.specular = 0.06
    geom.shininess = 0.08
    scn.ngeom += 1
    return True


def _add_flat_ribbon_seg(
    scn: mujoco.MjvScene,
    p0_xy: Tuple[float, float],
    p1_xy: Tuple[float, float],
    z: float,
    half_width: float,
    half_height: float,
    rgba: np.ndarray,
    emission: float = 0.30,
) -> bool:
    if scn.ngeom >= scn.maxgeom:
        return False
    dx = float(p1_xy[0]) - float(p0_xy[0])
    dy = float(p1_xy[1]) - float(p0_xy[1])
    length = math.hypot(dx, dy)
    if length < 1e-4:
        return True
    mx = 0.5 * (float(p0_xy[0]) + float(p1_xy[0]))
    my = 0.5 * (float(p0_xy[1]) + float(p1_xy[1]))
    yaw = math.atan2(dy, dx)
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        type=int(mujoco.mjtGeom.mjGEOM_BOX),
        size=np.array([0.5 * length, float(half_width), float(half_height)], dtype=np.float64),
        pos=np.array([mx, my, float(z)], dtype=np.float64),
        mat=_rot_z_mat9(yaw),
        rgba=rgba,
    )
    geom.emission = float(emission)
    geom.specular = 0.06
    geom.shininess = 0.08
    scn.ngeom += 1
    return True


def _add_flat_arrow(
    scn: mujoco.MjvScene,
    p0_xy: Tuple[float, float],
    p1_xy: Tuple[float, float],
    z: float,
    width: float,
    rgba: np.ndarray,
    emission: float = 0.40,
) -> bool:
    if scn.ngeom >= scn.maxgeom:
        return False
    p0 = np.array([float(p0_xy[0]), float(p0_xy[1]), float(z)], dtype=np.float64)
    p1 = np.array([float(p1_xy[0]), float(p1_xy[1]), float(z)], dtype=np.float64)
    if float(np.linalg.norm(p1 - p0)) < 1e-3:
        return True
    geom = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        geom,
        type=int(mujoco.mjtGeom.mjGEOM_ARROW),
        size=np.zeros(3, dtype=np.float64),
        pos=np.zeros(3, dtype=np.float64),
        mat=_IDENTITY_MAT,
        rgba=rgba,
    )
    mujoco.mjv_connector(
        geom,
        type=int(mujoco.mjtGeom.mjGEOM_ARROW),
        width=float(width),
        from_=p0,
        to=p1,
    )
    geom.emission = float(emission)
    geom.specular = 0.10
    geom.shininess = 0.12
    scn.ngeom += 1
    return True


def _add_solid_ribbon(
    scn: mujoco.MjvScene,
    pts_xy: Sequence[Tuple[float, float]],
    z: float,
    half_width: float,
    half_height: float,
    rgba: np.ndarray,
    add_joints: bool = True,
    max_segments: Optional[int] = None,
    emission: float = 0.36,
) -> int:
    if len(pts_xy) < 2:
        return 0
    pts = list(pts_xy)
    if max_segments is not None and (len(pts) - 1) > max_segments:
        idx = np.linspace(0, len(pts) - 1, max_segments + 1).round().astype(int)
        pts = [pts[int(i)] for i in idx]
    added = 0
    for i in range(len(pts) - 1):
        if not _add_flat_ribbon_seg(scn, pts[i], pts[i + 1], z, half_width, half_height, rgba, emission=emission):
            break
        added += 1
        if add_joints and i > 0:
            if not _add_flat_disc(scn, pts[i][0], pts[i][1], z, half_width, half_height, rgba, emission=emission):
                break
            added += 1
    return added


def _add_smooth_fan_arc(
    scn: mujoco.MjvScene,
    pts_xy: Sequence[Tuple[float, float]],
    z: float,
    half_width: float,
    half_height: float,
    colliding: bool,
    quality_score: float,
    max_segments: int = 8,
) -> int:
    """绘制单条平滑规整的常曲率扇面弧线，碰障弧线末端加微小撞击红点。"""
    if len(pts_xy) < 2:
        return 0
    pts = list(pts_xy)
    if (len(pts) - 1) > max_segments:
        idx = np.linspace(0, len(pts) - 1, max_segments + 1).round().astype(int)
        pts = [pts[int(i)] for i in idx]
    n_seg = len(pts) - 1
    added = 0
    for i in range(n_seg):
        frac = (i + 0.5) / max(n_seg, 1)
        rgba = _fan_colliding_rgba(frac) if colliding else _fan_safe_rgba(frac, quality_score)
        if not _add_flat_ribbon_seg(scn, pts[i], pts[i + 1], z, half_width, half_height, rgba, emission=0.28):
            break
        added += 1
    if colliding and len(pts) >= 2:
        ex, ey = pts[-1]
        if _add_flat_disc(
            scn,
            ex,
            ey,
            z=z + 0.0005,
            radius=0.011,
            half_height=half_height,
            rgba=np.array([0.95, 0.20, 0.18, 0.72], dtype=np.float32),
            emission=0.35,
        ):
            added += 1
    return added


def draw_paths_to_mjv_scene(
    scn: mujoco.MjvScene,
    vis: PathVisData,
    reset_scene: bool = False,
) -> int:
    """将全局路径、规整对称常曲率 MPPI 扇面、极简绕行标点与局部最优预测路径写入 MuJoCo MjvScene。"""
    if reset_scene:
        scn.ngeom = 0
    start_n = int(scn.ngeom)

    # 1. 全局参考路径：RoboCup 皇家亮蓝实心贴地带 + 紫红同心圆目标靶盘
    if len(vis.global_path_xy) >= 2:
        _add_solid_ribbon(
            scn,
            vis.global_path_xy,
            z=0.008,
            half_width=0.013,
            half_height=0.0009,
            rgba=COLOR_GLOBAL_PATH,
            add_joints=True,
            max_segments=12,
            emission=0.32,
        )
    if vis.global_goal_xy is not None:
        gx, gy = float(vis.global_goal_xy[0]), float(vis.global_goal_xy[1])
        _add_flat_disc(scn, gx, gy, z=0.0065, radius=0.092, half_height=0.0008, rgba=COLOR_GOAL_HALO, emission=0.30)
        _add_flat_disc(scn, gx, gy, z=0.0078, radius=0.046, half_height=0.0010, rgba=COLOR_GOAL_MID, emission=0.34)
        _add_flat_disc(scn, gx, gy, z=0.0092, radius=0.019, half_height=0.0012, rgba=COLOR_GOAL_CORE, emission=0.40)

    # 2. 绕行切点：仅保留精致扁平天青地面靶点（去掉杂乱折线，保持画面干净）
    for wx, wy in vis.detour_waypoints_xy[:2]:
        _add_flat_disc(scn, wx, wy, z=0.0090, radius=0.040, half_height=0.0008, rgba=COLOR_DETOUR_HALO, emission=0.30)
        _add_flat_disc(scn, wx, wy, z=0.0104, radius=0.015, half_height=0.0011, rgba=COLOR_DETOUR_CORE, emission=0.38)

    # 3. 局部最优预测路径：RoboCup 金黄色高亮扁平带 + 精致方向箭头（让行/脱困亮橙 / 急停警示红）
    if vis.avoid_mode in ("CONTACT_STOP", "FAIL_SAFE"):
        local_rgba = COLOR_LOCAL_STOP
    elif vis.avoid_mode in ("MPPI_YIELD", "RECOVERY"):
        local_rgba = COLOR_LOCAL_YIELD
    else:
        local_rgba = COLOR_LOCAL_OPTIMAL

    if len(vis.local_best_xy) >= 2:
        _add_solid_ribbon(
            scn,
            vis.local_best_xy,
            z=0.013,
            half_width=0.016,
            half_height=0.0013,
            rgba=local_rgba,
            add_joints=True,
            max_segments=10,
            emission=0.42,
        )
        p_prev = vis.local_best_xy[-2]
        p_end = vis.local_best_xy[-1]
        dx = float(p_end[0]) - float(p_prev[0])
        dy = float(p_end[1]) - float(p_prev[1])
        d_seg = math.hypot(dx, dy)
        if d_seg > 1e-3:
            ux, uy = dx / d_seg, dy / d_seg
            arrow_start = (float(p_end[0]) - 0.015 * ux, float(p_end[1]) - 0.015 * uy)
            arrow_end = (float(p_end[0]) + 0.095 * ux, float(p_end[1]) + 0.095 * uy)
            _add_flat_arrow(scn, arrow_start, arrow_end, z=0.015, width=0.012, rgba=local_rgba, emission=0.44)
    elif vis.avoid_mode in ("CONTACT_STOP", "FAIL_SAFE") and vis.robot_xy is not None:
        rx, ry = float(vis.robot_xy[0]), float(vis.robot_xy[1])
        _add_flat_disc(scn, rx, ry, z=0.010, radius=0.28, half_height=0.0010, rgba=COLOR_LOCAL_STOP_HALO, emission=0.34)
        _add_flat_disc(scn, rx, ry, z=0.012, radius=0.068, half_height=0.0014, rgba=COLOR_LOCAL_STOP, emission=0.44)

    # 4. 规整对称 19 条常曲率弧线扇面（安全弧线蓝→青→绿渐隐，碰障弧线在撞击处截断为珊瑚红）
    if vis.local_candidates_xy:
        avail = int(scn.maxgeom) - int(scn.ngeom)
        if avail > 30:
            n_cands = len(vis.local_candidates_xy)
            col_flags = vis.local_candidates_colliding
            scores = vis.local_candidates_scores
            # 先绘制外缘/碰障弧线，再绘制中心高优弧线，视觉层次更立体干净
            for i in range(n_cands):
                if (int(scn.maxgeom) - int(scn.ngeom)) <= 10:
                    break
                is_col = bool(col_flags[i]) if i < len(col_flags) else False
                q_score = float(scores[i]) if i < len(scores) else 0.5
                _add_smooth_fan_arc(
                    scn,
                    vis.local_candidates_xy[i],
                    z=0.0052 if not is_col else 0.0046,
                    half_width=0.0048 if not is_col else 0.0042,
                    half_height=0.0007,
                    colliding=is_col,
                    quality_score=q_score,
                    max_segments=8,
                )

    # 5. Kuavo 4 Pro 头部 Livox Mid-360 实时激光点云命中（RoboCup Live Laser 亮绿）与跟踪障碍速度矢量（亮橙）
    if vis.lidar_points_xyz and (int(scn.maxgeom) - int(scn.ngeom)) > 16:
        pts_l = vis.lidar_points_xyz
        max_pts = min(len(pts_l), 36, max(0, int(scn.maxgeom) - int(scn.ngeom) - 10))
        pick_l = np.linspace(0, len(pts_l) - 1, max_pts).round().astype(int) if max_pts < len(pts_l) else np.arange(len(pts_l))
        laser_rgba = np.array([0.08, 1.00, 0.25, 0.92], dtype=np.float32)
        for idx in pick_l:
            if scn.ngeom >= scn.maxgeom:
                break
            lx, ly, lz = pts_l[int(idx)]
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                geom,
                type=int(mujoco.mjtGeom.mjGEOM_SPHERE),
                size=np.array([0.013, 0.0, 0.0], dtype=np.float64),
                pos=np.array([float(lx), float(ly), float(lz)], dtype=np.float64),
                mat=_IDENTITY_MAT,
                rgba=laser_rgba,
            )
            geom.emission = 0.55
            scn.ngeom += 1

    if vis.lidar_tracked_obstacles and (int(scn.maxgeom) - int(scn.ngeom)) > 6:
        track_ring_rgba = np.array([1.00, 0.55, 0.00, 0.30], dtype=np.float32)
        track_arrow_rgba = np.array([1.00, 0.55, 0.00, 0.96], dtype=np.float32)
        for ox, oy, orad, ovx, ovy, is_dyn in vis.lidar_tracked_obstacles[:4]:
            _add_flat_disc(scn, ox, oy, z=0.005, radius=orad + 0.04, half_height=0.0008, rgba=track_ring_rgba, emission=0.35)
            spd = math.hypot(ovx, ovy)
            if is_dyn and spd > 0.06:
                v_len = min(0.55, max(0.18, spd * 1.2))
                ux, uy = ovx / spd, ovy / spd
                _add_flat_arrow(scn, (ox, oy), (ox + ux * v_len, oy + uy * v_len), z=0.020, width=0.014, rgba=track_arrow_rgba, emission=0.45)

    return int(scn.ngeom) - start_n
