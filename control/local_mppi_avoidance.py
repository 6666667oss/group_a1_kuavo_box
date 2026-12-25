"""轻量纯 Python/NumPy 局部 MPPI 避障模块（面向 Kuavo 双足人形）。

核心机制移植自 RoboCup opl_dynamic_avoidance v2.1.0 的纯数学与安全底座：
1. contact_cost_of（移植自 contact_cost.hpp）：全预测时域单调递减碰障代价，产生推迟/绕开碰撞梯度；
2. yield_primitives（移植自 yield_primitives.hpp）：在采样尾部注入原地急停、左右侧移让行与弧线绕障基元；
3. 双圆持箱包络（躯干圆 + 前伸蓝箱圆）与静态障碍距离场（static_floor + static_margin）：精确保护手抱蓝箱不蹭障；
4. 静态障碍切线绕行引导（移植自 dynamic_obstacles_critic.cpp 的 detour 机制）+ 换边锁存（yield_switch_weight）；
5. StopOnFail 1.2 s 碰障停车保护（移植自 stop_on_fail_controller.cpp）：1.2 s 内存在动态碰撞风险时原地立定让行直至通道清空。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from control.trajectory import quintic_interp
from interfaces import StandPose


def _wrap_angle(angle: float) -> float:
    w = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if w <= -math.pi else w


def contact_cost_of(
    t_hit: float,
    horizon: float,
    stop_time: float = 1.2,
    cost: float = 1.0e6,
    flat_top: bool = False,
) -> float:
    """移植自 opl_dynamic_avoidance/src/contact_cost.hpp 的碰障代价纯函数。"""
    if flat_top:
        if t_hit <= stop_time or horizon <= stop_time:
            return float(cost)
        u = min((t_hit - stop_time) / (horizon - stop_time), 1.0)
        return float(cost * (1.0 - 0.9 * u))
    return float(cost * (1.0 - 0.9 * min(t_hit / max(horizon, 1e-6), 1.0)))


@dataclass(frozen=True)
class StaticRectObstacle:
    """轴对齐 2D 静态矩形障碍（如料架、工作台）。"""

    cx: float
    cy: float
    hx: float
    hy: float
    name: str = "rect"
    z_max: float = 0.82


@dataclass(frozen=True)
class CircleObstacle:
    """2D 圆形静态或匀速预测动态障碍（如通道料车、移动工人）。"""

    x: float
    y: float
    radius: float
    vx: float = 0.0
    vy: float = 0.0
    is_dynamic: bool = False
    name: str = "circle"
    z_min: float = 0.0
    z_max: float = 0.96


@dataclass
class AvoidanceDecision:
    """单周期局部 MPPI 避障决策输出（交给 FreebaseNavigator 做双足动力学滤波）。"""

    v_des: float
    vy_des: float
    wz_des: float
    force_stop: bool
    active: bool
    mode: str  # "PASSTHROUGH" / "MPPI_CLEAR" / "MPPI_DETOUR" / "MPPI_YIELD" / "CONTACT_STOP"
    min_clearance_m: float
    min_hit_time_s: Optional[float] = None
    used_primitive: bool = False
    best_traj_xy: Tuple[Tuple[float, float], ...] = ()
    candidate_trajs_xy: Tuple[Tuple[Tuple[float, float], ...], ...] = ()
    detour_waypoints_xy: Tuple[Tuple[float, float], ...] = ()
    guide_target_xy: Optional[Tuple[float, float]] = None


@dataclass
class LocalMPPIConfig:
    """适配 Kuavo 自由浮动双足（双圆持箱包络 + 低速全向）的 MPPI 参数。"""

    horizon_steps: int = 24
    dt_s: float = 0.12                 # 预测时域 = 2.88 s
    num_samples: int = 128             # 高斯采样条数（再追加确定性让行/绕行基元）
    temperature: float = 10.0
    torso_radius_m: float = 0.25
    box_forward_offset_m: float = 0.34 # 持箱时蓝箱中心相对 base_link 前伸距离
    box_radius_m: float = 0.24         # 蓝箱+双掌外包圆半径（覆盖 0.24×0.34 m 及双掌）
    static_floor_m: float = 0.08       # 致命净空底线
    static_margin_m: float = 0.26      # 静态障碍软排斥区宽度
    dynamic_margin_m: float = 0.16     # 动态障碍安全缓冲
    repulsion_distance_m: float = 0.55 # 动态社交排斥距离
    contact_stop_time_s: float = 1.2   # v2.1.0 碰人停车前瞻窗口
    contact_binary_cost: float = 1.0e6
    static_collision_cost: float = 2.0e6
    yield_switch_weight: float = 40.0
    activate_dist_m: float = 1.75      # 障碍进入此距离才接管巡航
    near_dock_release_m: float = 0.30  # 距最终工位 < 30 cm 交还精准停靠导航
    seed: int = 2026
    # 内部精确安全几何参数（保持上方旧双圆字段与历史契约 100% 兼容）
    safety_box_forward_m: float = 0.295
    safety_box_half_x_m: float = 0.120
    safety_box_half_y_m: float = 0.170
    safety_box_inflate_m: float = 0.020
    safety_hand_y_pad_m: float = 0.025
    empty_arm_radius_m: float = 0.345
    arm_sweep_margin_m: float = 0.050
    arm_sweep_tracking_margin_m: float = 0.020
    static_hard_margin_m: float = 0.050
    dynamic_hard_margin_m: float = 0.080

    @classmethod
    def from_control_config(cls, control_config: Optional[Dict[str, Any]] = None) -> "LocalMPPIConfig":
        """从 control_freebase_config.yaml 的 avoidance 段加载安全参数（未配置项使用默认值）。"""
        cfg = cls()
        if not control_config:
            return cfg
        av = control_config.get("avoidance", {})
        if not isinstance(av, dict):
            return cfg
        for field_name in (
            "safety_box_forward_m",
            "safety_box_half_x_m",
            "safety_box_half_y_m",
            "safety_box_inflate_m",
            "safety_hand_y_pad_m",
            "empty_arm_radius_m",
            "arm_sweep_margin_m",
            "arm_sweep_tracking_margin_m",
            "static_hard_margin_m",
            "dynamic_hard_margin_m",
        ):
            if field_name in av and av[field_name] is not None:
                setattr(cfg, field_name, float(av[field_name]))
        return cfg


def compute_arm_fade_q(q_start_14: np.ndarray, elapsed_s: float, duration_s: float = 0.45) -> np.ndarray:
    """计算 RETURN_HOME 垂臂过渡的 14-DOF 关节轨迹（离线扫掠预检查与运行时严格共享同一公式）。"""
    s_fade = quintic_interp(elapsed_s, duration_s)
    q_fade = np.asarray(q_start_14, dtype=np.float64).reshape(14) * (1.0 - s_fade)
    back_arc = 0.42 * math.sin(math.pi * s_fade)
    q_fade[0] += back_arc
    q_fade[7] += back_arc
    return q_fade


@dataclass(frozen=True)
class ArmSweepResult:
    """离线双臂胶囊扫掠预检查结果。"""

    safe: bool
    raw_min_clearance_m: float
    conservative_clearance_m: float
    worst_geom_name: str
    worst_time_s: float
    sampling_err_m: float


class ArmSweepChecker:
    """基于隔离 MjData 的双臂/双手碰撞体扫掠预检查与 100 Hz 实时净空监控器。"""

    DEFAULT_ARM_BODY_GEOMS: Tuple[str, ...] = (
        "l_upperarm_col",
        "r_upperarm_col",
        "l_forearm_col",
        "r_forearm_col",
    )

    def __init__(
        self,
        model: mujoco.MjModel,
        left_arm_joints: Sequence[str],
        right_arm_joints: Sequence[str],
        arm_geom_names: Sequence[str],
        base_freejoint_name: str = "base_freejoint",
    ) -> None:
        self.model = model
        self._sweep_data = mujoco.MjData(model)
        free_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, base_freejoint_name)
        self._base_free_qpos_adr = int(model.jnt_qposadr[free_jid]) if free_jid >= 0 else -1

        self._arm_qpos_adrs: List[int] = []
        for jn in list(left_arm_joints) + list(right_arm_joints):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid >= 0:
                self._arm_qpos_adrs.append(int(model.jnt_qposadr[jid]))

        self._geom_ids: List[int] = []
        self._geom_names: List[str] = []
        seen: set[int] = set()
        for gn in list(self.DEFAULT_ARM_BODY_GEOMS) + list(arm_geom_names):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
            if gid >= 0 and gid not in seen:
                seen.add(gid)
                self._geom_ids.append(int(gid))
                self._geom_names.append(str(gn))

    def _geom_circle_clearance_xy(
        self,
        data: mujoco.MjData,
        gid: int,
        ox: float,
        oy: float,
        obs_r: float,
        obs_z_min: float,
        obs_z_max: float,
    ) -> float:
        """计算单个手臂/手掌碰撞体与竖直圆柱障碍在高度交叠时的保守平面净空。"""
        m = self.model
        gtype = int(m.geom_type[gid])
        center = data.geom_xpos[gid]
        R = data.geom_xmat[gid].reshape(3, 3)
        sz = m.geom_size[gid]

        if gtype in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            r_arm = float(sz[0])
            half_len = float(sz[1])
            axis = R[:, 2]
            p_a = center - half_len * axis
            p_b = center + half_len * axis
            z_pad = r_arm if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE else r_arm * math.hypot(float(axis[0]), float(axis[1]))
            g_z_min = min(float(p_a[2]), float(p_b[2])) - z_pad
            g_z_max = max(float(p_a[2]), float(p_b[2])) + z_pad
            if g_z_max < obs_z_min or g_z_min > obs_z_max:
                return float("inf")
            ab_x = float(p_b[0] - p_a[0])
            ab_y = float(p_b[1] - p_a[1])
            ao_x = ox - float(p_a[0])
            ao_y = oy - float(p_a[1])
            denom = ab_x * ab_x + ab_y * ab_y
            u = 0.0 if denom < 1e-12 else max(0.0, min(1.0, (ao_x * ab_x + ao_y * ab_y) / denom))
            px = float(p_a[0]) + u * ab_x
            py = float(p_a[1]) + u * ab_y
            return math.hypot(px - ox, py - oy) - r_arm - obs_r

        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            r_bound = float(np.linalg.norm(sz[:3]))
            if float(center[2]) + r_bound < obs_z_min or float(center[2]) - r_bound > obs_z_max:
                return float("inf")
            # 盒体在水平面保守投影半径
            xy_rad = float(
                abs(R[0, 0]) * sz[0] + abs(R[0, 1]) * sz[1] + abs(R[0, 2]) * sz[2]
            )
            yy_rad = float(
                abs(R[1, 0]) * sz[0] + abs(R[1, 1]) * sz[1] + abs(R[1, 2]) * sz[2]
            )
            r_xy = math.hypot(xy_rad, yy_rad)
            return math.hypot(float(center[0]) - ox, float(center[1]) - oy) - r_xy - obs_r

        r_sph = float(np.max(sz[:3]))
        if float(center[2]) + r_sph < obs_z_min or float(center[2]) - r_sph > obs_z_max:
            return float("inf")
        return math.hypot(float(center[0]) - ox, float(center[1]) - oy) - r_sph - obs_r

    def check_current_arm_clearance(
        self,
        data: mujoco.MjData,
        obstacles: Sequence[CircleObstacle],
    ) -> Tuple[float, str]:
        """100 Hz 实时单帧手臂/手部净空检查（直接读取实时 data.geom_xpos，零 FK 开销）。"""
        if not obstacles or not self._geom_ids:
            return float("inf"), ""
        min_gap = float("inf")
        worst_name = ""
        for obs in obstacles:
            for gid, gname in zip(self._geom_ids, self._geom_names):
                g = self._geom_circle_clearance_xy(data, gid, obs.x, obs.y, obs.radius, obs.z_min, obs.z_max)
                if g < min_gap:
                    min_gap = g
                    worst_name = gname
        return min_gap, worst_name

    def check_arm_fade_trajectory(
        self,
        base_pose: StandPose,
        base_z: float,
        q_arm_start_14: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        duration_s: float = 0.45,
        dt_sample: float = 0.01,
        tracking_margin_m: float = 0.020,
        required_margin_m: float = 0.050,
        base_qpos_template: Optional[np.ndarray] = None,
        traj_fn: Optional[Callable[[np.ndarray, float, float], np.ndarray]] = None,
    ) -> ArmSweepResult:
        """在隔离 MjData 上按 0.01 s 间隔对完整垂臂轨迹（默认 46 姿态）执行精确胶囊扫掠检查。"""
        if not obstacles or not self._geom_ids or self._base_free_qpos_adr < 0:
            return ArmSweepResult(True, float("inf"), float("inf"), "", 0.0, 0.0)

        fn = compute_arm_fade_q if traj_fn is None else traj_fn
        sd = self._sweep_data
        if base_qpos_template is not None:
            sd.qpos[:] = base_qpos_template[:]
        else:
            mujoco.mj_resetData(self.model, sd)

        sd.qpos[self._base_free_qpos_adr : self._base_free_qpos_adr + 7] = [
            float(base_pose.x),
            float(base_pose.y),
            float(base_z),
            math.cos(0.5 * float(base_pose.yaw)),
            0.0,
            0.0,
            math.sin(0.5 * float(base_pose.yaw)),
        ]

        n_steps = max(1, int(round(duration_s / max(dt_sample, 1e-3))))
        min_gap = float("inf")
        worst_geom = ""
        worst_t = 0.0
        prev_centers: Optional[np.ndarray] = None
        max_step_disp = 0.0

        for k in range(n_steps + 1):
            t_k = min(duration_s, k * dt_sample)
            q14 = fn(q_arm_start_14, t_k, duration_s)
            for adr, val in zip(self._arm_qpos_adrs, q14):
                sd.qpos[adr] = float(val)
            mujoco.mj_fwdPosition(self.model, sd)

            cur_centers = np.array([sd.geom_xpos[gid] for gid in self._geom_ids], dtype=np.float64)
            if prev_centers is not None:
                disp = float(np.max(np.linalg.norm(cur_centers - prev_centers, axis=1)))
                if disp > max_step_disp:
                    max_step_disp = disp
            prev_centers = cur_centers

            for obs in obstacles:
                ox_t = obs.x + (obs.vx * t_k if obs.is_dynamic else 0.0)
                oy_t = obs.y + (obs.vy * t_k if obs.is_dynamic else 0.0)
                for gid, gname in zip(self._geom_ids, self._geom_names):
                    g = self._geom_circle_clearance_xy(sd, gid, ox_t, oy_t, obs.radius, obs.z_min, obs.z_max)
                    if g < min_gap:
                        min_gap = g
                        worst_geom = gname
                        worst_t = t_k

        sampling_err = 0.5 * max_step_disp
        conservative = min_gap - float(tracking_margin_m) - sampling_err
        return ArmSweepResult(
            safe=(conservative >= float(required_margin_m)),
            raw_min_clearance_m=float(min_gap),
            conservative_clearance_m=float(conservative),
            worst_geom_name=worst_geom,
            worst_time_s=float(worst_t),
            sampling_err_m=float(sampling_err),
        )

    def find_safe_arm_fade_pose(
        self,
        base_pose: StandPose,
        base_z: float,
        q_arm_start_14: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        static_rects: Sequence[StaticRectObstacle],
        duration_s: float = 0.45,
        tracking_margin_m: float = 0.020,
        required_margin_m: float = 0.050,
        base_qpos_template: Optional[np.ndarray] = None,
    ) -> Optional[StandPose]:
        """当当前站位垂臂扫掠不安全时，在开阔走廊方向搜索距离最短且无桌/柱冲突的安全垂臂站位。"""
        # 优先沿当前机器人的横向（垂直于朝向）向远离最近障碍的一侧微移，其次微调前后退离
        fx, fy = math.cos(base_pose.yaw), math.sin(base_pose.yaw)
        lx, ly = -fy, fx
        # 确定远离最近障碍物的首选横向符号
        pref_sign = 1.0
        if obstacles:
            nearest = min(obstacles, key=lambda o: math.hypot(o.x - base_pose.x, o.y - base_pose.y))
            lat_obs = (nearest.x - base_pose.x) * lx + (nearest.y - base_pose.y) * ly
            pref_sign = -1.0 if lat_obs >= 0.0 else 1.0

        lat_offsets = [0.0, 0.10, 0.16, 0.22, 0.28, 0.34, 0.40]
        fwd_offsets = [0.0, -0.08, 0.08]
        candidates: List[Tuple[float, StandPose]] = []
        for sign in (pref_sign, -pref_sign):
            for dl in lat_offsets:
                if dl == 0.0 and sign != pref_sign:
                    continue
                for df in fwd_offsets:
                    cx = base_pose.x + sign * dl * lx + df * fx
                    cy = base_pose.y + sign * dl * ly + df * fy
                    cand = StandPose(x=cx, y=cy, yaw=base_pose.yaw)
                    # 检查底座到工作台/料架的躯干净空（>= 0.26 m）
                    rect_ok = True
                    for rect in static_rects:
                        dx_r = abs(cx - rect.cx) - rect.hx
                        dy_r = abs(cy - rect.cy) - rect.hy
                        dist_r = math.hypot(max(dx_r, 0.0), max(dy_r, 0.0)) + min(max(dx_r, dy_r), 0.0)
                        if dist_r < 0.26:
                            rect_ok = False
                            break
                    if not rect_ok:
                        continue
                    dist_move = math.hypot(cx - base_pose.x, cy - base_pose.y)
                    candidates.append((dist_move, cand))

        candidates.sort(key=lambda item: item[0])
        for _, cand in candidates:
            res = self.check_arm_fade_trajectory(
                base_pose=cand,
                base_z=base_z,
                q_arm_start_14=q_arm_start_14,
                obstacles=obstacles,
                duration_s=duration_s,
                tracking_margin_m=tracking_margin_m,
                required_margin_m=required_margin_m,
                base_qpos_template=base_qpos_template,
            )
            if res.safe:
                return cand
        return None


class LocalMPPIAvoidance:
    """纯 NumPy 向量化局部 MPPI 避障器（支持双圆持箱包络、静态切线绕行与动态 1.2 s 碰人停车）。"""

    def __init__(
        self,
        config: Optional[LocalMPPIConfig] = None,
        static_rects: Optional[Sequence[StaticRectObstacle]] = None,
    ) -> None:
        self.cfg = config or LocalMPPIConfig()
        self.static_rects: List[StaticRectObstacle] = list(static_rects or [])
        self._rng = np.random.default_rng(self.cfg.seed)
        self._last_cmd = np.zeros(3, dtype=np.float64)
        self._committed_side: int = 0  # +1 左侧绕行, -1 右侧绕行, 0 未锁定
        self._detour_waypoints: List[StandPose] = []
        self._detour_target_key: Optional[Tuple[float, float]] = None
        self._contact_stop_active: bool = False
        self._contact_stop_hold_until_s: float = -1.0
        self._last_decision: Optional[AvoidanceDecision] = None
        self._last_eval_time_s: float = -1.0

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.cfg.seed)
        self._last_cmd.fill(0.0)
        self._committed_side = 0
        self._detour_waypoints = []
        self._detour_target_key = None
        self._contact_stop_active = False
        self._contact_stop_hold_until_s = -1.0
        self._last_decision = None
        self._last_eval_time_s = -1.0

    @staticmethod
    def _rect_signed_gap(px: np.ndarray, py: np.ndarray, rect: StaticRectObstacle, r_body: float) -> np.ndarray:
        dx = np.abs(px - rect.cx) - rect.hx
        dy = np.abs(py - rect.cy) - rect.hy
        outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        inside = np.minimum(np.maximum(dx, dy), 0.0)
        return (outside + inside) - r_body

    def _footprint_circle_gap(
        self,
        px: np.ndarray,
        py: np.ndarray,
        yaw: np.ndarray,
        ox: np.ndarray | float,
        oy: np.ndarray | float,
        r_obs: float,
        carrying: bool,
    ) -> np.ndarray:
        """双圆包络到圆形障碍的最小表面净空（持箱时同时校核躯干圆与前伸蓝箱圆）。"""
        gap_torso = np.hypot(px - ox, py - oy) - (r_obs + self.cfg.torso_radius_m)
        if not carrying:
            return gap_torso
        bx = px + self.cfg.box_forward_offset_m * np.cos(yaw)
        by = py + self.cfg.box_forward_offset_m * np.sin(yaw)
        gap_box = np.hypot(bx - ox, by - oy) - (r_obs + self.cfg.box_radius_m)
        return np.minimum(gap_torso, gap_box)

    def _footprint_rect_gap(
        self,
        px: np.ndarray,
        py: np.ndarray,
        yaw: np.ndarray,
        rect: StaticRectObstacle,
        carrying: bool,
    ) -> np.ndarray:
        gap_torso = self._rect_signed_gap(px, py, rect, self.cfg.torso_radius_m)
        if not carrying:
            return gap_torso
        bx = px + self.cfg.box_forward_offset_m * np.cos(yaw)
        by = py + self.cfg.box_forward_offset_m * np.sin(yaw)
        gap_box = self._rect_signed_gap(bx, by, rect, self.cfg.box_radius_m)
        return np.minimum(gap_torso, gap_box)

    def current_min_clearance(
        self,
        pose: StandPose,
        obstacles: Sequence[CircleObstacle],
        carrying: bool,
    ) -> float:
        """历史双圆代理净空（严格保持与既有测试契约 100% 兼容）。"""
        px = np.array([[pose.x]], dtype=np.float64)
        py = np.array([[pose.y]], dtype=np.float64)
        yw = np.array([[pose.yaw]], dtype=np.float64)
        min_gap = float("inf")
        for obs in obstacles:
            g = float(self._footprint_circle_gap(px, py, yw, obs.x, obs.y, obs.radius, carrying)[0, 0])
            min_gap = min(min_gap, g)
        return min_gap

    def safety_footprint_circle_gap(
        self,
        px: np.ndarray,
        py: np.ndarray,
        yaw: np.ndarray,
        ox: np.ndarray | float,
        oy: np.ndarray | float,
        r_obs: float,
        carrying: bool,
        arm_raised: bool = False,
        obs_z_max: float = 0.96,
    ) -> np.ndarray:
        """内部姿态相关安全包络净空（持箱用真实前伸 0.295 m 朝向 OBB + 手掌/躯干；空手计入前臂肩宽 0.345 m）。"""
        if not carrying:
            if obs_z_max >= 0.85:
                r_body = 0.29 if arm_raised else self.cfg.empty_arm_radius_m
            else:
                r_body = self.cfg.torso_radius_m
            return np.hypot(px - ox, py - oy) - (r_obs + r_body)

        # 持箱：躯干圆 (0.26 m) 与前伸 0.295 m 朝向蓝箱 OBB（含双掌横向余量）取最小值
        gap_torso = np.hypot(px - ox, py - oy) - (r_obs + 0.26)
        c_y = np.cos(yaw)
        s_y = np.sin(yaw)
        bx = px + self.cfg.safety_box_forward_m * c_y
        by = py + self.cfg.safety_box_forward_m * s_y
        rel_x = ox - bx
        rel_y = oy - by
        # 投影到蓝箱局部系（+X 短边前向, +Y 长边左向）
        loc_x = c_y * rel_x + s_y * rel_y
        loc_y = -s_y * rel_x + c_y * rel_y
        hx = self.cfg.safety_box_half_x_m + self.cfg.safety_box_inflate_m
        hy = self.cfg.safety_box_half_y_m + self.cfg.safety_box_inflate_m + self.cfg.safety_hand_y_pad_m
        dx = np.abs(loc_x) - hx
        dy = np.abs(loc_y) - hy
        outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        inside = np.minimum(np.maximum(dx, dy), 0.0)
        gap_box_obb = (outside + inside) - r_obs
        return np.minimum(gap_torso, gap_box_obb)

    def current_safety_clearance(
        self,
        pose: StandPose,
        obstacles: Sequence[CircleObstacle],
        carrying: bool,
        arm_raised: bool = False,
    ) -> float:
        """在线内部安全几何净空（与历史双圆代理 current_min_clearance 明确分离）。"""
        px = np.array([[pose.x]], dtype=np.float64)
        py = np.array([[pose.y]], dtype=np.float64)
        yw = np.array([[pose.yaw]], dtype=np.float64)
        min_gap = float("inf")
        for obs in obstacles:
            g = float(
                self.safety_footprint_circle_gap(
                    px, py, yw, obs.x, obs.y, obs.radius, carrying=carrying, arm_raised=arm_raised, obs_z_max=obs.z_max
                )[0, 0]
            )
            min_gap = min(min_gap, g)
        return min_gap

    def _compute_detour_subgoal(
        self,
        pose: StandPose,
        target: StandPose,
        obstacles: Sequence[CircleObstacle],
        carrying: bool,
    ) -> Tuple[StandPose, bool]:
        """借鉴 v2.1.0 detour 逻辑：当静态障碍阻挡 pose->target 视线时，锁存双切角绕行路点（世界系稳定，不随位移翻边）。"""
        target_key = (round(target.x, 2), round(target.y, 2))
        if self._detour_target_key != target_key:
            self._detour_target_key = target_key
            self._detour_waypoints = []
            self._committed_side = 0

        dx = target.x - pose.x
        dy = target.y - pose.y
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.20:
            self._detour_waypoints = []
            return target, False

        ux, uy = dx / seg_len, dy / seg_len
        lnx, lny = -uy, ux

        # 绕障安全横向半径：切向通行时躯干与前伸蓝箱横向半宽均约 0.25 m，留足转弯时蓝箱外摆余量
        eff_r = 0.46 if carrying else 0.34

        def find_blocking() -> Optional[CircleObstacle]:
            blk: Optional[CircleObstacle] = None
            best_p = float("inf")
            for obs in obstacles:
                if obs.is_dynamic:
                    continue
                rx, ry = obs.x - pose.x, obs.y - pose.y
                proj = rx * ux + ry * uy
                t_seg = max(0.0, min(1.0, proj / seg_len))
                if t_seg <= 0.02 or t_seg >= 0.96:
                    continue
                cx = pose.x + t_seg * dx
                cy = pose.y + t_seg * dy
                seg_dist = math.hypot(obs.x - cx, obs.y - cy)
                obs_to_target = math.hypot(obs.x - target.x, obs.y - target.y)
                eff_thresh = min(obs.radius + eff_r, max(obs.radius + 0.26, obs_to_target - 0.04))
                if seg_dist < eff_thresh and proj < best_p:
                    best_p = proj
                    blk = obs
            return blk

        blocking = find_blocking()

        # 若已锁存绕行路点：先推进/弹出已到达路点；若直达终点视线已彻底清空则提前结束绕行
        if self._detour_waypoints:
            if blocking is None:
                self._detour_waypoints = []
                return target, False
            while self._detour_waypoints:
                wp0 = self._detour_waypoints[0]
                if math.hypot(pose.x - wp0.x, pose.y - wp0.y) < 0.26:
                    self._detour_waypoints.pop(0)
                else:
                    break
            if self._detour_waypoints:
                return self._detour_waypoints[0], True

        if blocking is None:
            return target, False

        # 计算左右两侧“入弯切角 wp1 + 出弯切角 wp2”稳定绕行折线，择优选择远离料架/工作台的一侧
        side_offset = blocking.radius + eff_r + 0.12
        along_half = 0.50 * side_offset
        candidates: List[Tuple[float, int, List[StandPose]]] = []
        for side in (+1, -1):
            cx = blocking.x + side * side_offset * lnx
            cy = blocking.y + side * side_offset * lny
            w1x, w1y = cx - along_half * ux, cy - along_half * uy
            w2x, w2y = cx + along_half * ux, cy + along_half * uy
            sample_pts = [
                (0.5 * (pose.x + w1x), 0.5 * (pose.y + w1y)),
                (w1x, w1y),
                (cx, cy),
                (w2x, w2y),
                (0.5 * (w2x + target.x), 0.5 * (w2y + target.y)),
            ]
            px = np.array([[p[0] for p in sample_pts]], dtype=np.float64)
            py = np.array([[p[1] for p in sample_pts]], dtype=np.float64)
            min_rect_gap = float("inf")
            for rect in self.static_rects:
                g = float(np.min(self._rect_signed_gap(px, py, rect, self.cfg.torso_radius_m)))
                min_rect_gap = min(min_rect_gap, g)
            rect_pen = (
                (20.0 if min_rect_gap < 0.0 else 0.0)
                + 18.0 * max(0.0, 0.30 - min_rect_gap) ** 2
                + 8.0 * max(0.0, 0.22 - min_rect_gap)
            )
            switch_pen = 0.9 if (self._committed_side != 0 and side != self._committed_side) else 0.0
            detour_len = (
                math.hypot(w1x - pose.x, w1y - pose.y)
                + math.hypot(w2x - w1x, w2y - w1y)
                + math.hypot(target.x - w2x, target.y - w2y)
            )
            wp1 = StandPose(x=w1x, y=w1y, yaw=math.atan2(w2y - w1y, w2x - w1x))
            wp2 = StandPose(x=w2x, y=w2y, yaw=math.atan2(target.y - w2y, target.x - w2x))
            wps = [wp1, wp2]
            if math.hypot(pose.x - w1x, pose.y - w1y) < 0.26:
                wps = [wp2]
            score = detour_len + rect_pen + switch_pen
            candidates.append((score, side, wps))

        candidates.sort(key=lambda item: item[0])
        _, chosen_side, chosen_wps = candidates[0]
        self._committed_side = chosen_side
        self._detour_waypoints = list(chosen_wps)
        return self._detour_waypoints[0], True

    def _build_primitives(
        self,
        pose: StandPose,
        guide_target: StandPose,
        v_max: float,
        vy_max: float,
        wz_max: float,
    ) -> np.ndarray:
        """构建确定性让行/绕行基元控制序列，形状 (P, H, 3) -> [vx, vy, wz]。"""
        H = self.cfg.horizon_steps
        dt = self.cfg.dt_s
        dx = guide_target.x - pose.x
        dy = guide_target.y - pose.y
        heading_goal = math.atan2(dy, dx)

        prims: List[np.ndarray] = []

        # 基元 0：原地立定急停（v2.1.0 安全兜底基元）
        prims.append(np.zeros((H, 3), dtype=np.float64))

        def make_arc(target_yaw: float, v_cmd: float, vy_cmd: float = 0.0, stop_after: int = H) -> np.ndarray:
            seq = np.zeros((H, 3), dtype=np.float64)
            yaw = pose.yaw
            for j in range(min(H, stop_after)):
                err = _wrap_angle(target_yaw - yaw)
                wz = float(np.clip(err / max(dt * 1.6, 0.16), -wz_max, wz_max))
                fwd_scale = max(0.0, math.cos(min(abs(err), 0.5 * math.pi))) ** 2
                seq[j, 0] = v_cmd * fwd_scale
                seq[j, 1] = vy_cmd
                seq[j, 2] = wz
                yaw = _wrap_angle(yaw + wz * dt)
            return seq

        # 基元 1–2：直奔引导目标（全速 / 低速）
        prims.append(make_arc(heading_goal, v_max))
        prims.append(make_arc(heading_goal, 0.45 * v_max))

        # 基元 3–8：左右 ±35° / ±60° / ±90° 绕障弧线
        for deg in (35.0, -35.0, 60.0, -60.0, 90.0, -90.0):
            prims.append(make_arc(_wrap_angle(heading_goal + math.radians(deg)), 0.88 * v_max))

        # 基元 9–12：移植自 yield_primitives.hpp 的“左右全向侧移后停”近/远让行基元
        for sign in (+1.0, -1.0):
            for stop_steps in (6, 12):
                seq = np.zeros((H, 3), dtype=np.float64)
                seq[:stop_steps, 1] = sign * vy_max
                prims.append(seq)

        # 基元 13–14：左前/右前斜向错车基元
        for sign in (+1.0, -1.0):
            prims.append(make_arc(_wrap_angle(heading_goal + sign * math.radians(25.0)), 0.72 * v_max, sign * 0.65 * vy_max))

        # 基元 15–16：强制逆时针(+wz) / 顺时针(-wz) 大角度掉头再前进基元
        # 避免持箱掉头时短角方向恰好把前伸蓝箱扫进障碍柱而陷入局部僵持
        for turn_sign in (+1.0, -1.0):
            seq = np.zeros((H, 3), dtype=np.float64)
            yaw = pose.yaw
            aligned = False
            for j in range(H):
                err = _wrap_angle(heading_goal - yaw)
                if aligned or abs(err) < 0.30:
                    aligned = True
                    wz = float(np.clip(err / max(dt * 1.6, 0.16), -wz_max, wz_max))
                    seq[j, 0] = v_max * max(0.0, math.cos(min(abs(err), 0.5 * math.pi))) ** 2
                    seq[j, 2] = wz
                else:
                    seq[j, 0] = 0.0
                    seq[j, 2] = turn_sign * wz_max
                yaw = _wrap_angle(yaw + seq[j, 2] * dt)
            prims.append(seq)

        return np.stack(prims, axis=0)

    def compute_avoidance_cmd(
        self,
        pose: StandPose,
        target: StandPose,
        obstacles: Sequence[CircleObstacle],
        sim_time_s: float,
        carrying: bool,
        eval_period_s: float = 0.05,
    ) -> AvoidanceDecision:
        """运行一次 MPPI 采样打分 + 静态切线绕行 + v2.1.0 1.2 s 动态碰障停车保护。"""
        dist_goal = math.hypot(target.x - pose.x, target.y - pose.y)
        cur_gap = self.current_min_clearance(pose, obstacles, carrying)

        if (not obstacles) or dist_goal <= self.cfg.near_dock_release_m:
            self._committed_side = 0
            self._contact_stop_active = False
            return AvoidanceDecision(0.0, 0.0, 0.0, False, False, "PASSTHROUGH", cur_gap)

        nearest_obs_center = min(math.hypot(o.x - pose.x, o.y - pose.y) for o in obstacles)
        if nearest_obs_center > self.cfg.activate_dist_m:
            self._committed_side = 0
            self._contact_stop_active = False
            return AvoidanceDecision(0.0, 0.0, 0.0, False, False, "PASSTHROUGH", cur_gap)

        if (
            self._last_decision is not None
            and self._last_eval_time_s >= 0.0
            and (sim_time_s - self._last_eval_time_s) < eval_period_s
        ):
            return self._last_decision

        self._last_eval_time_s = float(sim_time_s)
        H = self.cfg.horizon_steps
        dt = self.cfg.dt_s
        horizon = H * dt

        v_max = 0.23 if carrying else 0.28
        v_min = -0.05 if carrying else -0.08
        vy_max = 0.13 if carrying else 0.17
        wz_max = 0.45 if carrying else 0.55

        # 若静态障碍直接挡在 pose->target 路径上，生成绕行切线引导子目标
        guide_target, detour_guided = self._compute_detour_subgoal(pose, target, obstacles, carrying)

        # 若已绕过静态障碍且距离最终工位 < 0.42 m、周围无动态近障，则提前交还 FreebaseNavigator 精准对准停靠
        has_near_dyn = any(
            o.is_dynamic and math.hypot(o.x - pose.x, o.y - pose.y) < 0.90 for o in obstacles
        )
        if (not detour_guided) and (not has_near_dyn) and dist_goal <= 0.42 and cur_gap > 0.10:
            self._last_decision = None
            return AvoidanceDecision(0.0, 0.0, 0.0, False, False, "PASSTHROUGH", cur_gap)

        prims = self._build_primitives(pose, guide_target, v_max, vy_max, wz_max)
        K_noise = self.cfg.num_samples

        base_nom = 0.55 * prims[1] + 0.45 * self._last_cmd[None, :]
        noise = np.empty((K_noise, H, 3), dtype=np.float64)
        noise[:, :, 0] = self._rng.normal(0.0, 0.09, size=(K_noise, H))
        noise[:, :, 1] = self._rng.normal(0.0, 0.08, size=(K_noise, H))
        noise[:, :, 2] = self._rng.normal(0.0, 0.22, size=(K_noise, H))
        for j in range(1, H):
            noise[:, j, :] = 0.68 * noise[:, j - 1, :] + 0.32 * noise[:, j, :]

        noisy_u = base_nom[None, :, :] + noise
        noisy_u[:, :, 0] = np.clip(noisy_u[:, :, 0], v_min, v_max)
        noisy_u[:, :, 1] = np.clip(noisy_u[:, :, 1], -vy_max, vy_max)
        noisy_u[:, :, 2] = np.clip(noisy_u[:, :, 2], -wz_max, wz_max)

        U = np.concatenate([noisy_u, prims], axis=0)
        K_tot = U.shape[0]
        stop_prim_idx = K_noise

        vx, vy, wz = U[:, :, 0], U[:, :, 1], U[:, :, 2]
        yaw_traj = pose.yaw + np.cumsum(wz * dt, axis=1)
        yaw_prev = np.concatenate([np.full((K_tot, 1), pose.yaw), yaw_traj[:, :-1]], axis=1)
        cy, sy = np.cos(yaw_prev), np.sin(yaw_prev)
        px = pose.x + np.cumsum((vx * cy - vy * sy) * dt, axis=1)
        py = pose.y + np.cumsum((vx * sy + vy * cy) * dt, axis=1)

        # 1. 目标推进代价（朝向 guide_target 推进 + 航向对准 + 平滑项）
        dist_traj = np.hypot(px - guide_target.x, py - guide_target.y)
        cost = 26.0 * dist_traj[:, -1] + 6.0 * np.mean(dist_traj, axis=1)
        heading_to_guide = np.arctan2(guide_target.y - py[:, -1], guide_target.x - px[:, -1])
        cost += 4.5 * (1.0 - np.cos(heading_to_guide - yaw_traj[:, -1]))
        cost += 2.2 * np.mean(vy ** 2, axis=1) / max(vy_max ** 2, 1e-4)
        cost += 1.0 * np.mean(wz ** 2, axis=1) / max(wz_max ** 2, 1e-4)
        cost += 1.2 * np.sum((U[:, 0, :] - self._last_cmd[None, :]) ** 2, axis=1)

        # 2. 静态矩形障碍（料架/工作台台面高 0.80 m，低于持箱高度 1.02 m，仅校核躯干底盘防撞，允许蓝箱正常悬停于台面上方）
        for rect in self.static_rects:
            gap = self._rect_signed_gap(px, py, rect, 0.16)
            hit_mask = gap < 0.02
            any_hit = np.any(hit_mask, axis=1)
            first_idx = np.argmax(hit_mask, axis=1)
            t_hits = np.where(any_hit, (first_idx + 1) * dt, np.inf)
            for k in np.nonzero(any_hit)[0]:
                cost[k] += contact_cost_of(
                    float(t_hits[k]),
                    horizon=horizon,
                    stop_time=self.cfg.contact_stop_time_s,
                    cost=self.cfg.static_collision_cost,
                    flat_top=False,
                )
            pen = np.clip(0.02 - gap, 0.0, None)
            cost += 3000.0 * np.mean(pen ** 2, axis=1) + 600.0 * np.mean(pen, axis=1)
            in_margin = np.clip(0.14 - gap, 0.0, None)
            cost += 120.0 * np.mean(in_margin ** 2, axis=1)

        # 3. 走廊静态/动态圆形障碍预测与 v2.1.0 contact_cost_of 碰撞代价
        t_grid = (np.arange(1, H + 1, dtype=np.float64) * dt)[None, :]
        dyn_min_hit_s = np.full(K_tot, np.inf, dtype=np.float64)
        has_dynamic = False
        corridor_blocking_soon = False

        for obs in obstacles:
            if obs.is_dynamic:
                has_dynamic = True
                ox = obs.x + obs.vx * t_grid
                oy = obs.y + obs.vy * t_grid
                gap = self._footprint_circle_gap(px, py, yaw_traj, ox, oy, obs.radius, carrying)
                hit_mask = gap < self.cfg.dynamic_margin_m
                any_hit = np.any(hit_mask, axis=1)
                first_idx = np.argmax(hit_mask, axis=1)
                t_hits = np.where(any_hit, (first_idx + 1) * dt, np.inf)
                dyn_min_hit_s = np.minimum(dyn_min_hit_s, t_hits)
                for k in np.nonzero(any_hit)[0]:
                    cost[k] += contact_cost_of(
                        float(t_hits[k]),
                        horizon=horizon,
                        stop_time=self.cfg.contact_stop_time_s,
                        cost=self.cfg.contact_binary_cost,
                        flat_top=False,
                    )
                rep = np.clip(self.cfg.repulsion_distance_m - gap, 0.0, None)
                cost += 260.0 * np.mean(rep ** 2, axis=1)

                # 检查“标称直奔基元（prims[1]）”是否在未来 2.0 s 内会与动态障碍相遇
                nom_idx = K_noise + 1
                if dyn_min_hit_s[nom_idx] <= (self.cfg.contact_stop_time_s + 0.8):
                    corridor_blocking_soon = True
            else:
                gap = self._footprint_circle_gap(px, py, yaw_traj, obs.x, obs.y, obs.radius, carrying)
                hit_mask = gap < self.cfg.static_floor_m
                any_hit = np.any(hit_mask, axis=1)
                first_idx = np.argmax(hit_mask, axis=1)
                t_hits = np.where(any_hit, (first_idx + 1) * dt, np.inf)
                for k in np.nonzero(any_hit)[0]:
                    cost[k] += contact_cost_of(
                        float(t_hits[k]),
                        horizon=horizon,
                        stop_time=self.cfg.contact_stop_time_s,
                        cost=self.cfg.static_collision_cost,
                        flat_top=False,
                    )
                pen = np.clip(self.cfg.static_floor_m - gap, 0.0, None)
                cost += 4000.0 * np.mean(pen ** 2, axis=1) + 900.0 * np.mean(pen, axis=1)
                in_margin = np.clip(self.cfg.static_margin_m - gap, 0.0, None)
                cost += 420.0 * np.mean(in_margin ** 2, axis=1)
                cost += 220.0 * np.clip(self.cfg.static_margin_m - gap[:, -1], 0.0, None)

        # 4. v2.1.0 StopOnFail 1.2 s 动态碰人停车保护（带清晰滞回，不反复启停抖动）
        best_idx = int(np.argmin(cost))
        min_cost = float(cost[best_idx])

        non_stop_mask = np.ones(K_tot, dtype=bool)
        non_stop_mask[stop_prim_idx] = False
        safe_non_stop = (
            non_stop_mask
            & (dyn_min_hit_s > self.cfg.contact_stop_time_s)
            & (cost < 0.5 * self.cfg.contact_binary_cost)
        )

        # 检查动态障碍是否正逼近机器人当前位置或前方路径
        approaching_or_crossing = False
        for obs in obstacles:
            if obs.is_dynamic:
                # 预测未来 2.2 s 内动态障碍与当前站位的最小距离
                t_check = np.linspace(0.0, 2.2, 23)
                ox_c = obs.x + obs.vx * t_check
                oy_c = obs.y + obs.vy * t_check
                g_now = self._footprint_circle_gap(
                    np.full_like(t_check, pose.x),
                    np.full_like(t_check, pose.y),
                    np.full_like(t_check, pose.yaw),
                    ox_c,
                    oy_c,
                    obs.radius,
                    carrying,
                )
                if float(np.min(g_now)) < 0.30 or (corridor_blocking_soon and cur_gap < 0.85):
                    approaching_or_crossing = True

        want_stop = has_dynamic and (
            (not np.any(safe_non_stop))
            or best_idx == stop_prim_idx
            or approaching_or_crossing
        )
        if want_stop:
            self._contact_stop_active = True
            self._contact_stop_hold_until_s = max(self._contact_stop_hold_until_s, sim_time_s + 0.50)
        elif self._contact_stop_active:
            # 滞回解除：超过最小驻留时间，且标称路径在 1.2 s 内不再碰人且当前安全净空 > 0.28 m
            if (
                sim_time_s >= self._contact_stop_hold_until_s
                and (not corridor_blocking_soon)
                and cur_gap > 0.28
            ):
                self._contact_stop_active = False

        # 提取局部可视化轨迹（最优 rollout + 代表性低代价候选扇面 + 当前锁存绕行切点）
        vis_step_idx = list(range(2, H, 3))
        if (H - 1) not in vis_step_idx:
            vis_step_idx.append(H - 1)

        def _extract_traj(k_idx: int) -> Tuple[Tuple[float, float], ...]:
            pts: List[Tuple[float, float]] = [(float(pose.x), float(pose.y))]
            for j in vis_step_idx:
                pts.append((float(px[k_idx, j]), float(py[k_idx, j])))
            return tuple(pts)

        detour_wps_xy = tuple((float(wp.x), float(wp.y)) for wp in self._detour_waypoints)
        guide_xy = (float(guide_target.x), float(guide_target.y))

        if self._contact_stop_active and has_dynamic:
            self._last_cmd.fill(0.0)
            dec = AvoidanceDecision(
                v_des=0.0,
                vy_des=0.0,
                wz_des=0.0,
                force_stop=True,
                active=True,
                mode="CONTACT_STOP",
                min_clearance_m=cur_gap,
                min_hit_time_s=float(np.min(dyn_min_hit_s)) if np.isfinite(np.min(dyn_min_hit_s)) else None,
                used_primitive=True,
                best_traj_xy=((float(pose.x), float(pose.y)),),
                candidate_trajs_xy=(),
                detour_waypoints_xy=detour_wps_xy,
                guide_target_xy=guide_xy,
            )
            self._last_decision = dec
            return dec

        # 5. Softmax 融合安全轨迹（若最佳确定性基元显著更优则直接取基元首步）
        valid_mask = cost < (min_cost + 60.0)
        if not np.any(valid_mask):
            valid_mask[best_idx] = True
        shifted = cost[valid_mask] - min_cost
        weights = np.exp(-shifted / max(self.cfg.temperature, 1.0))
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            cmd0 = U[best_idx, 0, :].copy()
        else:
            cmd0 = np.sum(U[valid_mask, 0, :] * weights[:, None], axis=0) / w_sum

        used_prim = best_idx >= K_noise
        if used_prim and (float(np.min(cost[:K_noise])) > min_cost + 15.0):
            cmd0 = U[best_idx, 0, :].copy()

        order = np.argsort(cost)
        cand_pick: List[Tuple[Tuple[float, float], ...]] = []
        for rank in (1, 4, 10, 20, 35):
            if rank < len(order):
                k_c = int(order[rank])
                if cost[k_c] < 0.5 * self.cfg.contact_binary_cost:
                    cand_pick.append(_extract_traj(k_c))

        self._last_cmd = cmd0.copy()
        if has_dynamic:
            mode_str = "MPPI_YIELD" if (cur_gap < 0.65 or used_prim) else "MPPI_CLEAR"
        else:
            mode_str = "MPPI_DETOUR" if (detour_guided or cur_gap < 0.55) else "MPPI_CLEAR"

        dec = AvoidanceDecision(
            v_des=float(cmd0[0]),
            vy_des=float(cmd0[1]),
            wz_des=float(cmd0[2]),
            force_stop=False,
            active=True,
            mode=mode_str,
            min_clearance_m=cur_gap,
            min_hit_time_s=float(dyn_min_hit_s[best_idx]) if np.isfinite(dyn_min_hit_s[best_idx]) else None,
            used_primitive=used_prim,
            best_traj_xy=_extract_traj(best_idx),
            candidate_trajs_xy=tuple(cand_pick),
            detour_waypoints_xy=detour_wps_xy,
            guide_target_xy=guide_xy,
        )
        self._last_decision = dec
        return dec
