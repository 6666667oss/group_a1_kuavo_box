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
    mode: str  # "PASSTHROUGH" / "MPPI_CLEAR" / "MPPI_DETOUR" / "MPPI_YIELD" / "CONTACT_STOP" / "RECOVERY" / "FAIL_SAFE"
    min_clearance_m: float
    min_hit_time_s: Optional[float] = None
    used_primitive: bool = False
    best_traj_xy: Tuple[Tuple[float, float], ...] = ()
    candidate_trajs_xy: Tuple[Tuple[Tuple[float, float], ...], ...] = ()
    candidate_colliding: Tuple[bool, ...] = ()
    candidate_scores: Tuple[float, ...] = ()
    detour_waypoints_xy: Tuple[Tuple[float, float], ...] = ()
    guide_target_xy: Optional[Tuple[float, float]] = None
    safety_clearance_m: float = float("inf")
    feasible_count: int = 0
    replan_executed: bool = False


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
    near_dock_release_m: float = 0.30  # 距最终工位 < 30 cm 在无威胁时交还精准停靠导航
    seed: int = 2026
    # 内部精确安全几何参数（保持上方旧双圆字段与历史契约 100% 兼容）
    safety_box_forward_m: float = 0.295
    safety_box_half_x_m: float = 0.120
    safety_box_half_y_m: float = 0.170
    safety_box_inflate_m: float = 0.020
    safety_hand_y_pad_m: float = 0.025
    empty_arm_radius_m: float = 0.345
    # 高于手臂的货架（rect.z_max >= tall_rect_min_z_m）按实测上身外形避让：持箱肘部外缘 0.41 m、空手摆臂 0.46 m
    tall_rect_min_z_m: float = 1.00
    tall_rect_radius_carrying_m: float = 0.42
    tall_rect_radius_empty_m: float = 0.46
    tall_rect_radius_min_m: float = 0.30
    dock_rect_radius_m: float = 0.21   # 正在靠架的目标货架允许贴近，只按躯干/腿部包络校核
    arm_sweep_margin_m: float = 0.050
    arm_sweep_tracking_margin_m: float = 0.020
    static_hard_margin_m: float = 0.050
    dynamic_hard_margin_m: float = 0.080
    # Stage 3 双频调度、动力学 rollout 与动态停让参数
    eval_interval_ticks: int = 4       # 40 ms (25 Hz) 整数 tick 重规划，对齐 50 Hz AMP-RL
    rollout_substeps: int = 3          # 每 0.12 s 预测步 3 次细分 (0.04 s)，杜绝交叉穿越漏检
    tau_v_carrying_s: float = 0.20
    tau_wz_carrying_s: float = 0.16
    tau_v_empty_s: float = 0.15
    tau_wz_empty_s: float = 0.13
    dynamic_crossing_window_s: float = 7.5
    dynamic_stop_debounce_s: float = 0.25
    contact_stop_min_hold_s: float = 0.40
    contact_stop_clear_hold_s: float = 0.20
    mode_min_hold_s: float = 0.30

    @classmethod
    def from_control_config(cls, control_config: Optional[Dict[str, Any]] = None) -> "LocalMPPIConfig":
        """从 control_freebase_config.yaml 的 avoidance 段加载安全参数（未配置项使用默认值）。"""
        cfg = cls()
        if not control_config:
            return cfg
        av = control_config.get("avoidance", {})
        if not isinstance(av, dict):
            return cfg
        int_fields = {"eval_interval_ticks", "rollout_substeps"}
        for field_name in (
            "safety_box_forward_m",
            "safety_box_half_x_m",
            "safety_box_half_y_m",
            "safety_box_inflate_m",
            "safety_hand_y_pad_m",
            "empty_arm_radius_m",
            "tall_rect_radius_carrying_m",
            "tall_rect_radius_empty_m",
            "dock_rect_radius_m",
            "arm_sweep_margin_m",
            "arm_sweep_tracking_margin_m",
            "static_hard_margin_m",
            "dynamic_hard_margin_m",
            "eval_interval_ticks",
            "rollout_substeps",
            "tau_v_carrying_s",
            "tau_wz_carrying_s",
            "tau_v_empty_s",
            "tau_wz_empty_s",
            "dynamic_crossing_window_s",
            "dynamic_stop_debounce_s",
            "contact_stop_min_hold_s",
            "contact_stop_clear_hold_s",
            "mode_min_hold_s",
        ):
            if field_name in av and av[field_name] is not None:
                val = int(av[field_name]) if field_name in int_fields else float(av[field_name])
                setattr(cfg, field_name, val)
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

        lat_offsets = [0.0, 0.10, 0.16, 0.22, 0.28, 0.34, 0.40, 0.52, 0.65]
        # 禁止沿朝向正向 (+df) 逼近工作台/料架，仅允许原地横向微移或后退 (-df) 远离多障碍夹角
        fwd_offsets = [0.0, -0.08, -0.14, -0.24, -0.36, -0.50]
        candidates: List[Tuple[float, StandPose]] = []
        base_obs_dists = [math.hypot(o.x - base_pose.x, o.y - base_pose.y) for o in obstacles]
        for sign in (pref_sign, -pref_sign):
            for dl in lat_offsets:
                if dl == 0.0 and sign != pref_sign:
                    continue
                for df in fwd_offsets:
                    cx = base_pose.x + sign * dl * lx + df * fx
                    cy = base_pose.y + sign * dl * ly + df * fy
                    cand = StandPose(x=cx, y=cy, yaw=base_pose.yaw)
                    # 检查整条微移路径（含终点）对静态桌架与走廊障碍的安全性，严禁穿越障碍到另一侧
                    path_ok = True
                    for alpha in (0.25, 0.50, 0.75, 1.0):
                        px_a = base_pose.x + alpha * (cx - base_pose.x)
                        py_a = base_pose.y + alpha * (cy - base_pose.y)
                        for rect in static_rects:
                            dx_r = abs(px_a - rect.cx) - rect.hx
                            dy_r = abs(py_a - rect.cy) - rect.hy
                            dist_r = math.hypot(max(dx_r, 0.0), max(dy_r, 0.0)) + min(max(dx_r, dy_r), 0.0)
                            if dist_r < 0.38:
                                path_ok = False
                                break
                        if not path_ok:
                            break
                        for obs, d0 in zip(obstacles, base_obs_dists):
                            d_a = math.hypot(px_a - obs.x, py_a - obs.y)
                            gap_a = d_a - obs.radius - 0.31
                            gap_0 = d0 - obs.radius - 0.31
                            # 若某障碍已偏近 (<0.08 m) 则要求单调远离退出；对远距次级障碍仅约束不侵入 >=0.08 m 安全裕度
                            min_req_a = 0.05 if alpha >= 0.99 else min(0.05, gap_0 - 0.01)
                            if gap_a < min_req_a or (gap_a < 0.08 and d_a < d0 - 0.02):
                                path_ok = False
                                break
                        if not path_ok:
                            break
                    if not path_ok:
                        continue
                    dist_move = math.hypot(cx - base_pose.x, cy - base_pose.y)
                    candidates.append((dist_move, cand))

        candidates.sort(key=lambda item: item[0])
        # 优先选择带 +25 mm 规划裕量的站位，防止双足侧移步态微小晃动导致安全标志在边界处反复翻转
        for req_m in (float(required_margin_m) + 0.025, float(required_margin_m)):
            for _, cand in candidates:
                res = self.check_arm_fade_trajectory(
                    base_pose=cand,
                    base_z=base_z,
                    q_arm_start_14=q_arm_start_14,
                    obstacles=obstacles,
                    duration_s=duration_s,
                    tracking_margin_m=tracking_margin_m,
                    required_margin_m=req_m,
                    base_qpos_template=base_qpos_template,
                )
                if res.safe:
                    return cand
        return None


class LocalMPPIAvoidance:
    """纯 NumPy 向量化局部 MPPI 避障器（100 Hz 安全监控 + 40 ms 整数规划 + 全障碍硬可行性筛选 + 短角绕行）。"""

    _NORMAL_MODES = frozenset({"MPPI_CLEAR", "MPPI_DETOUR", "MPPI_YIELD"})

    def __init__(
        self,
        config: Optional[LocalMPPIConfig] = None,
        static_rects: Optional[Sequence[StaticRectObstacle]] = None,
    ) -> None:
        self.cfg = config or LocalMPPIConfig()
        self.static_rects: List[StaticRectObstacle] = list(static_rects or [])
        self.dock_rect_name: Optional[str] = None  # 正在靠架作业的货架名，由执行层按任务阶段设置
        self._guide_xy: Optional[Tuple[float, float]] = None
        self._rng = np.random.default_rng(self.cfg.seed)
        self._last_cmd = np.zeros(3, dtype=np.float64)
        self._warm_u: Optional[np.ndarray] = None
        self._warm_time_s: float = -1.0
        self._committed_side: int = 0  # +1 左侧绕行, -1 右侧绕行, 0 未锁定
        self._detour_waypoints: List[StandPose] = []
        self._detour_target_key: Optional[Tuple[float, float]] = None
        self._detour_obs_name: Optional[str] = None
        self._contact_stop_active: bool = False
        self._contact_stop_hold_until_s: float = -1.0
        self._contact_clear_since_s: Optional[float] = None
        self._last_decision: Optional[AvoidanceDecision] = None
        self._last_eval_time_s: float = -1.0
        self._last_monitor_time_s: float = -1.0
        self._last_plan_tick: Optional[int] = None
        self._last_safety_gap: float = float("inf")
        self._last_obs_dyn_flags: Dict[str, bool] = {}
        self._obs_last_dynamic_time_s: Dict[str, float] = {}
        self._obs_last_vel: Dict[str, Tuple[float, float]] = {}
        self._last_active_mode: str = "PASSTHROUGH"
        self._mode_last_switch_s: float = -1e9
        self._guide_mode: str = "DIRECT"  # "DIRECT" / "BACK_CLEAR" / "SHORT_ARC"
        self.infeasible_normal_cmd_count: int = 0

    def reset(self) -> None:
        self.dock_rect_name = None
        self._guide_xy = None
        self._rng = np.random.default_rng(self.cfg.seed)
        self._last_cmd.fill(0.0)
        self._warm_u = None
        self._warm_time_s = -1.0
        self._committed_side = 0
        self._detour_waypoints = []
        self._detour_target_key = None
        self._detour_obs_name = None
        self._contact_stop_active = False
        self._contact_stop_hold_until_s = -1.0
        self._contact_clear_since_s = None
        self._last_decision = None
        self._last_eval_time_s = -1.0
        self._last_monitor_time_s = -1.0
        self._last_plan_tick = None
        self._last_safety_gap = float("inf")
        self._last_obs_dyn_flags = {}
        self._obs_last_dynamic_time_s = {}
        self._obs_last_vel = {}
        self._last_active_mode = "PASSTHROUGH"
        self._mode_last_switch_s = -1e9
        self._guide_mode = "DIRECT"
        self.infeasible_normal_cmd_count = 0

    def _rect_body_radius(self, rect: StaticRectObstacle, carrying: bool) -> float:
        """机身相对静态矩形的避让半径：矮工作台只会碰到躯干/腿部，高货架会碰到肘部与摆动的手臂。"""
        if rect.z_max < self.cfg.tall_rect_min_z_m:
            return 0.16
        if rect.name == self.dock_rect_name:
            return self.cfg.dock_rect_radius_m
        radius = self.cfg.tall_rect_radius_carrying_m if carrying else self.cfg.tall_rect_radius_empty_m
        if self._guide_xy is not None:
            # 全局规划只在没有更宽通道时才给出贴近货架的路点，此时按路点间距放行，避免在通道口停死
            gx, gy = self._guide_xy
            guide_gap = float(self._rect_signed_gap(np.array([gx]), np.array([gy]), rect, 0.0)[0])
            radius = min(radius, max(self.cfg.tall_rect_radius_min_m, guide_gap - 0.02))
        return radius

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
            if obs_z_max >= 0.48:
                r_body = 0.29 if arm_raised else self.cfg.empty_arm_radius_m
            else:
                r_body = max(self.cfg.torso_radius_m, 0.27)
            return np.hypot(px - ox, py - oy) - (r_obs + r_body)

        # 持箱：躯干圆 (0.26 m) 与前伸 0.295 m 朝向蓝箱 OBB（含双掌横向余量）取最小值
        gap_torso = np.hypot(px - ox, py - oy) - (r_obs + 0.26)
        c_y = np.cos(yaw)
        s_y = np.sin(yaw)
        bx = px + self.cfg.safety_box_forward_m * c_y
        by = py + self.cfg.safety_box_forward_m * s_y
        rel_x = ox - bx
        rel_y = oy - by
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

    def _predict_analytic_crossing_gap(
        self,
        px: np.ndarray,
        py: np.ndarray,
        yaw: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        t_start_s: float,
        t_end_s: float,
        carrying: bool,
        arm_raised: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """长期解析横穿预测（默认 7.5 s）：计算固定站位阵列 (K,) 在 [t_start_s, t_end_s] 内对动态障碍的最小净空与最近时刻。"""
        px_a = np.asarray(px, dtype=np.float64).reshape(-1)
        py_a = np.asarray(py, dtype=np.float64).reshape(-1)
        yaw_a = np.asarray(yaw, dtype=np.float64).reshape(-1)
        K = px_a.shape[0]
        min_gap = np.full(K, np.inf, dtype=np.float64)
        best_t = np.full(K, np.inf, dtype=np.float64)
        if t_end_s <= t_start_s:
            return min_gap, best_t

        for obs in obstacles:
            if not obs.is_dynamic:
                continue
            v2 = obs.vx * obs.vx + obs.vy * obs.vy
            if v2 < 1e-6:
                continue
            # 解析最近点时刻（对躯干中心与持箱前伸中心分别取极值并做邻域采样，避免朝向 OBB 偏置漏检）
            t_torso = np.clip(((px_a - obs.x) * obs.vx + (py_a - obs.y) * obs.vy) / v2, t_start_s, t_end_s)
            sample_ts = [t_torso, np.full(K, t_start_s), np.full(K, t_end_s)]
            if carrying:
                bx = px_a + self.cfg.safety_box_forward_m * np.cos(yaw_a)
                by = py_a + self.cfg.safety_box_forward_m * np.sin(yaw_a)
                t_box = np.clip(((bx - obs.x) * obs.vx + (by - obs.y) * obs.vy) / v2, t_start_s, t_end_s)
                sample_ts.append(t_box)
                sample_ts.append(0.5 * (t_torso + t_box))
            for delta in (-0.35, 0.35):
                sample_ts.append(np.clip(t_torso + delta, t_start_s, t_end_s))

            for t_s in sample_ts:
                ox_t = obs.x + obs.vx * t_s
                oy_t = obs.y + obs.vy * t_s
                g = self.safety_footprint_circle_gap(
                    px_a, py_a, yaw_a, ox_t, oy_t, obs.radius, carrying=carrying, arm_raised=arm_raised, obs_z_max=obs.z_max
                )
                better = g < min_gap
                min_gap = np.where(better, g, min_gap)
                best_t = np.where(better, t_s, best_t)
        return min_gap, best_t

    def _compute_detour_subgoal(
        self,
        pose: StandPose,
        target: StandPose,
        obstacles: Sequence[CircleObstacle],
        carrying: bool,
    ) -> Tuple[StandPose, bool]:
        """当静态障碍阻挡 pose->target 视线时，锁存开阔走廊侧双切角绕行路点并自动判定 BACK_CLEAR / SHORT_ARC。"""
        target_key = (round(target.x, 2), round(target.y, 2))
        if self._detour_target_key != target_key:
            self._detour_target_key = target_key
            self._detour_waypoints = []
            self._detour_obs_name = None
            self._committed_side = 0
            self._guide_mode = "DIRECT"

        dx = target.x - pose.x
        dy = target.y - pose.y
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.20:
            self._detour_waypoints = []
            self._detour_obs_name = None
            self._guide_mode = "DIRECT"
            return target, False

        ux, uy = dx / seg_len, dy / seg_len
        lnx, lny = -uy, ux

        eff_r = 0.36 if carrying else (self.cfg.empty_arm_radius_m + self.cfg.static_hard_margin_m + 0.01)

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
                if carrying:
                    obs_eff_r = 0.36
                else:
                    obs_eff_r = 0.40 if obs.z_max >= 0.85 else (0.36 if obs.z_max >= 0.48 else 0.33)
                eff_thresh = min(obs.radius + obs_eff_r, max(obs.radius + 0.26, obs_to_target - 0.04))
                if seg_dist < eff_thresh and proj < best_p:
                    best_p = proj
                    blk = obs
            return blk

        blocking = find_blocking()

        def _update_guide_mode(subgoal: StandPose, blk_obs: Optional[CircleObstacle]) -> None:
            prev_gm = self._guide_mode
            if blk_obs is None:
                self._guide_mode = "DIRECT"
                return
            c_y, s_y = math.cos(pose.yaw), math.sin(pose.yaw)
            ex_sg = c_y * (subgoal.x - pose.x) + s_y * (subgoal.y - pose.y)
            d_turn = (
                self.cfg.safety_box_forward_m
                + self.cfg.box_radius_m
                + blk_obs.radius
                + self.cfg.static_hard_margin_m
            )
            dist_obs = math.hypot(blk_obs.x - pose.x, blk_obs.y - pose.y)
            # 持箱仅在尚未完成朝向转向（|e_yaw_target| > 0.45 rad）且距离障碍不足安全转弯半径时使用 BACK_CLEAR；
            # 一旦已对准目标走廊或已退清 d_turn，立即切入 SHORT_ARC 顺畅前向推进，严禁途经障碍旁时误触发倒退！
            yaw_err_final = abs(_wrap_angle(target.yaw - pose.yaw))
            if carrying:
                if yaw_err_final > 0.45 and dist_obs < d_turn:
                    self._guide_mode = "BACK_CLEAR"
                else:
                    self._guide_mode = "SHORT_ARC"
            else:
                self._guide_mode = "BACK_CLEAR" if (yaw_err_final > 0.60 and ex_sg < -0.15) else "SHORT_ARC"
            # 从倒退清障切换至短角转向时清除倒退 warm-start，立即开始顺时针短转避免多余倒车
            if prev_gm == "BACK_CLEAR" and self._guide_mode != "BACK_CLEAR":
                self._warm_u = None

        # 若已锁存绕行路点：推进/弹出已到达路点，若直达视线清空且已过安全转弯半径则提前结束绕行
        if self._detour_waypoints:
            if blocking is None:
                self._detour_waypoints = []
                self._detour_obs_name = None
                self._guide_mode = "DIRECT"
                return target, False
            # 多障碍车间中若前方切换为新的阻挡障碍物，则基于新障碍物重新生成双切角绕行路点
            if self._detour_obs_name is not None and blocking.name != self._detour_obs_name:
                self._detour_waypoints = []
                self._detour_obs_name = None
                self._committed_side = 0
            else:
                d_turn = (
                    self.cfg.safety_box_forward_m
                    + self.cfg.box_radius_m
                    + blocking.radius
                    + self.cfg.static_hard_margin_m
                )
                while self._detour_waypoints:
                    wp0 = self._detour_waypoints[0]
                    d_wp0 = math.hypot(pose.x - wp0.x, pose.y - wp0.y)
                    # 首点达到 0.22 m（或持箱已退清安全转弯半径且越过首点）即顺滑切入下一点
                    pop_early = (
                        len(self._detour_waypoints) >= 2
                        and carrying
                        and math.hypot(blocking.x - pose.x, blocking.y - pose.y) >= d_turn + 0.03
                        and (pose.x - wp0.x) * (self._detour_waypoints[1].x - wp0.x)
                        + (pose.y - wp0.y) * (self._detour_waypoints[1].y - wp0.y)
                        > -0.05
                    )
                    if d_wp0 < 0.22 or pop_early:
                        self._detour_waypoints.pop(0)
                    else:
                        break
                if self._detour_waypoints:
                    _update_guide_mode(self._detour_waypoints[0], blocking)
                    return self._detour_waypoints[0], True

        if blocking is None:
            self._guide_mode = "DIRECT"
            return target, False

        # 计算左右两侧“入弯切角 wp1 + 出弯切角 wp2”稳定绕行折线，优先远离料架/工作台且满足安全转弯距离的一侧
        eff_r_blk = eff_r
        if not carrying:
            eff_r_blk = max(eff_r, self.cfg.empty_arm_radius_m if blocking.z_max >= 0.85 else 0.31)
        side_offset = blocking.radius + eff_r_blk + (0.06 if carrying else 0.08)
        # 限制沿路径前后偏置，严禁 wp2 越过目标点冲入工作台/料架内部
        blk_proj = (blocking.x - pose.x) * ux + (blocking.y - pose.y) * uy
        along_back = min(0.45 * side_offset, max(0.18, blk_proj + 0.12))
        along_fwd = min(0.42 * side_offset, max(0.08, (seg_len - blk_proj) - 0.25))
        candidates: List[Tuple[float, int, List[StandPose]]] = []
        for side in (+1, -1):
            cx = blocking.x + side * side_offset * lnx
            cy = blocking.y + side * side_offset * lny
            w1x, w1y = cx - along_back * ux, cy - along_back * uy
            w2x, w2y = cx + along_fwd * ux, cy + along_fwd * uy
            sample_pts = [
                (pose.x + 0.25 * (w1x - pose.x), pose.y + 0.25 * (w1y - pose.y)),
                (0.5 * (pose.x + w1x), 0.5 * (pose.y + w1y)),
                (pose.x + 0.75 * (w1x - pose.x), pose.y + 0.75 * (w1y - pose.y)),
                (w1x, w1y),
                (cx, cy),
                (w2x, w2y),
                (0.5 * (w2x + target.x), 0.5 * (w2y + target.y)),
            ]
            px = np.array([[p[0] for p in sample_pts]], dtype=np.float64)
            py = np.array([[p[1] for p in sample_pts]], dtype=np.float64)
            min_rect_gap = float("inf")
            for rect in self.static_rects:
                r_rect = max(self.cfg.torso_radius_m, self._rect_body_radius(rect, carrying))
                g = float(np.min(self._rect_signed_gap(px, py, rect, r_rect)))
                min_rect_gap = min(min_rect_gap, g)
            rect_pen = (
                (20.0 if min_rect_gap < 0.0 else 0.0)
                + 18.0 * max(0.0, 0.30 - min_rect_gap) ** 2
                + 8.0 * max(0.0, 0.22 - min_rect_gap)
            )
            # 多障碍车间协同惩罚：避免绕开障碍 A 时把切角路点落到其他静态障碍 B 或厂房墙体上
            min_other_gap = float("inf")
            for o_other in obstacles:
                if o_other is blocking or o_other.is_dynamic:
                    continue
                for sx_p, sy_p in sample_pts:
                    g_o = math.hypot(sx_p - o_other.x, sy_p - o_other.y) - (o_other.radius + eff_r)
                    min_other_gap = min(min_other_gap, g_o)
            other_pen = (
                (22.0 if min_other_gap < 0.0 else 0.0)
                + 16.0 * max(0.0, 0.25 - min_other_gap) ** 2
                + 6.0 * max(0.0, 0.16 - min_other_gap)
            )
            wall_pen = 0.0
            for sx_p, sy_p in sample_pts:
                if sx_p < -4.60 or sx_p > 6.20 or sy_p < -5.60 or sy_p > 3.25:
                    wall_pen += 25.0
            switch_pen = (0.1 * self.cfg.yield_switch_weight) if (self._committed_side != 0 and side != self._committed_side) else 0.0
            detour_len = (
                math.hypot(w1x - pose.x, w1y - pose.y)
                + math.hypot(w2x - w1x, w2y - w1y)
                + math.hypot(target.x - w2x, target.y - w2y)
            )
            # 长走廊（>1.6 m）沿切角方向顺畅前行避免侧蟹走；短走廊保持终态短角一致防止 270° 绕圈
            if seg_len > 1.60:
                wp1 = StandPose(x=w1x, y=w1y, yaw=math.atan2(w2y - w1y, w2x - w1x))
                wp2 = StandPose(x=w2x, y=w2y, yaw=math.atan2(target.y - w2y, target.x - w2x))
            else:
                wp1 = StandPose(x=w1x, y=w1y, yaw=target.yaw)
                wp2 = StandPose(x=w2x, y=w2y, yaw=target.yaw)
            wps = [wp1, wp2]
            if math.hypot(pose.x - w1x, pose.y - w1y) < 0.22:
                wps = [wp2]
            score = detour_len + rect_pen + other_pen + wall_pen + switch_pen
            candidates.append((score, side, wps))

        candidates.sort(key=lambda item: item[0])
        _, chosen_side, chosen_wps = candidates[0]
        self._committed_side = chosen_side
        self._detour_waypoints = list(chosen_wps)
        self._detour_obs_name = blocking.name
        _update_guide_mode(self._detour_waypoints[0], blocking)
        return self._detour_waypoints[0], True

    def _rollout_trajectories(
        self,
        pose: StandPose,
        U: np.ndarray,
        carrying: bool,
        body_vx: float = 0.0,
        body_vy: float = 0.0,
        body_wz: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """载荷相关一阶动力学 3 细分（0.04 s）向量化 rollout，避免 0.12 s 步间交叉穿越漏检。"""
        K, H, _ = U.shape
        dt = self.cfg.dt_s
        n_sub = max(1, int(self.cfg.rollout_substeps))
        sub_dt = dt / float(n_sub)
        M = H * n_sub

        tau_v = self.cfg.tau_v_carrying_s if carrying else self.cfg.tau_v_empty_s
        tau_wz = self.cfg.tau_wz_carrying_s if carrying else self.cfg.tau_wz_empty_s
        alpha_v = 1.0 - math.exp(-sub_dt / max(tau_v, 1e-3))
        alpha_wz = 1.0 - math.exp(-sub_dt / max(tau_wz, 1e-3))

        px_sub = np.empty((K, M), dtype=np.float64)
        py_sub = np.empty((K, M), dtype=np.float64)
        yaw_sub = np.empty((K, M), dtype=np.float64)

        vx_s = np.full(K, float(body_vx), dtype=np.float64)
        vy_s = np.full(K, float(body_vy), dtype=np.float64)
        wz_s = np.full(K, float(body_wz), dtype=np.float64)
        x_s = np.full(K, float(pose.x), dtype=np.float64)
        y_s = np.full(K, float(pose.y), dtype=np.float64)
        yw_s = np.full(K, float(pose.yaw), dtype=np.float64)

        idx = 0
        for j in range(H):
            ux = U[:, j, 0]
            uy = U[:, j, 1]
            uw = U[:, j, 2]
            for _ in range(n_sub):
                vx_s = vx_s + alpha_v * (ux - vx_s)
                vy_s = vy_s + alpha_v * (uy - vy_s)
                wz_s = wz_s + alpha_wz * (uw - wz_s)
                c_y = np.cos(yw_s)
                s_y = np.sin(yw_s)
                x_s = x_s + (vx_s * c_y - vy_s * s_y) * sub_dt
                y_s = y_s + (vx_s * s_y + vy_s * c_y) * sub_dt
                yw_s = yw_s + wz_s * sub_dt
                px_sub[:, idx] = x_s
                py_sub[:, idx] = y_s
                yaw_sub[:, idx] = yw_s
                idx += 1

        t_sub = (np.arange(1, M + 1, dtype=np.float64) * sub_dt)[None, :]
        mac_idx = np.arange(n_sub - 1, M, n_sub)
        return px_sub, py_sub, yaw_sub, t_sub, px_sub[:, mac_idx], py_sub[:, mac_idx], yaw_sub[:, mac_idx]

    def _evaluate_trajectories_safety(
        self,
        pose: StandPose,
        px_sub: np.ndarray,
        py_sub: np.ndarray,
        yaw_sub: np.ndarray,
        t_sub: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        carrying: bool,
        arm_raised: bool,
        obs_eff_dyn: Dict[str, bool],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """全障碍（静态矩形 + 静态/动态圆 + 7.5 s 终点横穿）向量化硬可行性掩码与碰障代价评估。"""
        K, M = px_sub.shape
        sub_dt = float(t_sub[0, 0]) if M > 0 else self.cfg.dt_s
        horizon = float(t_sub[0, -1]) if M > 0 else self.cfg.horizon_steps * self.cfg.dt_s
        escape_start_idx = min(max(1, int(round(0.60 / max(sub_dt, 1e-3)))), max(1, M - 1))

        feasible_mask = np.ones(K, dtype=bool)
        min_circle_gap = np.full(K, np.inf, dtype=np.float64)
        min_all_gap = np.full(K, np.inf, dtype=np.float64)
        dyn_min_hit_s = np.full(K, np.inf, dtype=np.float64)
        obs_cost = np.zeros(K, dtype=np.float64)

        p0x = np.array([pose.x], dtype=np.float64)
        p0y = np.array([pose.y], dtype=np.float64)
        p0w = np.array([pose.yaw], dtype=np.float64)

        # 1. 静态矩形障碍（工作台面高 0.80 m 低于持箱高度，用躯干/腿部包络；多层货架高于手臂，用上身外形）
        for rect in self.static_rects:
            r_rect = self._rect_body_radius(rect, carrying)
            tall = r_rect > 0.16
            gap = self._rect_signed_gap(px_sub, py_sub, rect, r_rect)
            g_min_k = np.min(gap, axis=1)
            # min_all_gap 供急停让行判定使用，保持躯干口径：站在货架旁停让行人仍视为安全
            min_all_gap = np.minimum(min_all_gap, g_min_k + (r_rect - 0.16))
            g0_r = float(self._rect_signed_gap(p0x, p0y, rect, r_rect)[0])
            if g0_r >= 0.01:
                feasible_mask &= g_min_k >= 0.01
            elif tall:
                # 离架后或避让行人时可能已处于上身余量带内：只要求不再靠近，由代价项引导向外离开
                feasible_mask &= g_min_k >= g0_r - 0.01
            else:
                feasible_mask &= (g_min_k >= g0_r - 0.005) & (np.min(gap[:, escape_start_idx:], axis=1) >= 0.01)
            hit_mask = gap < 0.02
            any_hit = np.any(hit_mask, axis=1)
            first_idx = np.argmax(hit_mask, axis=1)
            t_hits = np.where(any_hit, (first_idx + 1) * sub_dt, np.inf)
            for k in np.nonzero(any_hit)[0]:
                obs_cost[k] += contact_cost_of(
                    float(t_hits[k]),
                    horizon=horizon,
                    stop_time=self.cfg.contact_stop_time_s,
                    cost=self.cfg.static_collision_cost,
                    flat_top=False,
                )
            pen = np.clip(0.02 - gap, 0.0, None)
            obs_cost += 3000.0 * np.mean(pen ** 2, axis=1) + 600.0 * np.mean(pen, axis=1)
            in_margin = np.clip(0.14 - gap, 0.0, None)
            obs_cost += 120.0 * np.mean(in_margin ** 2, axis=1)

        # 2. 走廊静态/动态圆形障碍（使用内部姿态相关 safety_footprint_circle_gap）
        for obs in obstacles:
            eff_dyn = bool(obs.is_dynamic or obs_eff_dyn.get(obs.name, False))
            if obs.is_dynamic:
                ox = obs.x + obs.vx * t_sub
                oy = obs.y + obs.vy * t_sub
            else:
                ox = obs.x
                oy = obs.y

            gap = self.safety_footprint_circle_gap(
                px_sub, py_sub, yaw_sub, ox, oy, obs.radius, carrying=carrying, arm_raised=arm_raised, obs_z_max=obs.z_max
            )
            g_min_k = np.min(gap, axis=1)
            min_circle_gap = np.minimum(min_circle_gap, g_min_k)
            min_all_gap = np.minimum(min_all_gap, g_min_k)

            hard_m = self.cfg.dynamic_hard_margin_m if eff_dyn else self.cfg.static_hard_margin_m
            g0_obs = float(
                self.safety_footprint_circle_gap(
                    p0x, p0y, p0w, obs.x, obs.y, obs.radius, carrying=carrying, arm_raised=arm_raised, obs_z_max=obs.z_max
                )[0]
            )
            if g0_obs >= hard_m:
                feasible_mask &= g_min_k >= hard_m
            elif g0_obs >= 0.015:
                # 若初始站位已略低于规划硬裕量（例如离架时 0.045 m < 0.050 m），要求全程不继续逼近并在 0.60 s 内脱离至 >= hard_m
                feasible_mask &= (g_min_k >= max(0.015, g0_obs - 0.008)) & (
                    np.min(gap[:, escape_start_idx:], axis=1) >= hard_m
                )
            else:
                feasible_mask &= False

            if eff_dyn:
                hit_mask = gap < self.cfg.dynamic_margin_m
                any_hit = np.any(hit_mask, axis=1)
                first_idx = np.argmax(hit_mask, axis=1)
                t_hits = np.where(any_hit, (first_idx + 1) * sub_dt, np.inf)
                if obs.is_dynamic:
                    dyn_min_hit_s = np.minimum(dyn_min_hit_s, t_hits)
                for k in np.nonzero(any_hit)[0]:
                    obs_cost[k] += contact_cost_of(
                        float(t_hits[k]),
                        horizon=horizon,
                        stop_time=self.cfg.contact_stop_time_s,
                        cost=self.cfg.contact_binary_cost,
                        flat_top=False,
                    )
                rep = np.clip(self.cfg.repulsion_distance_m - gap, 0.0, None)
                obs_cost += 260.0 * np.mean(rep ** 2, axis=1)
            else:
                hit_mask = gap < self.cfg.static_floor_m
                any_hit = np.any(hit_mask, axis=1)
                first_idx = np.argmax(hit_mask, axis=1)
                t_hits = np.where(any_hit, (first_idx + 1) * sub_dt, np.inf)
                for k in np.nonzero(any_hit)[0]:
                    obs_cost[k] += contact_cost_of(
                        float(t_hits[k]),
                        horizon=horizon,
                        stop_time=self.cfg.contact_stop_time_s,
                        cost=self.cfg.static_collision_cost,
                        flat_top=False,
                    )
                pen = np.clip(self.cfg.static_floor_m - gap, 0.0, None)
                obs_cost += 4000.0 * np.mean(pen ** 2, axis=1) + 900.0 * np.mean(pen, axis=1)
                in_margin = np.clip(self.cfg.static_margin_m - gap, 0.0, None)
                obs_cost += 420.0 * np.mean(in_margin ** 2, axis=1)
                obs_cost += 220.0 * np.clip(self.cfg.static_margin_m - gap[:, -1], 0.0, None)

        # 3. 长期 7.5 s 终点横穿可行性：避免轨迹末端停在动态障碍即将扫过的走廊带上
        end_cross_gap, _ = self._predict_analytic_crossing_gap(
            px_sub[:, -1],
            py_sub[:, -1],
            yaw_sub[:, -1],
            obstacles=obstacles,
            t_start_s=horizon,
            t_end_s=self.cfg.dynamic_crossing_window_s,
            carrying=carrying,
            arm_raised=arm_raised,
        )
        # 若有动态障碍在 [horizon, 7.5 s] 会扫过轨迹末端停驻位置，则施加强排斥并标记不可行
        end_bad = end_cross_gap < self.cfg.dynamic_hard_margin_m
        feasible_mask &= ~end_bad
        end_pen = np.clip(self.cfg.dynamic_margin_m - end_cross_gap, 0.0, None)
        obs_cost += 8000.0 * (end_pen ** 2) + 1500.0 * end_pen

        return feasible_mask, min_circle_gap, min_all_gap, dyn_min_hit_s, obs_cost, end_cross_gap

    def _compute_ordered_fan(
        self,
        pose: StandPose,
        guide_target: StandPose,
        obstacles: Sequence[CircleObstacle],
        carrying: bool,
        num_arcs: int = 19,
        n_steps: int = 12,
        dt_fan: float = 0.22,
    ) -> Tuple[Tuple[Tuple[Tuple[float, float], ...], ...], Tuple[bool, ...], Tuple[float, ...]]:
        """生成规整对称的常曲率弧线采样扇面（19 条等角间距平滑圆弧），按真实包络与障碍物逐点校核碰撞并截断。"""
        v_fan = 0.24 if carrying else 0.28
        wz_grid = np.linspace(-0.85, 0.85, num_arcs, dtype=np.float64)
        t_steps = np.arange(1, n_steps + 1, dtype=np.float64) * dt_fan

        yaw_seq = float(pose.yaw) + wz_grid[:, None] * t_steps[None, :]
        yaw_mid = float(pose.yaw) + wz_grid[:, None] * (t_steps[None, :] - 0.5 * dt_fan)
        fx = float(pose.x) + np.cumsum(v_fan * np.cos(yaw_mid) * dt_fan, axis=1)
        fy = float(pose.y) + np.cumsum(v_fan * np.sin(yaw_mid) * dt_fan, axis=1)

        hit_mask = np.zeros((num_arcs, n_steps), dtype=bool)
        for rect in self.static_rects:
            g_r = self._rect_signed_gap(fx, fy, rect, self._rect_body_radius(rect, carrying))
            hit_mask |= g_r < 0.02
        for obs in obstacles:
            if obs.is_dynamic:
                ox = obs.x + obs.vx * t_steps[None, :]
                oy = obs.y + obs.vy * t_steps[None, :]
                g_o = self._footprint_circle_gap(fx, fy, yaw_seq, ox, oy, obs.radius, carrying)
                hit_mask |= g_o < self.cfg.dynamic_margin_m
            else:
                g_o = self._footprint_circle_gap(fx, fy, yaw_seq, obs.x, obs.y, obs.radius, carrying)
                hit_mask |= g_o < self.cfg.static_floor_m

        end_dist = np.hypot(fx[:, -1] - guide_target.x, fy[:, -1] - guide_target.y)
        d_min, d_max = float(np.min(end_dist)), float(np.max(end_dist))
        d_span = max(d_max - d_min, 1e-3)

        trajs: List[Tuple[Tuple[float, float], ...]] = []
        cols: List[bool] = []
        scores: List[float] = []
        for i in range(num_arcs):
            row_hit = hit_mask[i]
            is_col = bool(np.any(row_hit))
            if is_col:
                cut_idx = int(np.argmax(row_hit))
                end_j = max(1, cut_idx + 1)
            else:
                end_j = n_steps
            pts: List[Tuple[float, float]] = [(float(pose.x), float(pose.y))]
            for j in range(end_j):
                pts.append((float(fx[i, j]), float(fy[i, j])))
            trajs.append(tuple(pts))
            cols.append(is_col)
            center_bias = abs(i - 0.5 * (num_arcs - 1)) / max(0.5 * (num_arcs - 1), 1.0)
            goal_norm = (float(end_dist[i]) - d_min) / d_span
            scores.append(float(np.clip(0.65 * goal_norm + 0.35 * center_bias, 0.0, 1.0)))
        return tuple(trajs), tuple(cols), tuple(scores)

    def _build_primitives(
        self,
        pose: StandPose,
        guide_target: StandPose,
        final_target: StandPose,
        v_max: float,
        v_min: float,
        vy_max: float,
        wz_max: float,
        carrying: bool,
        back_clear_mode: bool,
        smart_return_mode: bool,
    ) -> np.ndarray:
        """构建确定性让行/短角绕行/倒退清障/smart_return 基元控制序列，形状 (P, H, 3)；正常模式不含强制 180° 掉头。"""
        H = self.cfg.horizon_steps
        dt = self.cfg.dt_s
        dx = guide_target.x - pose.x
        dy = guide_target.y - pose.y
        heading_goal = math.atan2(dy, dx)

        prims: List[np.ndarray] = []

        # 基元 0：原地立定急停（安全制动基元）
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
        prims.append(make_arc(heading_goal, 0.48 * v_max))

        # 基元 3–8：左右 ±35° / ±60° / ±90° 绕障弧线
        for deg in (35.0, -35.0, 60.0, -60.0, 90.0, -90.0):
            prims.append(make_arc(_wrap_angle(heading_goal + math.radians(deg)), 0.85 * v_max))

        # 基元 9–12：左右全向侧移后停让行基元（yield_primitives）
        for sign in (+1.0, -1.0):
            for stop_steps in (6, 12):
                seq = np.zeros((H, 3), dtype=np.float64)
                seq[:stop_steps, 1] = sign * vy_max
                prims.append(seq)

        # 基元 13–14：左前/右前斜向错车基元
        for sign in (+1.0, -1.0):
            prims.append(make_arc(_wrap_angle(heading_goal + sign * math.radians(25.0)), 0.72 * v_max, sign * 0.65 * vy_max))

        # 基元 15–18：前后移入安全候车口袋后停（例如动态返程退入工作台前安全区等待行人通过）
        for sign in (+1.0, -1.0):
            for stop_steps in (6, 12):
                seq = np.zeros((H, 3), dtype=np.float64)
                seq[:stop_steps, 0] = (0.75 * v_max) if sign > 0.0 else (0.85 * v_min)
                prims.append(seq)

        # 基元 19–28：BACK_CLEAR / smart_return 短角倒退清障 + 最短圆周角转向终态朝向基元
        # 彻底替代旧版强制 180° 双向掉头，使持箱/空手离架先倒退或侧移拉开安全转弯半径，再沿短角直接对准目标
        if back_clear_mode or smart_return_mode or carrying:
            # 纯倒退 + 倒退带侧移
            for vy_frac in (0.0, 0.65, -0.65):
                seq = np.zeros((H, 3), dtype=np.float64)
                seq[:, 0] = v_min
                seq[:, 1] = vy_frac * vy_max
                prims.append(seq)
            # 先倒退 k_back 步拉开安全转弯半径，再按最短角旋转至 final_target.yaw 并推进
            for k_back in (5, 10, 15):
                for vy_frac in (0.0, 0.45, -0.45):
                    seq = np.zeros((H, 3), dtype=np.float64)
                    yaw = pose.yaw
                    for j in range(H):
                        if j < k_back:
                            seq[j, 0] = v_min
                            seq[j, 1] = vy_frac * vy_max
                            seq[j, 2] = 0.0
                        else:
                            err_f = _wrap_angle(final_target.yaw - yaw)
                            wz = float(np.clip(err_f / max(dt * 1.5, 0.16), -wz_max, wz_max))
                            fwd_sc = max(0.0, math.cos(min(abs(err_f), 0.5 * math.pi))) ** 2
                            seq[j, 0] = 0.80 * v_max * fwd_sc
                            seq[j, 1] = 0.0
                            seq[j, 2] = wz
                            yaw = _wrap_angle(yaw + wz * dt)
                    prims.append(seq)

        # 基元末尾：直接按最短角转向最终目标朝向并推进（支持 SHORT_ARC 平滑收敛）
        prims.append(make_arc(final_target.yaw, 0.85 * v_max))
        prims.append(make_arc(final_target.yaw, 0.45 * v_max))

        return np.stack(prims, axis=0)

    def _build_recovery_primitives(
        self,
        v_max: float,
        v_min: float,
        vy_max: float,
        wz_max: float,
    ) -> np.ndarray:
        """0/K 可行时专用安全恢复退出基元（倒退/侧移/原地短转/斜退，单调增大障碍净空）。"""
        H = self.cfg.horizon_steps
        seqs: List[np.ndarray] = []
        cmds = [
            (v_min, 0.0, 0.0),
            (0.6 * v_min, 0.0, 0.0),
            (0.0, vy_max, 0.0),
            (0.0, -vy_max, 0.0),
            (v_min, 0.7 * vy_max, 0.0),
            (v_min, -0.7 * vy_max, 0.0),
            (0.5 * v_max, 0.0, 0.0),
            (0.85 * v_max, 0.0, 0.0),
            (0.4 * v_max, 0.7 * vy_max, 0.0),
            (0.4 * v_max, -0.7 * vy_max, 0.0),
            (0.0, 0.0, wz_max),
            (0.0, 0.0, -wz_max),
            (0.6 * v_min, 0.0, 0.7 * wz_max),
            (0.6 * v_min, 0.0, -0.7 * wz_max),
        ]
        for vx_c, vy_c, wz_c in cmds:
            for dur_steps in (8, 16, H):
                seq = np.zeros((H, 3), dtype=np.float64)
                seq[:dur_steps, 0] = vx_c
                seq[:dur_steps, 1] = vy_c
                seq[:dur_steps, 2] = wz_c
                seqs.append(seq)
        return np.stack(seqs, axis=0)

    def _shift_warm_start(self, elapsed_s: float) -> Optional[np.ndarray]:
        """按经过时间对完整时域 warm-start 控制序列做时间一致前移。"""
        if self._warm_u is None:
            return None
        H = self.cfg.horizon_steps
        dt = self.cfg.dt_s
        if elapsed_s <= 1e-6 or elapsed_s >= H * dt:
            return self._warm_u.copy()
        t_old = np.arange(H, dtype=np.float64) * dt
        t_new = np.minimum(t_old + elapsed_s, t_old[-1])
        shifted = np.empty_like(self._warm_u)
        for col in range(3):
            shifted[:, col] = np.interp(t_new, t_old, self._warm_u[:, col])
        return shifted

    @staticmethod
    def _classify_homotopy(
        pose: StandPose,
        px_mac: np.ndarray,
        py_mac: np.ndarray,
        U: np.ndarray,
        obstacles: Sequence[CircleObstacle],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """按绕障侧向（左/右）与运动模式（停/前/退/侧转）对候选轨迹分类，防止跨同伦融合把指令平均进障碍。"""
        K = U.shape[0]
        vx0 = U[:, 0, 0]
        vy0 = U[:, 0, 1]
        wz0 = U[:, 0, 2]
        # motion_class: 0=stop, +1=fwd, -1=rev, 2=lat/turn
        motion_cls = np.full(K, 2, dtype=np.int32)
        is_stop = (np.abs(vx0) < 0.015) & (np.abs(vy0) < 0.015) & (np.abs(wz0) < 0.04)
        motion_cls[vx0 >= 0.025] = 1
        motion_cls[vx0 <= -0.025] = -1
        motion_cls[is_stop] = 0

        side_cls = np.zeros(K, dtype=np.int32)
        if obstacles:
            nearest = min(obstacles, key=lambda o: math.hypot(o.x - pose.x, o.y - pose.y))
            dx_o = nearest.x - pose.x
            dy_o = nearest.y - pose.y
            mid_j = px_mac.shape[1] // 2
            dx_t = px_mac[:, mid_j] - pose.x
            dy_t = py_mac[:, mid_j] - pose.y
            cross = dx_o * dy_t - dy_o * dx_t
            side_cls = np.where(cross > 0.02, 1, np.where(cross < -0.02, -1, 0)).astype(np.int32)
        return side_cls, motion_cls

    def compute_avoidance_cmd(
        self,
        pose: StandPose,
        target: StandPose,
        obstacles: Sequence[CircleObstacle],
        sim_time_s: float,
        carrying: bool,
        eval_period_s: float = 0.04,
        tick_index: Optional[int] = None,
        body_vx: float = 0.0,
        body_vy: float = 0.0,
        body_wz: float = 0.0,
        arm_raised: bool = False,
        is_final_waypoint: bool = True,
    ) -> AvoidanceDecision:
        """100 Hz 安全监控 + 40 ms 整数 tick MPPI 硬可行性规划 + 7.5 s 动态解析横穿停让。"""
        t_now = float(sim_time_s)
        self._guide_xy = (float(target.x), float(target.y))
        tick_idx = int(round(t_now / 0.01)) if tick_index is None else int(tick_index)
        dt_since_monitor = (t_now - self._last_monitor_time_s) if self._last_monitor_time_s >= 0.0 else 0.01
        self._last_monitor_time_s = t_now

        dist_goal = math.hypot(target.x - pose.x, target.y - pose.y)
        cur_gap = self.current_min_clearance(pose, obstacles, carrying)
        cur_safety_gap = self.current_safety_clearance(pose, obstacles, carrying, arm_raised=arm_raised)

        if not obstacles:
            self._committed_side = 0
            self._contact_stop_active = False
            self._contact_clear_since_s = None
            self._last_decision = None
            self._last_plan_tick = None
            self._last_safety_gap = float("inf")
            self._last_active_mode = "PASSTHROUGH"
            return AvoidanceDecision(
                0.0, 0.0, 0.0, False, False, "PASSTHROUGH", cur_gap,
                safety_clearance_m=cur_safety_gap, feasible_count=0, replan_executed=False,
            )

        # 100 Hz 动态障碍历史与停止去抖更新（障碍停止后在 debounce 窗口内继续保持动态防线，绝不瞬间丢锁存）
        obs_eff_dyn: Dict[str, bool] = {}
        cur_dyn_flags: Dict[str, bool] = {}
        has_dynamic_raw = False
        has_dynamic_eff = False
        for obs in obstacles:
            moving_now = bool(obs.is_dynamic and math.hypot(obs.vx, obs.vy) > 1e-3)
            if moving_now:
                self._obs_last_dynamic_time_s[obs.name] = t_now
                self._obs_last_vel[obs.name] = (float(obs.vx), float(obs.vy))
                has_dynamic_raw = True
            recently_dyn = (t_now - self._obs_last_dynamic_time_s.get(obs.name, -1e9)) <= self.cfg.dynamic_stop_debounce_s
            eff_dyn = bool(obs.is_dynamic or recently_dyn)
            obs_eff_dyn[obs.name] = eff_dyn
            cur_dyn_flags[obs.name] = bool(obs.is_dynamic)
            if eff_dyn:
                has_dynamic_eff = True

        # 100 Hz 长期 7.5 s 解析横穿风险评估（在 PASSTHROUGH 与 <0.30 m 泊入期也保持运行）
        cur_cross_arr, cur_cross_t_arr = self._predict_analytic_crossing_gap(
            np.array([pose.x]),
            np.array([pose.y]),
            np.array([pose.yaw]),
            obstacles=obstacles,
            t_start_s=0.0,
            t_end_s=self.cfg.dynamic_crossing_window_s,
            carrying=carrying,
            arm_raised=arm_raised,
        )
        cur_cross_gap = float(cur_cross_arr[0])
        cur_cross_t = float(cur_cross_t_arr[0])

        # 按障碍物表面距离激活（对 r=0.14 m 柱体与原 activate_dist_m 完全等价；对 0.42~0.48 m 大型车间障碍提前 30 cm 触发平滑绕行）
        nearest_obs_surface = min(math.hypot(o.x - pose.x, o.y - pose.y) - o.radius for o in obstacles)
        activate_surface_m = max(0.50, self.cfg.activate_dist_m - 0.14)
        near_safety_threat = (
            cur_safety_gap < 0.16
            or cur_cross_gap < 0.24
            or self._contact_stop_active
        )

        # 仅在确实远离障碍（或进入最终泊入且无任何安全威胁）时才允许 PASSTHROUGH
        dock_release = is_final_waypoint and (dist_goal <= self.cfg.near_dock_release_m)
        if (nearest_obs_surface > activate_surface_m or dock_release) and (
            not near_safety_threat
        ):
            self._committed_side = 0
            self._contact_stop_active = False
            self._contact_clear_since_s = None
            self._last_decision = None
            self._last_plan_tick = None
            self._last_safety_gap = cur_safety_gap
            self._last_obs_dyn_flags = cur_dyn_flags
            self._last_active_mode = "PASSTHROUGH"
            return AvoidanceDecision(
                0.0, 0.0, 0.0, False, False, "PASSTHROUGH", cur_gap,
                safety_clearance_m=cur_safety_gap, feasible_count=0, replan_executed=False,
            )

        # 40 ms 整数 tick 调度 + 高风险提前触发重规划 + 缓存帧实时刷新净空
        target_key = (round(target.x, 2), round(target.y, 2))
        risk_escalated = (
            cur_safety_gap < 0.16
            or cur_safety_gap < (self._last_safety_gap - 0.03)
            or (cur_dyn_flags != self._last_obs_dyn_flags)
            or (self._detour_target_key is not None and target_key != self._detour_target_key)
        )
        interval_ticks = max(1, int(self.cfg.eval_interval_ticks))
        if (
            self._last_decision is not None
            and self._last_plan_tick is not None
            and (tick_idx - self._last_plan_tick) >= 0
            and (tick_idx - self._last_plan_tick) < interval_ticks
            and (not risk_escalated)
            and self._last_decision.mode not in ("FAIL_SAFE", "RECOVERY")
        ):
            self._last_safety_gap = cur_safety_gap
            cached = self._last_decision
            return AvoidanceDecision(
                v_des=cached.v_des,
                vy_des=cached.vy_des,
                wz_des=cached.wz_des,
                force_stop=cached.force_stop,
                active=cached.active,
                mode=cached.mode,
                min_clearance_m=cur_gap,
                min_hit_time_s=cached.min_hit_time_s,
                used_primitive=cached.used_primitive,
                best_traj_xy=cached.best_traj_xy,
                candidate_trajs_xy=cached.candidate_trajs_xy,
                candidate_colliding=cached.candidate_colliding,
                candidate_scores=cached.candidate_scores,
                detour_waypoints_xy=cached.detour_waypoints_xy,
                guide_target_xy=cached.guide_target_xy,
                safety_clearance_m=cur_safety_gap,
                feasible_count=cached.feasible_count,
                replan_executed=False,
            )

        elapsed_since_warm = (t_now - self._warm_time_s) if self._warm_time_s >= 0.0 else 0.0
        self._last_eval_time_s = t_now
        self._last_plan_tick = tick_idx
        self._last_safety_gap = cur_safety_gap
        self._last_obs_dyn_flags = cur_dyn_flags

        H = self.cfg.horizon_steps
        dt = self.cfg.dt_s
        horizon = H * dt

        # 若静态障碍挡在 pose->target 路径上，生成开阔侧绕行引导子目标并更新 BACK_CLEAR / SHORT_ARC
        guide_target, detour_guided = self._compute_detour_subgoal(pose, target, obstacles, carrying)

        # 若已绕过静态障碍且距离最终工位 <= 0.55 m（或附近静态障碍均在身后且净空充足）、周围无动态近障与安全威胁，则平滑交还精准泊入导航
        has_near_dyn = any(
            obs_eff_dyn.get(o.name, False) and (math.hypot(o.x - pose.x, o.y - pose.y) - o.radius) < 1.05 for o in obstacles
        )
        near_static_obs = [
            o for o in obstacles
            if (not obs_eff_dyn.get(o.name, False)) and (math.hypot(o.x - pose.x, o.y - pose.y) - o.radius) <= activate_surface_m
        ]
        all_static_behind = all(
            (o.x - pose.x) * (target.x - pose.x) + (o.y - pose.y) * (target.y - pose.y) <= 0.05
            for o in near_static_obs
        )
        if (
            (not detour_guided)
            and (not has_near_dyn)
            and (not near_safety_threat)
            and cur_safety_gap > 0.11
            and (
                (is_final_waypoint and (dist_goal <= 0.55 or (all_static_behind and dist_goal <= 0.85)))
                or ((not is_final_waypoint) and all_static_behind and cur_safety_gap > 0.25)
            )
        ):
            self._last_decision = None
            self._warm_u = None
            self._last_active_mode = "PASSTHROUGH"
            return AvoidanceDecision(
                0.0, 0.0, 0.0, False, False, "PASSTHROUGH", cur_gap,
                safety_clearance_m=cur_safety_gap, feasible_count=0, replan_executed=True,
            )

        # 载荷相关速度上限（与 2x 全阶段提速配置对齐，允许 BACK_CLEAR / smart_return 受控倒退）
        v_max = 0.40 if carrying else 0.56
        v_min = -0.18 if carrying else -0.28
        vy_max = 0.22 if carrying else 0.28
        wz_max = 0.78 if carrying else 0.92

        # 识别空手返程 smart_return 条件（目标位于机身身后且存在较大终态偏航角）
        c_p, s_p = math.cos(pose.yaw), math.sin(pose.yaw)
        ex_final = c_p * (target.x - pose.x) + s_p * (target.y - pose.y)
        ey_final = -s_p * (target.x - pose.x) + c_p * (target.y - pose.y)
        e_yaw_final = abs(_wrap_angle(target.yaw - pose.yaw))
        smart_return_mode = (
            (not carrying)
            and (dist_goal < 1.80)
            and (ex_final < -0.15)
            and (abs(ey_final) < 0.75)
            and (e_yaw_final > 0.75)
        )
        back_clear_mode = (self._guide_mode == "BACK_CLEAR") and detour_guided

        prims = self._build_primitives(
            pose=pose,
            guide_target=guide_target,
            final_target=target,
            v_max=v_max,
            v_min=v_min,
            vy_max=vy_max,
            wz_max=wz_max,
            carrying=carrying,
            back_clear_mode=back_clear_mode,
            smart_return_mode=smart_return_mode,
        )
        K_noise = self.cfg.num_samples

        # 完整时域时间一致 warm-start（无历史时以标称推进、短角转向或倒退清障基元居中）
        warm_shifted = self._shift_warm_start(elapsed_since_warm)
        nom_prim = prims[1]
        if back_clear_mode or smart_return_mode:
            rev_candidates = [p for p in prims if p[0, 0] < -0.05]
            if rev_candidates:
                nom_prim = rev_candidates[0]
        elif self._guide_mode == "SHORT_ARC" and dist_goal <= 1.35:
            # 短走廊 SHORT_ARC 时优先以最短圆周角转向终态朝向基元居中；长走廊直接顺向推进
            nom_prim = prims[-2]
        base_nom = (0.50 * nom_prim + 0.50 * warm_shifted) if warm_shifted is not None else nom_prim

        noise = np.empty((K_noise, H, 3), dtype=np.float64)
        noise[:, :, 0] = self._rng.normal(0.0, 0.085, size=(K_noise, H))
        noise[:, :, 1] = self._rng.normal(0.0, 0.075, size=(K_noise, H))
        wz_noise_std = 0.14 if back_clear_mode else 0.22
        noise[:, :, 2] = self._rng.normal(0.0, wz_noise_std, size=(K_noise, H))
        for j in range(1, H):
            noise[:, j, :] = 0.68 * noise[:, j - 1, :] + 0.32 * noise[:, j, :]

        noisy_u = base_nom[None, :, :] + noise
        noisy_u[:, :, 0] = np.clip(noisy_u[:, :, 0], v_min, v_max)
        noisy_u[:, :, 1] = np.clip(noisy_u[:, :, 1], -vy_max, vy_max)
        noisy_u[:, :, 2] = np.clip(noisy_u[:, :, 2], -wz_max, wz_max)

        U = np.concatenate([noisy_u, prims], axis=0)
        K_tot = U.shape[0]
        stop_prim_idx = K_noise

        # 1. 动力学 rollout（3 细分 × 0.04 s，从实时机体速度起步）
        px_sub, py_sub, yaw_sub, t_sub, px, py, yaw_traj = self._rollout_trajectories(
            pose=pose,
            U=U,
            carrying=carrying,
            body_vx=body_vx,
            body_vy=body_vy,
            body_wz=body_wz,
        )

        # 2. 全障碍硬可行性筛选 + 碰障代价
        feasible_mask, min_circle_gap, min_all_gap, dyn_min_hit_s, obs_cost, end_cross_gap = (
            self._evaluate_trajectories_safety(
                pose=pose,
                px_sub=px_sub,
                py_sub=py_sub,
                yaw_sub=yaw_sub,
                t_sub=t_sub,
                obstacles=obstacles,
                carrying=carrying,
                arm_raised=arm_raised,
                obs_eff_dyn=obs_eff_dyn,
            )
        )

        # 3. 综合任务代价：推进 + 终态航向一致性 + 累计绝对转角 + 全时域一/二阶指令平滑 + 换侧稳定
        dist_traj = np.hypot(px - guide_target.x, py - guide_target.y)
        cost = 26.0 * dist_traj[:, -1] + 6.0 * np.mean(dist_traj, axis=1)

        # 倒退清障或 smart_return 时关闭“朝向引导点”代价，彻底根治 270° 掉头；
        # 长走廊 (>1.15 m) 平滑提升沿路径前向权重、降低远距终态偏航刚性约束，消除长距离蟹走与大累计转角
        alpha_long = float(np.clip((dist_goal - 1.15) / 0.75, 0.0, 1.0)) if is_final_waypoint else 1.0
        w_guide_heading = 1.0 + 4.0 * alpha_long
        w_final_yaw = 6.0 * (1.0 - 0.85 * alpha_long)
        if (not back_clear_mode) and (not smart_return_mode):
            heading_to_guide = np.arctan2(guide_target.y - py[:, -1], guide_target.x - px[:, -1])
            cost += w_guide_heading * (1.0 - np.cos(heading_to_guide - yaw_traj[:, -1]))

        # 最终目标航向一致性 + 累计绝对转角约束（2.0 / rad）
        cost += w_final_yaw * (1.0 - np.cos(target.yaw - yaw_traj[:, -1]))
        wz_u = U[:, :, 2]
        vy_u = U[:, :, 1]
        cost += 2.0 * np.sum(np.abs(wz_u) * dt, axis=1)

        # 归一化侧移与角速度代价
        cost += 0.8 * np.mean(vy_u ** 2, axis=1) / max(vy_max ** 2, 1e-4)
        cost += 1.0 * np.mean(wz_u ** 2, axis=1) / max(wz_max ** 2, 1e-4)

        # 全时域一阶/二阶归一化指令变化平滑项（1.5 / 0.5）
        u_scale = np.array([max(v_max, 0.15), max(vy_max, 0.10), max(wz_max, 0.30)], dtype=np.float64)
        u_prev = np.broadcast_to(self._last_cmd[None, None, :], (K_tot, 1, 3))
        u_ext = np.concatenate([u_prev, U], axis=1)  # (K_tot, H+1, 3)
        du1 = np.diff(u_ext, axis=1) / u_scale[None, None, :]
        du2 = np.diff(du1, axis=1)
        cost += 1.5 * np.mean(np.sum(du1 ** 2, axis=2), axis=1)
        if du2.shape[1] > 0:
            cost += 0.5 * np.mean(np.sum(du2 ** 2, axis=2), axis=1)

        # 归一化换侧稳定惩罚（0.1 * yield_switch_weight = 4.0）
        side_cls, motion_cls = self._classify_homotopy(pose, px, py, U, obstacles)
        if self._committed_side != 0:
            switched = (side_cls != 0) & (side_cls != self._committed_side)
            cost += (0.1 * self.cfg.yield_switch_weight) * switched.astype(np.float64)

        cost = cost + obs_cost

        # 辅助轨迹可视化提取
        vis_step_idx = list(range(2, H, 3))
        if (H - 1) not in vis_step_idx:
            vis_step_idx.append(H - 1)

        def _extract_traj(px_arr: np.ndarray, py_arr: np.ndarray, k_idx: int) -> Tuple[Tuple[float, float], ...]:
            pts: List[Tuple[float, float]] = [(float(pose.x), float(pose.y))]
            for j in vis_step_idx:
                pts.append((float(px_arr[k_idx, j]), float(py_arr[k_idx, j])))
            return tuple(pts)

        detour_wps_xy = tuple((float(wp.x), float(wp.y)) for wp in self._detour_waypoints)
        guide_xy = (float(guide_target.x), float(guide_target.y))
        fan_trajs, fan_cols, fan_scores = self._compute_ordered_fan(
            pose=pose,
            guide_target=guide_target,
            obstacles=obstacles,
            carrying=carrying,
        )

        # 4. 动态双指标停让（g_stop vs g_moving）+ 7.5 s 横穿预测 + 停止后锁存保持
        non_stop_mask = np.ones(K_tot, dtype=bool)
        non_stop_mask[stop_prim_idx] = False
        feasible_non_stop = feasible_mask & non_stop_mask
        feasible_count = int(np.sum(feasible_mask))

        # g_stop：执行急停（基元 0）在 [0, 7.5 s] 内的最保守安全净空
        g_stop_horizon = float(min_all_gap[stop_prim_idx])
        g_stop_cross = float(end_cross_gap[stop_prim_idx])
        g_stop = min(g_stop_horizon, g_stop_cross, cur_cross_gap)
        stop_is_safe = bool(feasible_mask[stop_prim_idx]) and (g_stop >= self.cfg.dynamic_hard_margin_m if has_dynamic_raw else g_stop >= 0.0)

        # 检查标称推进基元（prims[1]）是否在未来 2.0 s 碰动态障碍，或 pose->target 路径将被动态障碍横穿
        nom_idx = K_noise + 1
        corridor_blocking_soon = bool(
            has_dynamic_raw and (
                dyn_min_hit_s[nom_idx] <= (self.cfg.contact_stop_time_s + 0.8)
                or end_cross_gap[nom_idx] < self.cfg.dynamic_margin_m
            )
        )
        # 检查动态障碍在未来 7.5 s 内是否会横穿 pose -> target 走廊中段
        path_crossing_threat = False
        # “行人是否够近需要停让”只看到动态障碍自身的净空；若误用含静态障碍的最近净空，
        # 站在纸箱旁时几米外的行人也会触发停让并长时间不解除
        dyn_gap = self.current_safety_clearance(
            pose, [o for o in obstacles if o.is_dynamic], carrying, arm_raised=arm_raised
        )
        if has_dynamic_raw and dyn_gap < 1.50:
            s_pts = np.linspace(0.15, 0.85, 6)
            sx = pose.x + s_pts * (target.x - pose.x)
            sy = pose.y + s_pts * (target.y - pose.y)
            syaw = np.full_like(s_pts, math.atan2(target.y - pose.y, target.x - pose.x))
            p_gaps, p_ts = self._predict_analytic_crossing_gap(
                sx, sy, syaw, obstacles=obstacles, t_start_s=0.0, t_end_s=self.cfg.dynamic_crossing_window_s,
                carrying=carrying, arm_raised=arm_raised,
            )
            if float(np.min(p_gaps)) < self.cfg.dynamic_margin_m and float(np.min(p_ts)) <= 6.2:
                path_crossing_threat = True

        # 当存在动态横穿威胁且当前站位可安全停让时进入 CONTACT_STOP；
        # 若当前站位停让不安全（如动态返程 y=-0.73 距 y=-0.26 过近）但存在安全让行口袋轨迹，则先移入安全口袋再停让！
        safe_non_stop_dyn = (
            feasible_non_stop
            & (dyn_min_hit_s > self.cfg.contact_stop_time_s)
            & (end_cross_gap >= self.cfg.dynamic_hard_margin_m)
        )
        best_feasible_idx = int(np.argmin(np.where(feasible_mask, cost, np.inf))) if feasible_count > 0 else -1

        # 仅当动态障碍距横穿当前位置还有 > 1.0 s 逃离裕量时优先离道逃逸；若 <= 1.0 s 已贴近则立即触发 CONTACT_STOP 急停
        can_lane_escape = has_dynamic_raw and (g_stop < 0.02) and (cur_cross_t > 1.0)
        want_dynamic_stop = False
        if has_dynamic_raw:
            if (not np.any(safe_non_stop_dyn)) and (not can_lane_escape):
                want_dynamic_stop = True
            elif best_feasible_idx == stop_prim_idx and (not can_lane_escape):
                want_dynamic_stop = True
            elif stop_is_safe and (
                (cur_cross_gap < 0.28 and cur_cross_t <= 2.6)
                or (corridor_blocking_soon and dyn_gap < 0.85)
                or (path_crossing_threat and dyn_gap < 1.35)
            ):
                want_dynamic_stop = True

        # 更新 CONTACT_STOP 状态机（障碍停止后不因 has_dynamic=False 瞬间丢锁存，须满足最小锁存与连续安全窗口，且存在可行非停轨迹）
        if want_dynamic_stop:
            self._contact_stop_active = True
            self._contact_stop_hold_until_s = max(self._contact_stop_hold_until_s, t_now + self.cfg.contact_stop_min_hold_s)
            self._contact_clear_since_s = None
        elif self._contact_stop_active:
            if has_dynamic_raw:
                # 动态障碍仍在移动：要求不再横穿、存在安全非停轨迹、净空高于动态硬裕量
                min_rel_gap = self.cfg.dynamic_hard_margin_m + 0.02
                clear_now = (
                    (not corridor_blocking_soon)
                    and (not path_crossing_threat)
                    and np.any(safe_non_stop_dyn)
                    and (cur_safety_gap >= min_rel_gap)
                    and (cur_cross_gap >= self.cfg.dynamic_hard_margin_m + 0.04)
                )
            else:
                # 动态障碍已完全静止：只要完成去抖且存在硬可行绕行轨迹（安全净空 >= 静态硬裕量）即可有序绕行恢复
                clear_now = bool(np.any(feasible_non_stop)) and (cur_safety_gap >= self.cfg.static_hard_margin_m)
            if t_now >= self._contact_stop_hold_until_s and clear_now:
                if self._contact_clear_since_s is None:
                    self._contact_clear_since_s = t_now
                discrete_wide_open = (
                    dt_since_monitor >= self.cfg.contact_stop_clear_hold_s
                    and cur_safety_gap > 0.50
                    and cur_cross_gap > 0.50
                )
                if (t_now - self._contact_clear_since_s) >= self.cfg.contact_stop_clear_hold_s or discrete_wide_open:
                    self._contact_stop_active = False
                    self._contact_clear_since_s = None
            else:
                self._contact_clear_since_s = None

        if self._contact_stop_active:
            # 若停让期间站位不再安全且尚有 > 1.0 s 离道裕量（或存在安全非停解），立即解除停让转入避让或离道 RECOVERY
            if g_stop < 0.02 and (np.any(safe_non_stop_dyn) or can_lane_escape):
                self._contact_stop_active = False
                self._contact_clear_since_s = None
            else:
                self._last_cmd.fill(0.0)
                self._warm_u = np.zeros((H, 3), dtype=np.float64)
                self._warm_time_s = t_now
                self._last_active_mode = "CONTACT_STOP"
                self._mode_last_switch_s = t_now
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
                    candidate_trajs_xy=fan_trajs,
                    candidate_colliding=fan_cols,
                    candidate_scores=fan_scores,
                    detour_waypoints_xy=detour_wps_xy,
                    guide_target_xy=guide_xy,
                    safety_clearance_m=cur_safety_gap,
                    feasible_count=feasible_count,
                    replan_executed=True,
                )
                self._last_decision = dec
                return dec

        # 5. 硬可行性无解（0/K 可行）或身处动态横穿道内且具备离道时间裕量时的严格安全降级链：安全 CONTACT_STOP -> RECOVERY（含动态离道）-> FAIL_SAFE
        need_lane_escape = can_lane_escape and (not np.any(safe_non_stop_dyn))
        if (not np.any(feasible_non_stop)) or need_lane_escape:
            # 5a. 存在动态障碍且急停制动轨迹在 7.5 s 横穿窗内安全（或已距横穿 <= 1.0 s 无逃离时间）时进入 CONTACT_STOP 让行
            if has_dynamic_eff and (not need_lane_escape) and ((min_all_gap[stop_prim_idx] >= 0.02 and end_cross_gap[stop_prim_idx] >= 0.02) or cur_cross_t <= 1.0):
                self._contact_stop_active = True
                self._contact_stop_hold_until_s = max(self._contact_stop_hold_until_s, t_now + self.cfg.contact_stop_min_hold_s)
                self._contact_clear_since_s = None
                self._last_cmd.fill(0.0)
                self._warm_u = np.zeros((H, 3), dtype=np.float64)
                self._warm_time_s = t_now
                self._last_active_mode = "CONTACT_STOP"
                self._mode_last_switch_s = t_now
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
                    candidate_trajs_xy=fan_trajs,
                    candidate_colliding=fan_cols,
                    candidate_scores=fan_scores,
                    detour_waypoints_xy=detour_wps_xy,
                    guide_target_xy=guide_xy,
                    safety_clearance_m=cur_safety_gap,
                    feasible_count=feasible_count,
                    replan_executed=True,
                )
                self._last_decision = dec
                return dec

            # 5b. 搜索可持续增大净空的受控 RECOVERY 退出基元
            rec_U = self._build_recovery_primitives(v_max, v_min, vy_max, wz_max)
            r_px_s, r_py_s, r_yw_s, r_t_s, r_px, r_py, _ = self._rollout_trajectories(
                pose=pose, U=rec_U, carrying=carrying, body_vx=body_vx, body_vy=body_vy, body_wz=body_wz,
            )
            _, r_min_circ, r_min_all, _, _, r_end_cross = self._evaluate_trajectories_safety(
                pose, r_px_s, r_py_s, r_yw_s, r_t_s, obstacles, carrying, arm_raised, obs_eff_dyn,
            )
            # 末端安全净空须明确高于当前净空且过程不碰撞静矩形
            r_end_circ = np.full(rec_U.shape[0], np.inf, dtype=np.float64)
            for obs in obstacles:
                ox_e = obs.x + (obs.vx * horizon if obs.is_dynamic else 0.0)
                oy_e = obs.y + (obs.vy * horizon if obs.is_dynamic else 0.0)
                g_e = self.safety_footprint_circle_gap(
                    r_px_s[:, -1], r_py_s[:, -1], r_yw_s[:, -1], ox_e, oy_e, obs.radius,
                    carrying=carrying, arm_raised=arm_raised, obs_z_max=obs.z_max,
                )
                r_end_circ = np.minimum(r_end_circ, g_e)
            r_score = np.minimum(r_min_all, r_end_cross) + 0.5 * r_end_circ
            valid_static_rec = (
                (r_end_circ > cur_safety_gap + 0.015)
                & (r_min_all >= min(cur_safety_gap - 0.005, 0.0) - 1e-6)
                & (r_end_cross >= 0.0)
            )
            valid_dyn_escape = (
                need_lane_escape
                & (r_end_cross > cur_cross_gap + 0.035)
                & (r_min_all >= -0.01)
            )
            valid_rec = valid_static_rec | valid_dyn_escape
            if np.any(valid_rec):
                # 动态离道逃逸时优先最大化终点 7.5 s 横穿净空，尽快侧移/前移脱离横穿带
                rank_score = (r_end_cross + 0.3 * r_min_all) if need_lane_escape else r_score
                r_best = int(np.argmax(np.where(valid_rec, rank_score, -np.inf)))
                cmd_r = rec_U[r_best, 0, :].copy()
                self._last_cmd = cmd_r.copy()
                self._warm_u = rec_U[r_best].copy()
                self._warm_time_s = t_now
                self._last_active_mode = "RECOVERY"
                self._mode_last_switch_s = t_now
                dec = AvoidanceDecision(
                    v_des=float(cmd_r[0]),
                    vy_des=float(cmd_r[1]),
                    wz_des=float(cmd_r[2]),
                    force_stop=False,
                    active=True,
                    mode="RECOVERY",
                    min_clearance_m=cur_gap,
                    min_hit_time_s=None,
                    used_primitive=True,
                    best_traj_xy=_extract_traj(r_px, r_py, r_best),
                    candidate_trajs_xy=fan_trajs,
                    candidate_colliding=fan_cols,
                    candidate_scores=fan_scores,
                    detour_waypoints_xy=detour_wps_xy,
                    guide_target_xy=guide_xy,
                    safety_clearance_m=cur_safety_gap,
                    feasible_count=0,
                    replan_executed=True,
                )
                self._last_decision = dec
                return dec

            # 5c. 确实被完全困死且无安全退出解：若仍有动态障碍则停让等待，纯静态困死则 FAIL_SAFE 立定停机
            deg_mode = "CONTACT_STOP" if has_dynamic_eff else "FAIL_SAFE"
            if has_dynamic_eff:
                self._contact_stop_active = True
                self._contact_stop_hold_until_s = max(self._contact_stop_hold_until_s, t_now + self.cfg.contact_stop_min_hold_s)
                self._contact_clear_since_s = None
            self._last_cmd.fill(0.0)
            self._warm_u = np.zeros((H, 3), dtype=np.float64)
            self._warm_time_s = t_now
            self._last_active_mode = deg_mode
            self._mode_last_switch_s = t_now
            dec = AvoidanceDecision(
                v_des=0.0,
                vy_des=0.0,
                wz_des=0.0,
                force_stop=True,
                active=True,
                mode=deg_mode,
                min_clearance_m=cur_gap,
                min_hit_time_s=float(np.min(dyn_min_hit_s)) if np.isfinite(np.min(dyn_min_hit_s)) else None,
                used_primitive=True,
                best_traj_xy=((float(pose.x), float(pose.y)),),
                candidate_trajs_xy=fan_trajs,
                candidate_colliding=fan_cols,
                candidate_scores=fan_scores,
                detour_waypoints_xy=detour_wps_xy,
                guide_target_xy=guide_xy,
                safety_clearance_m=cur_safety_gap,
                feasible_count=0,
                replan_executed=True,
            )
            self._last_decision = dec
            return dec

        # 6. 同伦同类可行轨迹 Softmax 融合 + 融合后完整动力学二次硬校核（不通过则回退至已验证单条最优可行轨迹）
        best_idx = int(np.argmin(np.where(feasible_non_stop, cost, np.inf)))
        min_cost = float(cost[best_idx])
        best_side = int(side_cls[best_idx])
        best_motion = int(motion_cls[best_idx])

        same_class_mask = (
            feasible_non_stop
            & (side_cls == best_side)
            & (motion_cls == best_motion)
            & (cost < (min_cost + 60.0))
        )
        if not np.any(same_class_mask):
            same_class_mask[best_idx] = True

        shifted_c = cost[same_class_mask] - min_cost
        weights = np.exp(-shifted_c / max(self.cfg.temperature, 1.0))
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            u_fused = U[best_idx].copy()
        else:
            u_fused = np.sum(U[same_class_mask] * weights[:, None, None], axis=0) / w_sum

        used_prim = best_idx >= K_noise
        if used_prim and (not np.any(feasible_non_stop[:K_noise]) or float(np.min(np.where(feasible_non_stop[:K_noise], cost[:K_noise], np.inf))) > min_cost + 15.0):
            u_fused = U[best_idx].copy()

        # 对融合后的完整时域序列执行二次动力学 rollout 与全障碍硬可行性复核
        f_px_s, f_py_s, f_yw_s, f_t_s, f_px, f_py, _ = self._rollout_trajectories(
            pose=pose,
            U=u_fused[None, :, :],
            carrying=carrying,
            body_vx=body_vx,
            body_vy=body_vy,
            body_wz=body_wz,
        )
        f_feas, _, _, f_dyn_hit, _, _ = self._evaluate_trajectories_safety(
            pose, f_px_s, f_py_s, f_yw_s, f_t_s, obstacles, carrying, arm_raised, obs_eff_dyn,
        )
        if not bool(f_feas[0]):
            u_fused = U[best_idx].copy()
            best_traj_xy = _extract_traj(px, py, best_idx)
            min_hit_out = float(dyn_min_hit_s[best_idx]) if np.isfinite(dyn_min_hit_s[best_idx]) else None
        else:
            best_traj_xy = _extract_traj(f_px, f_py, 0)
            min_hit_out = float(f_dyn_hit[0]) if np.isfinite(f_dyn_hit[0]) else None

        cmd0 = u_fused[0].copy()
        self._last_cmd = cmd0.copy()
        self._warm_u = u_fused.copy()
        self._warm_time_s = t_now

        order = np.argsort(np.where(feasible_non_stop, cost, np.inf))
        cand_pick: List[Tuple[Tuple[float, float], ...]] = []
        for rank in (1, 4, 10, 20, 35):
            if rank < len(order):
                k_c = int(order[rank])
                if bool(feasible_non_stop[k_c]):
                    cand_pick.append(_extract_traj(px, py, k_c))

        # 正常模式滞回（紧急保护不受最小保持限制）
        if has_dynamic_eff:
            raw_mode = "MPPI_YIELD" if (cur_safety_gap < 0.70 or used_prim) else "MPPI_CLEAR"
        else:
            raw_mode = "MPPI_DETOUR" if (detour_guided or cur_safety_gap < 0.55) else "MPPI_CLEAR"

        if (
            self._last_active_mode in self._NORMAL_MODES
            and raw_mode != self._last_active_mode
            and (t_now - self._mode_last_switch_s) < self.cfg.mode_min_hold_s
            and cur_safety_gap > 0.25
        ):
            mode_str = self._last_active_mode
        else:
            if raw_mode != self._last_active_mode:
                self._mode_last_switch_s = t_now
            mode_str = raw_mode
        self._last_active_mode = mode_str

        dec = AvoidanceDecision(
            v_des=float(cmd0[0]),
            vy_des=float(cmd0[1]),
            wz_des=float(cmd0[2]),
            force_stop=False,
            active=True,
            mode=mode_str,
            min_clearance_m=cur_gap,
            min_hit_time_s=min_hit_out,
            used_primitive=used_prim,
            best_traj_xy=best_traj_xy,
            candidate_trajs_xy=fan_trajs,
            candidate_colliding=fan_cols,
            candidate_scores=fan_scores,
            detour_waypoints_xy=detour_wps_xy,
            guide_target_xy=guide_xy,
            safety_clearance_m=cur_safety_gap,
            feasible_count=feasible_count,
            replan_executed=True,
        )
        self._last_decision = dec
        return dec
