"""M1/M4：全真物理自由浮动双足机器人（freebase_amp_rl）平稳速度闭环导航控制器。

基于标定后的 AMP-RL 线性速度响应模型（配官方 arm_obs_isolation 隔离观测）：
- 100 Hz 独立持续运动估计（update_motion_estimate），跨冻结/换目标不丢失真实速度状态；
- 普通导航与外部 MPPI 共用同一底层速度跟踪与安全保护内核（_track_velocity_and_guard）；
- 三档载荷物理前馈（自然摆臂 / 空手端臂 / 持箱搬运）+ 连续非对称过速阻尼 + 速度滞回解除急刹保护；
- 考虑执行延迟的平方根制动曲线 + 最短圆周角五次平滑航向混合 + 严格斜率限幅（彻底消除冻结恢复与起步阶跃）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from control.trajectory import quintic_interp
from interfaces import BaseStatus, StandPose


def _wrap_angle_rad(angle_rad: float) -> float:
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi else wrapped


def _slew_limit(prev: float, target: float, max_delta: float) -> float:
    delta = target - prev
    if delta > max_delta:
        return prev + max_delta
    if delta < -max_delta:
        return prev - max_delta
    return target


class FreebaseNavigator:
    """将目标世界系站位或外部局部避障速度转化为平滑无冲击的 Kuavo AMP-RL 速度与站立指令 (vx, vy, wz, stance)。"""

    # 发出站立指令后还会滑行“当时速度 x 该时长”（自由浮动双足 668 次随机停步实测拟合）
    COAST_FWD_S = 0.37
    COAST_LAT_S = 0.13
    # 直着进（靠架）、直着退（离台）共用：靠小幅转向修正左右偏差，横移命令反应慢约 1 s 且会突然窜动，只给很小的量
    STRAIGHT_STEER_PER_M = 2.5
    STRAIGHT_STEER_MAX_RAD = 0.16
    STRAIGHT_LAT_GAIN = 0.60
    STRAIGHT_LAT_MAX_MPS = 0.06
    # 走够距离就停，不等左右和角度也合格：在架前突然改成后退，骨盆会先往前甩约 10 cm
    STRAIGHT_STOP_SHORT_M = 0.02
    STRAIGHT_RESTART_SHORT_M = 0.06

    def __init__(self, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.config = control_config or {}
        motion_cfg = self.config.get("base_motion", {})
        ctrl_cfg = self.config.get("control", {})
        sim_cfg = self.config.get("simulation", {})

        self.nominal_dt_s: float = float(sim_cfg.get("control_dt_s", 0.01))
        self.default_pos_tol_m: float = float(motion_cfg.get("reach_pos_tol_m", 0.065))
        self.default_yaw_tol_rad: float = float(motion_cfg.get("reach_yaw_tol_rad", 0.10))
        self.settle_hold_s: float = float(motion_cfg.get("freebase_settle_hold_s", 0.35))
        self.arm_obs_isolation: bool = bool(ctrl_cfg.get("arm_obs_isolation", True))

        # 统一读取 YAML 配置，消除死参数
        self.nominal_cruise_mps: float = float(motion_cfg.get("nominal_lin_vel_mps", 0.26))
        self.return_cruise_mps: float = float(motion_cfg.get("return_lin_vel_mps", 0.30))
        self.carrying_cruise_mps: float = float(motion_cfg.get("carrying_lin_vel_mps", 0.20))
        self.carrying_max_wz_rps: float = float(motion_cfg.get("carrying_yaw_vel_rps", 0.48))
        self.nominal_max_wz_rps: float = float(motion_cfg.get("nominal_yaw_vel_rps", 0.56))

        self.cfg_nominal_fwd_cmd: float = float(motion_cfg.get("freebase_nominal_fwd_cmd", 0.210))
        self.cfg_carrying_fwd_cmd: float = float(motion_cfg.get("freebase_carrying_fwd_cmd", 0.140))
        self.cfg_carrying_bck_cmd: float = float(motion_cfg.get("freebase_carrying_bck_cmd", -0.14))
        self.cfg_max_lat_cmd: float = float(motion_cfg.get("freebase_max_lat_cmd", 0.22))
        self.cfg_carrying_max_lat_cmd: float = float(motion_cfg.get("freebase_carrying_max_lat_cmd", 0.17))
        self.cfg_carrying_lat_bias: float = float(motion_cfg.get("freebase_carrying_lat_bias", 0.0))

        # 指令平滑斜率上限（指令值/秒）
        self.vx_slew_rps: float = float(motion_cfg.get("freebase_vx_slew_per_s", 0.85))
        self.vx_decel_slew_rps: float = float(motion_cfg.get("freebase_vx_decel_slew_per_s", 0.75))
        self.vy_slew_rps: float = float(motion_cfg.get("freebase_vy_slew_per_s", 1.35))
        self.wz_slew_rps: float = float(motion_cfg.get("freebase_wz_slew_per_s", 1.35))

        # 非对称过速阻尼、相位超前加速度阻尼与速度滞回解除急刹参数
        self.overspeed_extra_kv: float = float(motion_cfg.get("freebase_overspeed_extra_kv", 0.06))
        self.overspeed_deadband_mps: float = float(motion_cfg.get("freebase_overspeed_deadband_mps", 0.02))
        self.overspeed_lead_kd: float = float(motion_cfg.get("freebase_overspeed_lead_kd", 1.20))
        self.overspeed_lead_thresh_mps: float = float(motion_cfg.get("freebase_overspeed_lead_thresh_mps", 0.12))
        self.fwd_overspeed_slow_mps: float = float(motion_cfg.get("freebase_fwd_overspeed_slow_mps", 0.42))
        self.fwd_overspeed_fast_mps: float = float(motion_cfg.get("freebase_fwd_overspeed_fast_mps", 0.48))
        self.fwd_overspeed_fast_hold_s: float = float(motion_cfg.get("freebase_fwd_overspeed_fast_hold_s", 0.02))
        self.brake_release_fast_mps: float = float(motion_cfg.get("freebase_brake_release_fast_mps", 0.16))
        self.brake_release_slow_mps: float = float(motion_cfg.get("freebase_brake_release_slow_mps", 0.18))
        self.brake_release_hold_s: float = float(motion_cfg.get("freebase_brake_release_hold_s", 0.08))

        # 延迟补偿平方根制动曲线参数
        self.brake_decel_empty: float = float(motion_cfg.get("freebase_brake_decel_empty_mps2", 0.45))
        self.brake_delay_empty: float = float(motion_cfg.get("freebase_brake_delay_empty_s", 0.18))
        self.brake_decel_carrying: float = float(motion_cfg.get("freebase_brake_decel_carrying_mps2", 0.35))
        self.brake_delay_carrying: float = float(motion_cfg.get("freebase_brake_delay_carrying_s", 0.22))

        self.pos_tol_m: float = self.default_pos_tol_m
        self.yaw_tol_rad: float = self.default_yaw_tol_rad

        self.target_pose: Optional[StandPose] = None
        self.carrying: bool = False
        self.arm_raised: bool = False
        self.stopped: bool = False
        self._back_only: bool = False
        self._back_lateral_tol_m: float = 0.25
        self._settle_hold_override: Optional[float] = None
        self._smart_return: bool = False
        self._is_return_mode: bool = False
        self._force_near: bool = False
        self._dynamic_settle: bool = False
        self._straight_dir: int = 0
        self._max_settle_speed_mps: float = 0.08
        self._max_settle_wz_rps: float = 0.12
        self._max_settle_tilt_deg: float = 3.5
        self._speed_cap_mps: Optional[float] = None
        self._wz_cap_rps: Optional[float] = None

        # 三档物理标定参数：cmd_vx_ff = _arm_bias + _vx_ff_gain * v_des
        self._arm_bias: float = 0.0
        self._turn_bias: float = 0.0
        self._vx_ff_gain: float = 0.50
        self._vx_max: float = self.cfg_nominal_fwd_cmd
        self._vx_min: float = -0.22

        self._in_tol_since_s: Optional[float] = None
        self._braking_in_zone: bool = False
        self._reached_stable: bool = False
        self._vx_lp: float = 0.0
        self._vy_lp: float = 0.0
        self._vx_fast_lp: float = 0.0
        self._vy_fast_lp: float = 0.0
        self._wz_lp: float = 0.0
        self._base_tilt_lp_deg: Optional[float] = None
        self._brake_active: bool = False
        self._brake_until_s: float = -1.0
        self._brake_recover_since_s: Optional[float] = None
        self._overspeed_fast_since_s: Optional[float] = None
        self.brake_trigger_count: int = 0
        self._near_mode: bool = False
        self._backing_latched: bool = False
        self._prev_pose: Optional[StandPose] = None
        self._prev_t_s: Optional[float] = None
        self._last_est_time_s: Optional[float] = None
        self._last_dt_s: float = self.nominal_dt_s

        # 输出指令平滑器状态
        self._cmd_vx_filt: float = 0.0
        self._cmd_vy_filt: float = 0.0
        self._cmd_wz_filt: float = 0.0
        self._was_standing: bool = True

    def _reset_cmd_filter(self) -> None:
        self._cmd_vx_filt = 0.0
        self._cmd_vy_filt = 0.0
        self._cmd_wz_filt = 0.0
        self._was_standing = True

    def reset(self, current_pose: Optional[StandPose] = None) -> None:
        """回合级全量复位：清除目标、速度估计、急刹状态与到位滞回计时。"""
        self.target_pose = None
        self.carrying = False
        self.arm_raised = False
        self.stopped = True
        self._back_only = False
        self._back_lateral_tol_m = 0.25
        self._settle_hold_override = None
        self._smart_return = False
        self._is_return_mode = False
        self._force_near = False
        self._dynamic_settle = False
        self._straight_dir = 0
        self._max_settle_speed_mps = 0.08
        self._max_settle_wz_rps = 0.12
        self._max_settle_tilt_deg = 3.5
        self._speed_cap_mps = None
        self._wz_cap_rps = None
        self._arm_bias = 0.0
        self._turn_bias = 0.0
        self._vx_ff_gain = 0.50
        self._vx_max = self.cfg_nominal_fwd_cmd
        self._vx_min = -0.22
        self.pos_tol_m = self.default_pos_tol_m
        self.yaw_tol_rad = self.default_yaw_tol_rad
        self._in_tol_since_s = None
        self._braking_in_zone = False
        self._reached_stable = False
        self._vx_lp = 0.0
        self._vy_lp = 0.0
        self._vx_fast_lp = 0.0
        self._vy_fast_lp = 0.0
        self._wz_lp = 0.0
        self._base_tilt_lp_deg = None
        self._brake_active = False
        self._brake_until_s = -1.0
        self._brake_recover_since_s = None
        self._overspeed_fast_since_s = None
        self.brake_trigger_count = 0
        self._near_mode = False
        self._backing_latched = False
        self._prev_pose = current_pose
        self._prev_t_s = None
        self._last_est_time_s = None
        self._last_dt_s = self.nominal_dt_s
        self._reset_cmd_filter()

    def set_target(
        self,
        target_pose: StandPose,
        carrying: bool = False,
        arm_raised: bool = False,
        pos_tol_m: Optional[float] = None,
        yaw_tol_rad: Optional[float] = None,
        back_only: bool = False,
        settle_hold_s: Optional[float] = None,
        smart_return: bool = False,
        lateral_tol_m: Optional[float] = None,
        force_near: bool = False,
        dynamic_settle: bool = False,
        max_settle_speed_mps: float = 0.08,
        max_settle_wz_rps: float = 0.12,
        max_settle_tilt_deg: float = 3.5,
        straight_dir: int = 0,
    ) -> None:
        """设置新目标站位；保留真实速度滤波器、输出斜率状态与急刹保护生命周期，仅重置目标相关状态。"""
        self.target_pose = StandPose(x=float(target_pose.x), y=float(target_pose.y), yaw=float(target_pose.yaw))
        self.carrying = bool(carrying)
        self.arm_raised = bool(arm_raised or carrying)
        self.stopped = False
        self._back_only = bool(back_only)
        self._back_lateral_tol_m = 0.25 if lateral_tol_m is None else float(lateral_tol_m)
        self._settle_hold_override = None if settle_hold_s is None else float(settle_hold_s)
        self._smart_return = bool(smart_return)
        self._is_return_mode = bool(smart_return)
        self._force_near = bool(force_near)
        self._dynamic_settle = bool(dynamic_settle)
        self._straight_dir = int(straight_dir)  # +1 直着进，-1 直着退，0 普通到点
        self._max_settle_speed_mps = float(max_settle_speed_mps)
        self._max_settle_wz_rps = float(max_settle_wz_rps)
        self._max_settle_tilt_deg = float(max_settle_tilt_deg)
        self._speed_cap_mps = None
        self._wz_cap_rps = None
        self.pos_tol_m = self.default_pos_tol_m if pos_tol_m is None else float(pos_tol_m)
        self.yaw_tol_rad = self.default_yaw_tol_rad if yaw_tol_rad is None else float(yaw_tol_rad)

        if self.arm_obs_isolation:
            if self.carrying:
                self._arm_bias = 0.085
                self._turn_bias = 0.045
                self._vx_ff_gain = 0.26
                self._vx_max = self.cfg_carrying_fwd_cmd
                self._vx_min = self.cfg_carrying_bck_cmd
            elif self.arm_raised:
                self._arm_bias = 0.062
                self._turn_bias = 0.040
                self._vx_ff_gain = 0.42
                self._vx_max = 0.165
                self._vx_min = -0.16
            else:
                self._arm_bias = 0.0
                self._turn_bias = 0.0
                self._vx_ff_gain = 0.50
                self._vx_max = self.cfg_nominal_fwd_cmd
                self._vx_min = -0.22
        else:
            if self.carrying:
                self._arm_bias = -0.15
                self._turn_bias = -0.15
                self._vx_ff_gain = 0.60
                self._vx_max = 0.09
                self._vx_min = -0.36
            elif self.arm_raised:
                self._arm_bias = -0.02
                self._turn_bias = -0.02
                self._vx_ff_gain = 0.55
                self._vx_max = 0.20
                self._vx_min = -0.32
            else:
                self._arm_bias = 0.0
                self._turn_bias = 0.0
                self._vx_ff_gain = 0.52
                self._vx_max = 0.26
                self._vx_min = -0.28

        # 仅重置目标到位与局部模式状态，保留真实速度估计与急刹保护生命周期
        self._in_tol_since_s = None
        self._braking_in_zone = False
        self._reached_stable = False
        self._near_mode = bool(force_near)
        self._backing_latched = bool(back_only)

    def set_speed_caps(
        self,
        max_lin_vel_mps: Optional[float] = None,
        max_wz_rps: Optional[float] = None,
    ) -> None:
        """设置或清除动作重叠期间的临时线速度/偏航角速度上限（设为 None 清除）。"""
        self._speed_cap_mps = None if max_lin_vel_mps is None else max(0.0, float(max_lin_vel_mps))
        self._wz_cap_rps = None if max_wz_rps is None else max(0.0, float(max_wz_rps))

    def stop(self, current_pose: Optional[StandPose] = None) -> None:
        """切换站立静止命令（cmd_stance = 1.0），保留真实速度估计与急刹状态生命周期。"""
        self.stopped = True
        self._in_tol_since_s = None
        self._braking_in_zone = False
        self._reached_stable = False
        self._reset_cmd_filter()

    def update_motion_estimate(
        self,
        current_pose: StandPose,
        sim_time_s: float,
        body_vx_mps: Optional[float] = None,
        body_vy_mps: Optional[float] = None,
        base_tilt_deg: Optional[float] = None,
    ) -> float:
        """每 10 ms 周期独立更新真实速度/角速度/倾角滤波与急刹解除检查（跨冻结与切换持续运行）。"""
        t_now = float(sim_time_s)
        if self._last_est_time_s is not None and abs(t_now - self._last_est_time_s) <= 1e-9:
            return self._last_dt_s

        dt = self.nominal_dt_s
        raw_dt = self.nominal_dt_s
        if self._prev_t_s is not None and (t_now - self._prev_t_s) > 1e-4:
            raw_dt = t_now - self._prev_t_s
            # 若经历超过 30 ms 的调用空窗（冻结期未调用），恢复首步强制按标称 10 ms 周期限幅，杜绝 3 倍斜率阶跃
            dt = self.nominal_dt_s if raw_dt > 0.03 else float(np.clip(raw_dt, 0.002, 0.025))

        if body_vx_mps is None or body_vy_mps is None:
            if self._prev_pose is not None and self._prev_t_s is not None and raw_dt > 1e-4:
                vx_w = (current_pose.x - self._prev_pose.x) / raw_dt
                vy_w = (current_pose.y - self._prev_pose.y) / raw_dt
                c_p, s_p = math.cos(current_pose.yaw), math.sin(current_pose.yaw)
                est_vx = c_p * vx_w + s_p * vy_w
                est_vy = -s_p * vx_w + c_p * vy_w
            else:
                est_vx, est_vy = 0.0, 0.0
            vx_act = est_vx if body_vx_mps is None else float(body_vx_mps)
            vy_act = est_vy if body_vy_mps is None else float(body_vy_mps)
        else:
            vx_act = float(body_vx_mps)
            vy_act = float(body_vy_mps)

        if self._prev_pose is not None and self._prev_t_s is not None and raw_dt > 1e-4:
            wz_act = _wrap_angle_rad(current_pose.yaw - self._prev_pose.yaw) / raw_dt
        else:
            wz_act = 0.0

        self._prev_pose = current_pose
        self._prev_t_s = t_now
        self._last_est_time_s = t_now
        self._last_dt_s = dt

        a_slow = float(np.clip(dt / (0.10 + dt), 0.04, 0.25))
        a_fast = float(np.clip(dt / (0.025 + dt), 0.15, 0.45))
        self._vx_lp = (1.0 - a_slow) * self._vx_lp + a_slow * vx_act
        self._vy_lp = (1.0 - a_slow) * self._vy_lp + a_slow * vy_act
        self._vx_fast_lp = (1.0 - a_fast) * self._vx_fast_lp + a_fast * vx_act
        self._vy_fast_lp = (1.0 - a_fast) * self._vy_fast_lp + a_fast * vy_act
        self._wz_lp = (1.0 - a_slow) * self._wz_lp + a_slow * wz_act
        if base_tilt_deg is not None:
            t_deg = abs(float(base_tilt_deg))
            self._base_tilt_lp_deg = (
                t_deg if self._base_tilt_lp_deg is None else (1.0 - a_slow) * self._base_tilt_lp_deg + a_slow * t_deg
            )

        # 更新急刹速度滞回解除计时
        if self._brake_active:
            speed_ok = (
                abs(self._vx_fast_lp) < self.brake_release_fast_mps
                and abs(self._vx_lp) < self.brake_release_slow_mps
            )
            if t_now >= self._brake_until_s and speed_ok:
                if self._brake_recover_since_s is None:
                    self._brake_recover_since_s = t_now
                if (t_now - self._brake_recover_since_s) >= self.brake_release_hold_s:
                    self._brake_active = False
                    self._brake_recover_since_s = None
            else:
                self._brake_recover_since_s = None

        return dt

    def _trigger_emergency_brake(self, sim_time_s: float, min_hold_s: float) -> None:
        if not self._brake_active:
            self.brake_trigger_count += 1
        self._brake_active = True
        self._brake_until_s = max(self._brake_until_s, float(sim_time_s) + float(min_hold_s))
        self._brake_recover_since_s = None
        self._reset_cmd_filter()

    def _check_overspeed_guard(
        self,
        sim_time_s: float,
        is_backing: bool,
        dist_to_goal: Optional[float],
    ) -> bool:
        """统一超速与倒车失控安全检查（普通导航与 MPPI 外部路径共享同一防线）。"""
        t_now = float(sim_time_s)
        if self.carrying:
            if self._back_only and is_backing:
                self._overspeed_fast_since_s = None
                if self._vx_fast_lp > 0.20:
                    self._trigger_emergency_brake(t_now, 0.35)
            else:
                slow_lim = self.fwd_overspeed_slow_mps if self.arm_obs_isolation else 0.28
                fast_lim = self.fwd_overspeed_fast_mps if self.arm_obs_isolation else 0.32
                near_lim = max(0.32, 1.45 * self.carrying_cruise_mps) if self.arm_obs_isolation else 0.15

                if self._vx_fast_lp > fast_lim:
                    if self._overspeed_fast_since_s is None:
                        self._overspeed_fast_since_s = t_now
                    if (t_now - self._overspeed_fast_since_s) >= self.fwd_overspeed_fast_hold_s:
                        self._trigger_emergency_brake(t_now, 0.25)
                else:
                    self._overspeed_fast_since_s = None

                if self._vx_lp > slow_lim or (
                    dist_to_goal is not None and dist_to_goal < 0.20 and self._vx_lp > near_lim
                ):
                    self._trigger_emergency_brake(t_now, 0.25)

                if is_backing:
                    # 主动受控倒退（如 MPPI BACK_CLEAR）允许步态短时纹波，仅低频倒速失控 <-0.28 m/s 时触发急刹
                    if self._vx_lp < -0.28:
                        self._trigger_emergency_brake(t_now, 0.35)
                elif min(self._vx_lp, self._vx_fast_lp) < -0.24:
                    self._trigger_emergency_brake(t_now, 0.35)
        else:
            self._overspeed_fast_since_s = None

        return self._brake_active

    def compute_delayed_braking_speed(self, dist_m: float, carrying: Optional[bool] = None) -> float:
        """考虑执行延迟 tau 的平方根制动速度上限：v = sqrt((a*tau)^2 + 2*a*d_eff) - a*tau。"""
        c_flag = self.carrying if carrying is None else bool(carrying)
        a_dec = self.brake_decel_carrying if c_flag else self.brake_decel_empty
        tau_d = self.brake_delay_carrying if c_flag else self.brake_delay_empty
        d_res = 0.020 if c_flag else 0.015
        d_eff = max(0.0, float(dist_m) - d_res)
        return max(0.0, math.sqrt((a_dec * tau_d) ** 2 + 2.0 * a_dec * d_eff) - a_dec * tau_d)

    def _track_velocity_and_guard(
        self,
        v_des: float,
        vy_des: float,
        wz_raw: float,
        dt: float,
        sim_time_s: float,
        is_pure_turn: bool = False,
        is_backing: bool = False,
        dist_to_goal: Optional[float] = None,
        force_stop: bool = False,
        near_mode: bool = False,
    ) -> Tuple[float, float, float, float]:
        """统一 100 Hz 速度跟踪与安全保护内核（供普通导航与外部 MPPI 共用）。"""
        if force_stop:
            self._in_tol_since_s = None
            self._reached_stable = False
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0

        # 无论是否 force_near，只要上层主动指令后退 (v_des < -0.02)，均按受控倒退防线检查，防止精调微退误触发后溜急刹
        effective_backing = bool(is_backing or (v_des < -0.02))
        if self._check_overspeed_guard(sim_time_s=sim_time_s, is_backing=effective_backing, dist_to_goal=dist_to_goal):
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0

        # 分档侧向阻尼（持箱使用 0.42 阻尼 + 轻度非线性过速抑制，防止侧向滚转冲速）
        if self.carrying:
            kd_vy = 0.42
            lat_lim = self.cfg_carrying_max_lat_cmd
            vy_bias = self.cfg_carrying_lat_bias if (self.arm_obs_isolation and not is_pure_turn) else 0.0
            vy_over = max(0.0, abs(self._vy_lp) - 0.16) * (1.0 if self._vy_lp >= 0.0 else -1.0)
        elif self.arm_raised and near_mode:
            kd_vy = 0.22
            lat_lim = self.cfg_max_lat_cmd
            vy_bias = 0.0
            vy_over = 0.0
        else:
            kd_vy = 0.20
            lat_lim = self.cfg_max_lat_cmd
            vy_bias = 0.0
            vy_over = 0.0
        vy_cmd_raw = float(np.clip(vy_bias + vy_des - kd_vy * self._vy_lp - 0.25 * vy_over, -lat_lim, lat_lim))

        # 物理标定前馈 + 相角裕度安全阻尼 + 持箱温和非对称过速抑制 + 真实后溜恢复
        # 仅当低频速度 _vx_lp < -0.075（真实持续后溜而非单步步态纹波）时才触发后溜恢复，
        # 且恢复上限锁定在 0.165（防止旧版 0.28 上限瞬间把 AMP-RL 踢入 0.6 m/s 冲刺）
        back_slip = self.carrying and (not is_backing) and (v_des >= 0.0) and (self._vx_lp < -0.075)
        if back_slip:
            kv = 0.70
            vx_max_eff = max(0.165, self._vx_max)
            vx_fb = self._vx_lp
            e_over = 0.0
        else:
            if self.carrying and (not is_backing) and (not is_pure_turn):
                kv = 0.36
            elif is_pure_turn or near_mode:
                kv = 0.44
            else:
                kv = 0.38
            vx_max_eff = self._vx_max
            if near_mode and not self.carrying:
                vx_max_eff = min(vx_max_eff, 0.20)
            vx_fb = self._vx_lp
            if self.carrying and (not is_backing) and (not is_pure_turn) and v_des >= 0.0:
                v_peak = max(self._vx_lp, self._vx_fast_lp)
                e_over = max(0.0, v_peak - v_des - self.overspeed_deadband_mps)
                # 带限相位超前（加速度）阻尼：在 vx_fast 超过阈值且正向加速时提前 150 ms 抑峰，稳态巡航零误差
                dv_lead = (
                    max(0.0, self._vx_fast_lp - self._vx_lp)
                    if self._vx_fast_lp > self.overspeed_lead_thresh_mps
                    else 0.0
                )
            else:
                e_over = 0.0
                dv_lead = 0.0

        if is_pure_turn and self.carrying:
            vx_min_eff = max(self._vx_min, -0.14)
        elif self.carrying and (not is_backing) and v_des >= 0.0:
            vx_min_eff = max(self._vx_min, -0.04) if self.arm_obs_isolation else self._vx_min
        else:
            vx_min_eff = self._vx_min
        bias_eff = self._turn_bias if is_pure_turn else self._arm_bias
        # 持箱/空手端臂倒退标定斜率高于前向（消除 v_des=-0.06/-0.10 时因正向偏置导致 cmd_vx>0 反向前冲的物理失配）
        is_carrying_rev = self.carrying and self.arm_obs_isolation and (v_des < 0.0)
        is_raised_rev = (not self.carrying) and self.arm_raised and self.arm_obs_isolation and (v_des < 0.0)
        if is_carrying_rev:
            if self._back_only and self._speed_cap_mps is not None:
                ff_gain_eff = 0.80
                kv_eff = 0.55
                vx_ff = 0.020 + ff_gain_eff * v_des
            else:
                ff_gain_eff = 0.72
                kv_eff = 0.55 if is_backing else kv
                vx_ff = bias_eff + ff_gain_eff * v_des
        elif is_raised_rev:
            ff_gain_eff = 0.80
            kv_eff = 0.50
            vx_ff = 0.020 + ff_gain_eff * v_des
        else:
            ff_gain_eff = self._vx_ff_gain
            kv_eff = kv
            vx_ff = bias_eff + ff_gain_eff * v_des
        vx_cmd_raw = float(
            np.clip(
                vx_ff
                + kv_eff * (v_des - vx_fb)
                - self.overspeed_extra_kv * e_over
                - (self.overspeed_lead_kd * dv_lead if not back_slip else 0.0),
                vx_min_eff,
                vx_max_eff,
            )
        )

        # 严格斜率限幅（从真实上一帧输出起步，取消半偏置阶跃）
        if self._was_standing:
            self._cmd_vx_filt = 0.0
            self._cmd_vy_filt = 0.0
            self._cmd_wz_filt = 0.0
            self._was_standing = False

        if back_slip:
            vx_rate = 1.80
        elif (e_over > 0.0 or dv_lead > 0.015) and vx_cmd_raw < self._cmd_vx_filt:
            vx_rate = self.vx_decel_slew_rps
        else:
            vx_rate = self.vx_slew_rps

        self._cmd_vx_filt = _slew_limit(self._cmd_vx_filt, vx_cmd_raw, vx_rate * dt)
        self._cmd_vy_filt = _slew_limit(self._cmd_vy_filt, vy_cmd_raw, self.vy_slew_rps * dt)
        self._cmd_wz_filt = _slew_limit(self._cmd_wz_filt, wz_raw, self.wz_slew_rps * dt)

        return self._cmd_vx_filt, self._cmd_vy_filt, self._cmd_wz_filt, 0.0

    def compute_velocity_cmd(
        self,
        current_pose: StandPose,
        sim_time_s: float,
        body_vx_mps: Optional[float] = None,
        body_vy_mps: Optional[float] = None,
        base_tilt_deg: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """根据当前底座位姿与实时机体速度反馈计算平滑无冲击指令 (vx, vy, wz, stance)。"""
        dt = self.update_motion_estimate(
            current_pose=current_pose,
            sim_time_s=sim_time_s,
            body_vx_mps=body_vx_mps,
            body_vy_mps=body_vy_mps,
            base_tilt_deg=base_tilt_deg,
        )

        if self.stopped or self.target_pose is None:
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0

        dx_w = self.target_pose.x - current_pose.x
        dy_w = self.target_pose.y - current_pose.y
        dist = math.hypot(dx_w, dy_w)
        e_yaw = _wrap_angle_rad(self.target_pose.yaw - current_pose.yaw)

        c = math.cos(current_pose.yaw)
        s = math.sin(current_pose.yaw)
        ex_b = c * dx_w + s * dy_w
        ey_b = -s * dx_w + c * dy_w

        # 到位容差滞回驻留（back_only 区分 CLEAR_RACK 与 RELEASE_RETREAT 横向容差）
        hold_req = self.settle_hold_s if self._settle_hold_override is None else self._settle_hold_override
        if self._back_only:
            lat_in = self._back_lateral_tol_m
            lat_out = lat_in * 1.28
            in_inner = (-self.pos_tol_m <= ex_b <= 0.28) and (abs(ey_b) <= lat_in) and (abs(e_yaw) <= 0.22)
            in_outer = (-self.pos_tol_m * 1.30 <= ex_b <= 0.35) and (abs(ey_b) <= lat_out) and (abs(e_yaw) <= 0.28)
        else:
            # 停令发出后还会滑行一段：精确停靠时按“现在停会停在哪”判断，而不是现在在哪
            ex_s, ey_s = ex_b, ey_b
            if self._dynamic_settle:
                ex_s -= self.COAST_FWD_S * self._vx_fast_lp
                ey_s -= self.COAST_LAT_S * self._vy_fast_lp
            if self._straight_dir:
                short_m = math.cos(self.target_pose.yaw) * dx_w + math.sin(self.target_pose.yaw) * dy_w
                short_m = self._straight_dir * (short_m - self.COAST_FWD_S * self._vx_fast_lp)
                in_inner = short_m <= self.STRAIGHT_STOP_SHORT_M
                in_outer = short_m <= self.STRAIGHT_RESTART_SHORT_M
            else:
                dist_s = math.hypot(ex_s, ey_s)
                in_inner = (dist_s <= self.pos_tol_m) and (abs(e_yaw) <= self.yaw_tol_rad)
                outer_k = 1.25 if self._is_return_mode else (1.40 if self._dynamic_settle else 1.30)
                in_outer = (dist_s <= self.pos_tol_m * outer_k) and (abs(e_yaw) <= self.yaw_tol_rad * 1.30)

        # 持箱倒退离架到位后须先立定刹稳(|vx| < 0.12 m/s)；启用 dynamic_settle 时须满足低频合速/偏航角速度/机身倾角收敛
        if self._back_only and self.carrying:
            vel_settled = abs(self._vx_lp) < 0.12 and abs(self._vx_fast_lp) < 0.12
        elif self._dynamic_settle:
            speed_lp = math.hypot(self._vx_lp, self._vy_lp)
            tilt_ok = (self._base_tilt_lp_deg is None) or (self._base_tilt_lp_deg < self._max_settle_tilt_deg)
            vel_settled = (
                speed_lp < self._max_settle_speed_mps
                and abs(self._wz_lp) < self._max_settle_wz_rps
                and tilt_ok
            )
        else:
            vel_settled = True

        if in_inner:
            self._braking_in_zone = True
        elif not in_outer:
            self._braking_in_zone = False

        if in_inner or (self._braking_in_zone and in_outer):
            if vel_settled:
                if self._in_tol_since_s is None:
                    self._in_tol_since_s = float(sim_time_s)
                if (float(sim_time_s) - self._in_tol_since_s) >= hold_req:
                    self._reached_stable = True
            else:
                self._in_tol_since_s = None
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0
        self._in_tol_since_s = None
        self._reached_stable = False

        # 迟滞进入近距全向精调模式（进入近距后一次性锁存关闭返程短退）
        near_enter = 0.38 if self._is_return_mode else 0.34
        near_exit = 0.62 if self._is_return_mode else 0.50
        if not self.carrying and abs(_wrap_angle_rad(self.target_pose.yaw - math.atan2(dy_w, dx_w))) > 0.90:
            # 目标在侧方时，“先转向目标”与“混合到终态朝向”会在 0.34~0.55 m 处互相抵消而原地停住，提前改用全向微移
            near_enter, near_exit = max(near_enter, 0.55), max(near_exit, 0.72)
        if self._force_near:
            self._near_mode = True
            self._smart_return = False
        elif dist < near_enter:
            self._near_mode = True
            self._smart_return = False
        elif dist > near_exit:
            self._near_mode = False

        smart_back = (
            self._smart_return
            and (not self._near_mode)
            and ex_b < -0.15
            and abs(ey_b) < 0.42
            and dist < 0.95
            and abs(e_yaw) < 1.90
        )
        back_only_active = self._back_only and ex_b < 0.0

        # 带滞回的后退判定（force_near 全向微移时直接使用平滑比例近距控制，不切入硬倒退分支）
        if self._force_near:
            self._backing_latched = False
            is_backing = False
        else:
            if back_only_active or smart_back:
                self._backing_latched = True
            elif self._back_only and ex_b >= 0.0:
                self._backing_latched = False
            elif not self._backing_latched:
                if ex_b < -0.06 and abs(ey_b) < 0.28 and abs(e_yaw) < 0.32 and dist < 0.68:
                    self._backing_latched = True
            else:
                if ex_b > -0.01 or abs(ey_b) > 0.38 or abs(e_yaw) > 0.45 or dist > 0.78:
                    self._backing_latched = False
            is_backing = back_only_active or smart_back or self._backing_latched

        # 温和优雅的转向角速度上限（跟随 YAML 配置，解除旧版 0.52 硬顶）
        if self.carrying:
            max_wz = self.carrying_max_wz_rps
        elif self._is_return_mode:
            max_wz = self.nominal_max_wz_rps
        else:
            max_wz = self.nominal_max_wz_rps

        # 延迟补偿平方根制动上限
        v_brake = self.compute_delayed_braking_speed(dist, carrying=self.carrying)

        is_pure_turn = False
        if smart_back:
            v_des = float(np.clip(0.58 * ex_b, -0.26, -0.09))
            vy_des = float(np.clip(0.55 * ey_b, -0.15, 0.15))
            wz_raw = 0.0
        elif is_backing:
            v_des = float(np.clip(0.55 * ex_b, -0.22, 0.06 if self._back_only else -0.05))
            vy_des = float(np.clip((0.72 if self._back_only else 0.50) * ey_b, -0.16, 0.16))
            wz_raw = float(np.clip(0.90 * e_yaw, -max_wz, max_wz))
        elif not self._near_mode:
            heading_to_goal = math.atan2(dy_w, dx_w)
            # 最短圆周角五次连续航向混合（dist 0.55 m -> 0.20 m 平滑过渡至终态朝向，消除 near_mode 航向跳变）
            w_yaw = 1.0 - quintic_interp(dist - 0.20, 0.35)
            psi_ref = _wrap_angle_rad(
                heading_to_goal + w_yaw * _wrap_angle_rad(self.target_pose.yaw - heading_to_goal)
            )
            e_dir = _wrap_angle_rad(heading_to_goal - current_pose.yaw)
            e_steer = _wrap_angle_rad(psi_ref - current_pose.yaw)
            abs_ed = abs(e_dir)
            if abs_ed >= 0.52:
                is_pure_turn = True
                v_des = 0.0
                vy_des = 0.0
                wz_raw = float(np.clip(1.05 * e_dir, -max_wz, max_wz))
            else:
                if abs_ed <= 0.14:
                    fwd_scale = 1.0
                else:
                    u = (abs_ed - 0.14) / (0.52 - 0.14)
                    fwd_scale = math.cos(0.5 * math.pi * u) ** 2
                v_cruise = (
                    self.carrying_cruise_mps
                    if self.carrying
                    else (self.return_cruise_mps if self._is_return_mode else self.nominal_cruise_mps)
                )
                v_mag = min(v_cruise, max(0.06, v_brake))
                v_des = v_mag * fwd_scale
                vy_des = float(np.clip(0.30 * ey_b, -0.10, 0.10)) * fwd_scale
                wz_raw = float(np.clip(0.95 * e_steer, -max_wz, max_wz))
        else:
            # 近距全向精调：结合延迟补偿制动上限与末端比例控制，平滑减速至低速切 stance
            if abs(e_yaw) > 0.28:
                is_pure_turn = True
            yaw_scale = max(0.35, math.cos(min(abs(e_yaw), 1.0)))
            if self.carrying:
                v_lim, vy_lim, kp_vx, kp_vy = min(0.15, max(0.06, v_brake)), 0.17, 0.82, 0.90
            elif self.arm_raised:
                v_lim, vy_lim, kp_vx, kp_vy = min(0.15, max(0.06, v_brake)), 0.22, 0.75, 1.25
            else:
                v_lim, vy_lim, kp_vx, kp_vy = min(0.22, max(0.06, v_brake)), 0.22, 0.95, 1.20
            v_des = float(np.clip(kp_vx * ex_b, -v_lim, v_lim)) * yaw_scale
            vy_des = float(np.clip(kp_vy * ey_b, -vy_lim, vy_lim))
            if self._straight_dir:
                vy_des = float(np.clip(self.STRAIGHT_LAT_GAIN * ey_b, -self.STRAIGHT_LAT_MAX_MPS, self.STRAIGHT_LAT_MAX_MPS))
                # 左右偏差按目标朝向计；越接近终点转向越小，保证停下时正对货架
                side = -math.sin(self.target_pose.yaw) * dx_w + math.cos(self.target_pose.yaw) * dy_w
                steer = float(np.clip(self.STRAIGHT_STEER_PER_M * side, -self.STRAIGHT_STEER_MAX_RAD, self.STRAIGHT_STEER_MAX_RAD))
                e_yaw += steer * float(np.clip(ex_b / 0.20, -1.0, 1.0))
            wz_raw = float(np.clip(1.02 * e_yaw, -max_wz, max_wz))

        if self._speed_cap_mps is not None:
            v_des = float(np.clip(v_des, -self._speed_cap_mps, self._speed_cap_mps))
            vy_des = float(np.clip(vy_des, -self._speed_cap_mps, self._speed_cap_mps))
        if self._wz_cap_rps is not None:
            wz_raw = float(np.clip(wz_raw, -self._wz_cap_rps, self._wz_cap_rps))

        return self._track_velocity_and_guard(
            v_des=v_des,
            vy_des=vy_des,
            wz_raw=wz_raw,
            dt=dt,
            sim_time_s=sim_time_s,
            is_pure_turn=is_pure_turn,
            is_backing=is_backing,
            dist_to_goal=dist,
            force_stop=False,
            near_mode=self._near_mode,
        )

    def filter_external_velocity_cmd(
        self,
        v_des: float,
        vy_des: float,
        wz_raw: float,
        current_pose: StandPose,
        sim_time_s: float,
        body_vx_mps: Optional[float] = None,
        body_vy_mps: Optional[float] = None,
        force_stop: bool = False,
        base_tilt_deg: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """将外部局部避障（MPPI）输出的期望速度送入统一 100 Hz 速度跟踪与超速保护内核。"""
        dt = self.update_motion_estimate(
            current_pose=current_pose,
            sim_time_s=sim_time_s,
            body_vx_mps=body_vx_mps,
            body_vy_mps=body_vy_mps,
            base_tilt_deg=base_tilt_deg,
        )
        dist_to_goal: Optional[float] = None
        if self.target_pose is not None:
            dist_to_goal = math.hypot(self.target_pose.x - current_pose.x, self.target_pose.y - current_pose.y)
            if not self.stopped and self.settle_hold_s <= 0.05:
                yaw_err = abs(_wrap_angle_rad(self.target_pose.yaw - current_pose.yaw))
                if dist_to_goal <= self.pos_tol_m and yaw_err <= self.yaw_tol_rad:
                    self._reached_stable = True

        is_pure_turn = abs(v_des) < 0.03 and abs(wz_raw) > 0.10
        is_backing = v_des < -0.02
        if self._speed_cap_mps is not None:
            v_des = float(np.clip(v_des, -self._speed_cap_mps, self._speed_cap_mps))
            vy_des = float(np.clip(vy_des, -self._speed_cap_mps, self._speed_cap_mps))
        if self._wz_cap_rps is not None:
            wz_raw = float(np.clip(wz_raw, -self._wz_cap_rps, self._wz_cap_rps))

        return self._track_velocity_and_guard(
            v_des=float(v_des),
            vy_des=float(vy_des),
            wz_raw=float(wz_raw),
            dt=dt,
            sim_time_s=sim_time_s,
            is_pure_turn=is_pure_turn,
            is_backing=is_backing,
            dist_to_goal=dist_to_goal,
            force_stop=force_stop,
            near_mode=False,
        )

    def get_status(
        self,
        current_pose: StandPose,
        elapsed_s: float,
        collision_detected: bool = False,
        timeout_s: Optional[float] = None,
    ) -> BaseStatus:
        """返回与 BaseController 兼容的状态结构体，仅在停稳保持达标后才报告 reached=True。"""
        if self.target_pose is None:
            return BaseStatus(
                reached=False,
                timed_out=False,
                current_pose=current_pose,
                position_error_m=0.0,
                yaw_error_rad=0.0,
                collision_detected=bool(collision_detected),
                mode="freebase_amp_rl",
            )

        pos_err = math.hypot(self.target_pose.x - current_pose.x, self.target_pose.y - current_pose.y)
        yaw_err = abs(_wrap_angle_rad(self.target_pose.yaw - current_pose.yaw))
        reached = bool(not self.stopped and self._reached_stable)
        timed_out = (timeout_s is not None) and (float(elapsed_s) > float(timeout_s)) and (not reached)
        return BaseStatus(
            reached=reached,
            timed_out=timed_out,
            current_pose=current_pose,
            position_error_m=pos_err,
            yaw_error_rad=yaw_err,
            collision_detected=bool(collision_detected),
            mode="freebase_amp_rl",
        )
