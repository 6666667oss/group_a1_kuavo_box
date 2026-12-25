"""M1/M4：全真物理自由浮动双足机器人（freebase_amp_rl）平稳速度闭环导航控制器。

基于标定后的 AMP-RL 线性速度响应模型（配官方 arm_obs_isolation 隔离观测）：
- 三档载荷物理前馈（自然摆臂 / 空手端臂 / 持箱搬运）+ 滤除步频纹波的低频前向/侧向临界阻尼闭环；
- 连续余弦衰减弧线转向 + 提前平滑减速制动曲线 + 滞回模式切换（杜绝过冲拉锯与硬跳变）；
- 连续指令斜率限幅器（Slew-Rate Limiter，彻底消除单步阶跃冲击）；
- 离架刹稳门禁与异常失控立定保护（Speed Governor，正常巡航零急刹，仅在真实失控时兜底）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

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
    """将目标世界系站位转化为平滑无冲击的 Kuavo AMP-RL 速度与站立指令 (vx, vy, wz, stance)。"""

    def __init__(self, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.config = control_config or {}
        motion_cfg = self.config.get("base_motion", {})
        ctrl_cfg = self.config.get("control", {})
        self.default_pos_tol_m: float = float(motion_cfg.get("reach_pos_tol_m", 0.065))
        self.default_yaw_tol_rad: float = float(motion_cfg.get("reach_yaw_tol_rad", 0.10))
        self.settle_hold_s: float = float(motion_cfg.get("freebase_settle_hold_s", 0.35))
        self.arm_obs_isolation: bool = bool(ctrl_cfg.get("arm_obs_isolation", True))

        # 指令平滑斜率上限（指令值/秒）：
        # vx/wz 平缓限幅消除加速与甩头冲击；vy 略快保证侧向临界阻尼无相位滞后
        self.vx_slew_rps: float = float(motion_cfg.get("freebase_vx_slew_per_s", 0.85))
        self.vy_slew_rps: float = float(motion_cfg.get("freebase_vy_slew_per_s", 1.35))
        self.wz_slew_rps: float = float(motion_cfg.get("freebase_wz_slew_per_s", 1.35))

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

        # 三档物理标定参数：cmd_vx_ff = _arm_bias + _vx_ff_gain * v_des
        self._arm_bias: float = 0.0
        self._turn_bias: float = 0.0
        self._vx_ff_gain: float = 0.50
        self._vx_max: float = 0.21
        self._vx_min: float = -0.22

        self._in_tol_since_s: Optional[float] = None
        self._reached_stable: bool = False
        self._vx_lp: float = 0.0
        self._vy_lp: float = 0.0
        self._vx_fast_lp: float = 0.0
        self._brake_until_s: float = -1.0
        self._near_mode: bool = False
        self._backing_latched: bool = False
        self._prev_pose: Optional[StandPose] = None
        self._prev_t_s: Optional[float] = None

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
        """清除目标、速度滤波器与到位滞回计时。"""
        self.target_pose = None
        self.carrying = False
        self.arm_raised = False
        self.stopped = True
        self._back_only = False
        self._back_lateral_tol_m = 0.25
        self._settle_hold_override = None
        self._smart_return = False
        self._is_return_mode = False
        self._arm_bias = 0.0
        self._turn_bias = 0.0
        self._vx_ff_gain = 0.50
        self._vx_max = 0.21
        self._vx_min = -0.22
        self.pos_tol_m = self.default_pos_tol_m
        self.yaw_tol_rad = self.default_yaw_tol_rad
        self._in_tol_since_s = None
        self._reached_stable = False
        self._vx_lp = 0.0
        self._vy_lp = 0.0
        self._vx_fast_lp = 0.0
        self._brake_until_s = -1.0
        self._near_mode = False
        self._backing_latched = False
        self._prev_pose = current_pose
        self._prev_t_s = None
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
    ) -> None:
        """设置新目标站位，并按自然摆臂 / 空手端臂 / 持箱搬运三档配置标定前馈与速度上限。"""
        self.target_pose = StandPose(x=float(target_pose.x), y=float(target_pose.y), yaw=float(target_pose.yaw))
        self.carrying = bool(carrying)
        self.arm_raised = bool(arm_raised or carrying)
        self.stopped = False
        self._back_only = bool(back_only)
        self._back_lateral_tol_m = 0.25 if lateral_tol_m is None else float(lateral_tol_m)
        self._settle_hold_override = None if settle_hold_s is None else float(settle_hold_s)
        self._smart_return = bool(smart_return)
        self._is_return_mode = bool(smart_return)
        self.pos_tol_m = self.default_pos_tol_m if pos_tol_m is None else float(pos_tol_m)
        self.yaw_tol_rad = self.default_yaw_tol_rad if yaw_tol_rad is None else float(yaw_tol_rad)

        if self.arm_obs_isolation:
            # 对齐官方 arm_obs_isolation=True 实测速度—指令标定：
            # - 持箱(1kg): 直行零速偏置 +0.080，原地转偏置 +0.045，上限 +0.195 (实际 ~0.32 m/s 零急刹)
            # - 空手端臂:  直行零速偏置 +0.062，原地转偏置 +0.040，上限 +0.165 (近距精调无过冲)
            # - 自然摆臂:  零速偏置 0.000，上限 +0.210 (实际 ~0.40 m/s 稳态最优)
            if self.carrying:
                self._arm_bias = 0.080
                self._turn_bias = 0.045
                self._vx_ff_gain = 0.42
                self._vx_max = 0.172
                self._vx_min = -0.14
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
                self._vx_max = 0.210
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

        self._in_tol_since_s = None
        self._reached_stable = False
        self._vx_lp = 0.0
        self._vy_lp = 0.0
        self._vx_fast_lp = 0.0
        self._brake_until_s = -1.0
        self._near_mode = False
        self._backing_latched = bool(back_only)

    def stop(self, current_pose: Optional[StandPose] = None) -> None:
        """切换站立静止命令（cmd_stance = 1.0）。"""
        self.stopped = True
        self._in_tol_since_s = None
        self._reached_stable = False
        self._brake_until_s = -1.0
        self._reset_cmd_filter()

    def compute_velocity_cmd(
        self,
        current_pose: StandPose,
        sim_time_s: float,
        body_vx_mps: Optional[float] = None,
        body_vy_mps: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """根据当前底座位姿与实时机体速度反馈计算平滑无冲击指令 (vx, vy, wz, stance)。"""
        dt = 0.01
        if self._prev_t_s is not None and (sim_time_s - self._prev_t_s) > 1e-4:
            dt = float(np.clip(float(sim_time_s) - self._prev_t_s, 0.002, 0.05))

        if body_vx_mps is None or body_vy_mps is None:
            if self._prev_pose is not None and self._prev_t_s is not None and (sim_time_s - self._prev_t_s) > 1e-4:
                raw_dt = float(sim_time_s) - self._prev_t_s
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

        self._prev_pose = current_pose
        self._prev_t_s = float(sim_time_s)

        # 多带宽低通滤波器：
        # - _vx_lp / _vy_lp (tau=0.10 s) 滤除双足步频周期纹波，供平稳前向/侧向阻尼闭环使用；
        # - _vx_fast_lp (tau=0.025 s) 监测异常失控冲速/倒车滑行。
        a_vx = float(np.clip(dt / (0.10 + dt), 0.04, 0.25))
        a_vy = float(np.clip(dt / (0.10 + dt), 0.04, 0.25))
        a_fast = float(np.clip(dt / (0.025 + dt), 0.15, 0.45))
        self._vx_lp = (1.0 - a_vx) * self._vx_lp + a_vx * vx_act
        self._vy_lp = (1.0 - a_vy) * self._vy_lp + a_vy * vy_act
        self._vx_fast_lp = (1.0 - a_fast) * self._vx_fast_lp + a_fast * vx_act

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

        # 到位容差滞回驻留（back_only 按退离深度 + 安全走廊判定；常规阶段按欧氏距离滞回驻留）
        hold_req = self.settle_hold_s if self._settle_hold_override is None else self._settle_hold_override
        if self._back_only:
            lat_in = self._back_lateral_tol_m
            lat_out = lat_in * 1.28
            in_inner = (-self.pos_tol_m <= ex_b <= 0.28) and (abs(ey_b) <= lat_in) and (abs(e_yaw) <= 0.22)
            in_outer = (-self.pos_tol_m * 1.30 <= ex_b <= 0.35) and (abs(ey_b) <= lat_out) and (abs(e_yaw) <= 0.28)
        else:
            in_inner = (dist <= self.pos_tol_m) and (abs(e_yaw) <= self.yaw_tol_rad)
            in_outer = (dist <= self.pos_tol_m * 1.30) and (abs(e_yaw) <= self.yaw_tol_rad * 1.30)

        # 持箱倒退离架到位后，须先立定刹稳(|vx| < 0.12 m/s)才开始计时切换，严禁带着倒车初速冲入 TRANSPORT
        vel_settled = (not (self._back_only and self.carrying)) or (
            abs(self._vx_lp) < 0.12 and abs(self._vx_fast_lp) < 0.12
        )

        if in_inner:
            if vel_settled:
                if self._in_tol_since_s is None:
                    self._in_tol_since_s = float(sim_time_s)
                if (float(sim_time_s) - self._in_tol_since_s) >= hold_req:
                    self._reached_stable = True
            else:
                self._in_tol_since_s = None
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0

        if self._in_tol_since_s is not None and in_outer:
            if vel_settled and (float(sim_time_s) - self._in_tol_since_s) >= hold_req:
                self._reached_stable = True
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0
        self._in_tol_since_s = None
        self._reached_stable = False

        # 迟滞进入近距全向精调模式（进入近距后一次性锁存关闭返程短退）
        near_enter = 0.38 if self._is_return_mode else 0.34
        near_exit = 0.62 if self._is_return_mode else 0.50
        if dist < near_enter:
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
        # back_only 只在目标仍位于机体后方（ex_b < 0）时进入纯倒退分支；若已越过目标，则退出该分支，
        # 改为普通导航转向/前行回收侧向误差，避免持箱离架在目标后方持续后溜而超时。
        back_only_active = self._back_only and ex_b < 0.0

        # 带滞回的后退判定（防止 ex_b 在 0 附近抖动切换）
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

        # 异常失控立定安全保护（正常巡航因已收紧前馈上限+提前减速，几乎零触发；仅作真实失控兜底）
        if float(sim_time_s) < self._brake_until_s:
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0
        if self.carrying and is_backing and self._vx_fast_lp > 0.16:
            self._brake_until_s = float(sim_time_s) + 0.35
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0
        fwd_overspeed = 0.48 if self.arm_obs_isolation else 0.28
        near_overspeed = 0.32 if self.arm_obs_isolation else 0.15
        if self.carrying and (not is_backing) and (
            (self._vx_lp > fwd_overspeed) or (dist < 0.20 and self._vx_lp > near_overspeed)
        ):
            self._brake_until_s = float(sim_time_s) + 0.25
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0
        if self.carrying and (not is_backing) and min(self._vx_lp, self._vx_fast_lp) < -0.24:
            self._brake_until_s = float(sim_time_s) + 0.35
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0

        # 温和优雅的转向角速度上限（实测 0.45~0.55 rad/s 区间滚转摇晃最小）
        if self.carrying:
            max_wz = 0.48
        elif self._is_return_mode:
            max_wz = 0.56
        else:
            max_wz = 0.52

        is_pure_turn = False
        if smart_back:
            v_des = float(np.clip(0.48 * ex_b, -0.24, -0.08))
            vy_des = float(np.clip(0.50 * ey_b, -0.14, 0.14))
            wz_raw = 0.0
        elif is_backing:
            v_des = float(np.clip(0.55 * ex_b, -0.22, 0.06 if self._back_only else -0.05))
            vy_des = float(np.clip(0.50 * ey_b, -0.14, 0.14))
            wz_raw = float(np.clip(0.90 * e_yaw, -max_wz, max_wz))
        elif not self._near_mode:
            heading_to_goal = math.atan2(dy_w, dx_w)
            e_dir = _wrap_angle_rad(heading_to_goal - current_pose.yaw)
            abs_ed = abs(e_dir)
            if abs_ed >= 0.52:
                is_pure_turn = True
                v_des = 0.0
                vy_des = 0.0
                wz_raw = float(np.clip(1.05 * e_dir, -max_wz, max_wz))
            else:
                # 连续余弦平方平滑衰减 + 提前距离减速曲线，丝滑入弯并优雅减速停靠
                if abs_ed <= 0.14:
                    fwd_scale = 1.0
                else:
                    u = (abs_ed - 0.14) / (0.52 - 0.14)
                    fwd_scale = math.cos(0.5 * math.pi * u) ** 2
                v_cruise = 0.24 if self.carrying else (0.30 if self._is_return_mode else 0.26)
                # 距离 < 0.70 m 起柔和减速（dist=0.35m 时仅 ~0.12 m/s，消除到站急刹）
                v_mag = float(np.clip(0.36 * dist, 0.06, v_cruise))
                v_des = v_mag * fwd_scale
                vy_des = float(np.clip(0.30 * ey_b, -0.10, 0.10)) * fwd_scale
                wz_raw = float(np.clip(0.95 * e_dir, -max_wz, max_wz))
        else:
            # 近距全向精调：
            # - 自然摆臂横移响应较温和，使用更高比例增益跨越横移死区；
            # - 端臂/持箱横移更灵敏，使用温和比例 + 临界侧向阻尼抑制滚转晃动。
            if abs(e_yaw) > 0.28:
                is_pure_turn = True
            yaw_scale = max(0.35, math.cos(min(abs(e_yaw), 1.0)))
            if self.carrying:
                v_lim, vy_lim, kp_vy = 0.15, 0.17, 0.85
            elif self.arm_raised:
                v_lim, vy_lim, kp_vy = 0.15, 0.18, 0.90
            else:
                v_lim, vy_lim, kp_vy = 0.20, 0.22, 1.15
            v_des = float(np.clip(0.60 * ex_b, -v_lim, v_lim)) * yaw_scale
            vy_des = float(np.clip(kp_vy * ey_b, -vy_lim, vy_lim))
            wz_raw = float(np.clip(1.02 * e_yaw, -max_wz, max_wz))

        # 分档侧向速度阻尼（持箱/端臂近距强阻尼抑制滚转，自然摆臂轻阻尼避免拖慢进架）
        if self.carrying:
            kd_vy = 0.36
        elif self.arm_raised and self._near_mode:
            kd_vy = 0.34
        else:
            kd_vy = 0.20
        vy_cmd_raw = float(np.clip(vy_des - kd_vy * self._vy_lp, -0.22, 0.22))

        # 物理标定前馈 + 低频前向速度阻尼闭环
        back_slip = self.carrying and (not is_backing) and min(self._vx_lp, self._vx_fast_lp) < -0.06
        if back_slip:
            kv = 0.85
            vx_max_eff = max(0.28, self._vx_max)
            vx_fb = self._vx_fast_lp if self._vx_fast_lp < self._vx_lp else self._vx_lp
        else:
            kv = 0.44 if (is_pure_turn or self._near_mode) else 0.38
            vx_max_eff = self._vx_max
            vx_fb = self._vx_lp

        vx_min_eff = max(self._vx_min, -0.14) if (is_pure_turn and self.carrying) else self._vx_min
        bias_eff = self._turn_bias if is_pure_turn else self._arm_bias
        vx_ff = bias_eff + self._vx_ff_gain * v_des
        vx_cmd_raw = float(np.clip(vx_ff + kv * (v_des - vx_fb), vx_min_eff, vx_max_eff))

        # 连续斜率限幅器（Slew-Rate Limiter）
        if self._was_standing:
            self._cmd_vx_filt = 0.5 * bias_eff if self.arm_raised else 0.0
            self._cmd_vy_filt = 0.0
            self._cmd_wz_filt = 0.0
            self._was_standing = False

        vx_slew = (1.80 if back_slip else self.vx_slew_rps) * dt
        vy_slew = self.vy_slew_rps * dt
        wz_slew = self.wz_slew_rps * dt

        self._cmd_vx_filt = _slew_limit(self._cmd_vx_filt, vx_cmd_raw, vx_slew)
        self._cmd_vy_filt = _slew_limit(self._cmd_vy_filt, vy_cmd_raw, vy_slew)
        self._cmd_wz_filt = _slew_limit(self._cmd_wz_filt, wz_raw, wz_slew)

        return self._cmd_vx_filt, self._cmd_vy_filt, self._cmd_wz_filt, 0.0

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
    ) -> Tuple[float, float, float, float]:
        """将外部局部避障（MPPI）输出的期望速度经由双足三档前馈、速度阻尼与斜率限幅安全送入 AMP-RL。"""
        dt = 0.01
        if self._prev_t_s is not None and (sim_time_s - self._prev_t_s) > 1e-4:
            dt = float(np.clip(float(sim_time_s) - self._prev_t_s, 0.002, 0.05))
        vx_act = 0.0 if body_vx_mps is None else float(body_vx_mps)
        vy_act = 0.0 if body_vy_mps is None else float(body_vy_mps)
        self._prev_pose = current_pose
        self._prev_t_s = float(sim_time_s)

        a_vx = float(np.clip(dt / (0.10 + dt), 0.04, 0.25))
        a_vy = float(np.clip(dt / (0.10 + dt), 0.04, 0.25))
        a_fast = float(np.clip(dt / (0.025 + dt), 0.15, 0.45))
        self._vx_lp = (1.0 - a_vx) * self._vx_lp + a_vx * vx_act
        self._vy_lp = (1.0 - a_vy) * self._vy_lp + a_vy * vy_act
        self._vx_fast_lp = (1.0 - a_fast) * self._vx_fast_lp + a_fast * vx_act

        if force_stop:
            self._in_tol_since_s = None
            self._reached_stable = False
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0

        # 若处于异常急刹保护窗口内，维持立定
        if float(sim_time_s) < self._brake_until_s:
            self._reset_cmd_filter()
            return 0.0, 0.0, 0.0, 1.0

        kd_vy = 0.36 if self.carrying else 0.22
        vy_cmd_raw = float(np.clip(vy_des - kd_vy * self._vy_lp, -0.22, 0.22))

        is_pure_turn = abs(v_des) < 0.03 and abs(wz_raw) > 0.10
        back_slip = self.carrying and (v_des >= 0.0) and min(self._vx_lp, self._vx_fast_lp) < -0.06
        if back_slip:
            kv = 0.85
            vx_max_eff = max(0.28, self._vx_max)
            vx_fb = self._vx_fast_lp if self._vx_fast_lp < self._vx_lp else self._vx_lp
        else:
            kv = 0.42
            vx_max_eff = self._vx_max
            vx_fb = self._vx_lp

        bias_eff = self._turn_bias if is_pure_turn else self._arm_bias
        vx_ff = bias_eff + self._vx_ff_gain * v_des
        vx_cmd_raw = float(np.clip(vx_ff + kv * (v_des - vx_fb), self._vx_min, vx_max_eff))

        if self._was_standing:
            self._cmd_vx_filt = 0.5 * bias_eff if self.arm_raised else 0.0
            self._cmd_vy_filt = 0.0
            self._cmd_wz_filt = 0.0
            self._was_standing = False

        self._cmd_vx_filt = _slew_limit(self._cmd_vx_filt, vx_cmd_raw, (1.80 if back_slip else self.vx_slew_rps) * dt)
        self._cmd_vy_filt = _slew_limit(self._cmd_vy_filt, vy_cmd_raw, self.vy_slew_rps * dt)
        self._cmd_wz_filt = _slew_limit(self._cmd_wz_filt, wz_raw, self.wz_slew_rps * dt)
        return self._cmd_vx_filt, self._cmd_vy_filt, self._cmd_wz_filt, 0.0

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
