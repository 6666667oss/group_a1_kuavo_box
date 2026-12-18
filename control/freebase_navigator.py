"""M1/M4：全真物理自由浮动双足机器人（freebase_amp_rl）速度闭环导航控制器。

采用实时机体前向速度负反馈 + 三档载荷前倾偏置（自然摆臂 / 空手贴胸端臂 / 真持箱搬运）
+ 迟滞近距精调 + 持箱前行立定稳姿保护（Speed Governor），保证自由浮动双足零摔倒定点停稳。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from interfaces import BaseStatus, StandPose


def _wrap_angle_rad(angle_rad: float) -> float:
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi else wrapped


class FreebaseNavigator:
    """将目标世界系站位转化为 Kuavo AMP-RL 所需的机体速度与站立指令 (vx, vy, wz, stance)。"""

    def __init__(self, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.config = control_config or {}
        motion_cfg = self.config.get("base_motion", {})
        self.default_pos_tol_m: float = float(motion_cfg.get("reach_pos_tol_m", 0.065))
        self.default_yaw_tol_rad: float = float(motion_cfg.get("reach_yaw_tol_rad", 0.10))
        self.settle_hold_s: float = float(motion_cfg.get("freebase_settle_hold_s", 0.35))

        self.pos_tol_m: float = self.default_pos_tol_m
        self.yaw_tol_rad: float = self.default_yaw_tol_rad

        self.target_pose: Optional[StandPose] = None
        self.carrying: bool = False
        self.arm_raised: bool = False
        self.stopped: bool = False
        self._back_only: bool = False
        self._settle_hold_override: Optional[float] = None
        self._smart_return: bool = False
        self._is_return_mode: bool = False
        self._arm_bias: float = 0.0
        self._vx_max: float = 0.35

        self._in_tol_since_s: Optional[float] = None
        self._reached_stable: bool = False
        self._vx_lp: float = 0.0
        self._brake_until_s: float = -1.0
        self._near_mode: bool = False
        self._prev_pose: Optional[StandPose] = None
        self._prev_t_s: Optional[float] = None

    def reset(self, current_pose: Optional[StandPose] = None) -> None:
        """清除目标与到位滞回计时。"""
        self.target_pose = None
        self.carrying = False
        self.arm_raised = False
        self.stopped = True
        self._back_only = False
        self._settle_hold_override = None
        self._smart_return = False
        self._is_return_mode = False
        self._arm_bias = 0.0
        self._vx_max = 0.35
        self.pos_tol_m = self.default_pos_tol_m
        self.yaw_tol_rad = self.default_yaw_tol_rad
        self._in_tol_since_s = None
        self._reached_stable = False
        self._vx_lp = 0.0
        self._brake_until_s = -1.0
        self._near_mode = False
        self._prev_pose = current_pose
        self._prev_t_s = None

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
    ) -> None:
        """设置新目标站位，并按自然摆臂 / 空手贴胸端臂 / 真持箱三档配置偏置与速度上限。"""
        self.target_pose = StandPose(x=float(target_pose.x), y=float(target_pose.y), yaw=float(target_pose.yaw))
        self.carrying = bool(carrying)
        self.arm_raised = bool(arm_raised or carrying)
        self.stopped = False
        self._back_only = bool(back_only)
        self._settle_hold_override = None if settle_hold_s is None else float(settle_hold_s)
        self._smart_return = bool(smart_return)
        self._is_return_mode = bool(smart_return)
        self.pos_tol_m = self.default_pos_tol_m if pos_tol_m is None else float(pos_tol_m)
        self.yaw_tol_rad = self.default_yaw_tol_rad if yaw_tol_rad is None else float(yaw_tol_rad)

        if self.carrying:
            self._arm_bias = -0.15
            self._vx_max = 0.09
        elif self.arm_raised:
            self._arm_bias = -0.02
            self._vx_max = 0.24
        else:
            self._arm_bias = 0.0
            self._vx_max = 0.35

        self._in_tol_since_s = None
        self._reached_stable = False
        self._vx_lp = 0.0
        self._brake_until_s = -1.0
        self._near_mode = False

    def stop(self, current_pose: Optional[StandPose] = None) -> None:
        """切换站立静止命令（cmd_stance = 1.0）。"""
        self.stopped = True
        self._in_tol_since_s = None
        self._reached_stable = False
        self._brake_until_s = -1.0

    def compute_velocity_cmd(
        self,
        current_pose: StandPose,
        sim_time_s: float,
        body_vx_mps: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """根据当前底座位姿与实时前向速度反馈计算下一周期指令 (vx, vy, wz, stance)。"""
        if body_vx_mps is None:
            if self._prev_pose is not None and self._prev_t_s is not None and (sim_time_s - self._prev_t_s) > 1e-4:
                dt = float(sim_time_s) - self._prev_t_s
                vx_w = (current_pose.x - self._prev_pose.x) / dt
                vy_w = (current_pose.y - self._prev_pose.y) / dt
                c_p, s_p = math.cos(current_pose.yaw), math.sin(current_pose.yaw)
                vx_act = c_p * vx_w + s_p * vy_w
            else:
                vx_act = 0.0
        else:
            vx_act = float(body_vx_mps)

        self._prev_pose = current_pose
        self._prev_t_s = float(sim_time_s)
        self._vx_lp = 0.70 * self._vx_lp + 0.30 * float(vx_act)

        if self.stopped or self.target_pose is None:
            return 0.0, 0.0, 0.0, 1.0

        dx_w = self.target_pose.x - current_pose.x
        dy_w = self.target_pose.y - current_pose.y
        dist = math.hypot(dx_w, dy_w)
        e_yaw = _wrap_angle_rad(self.target_pose.yaw - current_pose.yaw)

        c = math.cos(current_pose.yaw)
        s = math.sin(current_pose.yaw)
        ex_b = c * dx_w + s * dy_w
        ey_b = -s * dx_w + c * dy_w

        # 到位容差滞回驻留（back_only 退架/撤离阶段按退离深度 + 安全走廊判定到位；常规阶段按欧氏距离滞回驻留）
        hold_req = self.settle_hold_s if self._settle_hold_override is None else self._settle_hold_override
        if self._back_only:
            in_inner = (-self.pos_tol_m <= ex_b <= 0.28) and (abs(ey_b) <= 0.25) and (abs(e_yaw) <= 0.22)
            in_outer = (-self.pos_tol_m * 1.30 <= ex_b <= 0.35) and (abs(ey_b) <= 0.32) and (abs(e_yaw) <= 0.28)
        else:
            in_inner = (dist <= self.pos_tol_m) and (abs(e_yaw) <= self.yaw_tol_rad)
            in_outer = (dist <= self.pos_tol_m * 1.30) and (abs(e_yaw) <= self.yaw_tol_rad * 1.30)

        # 持箱倒退离架到位后，须先立定刹稳(|_vx_lp| < 0.12 m/s)才开始计时切换，严禁带着倒车初速冲入 TRANSPORT
        vel_settled = (not (self._back_only and self.carrying)) or (abs(self._vx_lp) < 0.12)

        if in_inner:
            if vel_settled:
                if self._in_tol_since_s is None:
                    self._in_tol_since_s = float(sim_time_s)
                if (float(sim_time_s) - self._in_tol_since_s) >= hold_req:
                    self._reached_stable = True
            else:
                self._in_tol_since_s = None
            return 0.0, 0.0, 0.0, 1.0

        if self._in_tol_since_s is not None and in_outer:
            if vel_settled and (float(sim_time_s) - self._in_tol_since_s) >= hold_req:
                self._reached_stable = True
            return 0.0, 0.0, 0.0, 1.0
        self._in_tol_since_s = None
        self._reached_stable = False

        # 迟滞进入近距全向精调模式（返程适当扩大近距圈避免反复切出；进入近距后一次性锁存关闭短退）
        near_enter = 0.38 if self._is_return_mode else 0.36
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
        is_backing = back_only_active or smart_back or (ex_b < -0.04 and abs(ey_b) < 0.30 and abs(e_yaw) < 0.35 and dist < 0.72)

        # 双向防前冲立定稳姿保护（Speed Governor：后退前冲刹停 + 前行超速刹停）
        if float(sim_time_s) < self._brake_until_s:
            return 0.0, 0.0, 0.0, 1.0
        if self.carrying and is_backing and self._vx_lp > 0.12:
            self._brake_until_s = float(sim_time_s) + 0.35
            return 0.0, 0.0, 0.0, 1.0
        if self.carrying and (not is_backing) and ((self._vx_lp > 0.28) or (dist < 0.30 and self._vx_lp > 0.15)):
            self._brake_until_s = float(sim_time_s) + 0.25
            return 0.0, 0.0, 0.0, 1.0
        # 非后退持箱期出现向后失控滑行 (vx_lp < -0.24 m/s) 时，立即触发 0.35 s 立定急刹清零倒退动量
        if self.carrying and (not is_backing) and self._vx_lp < -0.24:
            self._brake_until_s = float(sim_time_s) + 0.35
            return 0.0, 0.0, 0.0, 1.0

        max_wz = 0.85 if self._is_return_mode else 0.75
        is_pure_turn = False
        if smart_back:
            v_des = float(np.clip(0.75 * ex_b, -0.32, -0.14))
            vy_cmd = float(np.clip(0.90 * ey_b, -0.20, 0.20))
            wz_cmd = 0.0
        elif is_backing:
            v_des = float(np.clip(0.95 * ex_b, -0.32, 0.12 if self._back_only else -0.10))
            vy_cmd = float(np.clip(0.85 * ey_b, -0.18, 0.18))
            wz_cmd = float(np.clip(1.3 * e_yaw, -max_wz, max_wz))
        elif not self._near_mode:
            heading_to_goal = math.atan2(dy_w, dx_w)
            e_dir = _wrap_angle_rad(heading_to_goal - current_pose.yaw)
            if abs(e_dir) > 0.28:
                is_pure_turn = True
                v_des = 0.0
                vy_cmd = 0.0
                wz_cmd = float(np.clip(1.6 * e_dir, -max_wz, max_wz))
            else:
                v_des = float(np.clip(0.40 * dist, 0.08, 0.18 if self.carrying else (0.32 if self._is_return_mode else 0.26)))
                vy_cmd = float(np.clip(0.60 * ey_b, -0.16, 0.16))
                wz_cmd = float(np.clip(1.3 * e_dir, -max_wz, max_wz))
        elif abs(e_yaw) > 0.22:
            is_pure_turn = True
            if self._is_return_mode:
                v_des = float(np.clip(0.70 * ex_b, -0.22, 0.20))
                vy_cmd = float(np.clip(0.95 * ey_b, -0.22, 0.22))
                wz_cmd = float(np.clip(1.65 * e_yaw, -max_wz, max_wz))
            elif self.carrying:
                v_des = float(np.clip(0.55 * ex_b, -0.18, 0.08))
                vy_cmd = float(np.clip(0.90 * ey_b, -0.22, 0.22))
                wz_cmd = float(np.clip(1.6 * e_yaw, -max_wz, max_wz))
            else:
                v_des = float(np.clip(0.55 * ex_b, -0.18, 0.08))
                vy_cmd = float(np.clip(0.80 * ey_b, -0.18, 0.18))
                wz_cmd = float(np.clip(1.6 * e_yaw, -max_wz, max_wz))
        else:
            if self._is_return_mode:
                v_des = float(np.clip(0.82 * ex_b, -0.26, 0.22))
                vy_cmd = float(np.clip(1.05 * ey_b, -0.24, 0.24))
                wz_cmd = float(np.clip(1.4 * e_yaw, -max_wz, max_wz))
            elif self.carrying:
                v_des = float(np.clip(0.75 * ex_b, -0.25, 0.16))
                vy_cmd = float(np.clip(1.15 * ey_b, -0.26, 0.26))
                wz_cmd = float(np.clip(1.3 * e_yaw, -max_wz, max_wz))
            else:
                v_des = float(np.clip(0.75 * ex_b, -0.25, 0.16))
                vy_cmd = float(np.clip(0.95 * ey_b, -0.20, 0.20))
                wz_cmd = float(np.clip(1.3 * e_yaw, -max_wz, max_wz))

        vx_min_eff = -0.28 if (is_pure_turn and self.carrying) else -0.50
        # 非后退持箱期若正在向后溜车 (vx_lp < -0.06)，动态放开前向恢复上限至 0.28 并提高阻尼增益破除饱和死锁
        back_slip = self.carrying and (not is_backing) and self._vx_lp < -0.06
        vx_max_eff = 0.28 if back_slip else self._vx_max
        kv = 1.00 if back_slip else 0.70
        vx_cmd = float(np.clip(v_des + self._arm_bias + kv * (v_des - self._vx_lp), vx_min_eff, vx_max_eff))
        return vx_cmd, vy_cmd, wz_cmd, 0.0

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
