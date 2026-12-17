"""M1：Kuavo 本体移动非阻塞控制器（默认 3-DOF 平面整体移动，支持接口兼容）。

工程红线：
- 严禁在内部阻塞式推进仿真循环！
- 本类只负责设置目标、速度限幅平滑插值与输出单步目标，由外层主循环按统一周期调用
  compute_step_ctrl()，从而保证移动过程中 M4 双臂控制器与 M3 异常监测持续运行。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from interfaces import BaseStatus, StandPose


def _wrap_angle(angle_rad: float) -> float:
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi else wrapped


class BaseController:
    """非阻塞 3-DOF 平面机器人基座移动控制器。"""

    def __init__(
        self,
        mode: str = "planar_3dof_base",
        control_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.mode = mode
        self.config = control_config or {}
        bm_cfg = self.config.get("base_motion", {})
        self.nominal_lin_vel_mps: float = float(bm_cfg.get("nominal_lin_vel_mps", 0.45))
        self.nominal_yaw_vel_rps: float = float(bm_cfg.get("nominal_yaw_vel_rps", 0.90))
        self.carrying_lin_vel_mps: float = float(bm_cfg.get("carrying_lin_vel_mps", 0.22))
        self.carrying_yaw_vel_rps: float = float(bm_cfg.get("carrying_yaw_vel_rps", 0.45))
        self.reach_pos_tol_m: float = float(bm_cfg.get("reach_pos_tol_m", 0.015))
        self.reach_yaw_tol_rad: float = float(bm_cfg.get("reach_yaw_tol_rad", 0.03))

        self.target_pose: Optional[StandPose] = None
        self._cmd_pose: Optional[StandPose] = None
        self._active: bool = False
        self._carrying: bool = False

    def reset(self, current_pose: Optional[StandPose] = None) -> None:
        """复位控制器状态与插值起点。"""
        self.target_pose = None
        self._cmd_pose = current_pose
        self._active = False
        self._carrying = False

    def set_target(self, target: StandPose, carrying: bool = False) -> None:
        """设置新的平面站位目标 (x, y, yaw)，非阻塞立即返回。"""
        self.target_pose = StandPose(x=float(target.x), y=float(target.y), yaw=_wrap_angle(float(target.yaw)))
        self._carrying = bool(carrying)
        self._active = True

    def stop(self, current_pose: Optional[StandPose] = None) -> None:
        """立即停止推进并将当前插值指令锚定在当前位姿。"""
        self._active = False
        if current_pose is not None:
            self._cmd_pose = StandPose(
                x=float(current_pose.x),
                y=float(current_pose.y),
                yaw=_wrap_angle(float(current_pose.yaw)),
            )

    def compute_step_ctrl(self, current_pose: StandPose, dt_s: float) -> np.ndarray:
        """计算本周期 3-DOF 底座位置伺服目标 [x_cmd, y_cmd, yaw_cmd]（不改双臂控制）。"""
        if self._cmd_pose is None:
            self._cmd_pose = StandPose(
                x=float(current_pose.x),
                y=float(current_pose.y),
                yaw=_wrap_angle(float(current_pose.yaw)),
            )

        if not self._active or self.target_pose is None:
            return np.array([self._cmd_pose.x, self._cmd_pose.y, self._cmd_pose.yaw], dtype=np.float64)

        dt = max(1e-4, float(dt_s))
        v_max = self.carrying_lin_vel_mps if self._carrying else self.nominal_lin_vel_mps
        w_max = self.carrying_yaw_vel_rps if self._carrying else self.nominal_yaw_vel_rps

        dx = self.target_pose.x - self._cmd_pose.x
        dy = self.target_pose.y - self._cmd_pose.y
        dist = math.hypot(dx, dy)
        max_step = v_max * dt
        if dist > max_step and dist > 1e-9:
            scale = max_step / dist
            next_x = self._cmd_pose.x + dx * scale
            next_y = self._cmd_pose.y + dy * scale
        else:
            next_x = self.target_pose.x
            next_y = self.target_pose.y

        # 航向沿最短角度路径推进
        dyaw = _wrap_angle(self.target_pose.yaw - self._cmd_pose.yaw)
        max_yaw_step = w_max * dt
        if abs(dyaw) > max_yaw_step:
            next_yaw = _wrap_angle(self._cmd_pose.yaw + math.copysign(max_yaw_step, dyaw))
        else:
            next_yaw = self.target_pose.yaw

        self._cmd_pose = StandPose(x=next_x, y=next_y, yaw=next_yaw)
        return np.array([next_x, next_y, next_yaw], dtype=np.float64)

    def get_status(
        self,
        current_pose: StandPose,
        elapsed_s: float,
        collision_detected: bool = False,
        timeout_s: Optional[float] = None,
    ) -> BaseStatus:
        """返回当前到位、误差、碰撞与超时反馈。"""
        if self.target_pose is None or not self._active:
            return BaseStatus(
                reached=False,
                timed_out=False,
                current_pose=current_pose,
                position_error_m=0.0,
                yaw_error_rad=0.0,
                collision_detected=bool(collision_detected),
                mode=self.mode,
            )

        pos_err = math.hypot(self.target_pose.x - current_pose.x, self.target_pose.y - current_pose.y)
        yaw_err = abs(_wrap_angle(self.target_pose.yaw - current_pose.yaw))
        reached = (pos_err <= self.reach_pos_tol_m) and (yaw_err <= self.reach_yaw_tol_rad)
        timed_out = (timeout_s is not None) and (float(elapsed_s) > float(timeout_s)) and (not reached)

        return BaseStatus(
            reached=reached,
            timed_out=timed_out,
            current_pose=current_pose,
            position_error_m=pos_err,
            yaw_error_rad=yaw_err,
            collision_detected=bool(collision_detected),
            mode=self.mode,
        )
