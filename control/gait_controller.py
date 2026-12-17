"""M1/M4：Kuavo 12-DOF 下肢解析逆运动学与无打滑交替双足步态控制器。"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Kuavo biped_s45 精确机械几何参数（m），与 kuavo_s45_planar.xml 严格一致
BASE_Z_M: float = 0.85
HIP_ROLL_Z_REL: float = -0.066
HIP_YAW_TO_PITCH_Z: float = 0.1287
L_THIGH: float = 0.284
L_SHIN: float = 0.346
SOLE_OFFSET_Z: float = 0.062
SOLE_OFFSET_X: float = 0.030
STAND_ANKLE_DROP_Z: float = (BASE_Z_M + HIP_ROLL_Z_REL - HIP_YAW_TO_PITCH_Z) - SOLE_OFFSET_Z  # 0.5933 m


def _clip(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def solve_leg_ik_6dof(
    side: str,
    dx_m: float,
    dy_m: float,
    lift_z_m: float,
    yaw_rad: float = 0.0,
) -> np.ndarray:
    """求解单腿 6-DOF 关节角 [hip_roll, hip_yaw, hip_pitch, knee_pitch, ankle_pitch, ankle_roll]。

    参数:
        side: "left" 或 "right"
        dx_m: 脚底相对名义站立点的前后位移 (m, +X 为前迈)
        dy_m: 脚底相对名义站立点的左右位移 (m, +Y 为左移)
        lift_z_m: 脚底相对地面抬起高度 (m, >= 0)
        yaw_rad: 脚底相对躯干前向的偏航角 (rad)
    """
    side_key = side.lower()
    if side_key not in ("left", "right"):
        raise ValueError(f"非法腿侧标识: {side}")

    lift_safe = _clip(float(lift_z_m), -0.02, 0.22)
    h_total = max(0.28, HIP_YAW_TO_PITCH_Z + STAND_ANKLE_DROP_Z - lift_safe)

    # 1. 髋偏航 q2（受限位保护）并补偿脚底相对踝中心 x=+0.03 m 的偏航转动偏置
    q2 = _clip(float(yaw_rad), -0.45, 0.45)
    dx_ankle = float(dx_m) - SOLE_OFFSET_X * (math.cos(q2) - 1.0)
    dy_ankle = float(dy_m) - SOLE_OFFSET_X * math.sin(q2)

    # 2. 髋侧倾 q1 与脚踝侧倾反向补偿 q6（保持脚底横向水平）
    q1_raw = math.atan2(dy_ankle, h_total)
    if side_key == "left":
        q1 = _clip(q1_raw, -0.30, 0.60)
    else:
        q1 = _clip(q1_raw, -0.60, 0.30)
    q6 = _clip(-q1, -0.25, 0.25)

    # 3. 折算侧倾平面内的髋 Pitch -> 踝中心垂直投影长度，并投影前向位移至旋转腿平面
    h_plane = max(0.18, math.hypot(dy_ankle, h_total) - HIP_YAW_TO_PITCH_Z)
    dx_sag = dx_ankle * math.cos(q2) + dy_ankle * math.sin(q2)
    d = math.hypot(dx_sag, h_plane)
    d = _clip(d, 0.28, L_THIGH + L_SHIN - 0.004)

    # 4. 矢状面 2R 闭式逆解（leg_*3/4/5 均绕 +Y 轴转动：q3<0 抬腿向前，q4>0 膝向后屈）
    cos_knee = _clip((d * d - L_THIGH * L_THIGH - L_SHIN * L_SHIN) / (2.0 * L_THIGH * L_SHIN), -1.0, 1.0)
    q4 = _clip(math.acos(cos_knee), 0.05, 2.40)

    cos_beta = _clip((L_THIGH * L_THIGH + d * d - L_SHIN * L_SHIN) / (2.0 * L_THIGH * d), -1.0, 1.0)
    beta = math.acos(cos_beta)
    alpha = math.atan2(dx_sag, h_plane)

    q3 = _clip(-(alpha + beta), -1.90, 1.40)
    # 保证脚掌在矢状面内绝对水平（q3 + q4 + q5 == 0）
    q5 = _clip(-(q3 + q4), -0.85, 0.33)

    return np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64)


class BipedalGaitController:
    """基于相位的双足交替步态规划器（支撑腿无打滑蹬地 + 摆动腿摆线平滑抬腿 + 停稳归正）。"""

    def __init__(self, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.control_config = control_config or {}
        gait_cfg = self.control_config.get("gait", {})
        self.enabled: bool = bool(gait_cfg.get("enabled", True))
        self.nominal_step_period_s: float = float(gait_cfg.get("nominal_step_period_s", 0.72))
        self.carrying_step_period_s: float = float(gait_cfg.get("carrying_step_period_s", 0.80))
        self.max_stride_x_m: float = float(gait_cfg.get("max_stride_x_m", 0.13))
        self.max_stride_y_m: float = float(gait_cfg.get("max_stride_y_m", 0.06))
        self.max_stride_yaw_rad: float = float(gait_cfg.get("max_stride_yaw_rad", 0.26))
        self.min_swing_lift_m: float = float(gait_cfg.get("min_swing_lift_m", 0.045))
        self.max_swing_lift_m: float = float(gait_cfg.get("max_swing_lift_m", 0.085))
        self.speed_deadband: float = float(gait_cfg.get("speed_deadband", 0.015))

        self.phase: float = 0.0
        self.amp: float = 0.0
        self.vx_filt: float = 0.0
        self.vy_filt: float = 0.0
        self.wz_filt: float = 0.0
        self._stand_left, self._stand_right = self.nominal_standing_q()

    @staticmethod
    def nominal_standing_q() -> Tuple[np.ndarray, np.ndarray]:
        """返回双腿垂直对称贴地微屈膝站立关节角。"""
        return (
            solve_leg_ik_6dof("left", 0.0, 0.0, 0.0, 0.0),
            solve_leg_ik_6dof("right", 0.0, 0.0, 0.0, 0.0),
        )

    def reset(self) -> None:
        """复位步态相位、启停包络与滤波速度。"""
        self.phase = 0.0
        self.amp = 0.0
        self.vx_filt = 0.0
        self.vy_filt = 0.0
        self.wz_filt = 0.0

    def _compute_foot_target(
        self,
        u: float,
        side: str,
        sx: float,
        sy: float,
        syaw: float,
        lift_peak: float,
    ) -> Tuple[float, float, float, float]:
        """根据单腿周期相位 u ∈ [0, 1) 计算脚底相对位移与抬腿高度。"""
        if u < 0.5:
            # 支撑相：脚底贴地随质心匀速向后平滑推进，避免地面视觉滑移
            tau = u / 0.5
            k = 0.5 - tau
            lift = 0.0
        else:
            # 摆动相：平滑摆线前迈并抬离地面
            tau = (u - 0.5) / 0.5
            s_hor = tau - math.sin(2.0 * math.pi * tau) / (2.0 * math.pi)
            k = -0.5 + s_hor
            lift = lift_peak * (math.sin(math.pi * tau) ** 2)

        # 叠加原地转向时双脚沿 0.087 m 髋距圆弧切线踩踏的前后微步
        hip_y = 0.087 if side == "left" else -0.087
        dx = k * (sx - syaw * hip_y)
        dy = k * sy
        dyaw = k * syaw
        return dx, dy, lift, dyaw

    def step(
        self,
        vx_body: float,
        vy_body: float,
        omega_z: float,
        dt_s: float,
        carrying: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """根据机体局部线速度与角速度生成当前控制周期的 12-DOF 双腿目标关节角。"""
        if not self.enabled:
            return self._stand_left.copy(), self._stand_right.copy()

        dt = max(1e-4, float(dt_s))
        alpha = min(1.0, dt / 0.08)
        self.vx_filt += alpha * (float(vx_body) - self.vx_filt)
        self.vy_filt += alpha * (float(vy_body) - self.vy_filt)
        self.wz_filt += alpha * (float(omega_z) - self.wz_filt)

        speed_eq = math.hypot(self.vx_filt, self.vy_filt) + 0.28 * abs(self.wz_filt)
        period_s = self.carrying_step_period_s if carrying else self.nominal_step_period_s

        if speed_eq > self.speed_deadband:
            self.amp = min(1.0, self.amp + dt / 0.14)
            self.phase = (self.phase + dt / period_s) % 1.0
        else:
            self.amp = max(0.0, self.amp - dt / 0.18)
            if self.amp <= 1e-3:
                self.amp = 0.0
                self.phase = 0.0
                return self._stand_left.copy(), self._stand_right.copy()

        sx = _clip(self.vx_filt * (0.5 * period_s), -self.max_stride_x_m, self.max_stride_x_m) * self.amp
        sy = _clip(self.vy_filt * (0.5 * period_s), -self.max_stride_y_m, self.max_stride_y_m) * self.amp
        syaw = _clip(self.wz_filt * (0.5 * period_s), -self.max_stride_yaw_rad, self.max_stride_yaw_rad) * self.amp
        lift_peak = _clip(0.035 + 0.14 * speed_eq, self.min_swing_lift_m, self.max_swing_lift_m) * self.amp

        l_dx, l_dy, l_lift, l_yaw = self._compute_foot_target(self.phase, "left", sx, sy, syaw, lift_peak)
        r_dx, r_dy, r_lift, r_yaw = self._compute_foot_target((self.phase + 0.5) % 1.0, "right", sx, sy, syaw, lift_peak)

        q_left = solve_leg_ik_6dof("left", l_dx, l_dy, l_lift, l_yaw)
        q_right = solve_leg_ik_6dof("right", r_dx, r_dy, r_lift, r_yaw)
        return q_left, q_right
