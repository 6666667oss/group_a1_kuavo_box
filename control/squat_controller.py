"""M4：全真物理自由浮动双足（freebase）下蹲与起身平衡控制器（面向下层货架 L1 抓取）。

设计原理：
1. 在双脚着地静立状态下，根据期望下蹲深度 squat_depth_m（0 ~ 0.18 m）按 2 连杆矢状面逆运动学
   计算对称髋/膝/踝俯仰角，保持双脚脚底平贴地面；
2. 利用 MuJoCo `mj_jacSite` 精确计算足底竖直支反力前馈力矩 `tau_ff = -J_foot^T * [0, 0, 0.5*M*g]`，
   消除 58 kg 机身重力导致的下蹲塌陷与前倾静差；
3. 叠加全身质心（subtree_com）相对双脚中心投影误差的 PI-D 闭环与躯干 IMU 俯仰/滚转阻尼稳定，
   确保下蹲、抱箱、抬升 1 kg 负载与起身回正全过程倾角受控，并可无扰切换回 AMP-RL 步行策略。
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import mujoco
import numpy as np

from control.amp_rl_controller import AMP_TORQUE_LIMITS


class FreebaseSquatController:
    """Kuavo S45 全真物理 500 Hz 准静态下蹲/起身平衡控制器。"""

    L_THIGH_M: float = 0.284
    L_SHIN_M: float = 0.346
    GRAVITY_MPS2: float = 9.81

    KP_SQUAT = np.array([280.0, 160.0, 320.0, 360.0, 200.0, 140.0] * 2, dtype=np.float64)
    KD_SQUAT = np.array([22.0, 12.0, 26.0, 28.0, 18.0, 12.0] * 2, dtype=np.float64)

    # 踝部对质心偏移 / 速度的附加反馈与积分泄放系数（每 2 ms）：抵抗伸臂与收箱引起的重心移动，
    # 积分缓慢泄放以免前后过冲
    COM_ANKLE_KP: float = 2.5
    COM_ANKLE_KV: float = 0.8
    DX_INT_LEAK: float = 0.999

    def __init__(self, max_depth_m: float = 0.18) -> None:
        self.max_depth_m: float = float(max_depth_m)
        self._active: bool = False
        self._q_leg_start: Optional[np.ndarray] = None
        self._q_h0: float = -0.25
        self._q_k0: float = 0.45
        self._q_a0: float = -0.22
        self._dx_com_ref: float = 0.015
        self._dy_com_ref: float = 0.0
        self._dx_int: float = 0.0
        self._pitch_int: float = 0.0
        self._jacp_l: Optional[np.ndarray] = None
        self._jacp_r: Optional[np.ndarray] = None

    @property
    def is_active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._active = False
        self._q_leg_start = None
        self._dx_int = 0.0
        self._pitch_int = 0.0

    def _capture_standing_reference(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        base_body_id: int,
        left_foot_site_id: int,
        right_foot_site_id: int,
        leg_qpos_adrs: Sequence[int],
    ) -> None:
        q_start = np.array([data.qpos[a] for a in leg_qpos_adrs], dtype=np.float64)
        self._q_leg_start = q_start
        self._q_h0 = 0.5 * float(q_start[2] + q_start[8])
        self._q_k0 = 0.5 * float(q_start[3] + q_start[9])
        self._q_a0 = 0.5 * float(q_start[4] + q_start[10])

        R0 = data.xmat[base_body_id].reshape(3, 3)
        yaw0 = math.atan2(float(R0[1, 0]), float(R0[0, 0]))
        foot_c0 = 0.5 * (data.site_xpos[left_foot_site_id] + data.site_xpos[right_foot_site_id])
        com0 = data.subtree_com[base_body_id]
        cy0, sy0 = math.cos(yaw0), math.sin(yaw0)
        dx0 = cy0 * float(com0[0] - foot_c0[0]) + sy0 * float(com0[1] - foot_c0[1])
        dy0 = -sy0 * float(com0[0] - foot_c0[0]) + cy0 * float(com0[1] - foot_c0[1])
        # 将参考质心限制在双足支撑中心安全范围内，保证起身与抱箱阶段重心居中稳态
        self._dx_com_ref = float(np.clip(dx0, -0.015, 0.030))
        self._dy_com_ref = float(np.clip(dy0, -0.015, 0.015))
        self._dx_int = 0.0
        self._pitch_int = 0.0
        self._jacp_l = np.zeros((3, model.nv), dtype=np.float64)
        self._jacp_r = np.zeros((3, model.nv), dtype=np.float64)
        self._active = True

    @staticmethod
    def squat_lean_rad(squat_depth_m: float) -> float:
        """下蹲时躯干的自然前倾角（随深度线性增至约 5.5°）。"""
        return 0.095 * float(squat_depth_m) / 0.18

    @classmethod
    def squat_leg_angles(cls, q_hka0: Sequence[float], squat_depth_m: float, x_foot_rel_hip_m: float = 0.0) -> tuple[float, float, float]:
        """从站立时的髋/膝/踝俯仰角出发，返回骨盆下降 squat_depth_m 后的三个角度（足底保持平放）。"""
        l1, l2 = cls.L_THIGH_M, cls.L_SHIN_M
        qh0, qk0, qa0 = (float(v) for v in q_hka0)
        z0 = l1 * math.cos(qh0) + l2 * math.cos(qh0 + qk0)
        x0 = -l1 * math.sin(qh0) - l2 * math.sin(qh0 + qk0)

        z_des = max(0.36, z0 - float(squat_depth_m))
        x_des = x0 + float(x_foot_rel_hip_m)
        r2 = x_des * x_des + z_des * z_des
        cos_k = max(-0.98, min(0.98, (r2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
        q_k = math.acos(cos_k)

        alpha = math.atan2(-x_des, z_des)
        beta = math.atan2(l2 * math.sin(q_k), l1 + l2 * math.cos(q_k))
        q_h = alpha - beta
        q_a = (qh0 + qk0 + qa0) - (q_h + q_k)
        q_a = max(-0.85, min(0.33, q_a))
        return q_h, q_k, q_a

    def compute_leg_torques_500hz(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        squat_depth_m: float,
        base_body_id: int,
        base_free_dof_adr: int,
        left_foot_site_id: int,
        right_foot_site_id: int,
        left_leg_qpos_adrs: Sequence[int],
        right_leg_qpos_adrs: Sequence[int],
        left_leg_dof_adrs: Sequence[int],
        right_leg_dof_adrs: Sequence[int],
        extra_load_mass_kg: float = 0.0,
        com_fwd_bias_m: float = 0.0,
        dt_s: float = 0.002,
    ) -> np.ndarray:
        """在单个 500 Hz 物理步计算 12-DOF 下肢平衡与下蹲力矩（N·m）；squat_depth_m=0 即直立伸臂作业。"""
        leg_qpos = list(left_leg_qpos_adrs) + list(right_leg_qpos_adrs)
        leg_dof = list(left_leg_dof_adrs) + list(right_leg_dof_adrs)

        if (not self._active) or (self._q_leg_start is None) or (self._jacp_l is None) or (self._jacp_l.shape[1] != model.nv):
            self._capture_standing_reference(
                model=model,
                data=data,
                base_body_id=base_body_id,
                left_foot_site_id=left_foot_site_id,
                right_foot_site_id=right_foot_site_id,
                leg_qpos_adrs=leg_qpos,
            )

        assert self._q_leg_start is not None and self._jacp_l is not None and self._jacp_r is not None
        depth = float(np.clip(squat_depth_m, 0.0, self.max_depth_m))

        R_wb = data.xmat[base_body_id].reshape(3, 3)
        yaw = math.atan2(float(R_wb[1, 0]), float(R_wb[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)

        com_w = data.subtree_com[base_body_id]
        foot_c = 0.5 * (data.site_xpos[left_foot_site_id] + data.site_xpos[right_foot_site_id])
        dx_com = cy * float(com_w[0] - foot_c[0]) + sy * float(com_w[1] - foot_c[1])
        dy_com = -sy * float(com_w[0] - foot_c[0]) + cy * float(com_w[1] - foot_c[1])

        # 将躯干 +Z 轴投影到与当前航向对齐的水平局部系（兼容西向 yaw≈0 与东向 yaw≈π 任意朝向）
        z_bx = cy * float(R_wb[0, 2]) + sy * float(R_wb[1, 2])
        z_by = -sy * float(R_wb[0, 2]) + cy * float(R_wb[1, 2])
        pitch = math.atan2(z_bx, float(R_wb[2, 2]))
        roll = math.atan2(-z_by, float(R_wb[2, 2]))
        ang_vel = data.qvel[base_free_dof_adr + 3 : base_free_dof_adr + 6]
        vx_b = cy * float(data.qvel[base_free_dof_adr]) + sy * float(data.qvel[base_free_dof_adr + 1])
        vy_b = -sy * float(data.qvel[base_free_dof_adr]) + cy * float(data.qvel[base_free_dof_adr + 1])

        # 下蹲时允许自然前倾，既符合人体工学又将双肩前移贴近下层料箱
        target_pitch = self.squat_lean_rad(depth)
        pitch_err = pitch - target_pitch

        dx_err = dx_com - (self._dx_com_ref + float(com_fwd_bias_m))
        self._dx_int = float(np.clip(self.DX_INT_LEAK * self._dx_int + dx_err * dt_s, -0.06, 0.06))
        self._pitch_int = float(np.clip(self._pitch_int + pitch_err * dt_s, -0.15, 0.15))

        # 足底支反力重力前馈（含可选持箱附加负载）
        m_total = float(model.body_subtreemass[base_body_id]) + max(0.0, float(extra_load_mass_kg))
        mujoco.mj_jacSite(model, data, self._jacp_l, None, left_foot_site_id)
        mujoco.mj_jacSite(model, data, self._jacp_r, None, right_foot_site_id)
        f_grf = np.array([0.0, 0.0, 0.5 * m_total * self.GRAVITY_MPS2], dtype=np.float64)
        tau_ff_l = -(self._jacp_l[:, left_leg_dof_adrs].T @ f_grf)
        tau_ff_r = -(self._jacp_r[:, right_leg_dof_adrs].T @ f_grf)
        tau_ff_l[5] = 0.0
        tau_ff_r[5] = 0.0
        tau_ff = np.concatenate([tau_ff_l, tau_ff_r])

        # 质心投影闭环 + 矢状面双腿对称下蹲逆解（保证双腿等长、骨盆水平无侧倾）
        x_foot = float(np.clip(0.90 * dx_err + 2.5 * self._dx_int + 0.16 * vx_b, -0.08, 0.10))
        qh_d, qk_d, qa_d = self.squat_leg_angles((self._q_h0, self._q_k0, self._q_a0), depth, x_foot)
        q_leg_des = self._q_leg_start.copy()
        q_leg_des[2], q_leg_des[3], q_leg_des[4] = qh_d, qk_d, qa_d
        q_leg_des[8], q_leg_des[9], q_leg_des[10] = qh_d, qk_d, qa_d

        # 俯仰角与前后质心闭环
        hip_p_corr = 0.75 * pitch_err + 1.2 * self._pitch_int + 0.10 * float(ang_vel[1])
        q_leg_des[2] += hip_p_corr
        q_leg_des[8] += hip_p_corr
        ank_p_corr = 1.00 * dx_err + 2.0 * self._dx_int + 0.22 * vx_b + 0.35 * pitch_err + 0.06 * float(ang_vel[1])
        ank_p_corr += float(np.clip(self.COM_ANKLE_KP * dx_err + self.COM_ANKLE_KV * vx_b, -0.20, 0.20))
        q_leg_des[4] += ank_p_corr
        q_leg_des[10] += ank_p_corr

        # 滚转角与左右质心闭环
        roll_corr = 0.35 * roll + 0.06 * float(ang_vel[0]) - 0.60 * (dy_com - self._dy_com_ref) - 0.14 * vy_b
        q_leg_des[5] += roll_corr
        q_leg_des[11] += roll_corr
        q_leg_des[0] -= 0.5 * roll_corr
        q_leg_des[6] -= 0.5 * roll_corr

        q_leg = np.array([data.qpos[a] for a in leg_qpos], dtype=np.float64)
        qd_leg = np.array([data.qvel[a] for a in leg_dof], dtype=np.float64)
        tau_leg = self.KP_SQUAT * (q_leg_des - q_leg) - self.KD_SQUAT * qd_leg + tau_ff
        return np.clip(tau_leg, -AMP_TORQUE_LIMITS[:12], AMP_TORQUE_LIMITS[:12])
