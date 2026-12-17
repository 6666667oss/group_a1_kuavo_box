"""M4：乐聚官方 kuavo_v45 AMP-RL 50 Hz ONNX 步行策略 + 500 Hz 纯力矩 PD 控制器。

严格对齐 LejuRobotics/kuavo-ros-opensource 仓库的 skw_rl_param.info 与 AmpWalkController.cpp：
- 88 维观测：[body_ang_vel(3), projected_gravity(3), command(4), joint_pos_rel(26), joint_vel(26), last_action(26)]
- 26 维动作：legs(12) + arms(14)，按 actionScale=0.25 叠加到默认关节角得到参考位置
- 支持 use_external_arm_controller 语义：下肢维持自由浮动自平衡行走/站立，双臂平滑由外部 DLS-IK 接管
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort

# 官方 skw_rl_param.info 锁定默认关节角（26 维：左腿6 + 右腿6 + 左臂7 + 右臂7）
AMP_DEFAULT_JOINT_POS = np.array(
    [
        0.0, 0.0, -0.27, 0.52, -0.30, 0.0,  # 左腿 6-DOF
        0.0, 0.0, -0.27, 0.52, -0.30, 0.0,  # 右腿 6-DOF
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # 左臂 7-DOF
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # 右臂 7-DOF
    ],
    dtype=np.float64,
)

# 官方 RL 内环位置/速度 PD 增益
AMP_JOINT_KP = np.array(
    [
        100.0, 100.0, 80.0, 80.0, 30.0, 30.0,
        100.0, 100.0, 80.0, 80.0, 30.0, 30.0,
        30.0, 30.0, 30.0, 20.0, 10.0, 10.0, 10.0,
        30.0, 30.0, 30.0, 20.0, 10.0, 10.0, 10.0,
    ],
    dtype=np.float64,
)
AMP_JOINT_KD = np.array(
    [4.0] * 12 + [3.0] * 14,
    dtype=np.float64,
)

# 外部双臂 DLS-IK 接管时使用的高精度轨迹跟踪 PD 增益
EXTERNAL_ARM_KP = np.array([260.0, 260.0, 200.0, 260.0, 150.0, 150.0, 150.0] * 2, dtype=np.float64)
EXTERNAL_ARM_KD = np.array([22.0, 22.0, 18.0, 22.0, 14.0, 14.0, 14.0] * 2, dtype=np.float64)

# 官方 kuavo_v45 电机力矩安全限幅（legs 12 + arms 14 + head 2）
AMP_TORQUE_LIMITS = np.array(
    [
        180.0, 100.0, 100.0, 180.0, 65.0, 36.0,
        180.0, 100.0, 100.0, 180.0, 65.0, 36.0,
        66.67, 75.0, 57.0, 75.0, 14.1, 14.1, 14.1,
        66.67, 75.0, 57.0, 75.0, 14.1, 14.1, 14.1,
    ],
    dtype=np.float64,
)
HEAD_KP = np.array([40.0, 40.0], dtype=np.float64)
HEAD_KD = np.array([4.0, 4.0], dtype=np.float64)
HEAD_TORQUE_LIMITS = np.array([3.0, 14.1], dtype=np.float64)

ACTION_SCALE: float = 0.25
CMD_VEL_LIMITS = (0.52, 0.30, 1.0)
CMD_OBS_SCALES = np.array([1.956, 1.467, 1.0, 1.0], dtype=np.float64)


class KuavoAmpRLController:
    """乐聚 kuavo_v45 AMP-RL 50 Hz ONNX 步态推理与 500 Hz 纯力矩 PD 控制器。"""

    def __init__(
        self,
        policy_path: str | Path,
        arm_obs_isolation: bool = False,
        decimation: int = 10,
    ) -> None:
        self.policy_path = Path(policy_path)
        if not self.policy_path.exists():
            raise FileNotFoundError(f"未找到官方 AMP-RL ONNX 模型文件: {self.policy_path}")

        self.arm_obs_isolation = bool(arm_obs_isolation)
        self.decimation = int(decimation)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.policy_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        self.output_name = out.name
        if list(inp.shape) != [1, 88] or list(out.shape) != [1, 26]:
            raise ValueError(f"ONNX 节点维度与 kuavo_v45 不匹配: in={inp.shape}, out={out.shape}")

        self.last_action = np.zeros(26, dtype=np.float64)
        self.q_ref_rl = AMP_DEFAULT_JOINT_POS.copy()
        self.substep_counter: int = 0

    def reset(self) -> None:
        """复位策略历史动作与步频计数器。"""
        self.last_action.fill(0.0)
        self.q_ref_rl = AMP_DEFAULT_JOINT_POS.copy()
        self.substep_counter = 0

    def build_observation(
        self,
        body_ang_vel: np.ndarray,
        R_world_base: np.ndarray,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        cmd_stance: float,
        q_26: np.ndarray,
        qd_26: np.ndarray,
        external_arm_active: bool = False,
    ) -> np.ndarray:
        """构造与 AmpWalkController.cpp 严格一致的 88 维 float32 观测向量。"""
        # 重力在机体局部系投影：R^T * [0, 0, -1]
        proj_grav = R_world_base.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        vx_c = float(np.clip(cmd_vx, -CMD_VEL_LIMITS[0], CMD_VEL_LIMITS[0]))
        vy_c = float(np.clip(cmd_vy, -CMD_VEL_LIMITS[1], CMD_VEL_LIMITS[1]))
        wz_c = float(np.clip(cmd_wz, -CMD_VEL_LIMITS[2], CMD_VEL_LIMITS[2]))
        cmd_vec = np.array([vx_c, vy_c, wz_c, float(cmd_stance)], dtype=np.float64) * CMD_OBS_SCALES

        q_rel = np.asarray(q_26, dtype=np.float64) - AMP_DEFAULT_JOINT_POS
        qd_obs = np.asarray(qd_26, dtype=np.float64).copy()
        if external_arm_active and self.arm_obs_isolation:
            # 对齐 AmpWalkController.cpp L1586：外部接管手臂时隔离手臂位姿扰动，维持腿部平衡策略在训练分布内
            q_rel[12:26] = 0.0
            qd_obs[12:26] = 0.0

        obs = np.concatenate(
            [
                np.asarray(body_ang_vel, dtype=np.float64).reshape(3),
                proj_grav.reshape(3),
                cmd_vec.reshape(4),
                q_rel.reshape(26),
                qd_obs.reshape(26),
                self.last_action.reshape(26),
            ]
        )
        return obs.astype(np.float32).reshape(1, 88)

    def infer_policy(self, obs_88: np.ndarray) -> np.ndarray:
        """运行 50 Hz ONNX 策略前向推理，更新 26-DOF 参考关节角。"""
        act = self.session.run([self.output_name], {self.input_name: obs_88})[0].reshape(26).astype(np.float64)
        self.last_action = act
        self.q_ref_rl = act * ACTION_SCALE + AMP_DEFAULT_JOINT_POS
        return self.q_ref_rl

    def step_500hz_torques(
        self,
        body_ang_vel: np.ndarray,
        R_world_base: np.ndarray,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        cmd_stance: float,
        q_26: np.ndarray,
        qd_26: np.ndarray,
        q_head_2: np.ndarray,
        qd_head_2: np.ndarray,
        head_target_2: np.ndarray,
        external_arm_q_14: Optional[np.ndarray] = None,
        arm_gravity_comp_14: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """在单个 500 Hz (dt=0.002s) 物理步调用：每 10 步刷新一次 50 Hz 策略，每步输出 28 维电机力矩。"""
        ext_active = external_arm_q_14 is not None
        if self.substep_counter % self.decimation == 0:
            obs = self.build_observation(
                body_ang_vel=body_ang_vel,
                R_world_base=R_world_base,
                cmd_vx=cmd_vx,
                cmd_vy=cmd_vy,
                cmd_wz=cmd_wz,
                cmd_stance=cmd_stance,
                q_26=q_26,
                qd_26=qd_26,
                external_arm_active=ext_active,
            )
            self.infer_policy(obs)
        self.substep_counter += 1

        # 下肢 12-DOF 恒定由官方 AMP-RL 策略保持站立/行走平衡
        tau_26 = np.zeros(26, dtype=np.float64)
        tau_26[:12] = AMP_JOINT_KP[:12] * (self.q_ref_rl[:12] - q_26[:12]) - AMP_JOINT_KD[:12] * qd_26[:12]

        # 双臂 14-DOF：搬箱/准备阶段由外部 DLS-IK 接管并叠加重力前馈，否则随 AMP-RL 自然摆臂保持平衡
        if external_arm_q_14 is not None:
            q_arm_ref = np.asarray(external_arm_q_14, dtype=np.float64).reshape(14)
            tau_arm = EXTERNAL_ARM_KP * (q_arm_ref - q_26[12:26]) - EXTERNAL_ARM_KD * qd_26[12:26]
            if arm_gravity_comp_14 is not None:
                tau_arm = tau_arm + np.asarray(arm_gravity_comp_14, dtype=np.float64).reshape(14)
            tau_26[12:26] = tau_arm
        else:
            tau_26[12:26] = AMP_JOINT_KP[12:26] * (self.q_ref_rl[12:26] - q_26[12:26]) - AMP_JOINT_KD[12:26] * qd_26[12:26]

        tau_26 = np.clip(tau_26, -AMP_TORQUE_LIMITS, AMP_TORQUE_LIMITS)

        # 头部 2-DOF 注视伺服
        tau_head = HEAD_KP * (np.asarray(head_target_2, dtype=np.float64).reshape(2) - q_head_2) - HEAD_KD * qd_head_2
        tau_head = np.clip(tau_head, -HEAD_TORQUE_LIMITS, HEAD_TORQUE_LIMITS)

        return np.concatenate([tau_26, tau_head])
