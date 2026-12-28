"""M4：基于 mujoco.mj_jacSite 的阻尼最小二乘（DLS）双臂数值逆运动学。

公式依据任务书 §3.4：
    dq = J^T (J J^T + lambda^2 I)^(-1) e,   e = [p_des - p_cur; w_rot * e_rot]
其中姿态误差与雅可比旋转行使用同一权重 w_rot，且仅修改双臂可控自由度。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from control.trajectory import rotation_error_vec
from interfaces import DualArmTargets


@dataclass
class IKResult:
    """双臂 DLS-IK 求解结果。"""

    q_left: np.ndarray
    q_right: np.ndarray
    converged: bool
    left_pos_err_m: float
    right_pos_err_m: float
    left_rot_err_rad: float
    right_rot_err_rad: float
    hand_distance_m: float
    hand_gap_ok: bool
    iterations: int
    reason: str = "ok"


@dataclass
class _ArmBinding:
    qpos_indices: np.ndarray
    dof_indices: np.ndarray
    q_min: np.ndarray
    q_max: np.ndarray
    site_id: int


class DualArmIK:
    """双臂阻尼最小二乘（DLS）数值逆运动学求解器。"""

    ELBOW_BENT_RAD: float = 0.6

    def __init__(
        self,
        arm_dof_indices: Optional[Sequence[int]] = None,
        control_config: Optional[Dict[str, Any]] = None,
        left_joint_names: Optional[Sequence[str]] = None,
        right_joint_names: Optional[Sequence[str]] = None,
        left_site_name: str = "ee_left",
        right_site_name: str = "ee_right",
    ) -> None:
        self.arm_dof_indices = list(arm_dof_indices or [])
        self.left_joint_names = list(left_joint_names or [])
        self.right_joint_names = list(right_joint_names or [])
        self.left_site_name = left_site_name
        self.right_site_name = right_site_name

        self.config = control_config or {}
        ctrl_cfg = self.config.get("control", {})
        self.damping: float = float(ctrl_cfg.get("dls_lambda", 0.05))
        self.rot_weight: float = float(ctrl_cfg.get("ik_rot_weight", 0.5))
        self.max_iters: int = int(ctrl_cfg.get("ik_max_iters", 30))
        self.step_clip_rad: float = float(ctrl_cfg.get("ik_step_clip_rad", 0.05))
        self.pos_tol_m: float = float(ctrl_cfg.get("ik_pos_tol_m", 0.003))
        self.rot_tol_rad: float = float(ctrl_cfg.get("ik_rot_tol_rad", 0.03))
        # 7 个关节只需 6 个就能定住手，多出的自由度让上臂/前臂自转（第 3、5 关节）缓慢回正，
        # 手肘快伸直时留一点往里弯的倾向；否则手臂伸直后自转会漂到限位，手肘再也弯不回来
        self.posture_gain: float = float(ctrl_cfg.get("ik_posture_gain", 0.0))
        self.min_hand_gap_m: float = float(ctrl_cfg.get("min_hand_gap_m", 0.14))
        self.max_hand_gap_m: float = float(ctrl_cfg.get("max_hand_gap_m", 0.65))

        self._cached_model_id: Optional[int] = None
        self._ik_data: Optional[mujoco.MjData] = None
        self._left_binding: Optional[_ArmBinding] = None
        self._right_binding: Optional[_ArmBinding] = None

    @staticmethod
    def _build_arm_binding(model: mujoco.MjModel, joint_names: Sequence[str], site_name: str) -> _ArmBinding:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site_id < 0:
            raise ValueError(f"MJCF 中未找到末端 site: {site_name}")

        qpos_idx: List[int] = []
        dof_idx: List[int] = []
        q_min: List[float] = []
        q_max: List[float] = []

        for jname in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"MJCF 中未找到手臂关节: {jname}")
            if model.jnt_type[jid] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                raise ValueError(f"关节 {jname} 不是单自由度 hinge/slide 关节")

            qpos_idx.append(int(model.jnt_qposadr[jid]))
            dof_idx.append(int(model.jnt_dofadr[jid]))
            if model.jnt_limited[jid]:
                q_min.append(float(model.jnt_range[jid, 0]))
                q_max.append(float(model.jnt_range[jid, 1]))
            else:
                q_min.append(-float("inf"))
                q_max.append(float("inf"))

        return _ArmBinding(
            qpos_indices=np.asarray(qpos_idx, dtype=np.int64),
            dof_indices=np.asarray(dof_idx, dtype=np.int64),
            q_min=np.asarray(q_min, dtype=np.float64),
            q_max=np.asarray(q_max, dtype=np.float64),
            site_id=int(site_id),
        )

    def _ensure_bound(self, model: mujoco.MjModel) -> Tuple[_ArmBinding, _ArmBinding, mujoco.MjData]:
        mid = id(model)
        if self._cached_model_id != mid or self._ik_data is None:
            if not self.left_joint_names or not self.right_joint_names:
                raise ValueError("必须指定 left_joint_names 与 right_joint_names")
            self._left_binding = self._build_arm_binding(model, self.left_joint_names, self.left_site_name)
            self._right_binding = self._build_arm_binding(model, self.right_joint_names, self.right_site_name)
            self._ik_data = mujoco.MjData(model)
            self._cached_model_id = mid
        assert self._left_binding is not None and self._right_binding is not None and self._ik_data is not None
        return self._left_binding, self._right_binding, self._ik_data

    def _solve_single_arm_step(
        self,
        model: mujoco.MjModel,
        ik_data: mujoco.MjData,
        binding: _ArmBinding,
        T_world_des: np.ndarray,
    ) -> Tuple[float, float]:
        """计算单臂一次 DLS 迭代并更新 ik_data.qpos 中对应手臂关节。"""
        p_des = T_world_des[:3, 3]
        R_des = T_world_des[:3, :3]
        p_cur = ik_data.site_xpos[binding.site_id]
        R_cur = ik_data.site_xmat[binding.site_id].reshape(3, 3)

        e_pos = p_des - p_cur
        e_rot = rotation_error_vec(R_des, R_cur)
        pos_err = float(np.linalg.norm(e_pos))
        rot_err = float(np.linalg.norm(e_rot))

        jacp = np.zeros((3, model.nv), dtype=np.float64)
        jacr = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacSite(model, ik_data, jacp, jacr, binding.site_id)

        J_pos = jacp[:, binding.dof_indices]
        J_rot = self.rot_weight * jacr[:, binding.dof_indices]
        J = np.vstack([J_pos, J_rot])
        e = np.concatenate([e_pos, self.rot_weight * e_rot])

        q = ik_data.qpos[binding.qpos_indices].copy()
        to_rest = np.zeros(len(q), dtype=np.float64)
        to_rest[[2, 4]] = -self.posture_gain * q[[2, 4]]
        to_rest[3] = -self.posture_gain * max(q[3] + self.ELBOW_BENT_RAD, 0.0)
        # dq = J^T (J J^T + lambda^2 I)^(-1) (e - J dq0) + dq0；到限位的关节就地固定，由其余关节重新分担
        dq = np.zeros(len(q), dtype=np.float64)
        free = np.ones(len(q), dtype=bool)
        for _ in range(3):
            Jf = J[:, free]
            A = Jf @ Jf.T + (self.damping ** 2) * np.eye(6, dtype=np.float64)
            left = e - J[:, ~free] @ dq[~free] - Jf @ to_rest[free]
            dq[free] = np.clip(Jf.T @ np.linalg.solve(A, left) + to_rest[free], -self.step_clip_rad, self.step_clip_rad)
            over = free & ((q + dq < binding.q_min) | (q + dq > binding.q_max))
            if not over.any():
                break
            dq[over] = np.clip(q[over] + dq[over], binding.q_min[over], binding.q_max[over]) - q[over]
            free &= ~over
        ik_data.qpos[binding.qpos_indices] = np.clip(q + dq, binding.q_min, binding.q_max)
        return pos_err, rot_err

    def solve(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        T_world_left_des: np.ndarray,
        T_world_right_des: np.ndarray,
        q_seed_left: Optional[np.ndarray] = None,
        q_seed_right: Optional[np.ndarray] = None,
    ) -> IKResult:
        """在内部隔离的 MjData 上执行双臂 DLS 迭代 IK（绝不污染实时仿真 data）。"""
        left_b, right_b, ik_data = self._ensure_bound(model)
        T_l = np.asarray(T_world_left_des, dtype=np.float64).reshape(4, 4)
        T_r = np.asarray(T_world_right_des, dtype=np.float64).reshape(4, 4)

        ik_data.qpos[:] = data.qpos[:]
        if q_seed_left is not None:
            ik_data.qpos[left_b.qpos_indices] = np.clip(q_seed_left, left_b.q_min, left_b.q_max)
        if q_seed_right is not None:
            ik_data.qpos[right_b.qpos_indices] = np.clip(q_seed_right, right_b.q_min, right_b.q_max)

        left_pos_err = float("inf")
        right_pos_err = float("inf")
        left_rot_err = float("inf")
        right_rot_err = float("inf")
        iters_done = 0

        for it in range(1, self.max_iters + 1):
            iters_done = it
            mujoco.mj_fwdPosition(model, ik_data)

            left_pos_err, left_rot_err = self._solve_single_arm_step(model, ik_data, left_b, T_l)
            right_pos_err, right_rot_err = self._solve_single_arm_step(model, ik_data, right_b, T_r)

            if (
                left_pos_err <= self.pos_tol_m
                and right_pos_err <= self.pos_tol_m
                and left_rot_err <= self.rot_tol_rad
                and right_rot_err <= self.rot_tol_rad
            ):
                break

        mujoco.mj_fwdPosition(model, ik_data)
        p_l_final = ik_data.site_xpos[left_b.site_id].copy()
        R_l_final = ik_data.site_xmat[left_b.site_id].reshape(3, 3)
        p_r_final = ik_data.site_xpos[right_b.site_id].copy()
        R_r_final = ik_data.site_xmat[right_b.site_id].reshape(3, 3)

        left_pos_err = float(np.linalg.norm(T_l[:3, 3] - p_l_final))
        right_pos_err = float(np.linalg.norm(T_r[:3, 3] - p_r_final))
        left_rot_err = float(np.linalg.norm(rotation_error_vec(T_l[:3, :3], R_l_final)))
        right_rot_err = float(np.linalg.norm(rotation_error_vec(T_r[:3, :3], R_r_final)))

        hand_distance = float(np.linalg.norm(p_l_final - p_r_final))
        hand_gap_ok = self.min_hand_gap_m <= hand_distance <= self.max_hand_gap_m
        pose_ok = (
            left_pos_err <= self.pos_tol_m
            and right_pos_err <= self.pos_tol_m
            and left_rot_err <= self.rot_tol_rad
            and right_rot_err <= self.rot_tol_rad
        )

        reason = "ok"
        if not hand_gap_ok:
            reason = f"双手间距 {hand_distance:.3f} m 超出安全范围 [{self.min_hand_gap_m}, {self.max_hand_gap_m}]"
        elif not pose_ok:
            reason = (
                f"IK未收敛 (L_pos={left_pos_err:.4f}, R_pos={right_pos_err:.4f}, "
                f"L_rot={left_rot_err:.4f}, R_rot={right_rot_err:.4f})"
            )

        return IKResult(
            q_left=ik_data.qpos[left_b.qpos_indices].copy(),
            q_right=ik_data.qpos[right_b.qpos_indices].copy(),
            converged=(pose_ok and hand_gap_ok),
            left_pos_err_m=left_pos_err,
            right_pos_err_m=right_pos_err,
            left_rot_err_rad=left_rot_err,
            right_rot_err_rad=right_rot_err,
            hand_distance_m=hand_distance,
            hand_gap_ok=hand_gap_ok,
            iterations=iters_done,
            reason=reason,
        )

    def solve_step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        targets: DualArmTargets,
        T_world_base: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool]:
        """兼容接口：返回拼接的双臂目标关节角 [q_left, q_right] 与是否收敛。"""
        T_l = np.asarray(targets.T_frame_left, dtype=np.float64).reshape(4, 4)
        T_r = np.asarray(targets.T_frame_right, dtype=np.float64).reshape(4, 4)
        if targets.frame == "base":
            if T_world_base is None:
                raise ValueError("targets.frame == 'base' 时必须提供 T_world_base")
            T_wb = np.asarray(T_world_base, dtype=np.float64).reshape(4, 4)
            T_l = T_wb @ T_l
            T_r = T_wb @ T_r
        elif targets.frame != "world":
            raise ValueError(f"DualArmIK 仅支持 world 或 base 参考系目标，当前为 {targets.frame}")

        res = self.solve(model, data, T_l, T_r)
        return np.concatenate([res.q_left, res.q_right]), res.converged
