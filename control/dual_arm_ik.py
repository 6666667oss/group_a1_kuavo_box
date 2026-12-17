"""M4：基于 mujoco.mj_jacSite 的阻尼最小二乘（DLS）双臂数值逆运动学。"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from interfaces import DualArmTargets


class DualArmIK:
    """双臂 DLS 迭代逆运动学求解器骨架。

    公式依据任务书 §3.4：
        dq = J^T (J J^T + lambda^2 I)^(-1) e
    其中姿态误差与雅可比旋转行使用相同权重 w_rot，且仅求解双臂可控自由度。
    """

    def __init__(
        self,
        arm_dof_indices: Sequence[int],
        control_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.arm_dof_indices = list(arm_dof_indices)
        self.config = control_config or {}
        ctrl_cfg = self.config.get("control", {})
        self.damping: float = float(ctrl_cfg.get("dls_lambda", 0.05))
        self.rot_weight: float = float(ctrl_cfg.get("ik_rot_weight", 0.5))
        self.max_iters: int = int(ctrl_cfg.get("ik_max_iters", 30))
        self.step_clip_rad: float = float(ctrl_cfg.get("ik_step_clip_rad", 0.05))

    def solve_step(
        self,
        model: Any,
        data: Any,
        targets: DualArmTargets,
    ) -> Tuple[np.ndarray, bool]:
        """在双臂关节限位与单步增量限制内求解目标对应的关节增量或目标角。"""
        raise NotImplementedError("M4 待实现：调用 mujoco.mj_jacSite 并求解左右臂 DLS-IK")
