"""M4：双臂抱紧控制、持箱基座随动更新、双侧接触校验与辅助约束门控。"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from interfaces import GraspFeedback


class GraspController:
    """双臂物理抱取与持箱随动控制器骨架。"""

    def __init__(self, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.config = control_config or {}
        self.T_base_left_hold: Optional[np.ndarray] = None
        self.T_base_right_hold: Optional[np.ndarray] = None

    def latch_hold_poses(self, T_world_base: np.ndarray, T_world_left: np.ndarray, T_world_right: np.ndarray) -> None:
        """在抬升稳定时记录左右手相对机器人基座（平滑水平参考系）的目标位姿。"""
        T_base_world = np.linalg.inv(T_world_base)
        self.T_base_left_hold = T_base_world @ T_world_left
        self.T_base_right_hold = T_base_world @ T_world_right

    def compute_hold_targets(self, T_world_base: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """持箱转运期间按控制周期更新世界系双手目标：T_world_hand(t) = T_world_base(t) @ T_base_hand_hold。"""
        if self.T_base_left_hold is None or self.T_base_right_hold is None:
            raise RuntimeError("尚未调用 latch_hold_poses() 记录持箱相对位姿")
        return T_world_base @ self.T_base_left_hold, T_world_base @ self.T_base_right_hold

    def evaluate_contacts(self, robot_state: Dict[str, Any]) -> GraspFeedback:
        """校验左右手与蓝箱双侧接触连续性及滑脱风险。"""
        raise NotImplementedError("M4 待实现：解析 MuJoCo contact 力与持续时间")
