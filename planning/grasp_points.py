"""M3：箱体局部系 -> 世界系左右手抓点与阶段目标生成。"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from interfaces import BoxDetection, DualArmTargets


class GraspPointGenerator:
    """生成预抱、闭合、抬升、调向与落台阶段的 DualArmTargets。"""

    def __init__(self, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.config = control_config or {}

    def make_pre_grasp_targets(self, detection: BoxDetection) -> DualArmTargets:
        """根据箱体位姿生成双侧外偏约 8 cm 的预抱目标（掌心相向）。"""
        raise NotImplementedError("M3 待实现：预抱点生成（需结合 Day 2 锁定的箱体与末端局部坐标系）")

    def make_close_targets(self, detection: BoxDetection) -> DualArmTargets:
        """生成同步合拢至箱体左右接触面的目标。"""
        raise NotImplementedError("M3 待实现：抱紧点生成")

    def make_lift_targets(self, current_left: np.ndarray, current_right: np.ndarray, lift_m: float = 0.12) -> DualArmTargets:
        """生成沿世界系竖直抬升 10–15 cm 的双手目标。"""
        raise NotImplementedError("M3 待实现：抬升目标生成")
