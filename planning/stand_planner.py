"""M3：料架前与工作台前站位规划及候选过滤。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from interfaces import BoxDetection, StandPose


class StandPlanner:
    """根据箱体位姿和工作台目标区域计算机器人可达且无碰撞的站位。"""

    def __init__(self, scene_config: Optional[Dict[str, Any]] = None, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.scene_config = scene_config or {}
        self.control_config = control_config or {}

    def plan_rack_stand_candidates(self, detection: BoxDetection) -> List[StandPose]:
        """生成料架前候选站位列表（初始距离 0.42–0.52 m，随偏航角与臂展/防碰筛选）。"""
        raise NotImplementedError("M3 待实现：料架前站位候选生成与碰撞/可达性筛查")

    def plan_workbench_stand(self) -> StandPose:
        """按工作台目标区中心与朝向计算落台前站位。"""
        raise NotImplementedError("M3 待实现：工作台前站位计算")
