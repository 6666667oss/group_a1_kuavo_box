"""机器人行走路线的唯一入口：统一规划，并明确区分“有路”和“现在没有路”。

规划器找不到路时返回 None。这里负责把它变成一致的行为：原地等待、定时重试、
超过时限后交由上层换目标或中止。各行走阶段不再各自处理，也不会沿未经校验的直线行走。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from control import robot_outline
from control.local_mppi_avoidance import CircleObstacle
from interfaces import StandPose
from planning.global_planner import GlobalGridPlanner


@dataclass
class RouteKeeperConfig:
    retry_s: float = 1.0      # 没有路时的重试间隔（等行人走开，或雷达看清更多环境）
    give_up_s: float = 20.0   # 持续没有路超过此时长，视为当前目标到不了
    recheck_s: float = 2.2    # 行走中复核前方路段是否仍然畅通的间隔


class RouteKeeper:
    def __init__(self, planner: GlobalGridPlanner, cfg: Optional[RouteKeeperConfig] = None) -> None:
        self._planner = planner
        self.cfg = cfg or RouteKeeperConfig()
        self.last_plan_s: float = -10.0
        self.blocked_since_s: Optional[float] = None
        self.no_route_count: int = 0
        self.blocked_total_s: float = 0.0
        self._legs: List[StandPose] = []
        self._goal: Optional[StandPose] = None

    @property
    def blocked(self) -> bool:
        """当前目标没有可走的路：机器人必须原地等待。"""
        return self.blocked_since_s is not None

    def find(
        self,
        base: StandPose,
        goal: StandPose,
        carrying: bool,
        obstacles: Sequence[CircleObstacle] = (),
        pre_dock_dist_m: float = 0.0,
    ) -> Optional[List[StandPose]]:
        """只查有没有路，不改变当前状态。终点按真实外形站得下才谈得上路线。"""
        still = [o for o in obstacles if not o.is_dynamic]
        if robot_outline.nearest_gap(goal, still, robot_outline.posture_of(carrying)) < 0.0:
            return None
        return self._planner.plan_path(base, goal, carrying=carrying, lidar_obstacles=still, pre_dock_dist_m=pre_dock_dist_m)

    def plan(
        self,
        base: StandPose,
        goal: StandPose,
        now_s: float,
        carrying: bool,
        obstacles: Sequence[CircleObstacle] = (),
        pre_dock_dist_m: float = 0.0,
    ) -> List[StandPose]:
        """规划到 goal 的路点。没有路时置 blocked 并只返回目标本身（用于记住要去哪，不代表可以直走）。"""
        route = self.find(base, goal, carrying, obstacles, pre_dock_dist_m)
        if self.blocked_since_s is not None:
            self.blocked_total_s += max(0.0, now_s - self.last_plan_s)
        self.last_plan_s = float(now_s)
        if route is None:
            self.no_route_count += 1
            if self.blocked_since_s is None:
                self.blocked_since_s = float(now_s)
            return [goal]
        self.blocked_since_s = None
        return route

    def retry_due(self, now_s: float) -> bool:
        return self.blocked and (now_s - self.last_plan_s) >= self.cfg.retry_s

    def should_give_up(self, now_s: float) -> bool:
        return self.blocked_since_s is not None and (now_s - self.blocked_since_s) >= self.cfg.give_up_s

    def corner_tolerance_m(self, corner: StandPose, nxt: StandPose, base: StandPose, carrying: bool) -> float:
        """拐点到位容差：若在容差边缘就转向下一段会蹭到货架，则收紧容差走到拐点再转。"""
        k = min(1.0, 0.34 / max(math.hypot(base.x - corner.x, base.y - corner.y), 1e-6))
        entry = (corner.x + k * (base.x - corner.x), corner.y + k * (base.y - corner.y))
        return 0.34 if self._planner.is_rack_clear(entry, (nxt.x, nxt.y), carrying) else 0.16

    def follow(
        self,
        base: StandPose,
        goal: StandPose,
        now_s: float,
        carrying: bool,
        obstacles: Sequence[CircleObstacle] = (),
        stalled: bool = False,
    ) -> Tuple[StandPose, bool]:
        """沿规划路线走向 goal，返回（眼下该去的路点, 是否已是终点）。目标微调不重新规划，路被挡住或停滞才换路。"""
        moved = self._goal is None or math.hypot(goal.x - self._goal.x, goal.y - self._goal.y) > 0.15
        need = moved or stalled or self.retry_due(now_s)
        if not need and not self.blocked and (now_s - self.last_plan_s) >= self.cfg.recheck_s:
            self.last_plan_s = float(now_s)
            need = self._planner.is_segment_blocked(
                (base.x, base.y), (self._legs[0].x, self._legs[0].y), carrying=carrying, lidar_obstacles=obstacles
            )
        if need:
            self._legs = self.plan(base, goal, now_s, carrying, obstacles)
            self._goal = goal
        self._legs[-1] = goal
        while len(self._legs) > 1:
            corner = self._legs[0]
            if math.hypot(base.x - corner.x, base.y - corner.y) >= self.corner_tolerance_m(corner, self._legs[1], base, carrying):
                break
            self._legs.pop(0)
        return self._legs[0], len(self._legs) == 1
