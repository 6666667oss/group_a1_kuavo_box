"""机器人行走路线的唯一入口：统一规划，并明确区分“有路”和“现在没有路”。

规划器找不到路时返回 None。这里负责把它变成一致的行为：原地等待、定时重试、
超过时限后交由上层换目标或中止。各行走阶段不再各自处理，也不会沿未经校验的直线行走。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from control.local_mppi_avoidance import CircleObstacle
from interfaces import StandPose
from planning.global_planner import GlobalGridPlanner


@dataclass
class RouteKeeperConfig:
    retry_s: float = 1.0      # 没有路时的重试间隔（等行人走开，或雷达看清更多环境）
    give_up_s: float = 20.0   # 持续没有路超过此时长，视为当前目标到不了


class RouteKeeper:
    def __init__(self, planner: GlobalGridPlanner, cfg: Optional[RouteKeeperConfig] = None) -> None:
        self._planner = planner
        self.cfg = cfg or RouteKeeperConfig()
        self.last_plan_s: float = -10.0
        self.blocked_since_s: Optional[float] = None
        self.no_route_count: int = 0
        self.blocked_total_s: float = 0.0

    @property
    def blocked(self) -> bool:
        """当前目标没有可走的路：机器人必须原地等待。"""
        return self.blocked_since_s is not None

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
        route = self._planner.plan_path(
            base, goal, carrying=carrying, lidar_obstacles=obstacles, pre_dock_dist_m=pre_dock_dist_m
        )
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
