"""任务层的巡检顺序与工位调度。路径由项目原有的 A* 生成，净空只使用雷达航迹。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Protocol, Sequence

import numpy as np

from control.local_mppi_avoidance import CircleObstacle, StaticRectObstacle
from control.robot_outline import (
    HARD_CLEARANCE_M, PLAN_CLEARANCE_M, gap_to_obstacle, nearest_gap, posture_of,
)
from interfaces import StandPose
from planning.global_planner import GlobalGridPlanner
from planning.stand_planner import StandPlanner, wrap_angle_rad


class Point(Protocol):
    @property
    def x(self) -> float: ...

    @property
    def y(self) -> float: ...


def distance(a: Point, b: Point) -> float:
    return math.hypot(b.x - a.x, b.y - a.y)


def xy(pose: StandPose) -> tuple[float, float]:
    return (round(pose.x, 3), round(pose.y, 3))


@dataclass(frozen=True)
class Leg:
    points: tuple[tuple[float, float], ...]
    length: float
    turn: float
    clearance: float | None
    exposure: float


@dataclass(frozen=True)
class Option:
    id: str
    cost: float | None = None
    reason: str = ""
    route: Leg | None = None
    home: Leg | None = None
    order: tuple[str, ...] = ()

    def summary(self) -> dict:
        data = asdict(self)
        if self.route and self.home:
            # 复用同一套计算，令看板只读地比较策略。不可行的选项没有试算分数。
            data["scores"] = {k: route_cost(self.route, self.home, k) for k in WEIGHTS}
        return data


# 持箱距离的权重为 1，其余项折算成等效米。短程模式严格按持箱路径长度排序。
WEIGHTS = {
    "balanced": (0.55, 0.16, 1.8),
    "shortest": (0.0, 0.0, 0.0),
    "safe": (0.55, 0.16, 5.5),
}
SWITCH_MARGIN = 0.25
SEARCH_TURN_WEIGHT = 0.14
SEARCH_RISK_WEIGHT = 1.8
EXPOSURE_DISTANCE = 0.40
SAMPLE_STEP = 0.04


def route_cost(loaded: Leg, home: Leg, strategy: str) -> float:
    w_home, w_turn, w_risk = WEIGHTS[strategy]
    return round(
        loaded.length + w_home * home.length + w_turn * (loaded.turn + home.turn)
        + w_risk * (loaded.exposure + home.exposure), 4,
    )


def _intersects_rect(a: StandPose, b: StandPose, rect: StaticRectObstacle) -> bool:
    """检查真实线段与静态实体相交，补上 A* 对 20 cm 内近目标的直达分支。"""
    lo, hi = 0.0, 1.0
    for offset, delta, half in (
        (a.x - rect.cx, b.x - a.x, rect.hx), (a.y - rect.cy, b.y - a.y, rect.hy),
    ):
        if abs(delta) < 1e-12:
            if abs(offset) > half:
                return False
            continue
        u, v = (-half - offset) / delta, (half - offset) / delta
        lo, hi = max(lo, min(u, v)), min(hi, max(u, v))
        if lo > hi:
            return False
    return True


def _sample_gaps(
    x, y, yaw, obstacles: Sequence[CircleObstacle], carrying: bool, margin: float,
) -> np.ndarray | None:
    """静态侵限直接淘汰。移动目标仅计入风险，实际让行交给局部控制器。"""
    gaps = np.full(np.broadcast(x, y, yaw).shape, np.inf)
    for obstacle in obstacles:
        gap = gap_to_obstacle(x, y, yaw, obstacle, posture_of(carrying))
        if not np.all(np.isfinite(gap)) or (not obstacle.is_dynamic and np.min(gap) < margin):
            return None
        np.minimum(gaps, gap, out=gaps)
    return gaps


def _retreat_blocked(dock: StandPose, retreat: StandPose, obstacles: Sequence[CircleObstacle]) -> bool:
    """空手直退时仍面向工作台，退出后还须留出转身余量。"""
    static = [o for o in obstacles if not o.is_dynamic]
    if not static:
        return False
    n = max(1, math.ceil(distance(dock, retreat) / SAMPLE_STEP))
    x = np.r_[np.linspace(dock.x, retreat.x, n + 1), np.full(24, retreat.x)]
    y = np.r_[np.linspace(dock.y, retreat.y, n + 1), np.full(24, retreat.y)]
    yaw = np.r_[np.full(n + 1, dock.yaw), np.arange(24) * math.pi / 12]
    return _sample_gaps(x, y, yaw, static, False, PLAN_CLEARANCE_M) is None


class Routing:
    """只读取静态地图、基座位姿与当前已感知障碍。"""

    def __init__(self, scene: dict, planner: GlobalGridPlanner, home: StandPose) -> None:
        self.planner = planner
        self.home = home
        self.solids = (*planner.rack_rects, *planner.workbench_rects)
        self.bidirectional = bool(scene["rack"].get("bidirectional_access", False))
        self.racks = {r["id"]: tuple(r["position_world"]) for r in scene["pick_racks"]}
        self.stations = {s["id"]: s for s in scene["goal_stations"]}
        self.docks = {}
        for sid, station in self.stations.items():
            layout = StandPlanner({"workbench": {**scene["workbench"], **station}})
            dock = layout.plan_workbench_stand()
            self.docks[sid] = (dock, layout.plan_workbench_retreat_pose(dock))

    def observation_pose(
        self, rack: str, obstacles: Sequence[CircleObstacle] = (), base: StandPose | None = None,
    ) -> StandPose:
        rx, ry = self.racks[rack][:2]
        # 先尝试同侧的正视与斜视位。近侧通道被占时，双面架可绕至另一侧。
        side = 1.0 if (base or self.home).x <= rx else -1.0
        candidates = []
        for direction in ((side, -side) if self.bidirectional else (side,)):
            for d, dy in ((1.18, 0), (0.92, 0), (0.76, 0), (0.84, 0.28), (0.84, -0.28)):
                pose = StandPose(rx - direction * d, ry + dy, math.atan2(-dy, direction * d))
                gap = nearest_gap(pose, obstacles, posture_of(False))
                if gap >= 0.15:
                    return pose
                candidates.append((gap, pose))
        return max(candidates, key=lambda pair: pair[0])[1]

    def _leg(
        self, start: StandPose, goal: StandPose, carrying: bool, obstacles: Sequence[CircleObstacle],
    ) -> Leg | None:
        """按实际行走朝向和雷达障碍高度计算净空，沿路程积分近障风险。"""
        waypoints = self.planner.plan_path(
            start, goal, carrying=carrying, lidar_obstacles=obstacles,
            pre_dock_dist_m=0.65 if carrying else 0.0,
        )
        if not waypoints or distance(waypoints[-1], goal) > 1e-6:
            return None
        clearance = math.inf
        length = turn = exposure = 0.0
        prev, heading = start, start.yaw
        for point in waypoints:
            if any(_intersects_rect(prev, point, r) for r in self.solids):
                return None
            d = distance(prev, point)
            if d > 1e-6:
                bearing = math.atan2(point.y - prev.y, point.x - prev.x)
                delta = wrap_angle_rad(bearing - heading)
                turn += abs(delta)
                length += d
                if obstacles:
                    # 每段包含出发时转向、两端与中间采样点，转向不重复计入路程积分。
                    n = math.ceil(d / SAMPLE_STEP)
                    m = math.ceil(abs(delta) / (math.pi / 12))
                    gaps = _sample_gaps(
                        np.r_[np.full(m, prev.x), np.linspace(prev.x, point.x, n + 1)],
                        np.r_[np.full(m, prev.y), np.linspace(prev.y, point.y, n + 1)],
                        np.r_[np.linspace(heading, heading + delta, m, endpoint=False), np.full(n + 1, bearing)],
                        obstacles, carrying, HARD_CLEARANCE_M,
                    )
                    if gaps is None:
                        return None
                    clearance = min(clearance, float(np.min(gaps)))
                    risk = np.maximum(0.0, 1.0 - gaps[m:] / EXPOSURE_DISTANCE)
                    exposure += d / n * float(np.sum((risk[:-1] + risk[1:]) * 0.5))
                heading = bearing
            prev = point
        delta = wrap_angle_rad(goal.yaw - heading)
        turn += abs(delta)
        if obstacles:
            n = math.ceil(abs(delta) / (math.pi / 12))
            gaps = _sample_gaps(
                goal.x, goal.y, np.linspace(heading, heading + delta, n + 1),
                obstacles, carrying, HARD_CLEARANCE_M,
            )
            if gaps is None:
                return None
            clearance = min(clearance, float(np.min(gaps)))
        return Leg(
            tuple(xy(p) for p in [start, *waypoints]), round(length, 4), round(turn, 4),
            round(clearance, 4) if math.isfinite(clearance) else None, round(exposure, 4),
        )

    def search_options(
        self, start: StandPose, remaining: set[str], obstacles: Sequence[CircleObstacle],
    ) -> list[Option]:
        """等概率先验下，最小化找到目标之前的期望累计路程、转向和近障代价。

        子集动态规划 F(i,S) = min_j [c(i,j) + (|S|-1)/|S| F(j,S-{j})]。
        评估一次搜索时缓存边和子问题。新观测到来后重新构图。
        """
        poses = {r: self.observation_pose(r, obstacles, start) for r in sorted(remaining)}

        @lru_cache(None)
        def edge(a: str, b: str) -> Leg | None:
            return self._leg(poses.get(a, start), poses[b], False, obstacles)

        def option(a: str, b: str, rest: tuple[str, ...]) -> Option:
            route = edge(a, b)
            if route is None:
                return Option(b, reason="观察位受阻")
            future_cost, order = best_from(b, rest)
            cost = route.length + SEARCH_TURN_WEIGHT * route.turn + SEARCH_RISK_WEIGHT * route.exposure
            cost += len(rest) / (1 + len(rest)) * future_cost
            return Option(b, round(cost, 4), route=route, order=(b, *order))

        @lru_cache(None)
        def best_from(a: str, ids: tuple[str, ...]) -> tuple[float, tuple[str, ...]]:
            if not ids:
                return 0.0, ()
            options = [option(a, b, tuple(r for r in ids if r != b)) for b in ids]
            # 暂时不可达的货架不妨碍检查其余位置。更换视角后再评估。
            return min(((o.cost, o.order) for o in options if o.cost is not None), default=(0.0, ()))

        return [option("", b, tuple(r for r in poses if r != b)) for b in poses]

    def station_options(
        self, start: StandPose, obstacles: Sequence[CircleObstacle], required: str | None,
        unavailable: set[str], strategy: str,
    ) -> list[Option]:
        result = []
        for sid, (dock, retreat) in self.docks.items():
            if required and sid != required:
                result.append(Option(sid, reason=f"工单限定 {required}"))
                continue
            if sid in unavailable:
                result.append(Option(sid, reason="工位已占用"))
                continue
            if any(_intersects_rect(dock, retreat, r) for r in self.solids) or _retreat_blocked(
                dock, retreat, obstacles,
            ):
                result.append(Option(sid, reason="退台走廊净空不足"))
                continue
            carry = self._leg(start, dock, True, obstacles)
            back = self._leg(retreat, self.home, False, obstacles) if carry is not None else None
            if carry is None or back is None:
                result.append(Option(sid, reason="持箱路线受阻" if carry is None else "返程路线受阻"))
                continue
            result.append(Option(sid, route_cost(carry, back, strategy), route=carry, home=back))
        return result
