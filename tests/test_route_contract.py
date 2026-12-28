"""路线约定：规划器要么给出不穿实体的路，要么明确说没有路；机器人与行人都不允许把“没有路”当成“直走”。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from control.local_mppi_avoidance import CircleObstacle
from interfaces import StandPose
from planning.global_planner import GlobalGridPlanner
from planning.route_keeper import RouteKeeper
from scene.dynamic_pedestrian import DynamicPedestrianController

ROOT = Path(__file__).resolve().parents[1]


def _scene() -> dict:
    return yaml.safe_load((ROOT / "configs/scene_freebase_config.yaml").read_text(encoding="utf-8"))


def _rect_gap(r, x: float, y: float) -> float:
    """到矩形实体的有符号距离，内部为负。"""
    dx, dy = abs(x - r.cx) - r.hx, abs(y - r.cy) - r.hy
    return math.hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0)


def _random_obstacles(rng: np.random.Generator, n: int) -> list[CircleObstacle]:
    return [
        CircleObstacle(float(rng.uniform(-2.0, 4.2)), float(rng.uniform(-3.0, 2.5)), float(rng.uniform(0.25, 0.55)))
        for _ in range(n)
    ]


def _walled_in(x: float, y: float) -> list[CircleObstacle]:
    return [CircleObstacle(x + 0.9 * math.cos(a), y + 0.9 * math.sin(a), 0.35) for a in np.arange(0.0, 6.2, 0.5)]


def test_random_routes_never_cross_solid_objects() -> None:
    """随机布置大量障碍（故意有堵死的）：给出的每条路都不穿实体，堵死时返回 None。"""
    planner = GlobalGridPlanner.from_scene_config(_scene())
    rects = (*planner.rack_rects, *planner.workbench_rects)
    rng = np.random.default_rng(7)
    found = none = 0
    while found + none < 400:
        obs = _random_obstacles(rng, int(rng.integers(2, 17)))
        a, b = (StandPose(float(rng.uniform(-3, 4.6)), float(rng.uniform(-3.1, 2.8)), 0.0) for _ in range(2))
        if any(_rect_gap(r, p.x, p.y) < 0.30 for r in rects for p in (a, b)):
            continue
        if any(math.hypot(o.x - p.x, o.y - p.y) < o.radius + 0.2 for o in obs for p in (a, b)):
            continue
        path = planner.plan_path(a, b, carrying=bool(rng.integers(0, 2)), lidar_obstacles=obs)
        if path is None:
            none += 1
            continue
        found += 1
        assert (path[-1].x, path[-1].y) == (b.x, b.y)
        pts = [(a.x, a.y)] + [(w.x, w.y) for w in path]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0.0, 1.0, 60):
                x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                assert min(_rect_gap(r, x, y) for r in rects) > 0.0
                assert all(math.hypot(x - o.x, y - o.y) > 0.55 * o.radius for o in obs)
    assert found > 200 and none >= 3, "样本里要同时有走得通和堵死的情况"


def test_walled_in_goal_reports_no_route_and_robot_waits() -> None:
    """目标被围死：明确报告没有路；路开之后自动恢复；一直没有路则到时放弃。"""
    planner = GlobalGridPlanner.from_scene_config(_scene())
    start, goal = StandPose(0.0, 0.0, 0.0), StandPose(3.2, -1.2, 0.0)
    wall = _walled_in(goal.x, goal.y)
    assert planner.plan_path(start, goal, lidar_obstacles=wall) is None

    route = RouteKeeper(planner)
    route.plan(start, goal, 10.0, carrying=False, obstacles=wall)
    assert route.blocked and not route.retry_due(10.5) and route.retry_due(11.1)
    assert not route.should_give_up(20.0) and route.should_give_up(30.5)
    assert route.plan(start, goal, 31.0, carrying=False) and not route.blocked


@pytest.mark.parametrize("seed", range(12))
def test_pedestrian_never_walks_into_solid_objects(seed: int) -> None:
    """行人在随机障碍、机器人挡路的车间里走 150 s，任何时刻身体都不进入货架、工作台或障碍。"""
    rng = np.random.default_rng(seed)
    obs: list[dict] = []
    while len(obs) < 4:
        x, y = float(rng.uniform(-1.6, 3.3)), float(rng.uniform(-2.7, 2.3))
        if abs(x - 1.2) > 0.95 and all(math.hypot(x - o["pos"][0], y - o["pos"][1]) > 1.1 for o in obs):
            obs.append({"pos": (x, y), "radius_m": 0.45, "body": f"o{len(obs)}"})
    ped = DynamicPedestrianController(_scene(), obs, robot_home_pose=StandPose(-1.5, 0.0, 0.0), seed=seed)
    rects = (*ped._planner.rack_rects, *ped._planner.workbench_rects)
    side = -1.0 if seed % 2 else 1.0
    walked = 0.0
    for i in range(3000):
        robot = StandPose(1.2 + side * 0.65, 1.2 * ((i // 600) % 4 - 1), 0.0)
        x0, y0 = ped._x, ped._y
        st = ped.step(0.05, 0.05 * i, robot, robot_is_stationary_work=True)
        walked += math.hypot(st.x - x0, st.y - y0)
        assert min(_rect_gap(r, st.x, st.y) for r in rects) >= ped.radius_m - 1e-6
        assert all(math.hypot(st.x - o["pos"][0], st.y - o["pos"][1]) >= 0.45 for o in obs)
    assert walked > 8.0, "行人不应一直站着不动"
