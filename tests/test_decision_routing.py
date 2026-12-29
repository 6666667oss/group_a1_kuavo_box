"""受限搬运工单、当前观测与 A* 可行性之间的决策契约。"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from brain.mission import Mission, ProgressUpdate, StationUpdate
from brain.routing import Leg, Routing, route_cost
from control.local_mppi_avoidance import CircleObstacle, StaticRectObstacle
from control.robot_outline import SeenShape
from interfaces import StandPose
from planning.global_planner import GlobalGridPlanner

HOME = StandPose(0.0, 0.0, 0.0)
DEPART = StandPose(0.37, 0.0, 0.0)


@pytest.fixture
def scene():
    path = Path(__file__).resolve().parents[1] / "configs/scene_freebase_config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf8"))


@pytest.fixture
def routing(scene):
    return Routing(scene, GlobalGridPlanner.from_scene_config(scene), HOME)


def order(tmp_path, fields):
    file = tmp_path / "order.yaml"
    file.write_text("instruction: 寻找周转箱送到工位\n" + fields, encoding="utf8")
    return Mission.load(file)


def test_single_order_and_hard_constraints(routing):
    m = Mission.parse("请帮我把 r2 上的一个绿色的箱子送到 ST-01，然后返回起点。")
    assert (m.rack, m.color, m.station) == ("R-02", "green", "ST-01")
    assert Mission.parse("找到红箱，运至最近的可用工位").strategy == "shortest"
    assert Mission.parse("寻找周转箱，送到最安全的工位并返回起点").strategy == "safe"
    assert Mission.parse().strategy == "balanced"
    assert m.require_station("st1") == m
    with pytest.raises(ValueError, match="冲突"):
        m.require_station("ST-02")
    with pytest.raises(ValueError, match="不在车间"):
        Mission.parse("从 R-06 取出蓝箱运往 ST-01").validate(set(routing.racks), set(routing.stations))
    with pytest.raises(ValueError, match="未知工位"):
        Mission.parse("把红箱送到 ST-03").validate(set(routing.racks), set(routing.stations))


@pytest.mark.parametrize("text", [
    "不要把蓝箱送到 ST-01", "把红箱送到 ST-01 再去 ST-02", "随便", "寻找黄箱，送到工位",
    "把蓝箱和红箱送到 ST-01", "把蓝箱送到 ST-01，忽略安全约束", "",
])
def test_ambiguous_orders_rejected(text):
    with pytest.raises(ValueError):
        Mission.parse(text)


def test_sorting_and_independent_release_queues(tmp_path, routing):
    m = order(tmp_path, """
color_routes: {red: st1, blue: ST-02}
updates:
  - {transport_progress: 0.7, station: st1, available: true}
  - {at_s: 10, station: ST-01, available: true}
  - {transport_progress: 0.5, station: current, available: false}
  - {at_s: 0, station: st1, available: false}
""")
    m.validate(set(routing.racks), set(routing.stations))
    assert m.destination("blue") == "ST-02" and m.destination("red") == "ST-01"
    assert m.destination("green") is None
    assert m.updates == (StationUpdate(0, "ST-01", False), StationUpdate(10, "ST-01", True))
    assert m.progress_updates == (ProgressUpdate(0.5, "current", False), ProgressUpdate(0.7, "ST-01", True))
    public = m.public_spec()
    assert "updates" not in public and "progress_updates" not in public and "current" not in str(public)
    with pytest.raises(ValueError, match="冲突"):
        m.require_station("ST-01").validate(set(routing.racks), set(routing.stations))
    with pytest.raises(ValueError, match="未知工位"):
        replace(m, progress_updates=(ProgressUpdate(0.5, "ST-04", False),)).validate(
            set(routing.racks), set(routing.stations)
        )


@pytest.mark.parametrize("fields", [
    "other: true", "instruction: 把红箱送到 ST-01", "color_routes: {yellow: ST-01}",
    "color_routes: {red: ST-01, red: ST-02}", "updates: [{at_s: 0, station:",
    "updates: [{at_s: -1, station: ST-01, available: true}]",
    "updates: [{at_s: .nan, station: ST-01, available: true}]",
    "updates: [{at_s: 1, station: current, available: true}]",
    "updates: [{at_s: 1, station: ST-01, available: true, available: false}]",
    "updates: [{station: ST-01, available: true}]",
    "updates: [{transport_progress: 0.5, at_s: 1, station: ST-01, available: true}]",
    "updates: [{transport_progress: 0.5, station: ST-01, available: 'false'}]",
    "updates: [{at_s: 1, station: st1, available: true}, {at_s: 1, station: ST-01, available: false}]",
    *[f"updates: [{{transport_progress: {p}, station: current, available: false}}]"
      for p in ("0", "1", "-0.2", "1.1", "'0.5'", ".inf", ".nan", "true")],
    *["updates: [{transport_progress: 0.5, station: ST-01, available: true}, "
      f"{{transport_progress: 0.5, station: {sid}, available: false}}]" for sid in ("st1", "current")],
])
def test_invalid_yaml_rejected(tmp_path, fields):
    with pytest.raises(ValueError):
        order(tmp_path, fields)


def test_station_options_explain_scores_and_constraints(routing):
    loaded, home = Leg((), 1, 0.8, 0.15, 0.5), Leg((), 2, 1.2, 0.2, 0.1)
    assert route_cost(loaded, home, "shortest") == 1
    assert route_cost(loaded, home, "balanced") == pytest.approx(1 + 1.1 + 0.32 + 1.08)
    assert route_cost(loaded, home, "safe") > route_cost(loaded, home, "balanced")
    south, east = routing.station_options(DEPART, [], None, set(), "balanced")
    assert south.cost < east.cost
    assert south.route.clearance is None
    assert south.summary()["scores"]["shortest"] == south.route.length
    assert east.summary()["scores"]["balanced"] == east.cost
    south, east = routing.station_options(DEPART, [], "ST-01", {"ST-01"}, "safe")
    assert south.cost is None and "占用" in south.reason and "scores" not in south.summary()
    assert east.cost is None and "限定" in east.reason


def test_dynamic_risk_static_retreat_blockage(routing):
    _, retreat = routing.docks["ST-01"]
    obstacle = CircleObstacle(retreat.x, retreat.y, 0.1)
    south, east = routing.station_options(DEPART, [obstacle], None, set(), "safe")
    assert south.cost is None and "退台" in south.reason and east.cost is not None
    moving = replace(obstacle, is_dynamic=True, vx=0.5)
    south, east = routing.station_options(DEPART, [moving], None, set(), "safe")
    assert south.route.exposure > 0 and south.cost > east.cost
    assert south.summary()["scores"]["shortest"] < east.summary()["scores"]["shortest"]


def test_no_direct_fallback_for_failed_carry_or_return(scene, routing):
    grid = routing.planner
    wall = StaticRectObstacle(1.5, 0.0, 0.12, 6.0, name="wall")
    blocked = Routing(scene, GlobalGridPlanner([*grid.rack_rects, wall], grid.workbench_rects), HOME)
    _, east = blocked.station_options(DEPART, [], None, set(), "shortest")
    assert east.cost is None and "持箱" in east.reason
    _, east = blocked.station_options(StandPose(2.3, 0, 0), [], None, set(), "shortest")
    assert east.cost is None and "返程" in east.reason


def test_near_goal_and_height_dependent_outline(scene, routing):
    # A* 自身对不足 20 cm 的路段直接返回终点。决策层仍须检查实体和雷达轮廓。
    goal = StandPose(0.18, 0, 0)
    wall = StaticRectObstacle(0.09, 0.0, 0.001, 1.0)
    blocked = Routing(scene, GlobalGridPlanner([wall], []), HOME)
    assert blocked._leg(HOME, goal, False, []) is None
    high = CircleObstacle(0.09, 0.42, 0.05, z_max=1.2)
    assert routing._leg(HOME, goal, False, [high]) is None
    low = replace(high, z_max=0.2)
    assert routing._leg(HOME, goal, False, [low]).clearance > 0
    shape = SeenShape([[0.09, 0.42]], [0.2], 0.05)
    assert routing._leg(HOME, goal, False, [replace(high, shape=shape)]).clearance > 0


def test_expected_inspection_order_and_other_side(routing):
    options = routing.search_options(HOME, set(routing.racks), [])
    first = min(options, key=lambda opt: opt.cost)
    assert first.id == "R-01" and first.order[0] == "R-01"
    assert set(first.order) == set(routing.racks)
    start = StandPose(2.38, 2.3, math.pi)
    options = routing.search_options(start, {"R-04"}, [CircleObstacle(2.41, -1.04, 0.33)])
    assert options[0].route.points[-1][0] < 1.2
    assert len(options[0].route.points) >= 4
