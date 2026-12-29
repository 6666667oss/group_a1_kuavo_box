"""工位消息必须到时才可见，调度只能从满足工单且可达的候选中选择。"""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from brain.mission import Mission, ProgressUpdate, StationUpdate
from brain.routing import Option, Routing, SWITCH_MARGIN
from brain.supervisor import Notifications, RouteProgress, Supervisor
from control.local_mppi_avoidance import CircleObstacle
from interfaces import StandPose
from planning.global_planner import GlobalGridPlanner

HOME = StandPose(0.0, 0.0, 0.0)
DEPART = StandPose(0.37, 0.0, 0.0)
SOUTH, EAST = "ST-01", "ST-02"


@pytest.fixture(scope="module")
def routing():
    config = Path(__file__).resolve().parents[1] / "configs/scene_freebase_config.yaml"
    scene = yaml.safe_load(config.read_text(encoding="utf8"))
    return Routing(scene, GlobalGridPlanner.from_scene_config(scene), HOME)


def test_future_messages_are_private_sorted_and_published_once(routing):
    order = replace(
        Mission.parse(),
        updates=(StationUpdate(9, SOUTH, True), StationUpdate(4, SOUTH, False)),
        progress_updates=(ProgressUpdate(0.5, "current", False),),
    )
    messages = Notifications(order)
    brain = Supervisor(order, routing)
    assert brain.mission.updates == brain.mission.progress_updates == ()
    assert len(order.updates) == 2 and len(order.progress_updates) == 1
    assert not brain.busy and [e["code"] for e in brain.events] == ["ORDER"]
    assert not list(messages.poll(3.99, None, 0))
    assert brain.allocate(3.99, DEPART, [], "初选")
    assert brain.station == SOUTH
    (due,) = messages.poll(4, brain.station, 0)
    assert due[:2] == (SOUTH, False)
    assert brain.receive(4, *due) and brain.busy == {SOUTH}
    assert not list(messages.poll(4, brain.station, 0))
    assert brain.allocate(4, DEPART, [], "工位状态更新") and brain.station == EAST
    (free,) = messages.poll(9, brain.station, 0.49)
    assert free[:2] == (SOUTH, True)
    assert brain.receive(9, *free) and not brain.busy
    # current 在消息触发时解析。未确定目的地时先保留此通知。
    assert not list(messages.poll(10, None, 0.5))
    (occupied,) = messages.poll(10, brain.station, 0.5)
    assert occupied[:2] == (EAST, False)
    assert not list(messages.poll(20, SOUTH, 1.0))


def test_route_progress_measures_arc_length_without_counting_wobble():
    p = RouteProgress()
    assert p.update(HOME) == 0
    corner = StandPose(1, 0, 0)
    p.begin(HOME, [HOME, corner, corner, StandPose(1, 3, 0)])
    assert p.length == 4
    assert p.update(corner) == pytest.approx(0.25)
    assert p.update(StandPose(1.05, 1, 1.57)) == pytest.approx(0.5)
    assert p.update(StandPose(0.95, 0.8, 3.14)) == pytest.approx(0.5)
    assert p.update(StandPose(1, 4, 1.57)) == 1
    p.begin(HOME, [HOME])
    assert p.update(HOME) == 0


def test_half_progress_switches_from_live_position_with_real_astar(routing):
    order = replace(Mission.parse(), progress_updates=(ProgressUpdate(0.5, "current", False),))
    brain = Supervisor(order, routing)
    messages = Notifications(order)
    assert brain.allocate(1, DEPART, [], "离架复算") and brain.station == SOUTH
    location = routing.docks[SOUTH][0]
    waypoints = routing.planner.plan_path(DEPART, location, carrying=True, pre_dock_dist_m=0.65)
    brain.progress.begin(DEPART, waypoints)
    # 初始第一段跨过路线中点，按第一段的方向走到总弧长的 49% 和 50%。
    dx, dy = waypoints[0].x - DEPART.x, waypoints[0].y - DEPART.y
    ratio = brain.progress.length / math.hypot(dx, dy)
    assert 0.5 * ratio < 1

    def pose(fraction):
        return StandPose(DEPART.x + fraction * ratio * dx, DEPART.y + fraction * ratio * dy, math.atan2(dy, dx))

    assert not list(messages.poll(20, SOUTH, brain.progress.update(pose(0.49))))
    mid = pose(0.5)
    assert brain.progress.update(mid) == pytest.approx(0.5)
    (update,) = messages.poll(20.1, brain.station, brain.progress.value)
    assert brain.receive(20.1, *update)
    assert brain.allocate(20.1, mid, [], "工位状态更新")
    event = brain.events[-1]
    assert (event["code"], event["previous"], event["choice"]) == ("SWITCH", SOUTH, EAST)
    assert event["progress"] == 0.5
    assert event["pose"] == pytest.approx([mid.x, mid.y])
    options = {item["id"]: item for item in event["options"]}
    assert options[SOUTH]["cost"] is None and "占用" in options[SOUTH]["reason"]
    points = options[EAST]["route"]["points"]
    dock = routing.docks[EAST][0]
    assert points[0] == pytest.approx([mid.x, mid.y], abs=0.001)
    assert points[-1] == pytest.approx([dock.x, dock.y], abs=0.001)
    assert not list(messages.poll(21, brain.station, 0.8))
    path = routing.planner.plan_path(mid, dock, carrying=True, pre_dock_dist_m=0.65)
    brain.progress.rebase(mid, path)
    assert brain.progress.update(mid) == pytest.approx(0.5)
    for wp in path:
        brain.progress.update(wp)
    assert brain.progress.value == pytest.approx(1)


def test_reserved_station_cannot_be_taken_by_late_notifications(routing):
    brain = Supervisor(Mission.parse(), routing)
    assert brain.allocate(0, DEPART, [], "初选") and brain.station == SOUTH
    brain.reserved = True
    assert not brain.receive(10, SOUTH, False, "延迟占用")
    assert brain.events[-1]["code"] == "RESERVED"
    assert not brain.receive(11, EAST, False, "其他工位占用")
    assert brain.busy == {EAST}
    assert brain.station == SOUTH and brain.reserved and not brain.failure
    with pytest.raises(ValueError, match="未知工位"):
        brain.receive(12, "ST-99", False, "错误编号")


@pytest.mark.parametrize("mission", [
    Mission.parse("把红箱送到 ST-02"),
    Mission.parse("把红箱送到最优工位").require_station("st2"),
    replace(Mission.parse(), color_routes=(("red", EAST), ("blue", SOUTH))),
])
def test_explicit_goal_and_sorting_rules_forbid_unauthorized_switches(mission, routing):
    brain = Supervisor(mission, routing)
    brain.color = "red"
    assert brain.allocate(0, DEPART, [], "初选") and brain.station == EAST
    assert brain.receive(1, EAST, False, "工位占用")
    assert not brain.allocate(1, DEPART, [], "工位状态更新")
    assert brain.failure and all(e["code"] != "SWITCH" for e in brain.events)
    blocked = next(e for e in brain.events if e["code"] == "BLOCKED")
    assert all(o["cost"] is None for o in blocked["options"])


def test_both_unavailable_stops_with_reasons_and_no_destination(routing):
    brain = Supervisor(Mission.parse(), routing)
    for station in (SOUTH, EAST):
        assert brain.receive(0, station, False, "占用")
    assert not brain.allocate(0, DEPART, [], "工位不可用")
    assert brain.station is None and brain.failure
    assert [e["code"] for e in brain.events[-2:]] == ["BLOCKED", "STOP"]
    assert all("占用" in o["reason"] for o in brain.events[-2]["options"])
    first_failure = brain.failure
    assert not brain.stop(1, "后续错误")
    assert brain.failure == first_failure and sum(e["code"] == "STOP" for e in brain.events) == 1


def test_static_blockage_invalidates_previous_choice(routing):
    brain = Supervisor(Mission.parse(), routing)
    assert brain.allocate(0, DEPART, [], "初选") and brain.station == SOUTH
    retreat = routing.docks[SOUTH][1]
    assert brain.allocate(1, DEPART, [CircleObstacle(retreat.x, retreat.y, 0.2)], "退台位受阻")
    assert brain.station == EAST and brain.events[-1]["code"] == "SWITCH"


@pytest.mark.parametrize("improvement, expected", [
    (0, "KEEP"), (SWITCH_MARGIN - 0.0001, "KEEP"),
    (SWITCH_MARGIN, "SWITCH"), (SWITCH_MARGIN + 0.0001, "SWITCH"),
])
def test_switch_hysteresis_boundary(monkeypatch, routing, improvement, expected):
    brain = Supervisor(Mission.parse(), routing)
    assert brain.allocate(0, DEPART, [], "初选") and brain.station == SOUTH
    monkeypatch.setattr(routing, "station_options", lambda *args: [
        Option(EAST, 1.0), Option(SOUTH, 1.0 + improvement)
    ])
    assert brain.allocate(1, DEPART, [], "复算")
    assert brain.events[-1]["code"] == expected
    assert brain.station == (EAST if expected == "SWITCH" else SOUTH)


def test_rebase_twice_preserves_remaining_notifications_and_finish():
    progress = RouteProgress()
    messages = Notifications(replace(Mission.parse(), progress_updates=(
        ProgressUpdate(0.5, "current", False), ProgressUpdate(0.75, "current", False),
    )))
    progress.begin(HOME, [StandPose(2, 0, 0)])
    halfway = StandPose(1, 0, 0)
    (first,) = messages.poll(10, SOUTH, progress.update(halfway))
    assert first[:2] == (SOUTH, False)
    progress.rebase(halfway, [StandPose(1, 6, 0)])
    assert progress.update(halfway) == pytest.approx(0.5)
    assert not list(messages.poll(11, EAST, progress.update(StandPose(1, 2.99, 0))))
    next_half = StandPose(1, 3, 0)
    (second,) = messages.poll(12, EAST, progress.update(next_half))
    assert second[:2] == (EAST, False) and progress.value == pytest.approx(0.75)
    progress.rebase(next_half, [StandPose(-3, 3, 0)])
    assert progress.update(StandPose(-1, 3, 0)) == pytest.approx(0.875)
    progress.rebase(StandPose(-1, 3, 0), [])
    assert progress.update(HOME) == pytest.approx(0.875)
    progress.finish()
    assert progress.value == 1.0 and progress.update(HOME) == 1.0
    assert not list(messages.poll(13, SOUTH, progress.value))
    progress.begin(HOME, [StandPose(2, 0, 0)])
    assert progress.update(halfway) == pytest.approx(0.5)


def test_allocate_cannot_override_reservation_or_revive_failed_task(routing, monkeypatch):
    brain = Supervisor(Mission.parse(), routing)
    assert brain.allocate(1, DEPART, [], "初选")
    brain.reserved = True
    monkeypatch.setattr(routing, "station_options", lambda *args: pytest.fail("锁定或停止后不应再评分"))
    assert brain.allocate(2, DEPART, [], "重复调用")
    assert brain.station == SOUTH and brain.events[-1]["code"] == "ALLOCATE"
    assert not brain.stop(3, "终止原因")
    assert not brain.allocate(4, DEPART, [], "已终止")
    assert not brain.receive(5, EAST, False, "迟到的通知")
    assert brain.failure == "终止原因" and brain.events[-1]["code"] == "STOP"


def test_failed_before_reservation_cannot_restart_with_new_information(routing):
    brain = Supervisor(Mission.parse(), routing)
    assert not brain.stop(0, "视觉无效")
    assert not brain.receive(1, SOUTH, True, "空闲")
    assert not brain.allocate(1, DEPART, [], "重试")
    assert brain.station is None and brain.events[-1]["code"] == "STOP"


def test_strategy_label_matches_actual_score(routing):
    brain = Supervisor(Mission.parse("把蓝箱送到最近的工位"), routing)
    brain.color = "blue"
    assert brain.allocate(0, DEPART, [], "初选")
    event = brain.events[-1]
    assert "短程优先" in event["detail"]
    chosen = next(o for o in event["options"] if o["id"] == event["choice"])
    assert chosen["cost"] == chosen["scores"]["shortest"]
