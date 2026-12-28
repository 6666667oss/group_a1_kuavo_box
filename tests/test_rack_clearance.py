"""货架避让与放箱台面回归测试：身体不蹭货架、窄处不停死、松手后箱体不滑动。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from control.freebase_navigator import FreebaseNavigator
from control.local_mppi_avoidance import CircleObstacle, LocalMPPIAvoidance, StaticRectObstacle
from control.rack_guard import RackGuardConfig, guard_rack_clearance
from experiments.runner import EpisodeConfig, run_episode
from interfaces import StandPose
from perception.multi_tier_search import MultiTierRackSearcher
from planning.global_planner import GlobalGridPlanner
from planning.stand_planner import StandPlanner
from planning.state_machine import TaskState
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent


def _configs() -> tuple[dict, dict]:
    sc = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    cc = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    return sc, cc


def _min_rack_clearance(planner: GlobalGridPlanner, pts: list[tuple[float, float]]) -> float:
    best = float("inf")
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        for k in range(41):
            best = min(best, planner.rack_clearance(x0 + k / 40 * (x1 - x0), y0 + k / 40 * (y1 - y0)))
    return best


@pytest.mark.parametrize("carrying, start", [(True, (0.20, -1.20)), (False, (3.10, -1.20))])
def test_global_path_keeps_arms_clear_of_rack_ends(carrying: bool, start: tuple[float, float]) -> None:
    """绕过货架排端头的路径全程要给手臂留够空间（旧版此处只有约 0.41 m，接近实际半身宽）。"""
    planner = GlobalGridPlanner.from_scene_config(_configs()[0])
    goal = StandPose(3.10, -1.20, 0.0) if carrying else StandPose(0.20, -1.20, 0.0)
    wps = planner.plan_path(StandPose(*start, 0.0), goal, carrying=carrying)
    assert len(wps) >= 2
    assert _min_rack_clearance(planner, [start] + [(w.x, w.y) for w in wps]) >= 0.50


def test_global_path_does_not_squeeze_behind_the_workbench() -> None:
    """东侧通道被纸箱占住一半时，路径经过放箱台附近也要给摆动的手臂留空间（台面高 0.80 m）。"""
    planner = GlobalGridPlanner.from_scene_config(_configs()[0])
    obs = [CircleObstacle(2.75, -0.60, 0.45, name="stack")]
    start = (3.00, -2.10)
    wps = planner.plan_path(StandPose(*start, 1.57), StandPose(2.90, 1.90, 1.57), carrying=False, lidar_obstacles=obs)
    pts = [start] + [(w.x, w.y) for w in wps]
    bench = next(r for r in planner.workbench_rects if r.name == "ST-02")
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        for k in range(41):
            x, y = x0 + k / 40 * (x1 - x0), y0 + k / 40 * (y1 - y0)
            assert math.hypot(max(abs(x - bench.cx) - bench.hx, 0.0), max(abs(y - bench.cy) - bench.hy, 0.0)) >= 0.34


def test_waypoint_shortcut_is_rejected_when_it_cuts_a_rack_corner() -> None:
    planner = GlobalGridPlanner.from_scene_config(_configs()[0])
    # 从西侧通道直接斜切到东侧会擦过 R-04 南端头；走到端头外侧再转则可以
    assert not planner.is_rack_clear((0.55, -1.95), (2.60, -1.95), carrying=True)
    assert planner.is_rack_clear((0.55, -2.35), (2.60, -2.35), carrying=True)


def test_global_planner_falls_back_to_tighter_margin_in_narrow_aisle() -> None:
    """留足余量走不通时应退回较小余量给出绕行路径，而不是直线穿过障碍。"""
    planner = GlobalGridPlanner.from_scene_config(_configs()[0])
    obs = [CircleObstacle(-0.45, 0.0, 0.62, name="stack"), CircleObstacle(-2.90, 0.0, 1.25, name="wide_stack")]
    start, goal = StandPose(-0.60, 1.60, -1.57), StandPose(-0.60, -1.60, -1.57)
    wps = planner.plan_path(start, goal, carrying=False, lidar_obstacles=obs)
    pts = [(start.x, start.y)] + [(w.x, w.y) for w in wps]
    assert len(wps) >= 2
    for o in obs:
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            assert min(math.hypot(x0 + k / 40 * (x1 - x0) - o.x, y0 + k / 40 * (y1 - y0) - o.y) for k in range(41)) > o.radius + 0.20


def test_mppi_body_radius_depends_on_rack_height_and_task() -> None:
    tall = StaticRectObstacle(1.20, 0.0, 0.20, 0.50, name="R-01", z_max=1.60)
    bench = StaticRectObstacle(-1.60, -3.80, 0.45, 0.30, name="ST-01")
    avoid = LocalMPPIAvoidance(static_rects=[tall, bench])
    assert avoid._rect_body_radius(bench, carrying=True) == pytest.approx(0.16)
    assert avoid._rect_body_radius(tall, carrying=True) >= 0.40
    assert avoid._rect_body_radius(tall, carrying=False) >= 0.44
    # 正在作业的货架允许贴近；路点本身就在窄处时按路点放行，但仍有下限
    avoid.dock_rect_name = "R-01"
    assert avoid._rect_body_radius(tall, carrying=False) < 0.25
    avoid.dock_rect_name = None
    avoid._guide_xy = (0.62, 0.0)
    assert avoid._rect_body_radius(tall, carrying=False) == pytest.approx(0.36, abs=1e-6)
    avoid._guide_xy = (0.95, 0.0)
    assert avoid._rect_body_radius(tall, carrying=False) == pytest.approx(0.30, abs=1e-6)


def test_far_pedestrian_does_not_stop_robot_standing_next_to_static_obstacle() -> None:
    """身旁有纸箱时，2 m 外横穿的行人不应触发停让（旧版把纸箱的间距当成了行人的间距）。"""
    avoid = LocalMPPIAvoidance()
    pose, goal = StandPose(0.0, 0.0, 0.0), StandPose(3.5, 0.0, 0.0)
    obs = [
        CircleObstacle(-0.10, 0.80, 0.30, name="stack"),
        CircleObstacle(2.60, -1.60, 0.20, vx=0.0, vy=0.35, is_dynamic=True, name="ped"),
    ]
    assert avoid.current_safety_clearance(pose, obs, carrying=False) < 0.40
    dec = avoid.compute_avoidance_cmd(pose, goal, obs, sim_time_s=0.0, carrying=False)
    assert dec.mode != "CONTACT_STOP"


def test_rack_guard_pushes_away_and_leaves_safe_commands_untouched() -> None:
    rack = [StaticRectObstacle(1.20, 0.0, 0.22, 0.52, name="R-01")]
    cfg = RackGuardConfig()
    # 距离充足：原样返回
    assert guard_rack_clearance(StandPose(-0.8, 0.0, 0.0), (0.3, 0.1, 0.5), (0.3, 0.0), rack, False) == (0.3, 0.1, 0.5)
    # 沿货架行走并正向货架侧漂（机头朝 -Y，货架在左侧 +Y_body）：指令应朝外，且机头朝外偏
    pose = StandPose(0.55, 0.0, -0.5 * math.pi)
    vx, vy, wz = guard_rack_clearance(pose, (0.2, 0.05, 0.0), (0.2, 0.15), rack, True)
    assert vx == pytest.approx(0.2, abs=1e-6) and vy < -0.05 and wz < -0.1
    # 刚离架仍面向货架转身：不允许前进、限制转速；机身已在后漂时放行前进指令
    pose = StandPose(0.25, 0.0, 0.0)
    vx, _, wz = guard_rack_clearance(pose, (0.15, 0.0, -0.8), (0.0, 0.0), rack, True)
    assert vx <= 1e-9 and wz == pytest.approx(-cfg.turn_max_wz_rps)
    vx, _, _ = guard_rack_clearance(pose, (0.10, 0.0, -0.3), (-0.25, 0.0), rack, True)
    assert vx == pytest.approx(0.10)


@pytest.mark.parametrize("yaw0", [-1.57, -1.80, -2.20])
def test_navigator_does_not_stall_when_target_is_beside_the_robot(yaw0: float) -> None:
    """目标在正侧方约 0.42 m 时能走到位；旧版以 -2.20 rad 起步会在“转向目标”和“摆正朝向”之间停死。"""
    nav = FreebaseNavigator(_configs()[1])
    x, y, yaw = 0.0, 0.0, yaw0
    vx = vy = wz = 0.0
    nav.reset(StandPose(x, y, yaw))
    goal = StandPose(0.0, -0.42, math.pi)
    nav.set_target(goal, carrying=False, pos_tol_m=0.06, yaw_tol_rad=0.10, settle_hold_s=0.1)
    for k in range(2000):
        cvx, cvy, cwz, _ = nav.compute_velocity_cmd(StandPose(x, y, yaw), 0.01 * k, body_vx_mps=vx, body_vy_mps=vy)
        # 步态对过小的速度指令没有响应，且响应有约 0.12 s 滞后
        cvx, cvy = (cvx if abs(cvx) >= 0.08 else 0.0), (cvy if abs(cvy) >= 0.05 else 0.0)
        vx, vy, wz = vx + 0.08 * (cvx - vx), vy + 0.08 * (cvy - vy), wz + 0.08 * (cwz - wz)
        x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * 0.01
        y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * 0.01
        yaw = math.atan2(math.sin(yaw + wz * 0.01), math.cos(yaw + wz * 0.01))
    assert math.hypot(x - goal.x, y - goal.y) < 0.12
    assert abs(math.atan2(math.sin(yaw - goal.yaw), math.cos(yaw - goal.yaw))) < 0.20


def test_searcher_defers_blocked_viewpoint_and_revisits_side_seen_rack() -> None:
    searcher = MultiTierRackSearcher(_configs()[0], home_pose=StandPose(0.0, 0.0, 0.0))
    order = [vp.rack_id for vp in searcher.viewpoints]
    assert searcher.defer_current_viewpoint()
    assert [vp.rack_id for vp in searcher.viewpoints] == order[1:] + order[:1]
    # 扫过一个货架后斜着看到之前的货架：跳回去，但每个货架只跳一次，且不会漏掉其余货架
    searcher.vp_idx = 1
    first = searcher.viewpoints[0].rack_id
    assert searcher.jump_to_rack(first) and searcher.current_viewpoint().rack_id == first
    assert not searcher.jump_to_rack(first)
    assert sorted(vp.rack_id for vp in searcher.viewpoints) == sorted(order)


def test_clear_rack_retreats_further_only_as_candidates() -> None:
    sc, cc = _configs()
    planner = StandPlanner(scene_config=sc, control_config=cc)
    stand = StandPose(0.55, 0.0, 0.0)
    base = planner.plan_clear_rack_pose(stand)
    roomy = planner.roomy_clear_rack_poses(stand)
    assert roomy and all(p.x < base.x for p in roomy)
    assert [p.x for p in roomy] == sorted(p.x for p in roomy)
    assert roomy[0].x == pytest.approx(0.0, abs=1e-6)


def test_released_box_does_not_creep_on_either_bench() -> None:
    """箱体落台静置 4 s 不应滑动（旧台面参数下以 0.3~0.9 mm/s 持续滑动）。"""
    sc, cc = _configs()
    env = FactoryEnv(ROOT / sc["robot_model"]["xml_path"], scene_config=sc, control_config=cc)
    env.load()
    try:
        env.reset(seed=0, fixed_baseline=True)
        model, data = env.model, env.data
        assert model is not None and data is not None
        for name in ("workbench_top_geom", "workbench_east_top_geom"):
            assert int(model.geom(name).priority[0]) == 1 and int(model.geom(name).condim[0]) == 4
        adr, dadr = env._box_qpos_adr, env._box_dof_adr
        for cx, cy in ((-1.60, -3.80), (4.15, 0.20)):
            tilt = math.radians(1.5)
            data.qpos[adr : adr + 3] = (cx, cy, 0.90)
            data.qpos[adr + 3 : adr + 7] = (math.cos(0.5 * tilt), 0.0, math.sin(0.5 * tilt), 0.0)
            data.qvel[dadr : dadr + 6] = 0.0
            mujoco.mj_forward(model, data)
            pos, t0 = [], float(data.time)
            for t_mark in (1.5, 5.5):
                while float(data.time) - t0 < t_mark:
                    env.step_freebase_control(cmd_vx=0.0, cmd_vy=0.0, cmd_wz=0.0, cmd_stance=1.0)
                pos.append(data.xpos[env._box_body_id].copy())
            slide_mm = 1000.0 * float(np.linalg.norm(pos[1] - pos[0]))
            assert slide_mm < 0.1, f"台面 ({cx}, {cy}) 箱体 4 s 内滑动 {slide_mm:.2f} mm"
    finally:
        env.close()


def test_freebase_e2e_high_tier_whole_body_never_touches_racks(tmp_path: Path) -> None:
    """R-01 上层、2 个随机障碍 + 行人（种子 116，旧版靠架时手掌撞上层层板 112 N）：全身零货架/障碍接触。"""
    sc, cc = _configs()
    out = run_episode(
        scene_config=sc,
        control_config=cc,
        episode_cfg=EpisodeConfig(
            trial_id=116,
            seed=116,
            run_set="demo",
            assistance_mode="none",
            evidence_dir=tmp_path,
            physics_mode="freebase",
            shelf_level="high",
            randomize_start=True,
            randomize_goal=True,
            dynamic_pedestrian=True,
        ),
        repo_root=ROOT,
    )
    ck = out.offline_checks
    assert out.final_state == TaskState.DONE, f"{out.record.note}, {ck}"
    assert ck["body_contact_max_n"] == {}, ck["body_contact_max_n"]
    assert float(ck["place_gt_oob_m"]) == 0.0


def _ring_scan(origin: np.ndarray, boxes: list) -> np.ndarray:
    """合成一帧雷达：水平一圈、俯角 8~40 度的射线，打到方块侧面/顶面或地面。"""
    pts = []
    for az in np.linspace(-math.pi, math.pi, 180, endpoint=False):
        for el in np.radians(np.arange(8.0, 41.0, 4.0)):
            d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), -math.sin(el)])
            t = origin[2] / math.sin(el)
            for cx, cy, h, top in boxes:
                lo, hi = np.array([cx - h, cy - h, 0.0]), np.array([cx + h, cy + h, top])
                with np.errstate(divide="ignore", invalid="ignore"):
                    a, b = (lo - origin) / d, (hi - origin) / d
                t0, t1 = float(np.max(np.minimum(a, b))), float(np.min(np.maximum(a, b)))
                if 0.0 < t0 <= t1:
                    t = min(t, t0)
            pts.append(origin + t * d)
    return np.array(pts)


def test_static_obstacle_is_remembered_until_seen_empty() -> None:
    """看不到不等于没有：静止障碍在盲区里要一直记着；激光真的看穿那个位置后才删除。"""
    from perception.lidar_obstacle_tracker import LidarObstacleTracker

    origin, pose = np.array([-1.5, -1.0, 1.60]), StandPose(-1.5, -1.0, 0.0)
    tracker = LidarObstacleTracker()
    box = (0.0, -1.0, 0.22, 0.60)
    t = 0.0
    for _ in range(20):
        t += 0.1
        tracker.update(_ring_scan(origin, [box]), origin, pose, t, carrying=False)
    near = lambda: [o for o in tracker.predict_obstacles(t) if math.hypot(o.x, o.y + 1.0) < 0.35]  # noqa: E731
    assert len(near()) == 1

    full = _ring_scan(origin, [])
    blind = full[np.abs(np.arctan2(full[:, 1] - origin[1], full[:, 0] - origin[0])) > 0.6]  # 朝障碍方向被遮挡
    for _ in range(300):
        t += 0.1
        tracker.update(blind, origin, pose, t, carrying=False)
    assert len(near()) == 1, "被遮挡 30 s 后不应遗忘"

    for _ in range(8):
        t += 0.1
        tracker.update(full, origin, pose, t, carrying=False)
    assert not near(), "已看到此处为空，应当删除"
