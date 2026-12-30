"""真实车间扩展场景运动控制与多障碍避障回归测试（双向取放、纯雷达 A* 路由、500 Hz 车间碰撞锁存）。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from control.local_mppi_avoidance import (
    ArmSweepChecker,
    CircleObstacle,
    LocalMPPIAvoidance,
    LocalMPPIConfig,
    StaticRectObstacle,
)
from experiments.runner import EpisodeConfig, run_episode
from interfaces import StandPose
from perception.lidar_obstacle_tracker import LidarObstacleTracker
from planning.global_planner import GlobalGridPlanner
from planning.state_machine import TaskState
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent


def _load_freebase_configs():
    sc = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    cc = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    return sc, cc


def test_workshop_500hz_collision_latching_and_z_max_metadata() -> None:
    """验证随机车间障碍物自动导出准确 z_max，且 500 Hz 碰撞监测可真实捕获并锁存任意障碍碰撞。"""
    sc, cc = _load_freebase_configs()
    env = FactoryEnv(ROOT / sc["robot_model"]["xml_path"], scene_config=sc, control_config=cc)
    env.load()
    try:
        info = env.reset(seed=11, fixed_baseline=False, num_obstacles=4)
        obs_list = info["active_obstacles"]
        assert len(obs_list) == 4
        by_body = {o["body"]: o for o in obs_list}
        assert 0.65 <= by_body["obs_box_stack_1"]["z_max"] <= 0.78
        assert 0.75 <= by_body["obs_box_stack_2"]["z_max"] <= 0.85
        assert 0.50 <= by_body["obs_wheeled_robot_1"]["z_max"] <= 0.62
        assert 0.90 <= by_body["obs_wheeled_robot_2"]["z_max"] <= 1.05

        st0 = env.get_workshop_collision_stats()
        assert st0["workshop_collision_substeps"] == 0
        assert not env.has_workshop_obstacle_collision(latched=True)

        # 将一个活动 mocap 障碍短暂移到机器人机身处，推进 1 周期并验证 500 Hz 锁存捕获
        assert env.model is not None and env.data is not None
        rpose = env.get_robot_state()["base_pose"]
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "obs_wheeled_robot_2")
        mid = int(env.model.body_mocapid[bid])
        assert mid >= 0
        env.data.mocap_pos[mid] = np.array([rpose.x, rpose.y, 0.0], dtype=np.float64)
        env.step_freebase_control(0.0, 0.0, 0.0, 1.0)
        st1 = env.get_workshop_collision_stats()
        assert st1["workshop_collision_substeps"] > 0
        assert env.has_workshop_obstacle_collision(latched=True)
        assert env.has_any_obstacle_collision(latched=True)

        env.reset_corridor_collision_stats()
        assert env.get_workshop_collision_stats()["workshop_collision_substeps"] == 0
    finally:
        env.close()


def test_global_planner_cross_aisle_u_trap_and_lidar_z_max_estimation() -> None:
    """验证 4 联货架跨通道南过道路由、多障碍 U 型夹角纯雷达 A* 脱困，以及头部雷达 3D 高度估计。"""
    sc, _ = _load_freebase_configs()
    gp = GlobalGridPlanner.from_scene_config(sc)

    # 1. 无随机障碍时跨通道（西侧 S-01 -> 输送线东端 ST-02）走南侧宽过道且不穿越货架排
    wps_cross = gp.plan_path(StandPose(0.0, 0.0, 0.0), StandPose(4.16, -3.28, -0.5 * math.pi), carrying=True)
    assert len(wps_cross) >= 2
    assert any(w.y < -1.85 for w in wps_cross[:-1])
    pts = [StandPose(0.0, 0.0, 0.0)] + wps_cross[:-1]  # 最后一段是贴近工位的对接，不按行走余量检查
    for a, b in zip(pts[:-1], pts[1:]):
        assert not gp.is_segment_blocked((a.x, a.y), (b.x, b.y), carrying=True)

    # 2. 注入雷达感知到的 ST-01 多障碍 U 型夹角，A* 应规划绕出夹角的无碰撞全局路径
    u_obs = [
        CircleObstacle(x=-0.966, y=-2.518, radius=0.42, name="lidar_u1", z_max=0.99),
        CircleObstacle(x=-2.853, y=-2.053, radius=0.44, name="lidar_u2", z_max=0.795),
        CircleObstacle(x=-1.296, y=-1.025, radius=0.46, name="lidar_u3", z_max=0.55),
    ]
    wps_u = gp.plan_path(
        StandPose(-1.60, -2.93, -0.5 * math.pi),
        StandPose(0.0, 0.0, 0.0),
        carrying=False,
        lidar_obstacles=u_obs,
    )
    assert len(wps_u) >= 2
    for wp in wps_u[:-1]:
        for ob in u_obs:
            assert math.hypot(wp.x - ob.x, wp.y - ob.y) >= ob.radius + 0.15

    # 3. 纯 3D 雷达点云跟踪器应能准确从点云估计障碍顶部高度 z_max（不依赖真值）
    tracker = LidarObstacleTracker.from_scene_config(sc)
    tall_pts = np.array(
        [[-0.50, -1.50, 0.30], [-0.46, -1.52, 0.72], [-0.54, -1.48, 0.96], [-0.50, -1.54, 0.88]],
        dtype=np.float64,
    )
    low_pts = np.array(
        [[2.40, -1.50, 0.20], [2.44, -1.52, 0.48], [2.36, -1.48, 0.54], [2.40, -1.54, 0.42]],
        dtype=np.float64,
    )
    res = tracker.update(
        points_world=np.vstack([tall_pts, low_pts]),
        lidar_origin_world=np.array([0.0, 0.0, 1.48]),
        robot_pose=StandPose(0.0, 0.0, 0.0),
        sim_time_s=0.10,
        carrying=False,
    )
    assert len(res.obstacles) == 2
    z_vals = sorted(o.z_max for o in res.obstacles)
    assert 0.50 <= z_vals[0] <= 0.65
    assert 0.95 <= z_vals[1] <= 1.08


def test_mppi_large_obstacle_activation_nested_clearance_and_arm_sweep_escape() -> None:
    """验证大半径车间障碍提前激活、与 A* 嵌套净空一致不误振荡，以及多障碍垂臂微移脱困。"""
    sc, cc = _load_freebase_configs()
    cfg = LocalMPPIConfig.from_control_config(cc)
    # 此处保留 s9 回归工况的合成几何，复现当时双障碍走廊的净空。
    rects = [
        StaticRectObstacle(1.20, 0.0, 0.25, 0.50, "R-01"),
        StaticRectObstacle(-1.60, -3.80, 0.45, 0.30, "ST-01"),
        StaticRectObstacle(4.15, 0.20, 0.30, 0.45, "ST-02"),
    ]
    la = LocalMPPIAvoidance(config=cfg, static_rects=rects)

    # 1. 大半径障碍 (r=0.48 m) 在圆心距 1.95 m（表面距 1.47 m < 1.61 m）即应提前激活 MPPI
    big_obs = [CircleObstacle(x=1.95, y=0.0, radius=0.48, name="obs_box_stack_1", z_max=0.71)]
    dec_big = la.compute_avoidance_cmd(
        pose=StandPose(0.0, 0.0, 0.0),
        target=StandPose(3.5, 0.0, 0.0),
        obstacles=big_obs,
        sim_time_s=0.10,
        carrying=True,
        arm_raised=True,
    )
    assert dec_big.active

    # 2. A* 已留足 0.38 m 侧向净空的双障碍走廊（s9 工况），MPPI 不应误判阻挡而向反方向甩出大绕行
    la.reset()
    corridor_obs = [
        CircleObstacle(3.05, 1.60, 0.48, name="obs_box_stack_1", z_max=0.71),
        CircleObstacle(2.58, -0.26, 0.46, name="obs_wheeled_robot_1", z_max=0.55),
    ]
    subgoal, detour_active = la._compute_detour_subgoal(
        pose=StandPose(2.10, 1.20, -0.60),
        target=StandPose(3.63, 0.20, 0.0),
        obstacles=corridor_obs,
        carrying=True,
    )
    assert not detour_active
    assert math.isclose(subgoal.x, 3.63, abs_tol=1e-6)

    # 3. 多障碍环境下存在远距次级障碍时，ArmSweepChecker 仍可找到安全垂臂微移站位
    env = FactoryEnv(ROOT / sc["robot_model"]["xml_path"], scene_config=sc, control_config=cc)
    env.load()
    try:
        env.reset(seed=0, fixed_baseline=True)
        assert env.model is not None and env.data is not None
        rm = sc["robot_model"]
        checker = ArmSweepChecker(
            model=env.model,
            left_arm_joints=rm["left_arm_joints"],
            right_arm_joints=rm["right_arm_joints"],
            arm_geom_names=list(rm["left_palm_geoms"]) + list(rm["right_palm_geoms"]),
        )
        q_retreat = np.array(
            [-0.45, 0.14, 0.0, -0.62, 0.0, 0.0, 0.0, -0.45, -0.14, 0.0, -0.62, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        multi_obs = [
            CircleObstacle(-0.98, -2.52, 0.42, name="near_amr", z_max=0.99),
            CircleObstacle(-2.65, -2.10, 0.44, name="far_stack", z_max=0.795),
        ]
        safe_p = checker.find_safe_arm_fade_pose(
            base_pose=StandPose(-1.60, -2.70, -0.5 * math.pi),
            base_z=0.86,
            q_arm_start_14=q_retreat,
            obstacles=multi_obs,
            static_rects=rects,
            base_qpos_template=env.data.qpos,
        )
        assert safe_p is not None
    finally:
        env.close()


def test_freebase_realistic_workshop_random_obstacles_e2e_zero_collision(tmp_path: Path) -> None:
    """真实车间随机 3 障碍物（堆叠箱 + 轮式机器人）纯视觉+纯头部激光雷达闭环：100% 零 500 Hz 碰撞且精准落台返航。"""
    sc, cc = _load_freebase_configs()
    cfg = EpisodeConfig(
        trial_id=301,
        seed=7,
        run_set="demo",
        fixed_baseline=False,
        debug_gt=False,
        assistance_mode="none",
        record_video=False,
        evidence_dir=tmp_path / "workshop_obs3_e2e",
        physics_mode="freebase",
        rack_id="R-01",
        goal_id="ST-01",
        num_obstacles=3,
        avoidance_mode="none",
    )
    out = run_episode(scene_config=sc, control_config=cc, episode_cfg=cfg, repo_root=ROOT)
    ck = out.offline_checks
    assert out.final_state == TaskState.DONE, f"随机 3 障碍车间未完成: {out.record.note}, {ck}"
    assert ck["avoidance_sensor"] == "head_lidar_livox_mid360"
    assert int(ck["lidar_scans_count"]) >= 100
    assert ck["collision_substeps"] == 0, f"500 Hz 发生障碍碰撞: {ck}"
    assert ck["workshop_collision_substeps"] == 0, f"500 Hz 发生随机车间障碍碰撞: {ck}"
    assert ck["place_gt_inside"] and float(ck["place_gt_oob_m"]) == 0.0
    assert int(ck["brake_trigger_count"]) <= 2
    assert float(ck["transport_max_speed_100hz_mps"]) <= 0.75
    assert float(ck["return_pos_err_m"]) <= 0.08


def test_freebase_east_bidirectional_pick_and_conveyor_station_e2e(tmp_path: Path) -> None:
    """东侧双向取箱 (S-03 -> R-01 东面) 并放置到输送线东端工位 ST-02 的纯视觉全真物理闭环。"""
    sc, cc = _load_freebase_configs()
    cfg = EpisodeConfig(
        trial_id=302,
        seed=0,
        run_set="demo",
        fixed_baseline=True,
        debug_gt=False,
        assistance_mode="none",
        record_video=False,
        evidence_dir=tmp_path / "workshop_east_st02",
        physics_mode="freebase",
        start_id="S-03",
        rack_id="R-01",
        goal_id="ST-02",
        avoidance_mode="none",
    )
    out = run_episode(scene_config=sc, control_config=cc, episode_cfg=cfg, repo_root=ROOT)
    ck = out.offline_checks
    assert out.final_state == TaskState.DONE, f"东侧取放未完成: {out.record.note}, {ck}"
    assert ck["place_gt_inside"] and float(ck["place_gt_oob_m"]) == 0.0
    assert float(ck["return_pos_err_m"]) <= 0.06
    assert float(ck["transport_max_tilt_deg"]) <= 4.0


def test_freebase_random_pedestrian_and_static_obstacles_lidar_e2e(tmp_path: Path) -> None:
    """真实车间随机静态障碍 + 随机路径动态行人（0.35 m/s）纯激光雷达全真物理闭环：零 500 Hz 碰撞且精准完赛。"""
    sc, cc = _load_freebase_configs()
    cfg = EpisodeConfig(
        trial_id=303,
        seed=3,
        run_set="demo",
        fixed_baseline=False,
        debug_gt=False,
        assistance_mode="none",
        record_video=False,
        evidence_dir=tmp_path / "workshop_ped_e2e",
        physics_mode="freebase",
        rack_id="R-01",
        goal_id="ST-01",
        num_obstacles=2,
        avoidance_mode="none",
        dynamic_pedestrian=True,
        dynamic_pedestrian_speed_mps=0.35,
    )
    out = run_episode(scene_config=sc, control_config=cc, episode_cfg=cfg, repo_root=ROOT)
    ck = out.offline_checks
    assert out.final_state == TaskState.DONE, f"随机动态行人车间未完成: {out.record.note}, {ck}"
    assert ck["dynamic_pedestrian_enabled"] is True
    assert ck["avoidance_sensor"] == "head_lidar_livox_mid360"
    assert int(ck["lidar_detected_dynamic_ticks"]) > 0, f"激光雷达未识别到动态行人运动: {ck}"
    assert ck["collision_substeps"] == 0, f"500 Hz 发生障碍/行人碰撞: {ck}"
    assert ck["workshop_collision_substeps"] == 0, f"500 Hz 发生车间障碍/行人碰撞: {ck}"
    assert ck["place_gt_inside"] and float(ck["place_gt_oob_m"]) == 0.0

