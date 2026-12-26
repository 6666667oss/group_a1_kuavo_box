"""局部 MPPI 避障模块（移植自 RoboCup opl_dynamic_avoidance v2.1.0 核心底座）单元测试与自由浮动双足端到端测试。"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from control.local_mppi_avoidance import (
    CircleObstacle,
    LocalMPPIAvoidance,
    StaticRectObstacle,
    contact_cost_of,
)
from experiments.runner import EpisodeConfig, run_episode
from interfaces import StandPose
from planning.state_machine import TaskState

ROOT = Path(__file__).resolve().parent.parent


def test_contact_cost_of_monotonic_and_flat_top() -> None:
    """验证移植自 contact_cost.hpp 的碰障代价在时域内单调递减且支持 flat_top 模式。"""
    c_now = contact_cost_of(0.1, horizon=2.88, stop_time=1.2, cost=1.0e6, flat_top=False)
    c_mid = contact_cost_of(1.2, horizon=2.88, stop_time=1.2, cost=1.0e6, flat_top=False)
    c_far = contact_cost_of(2.88, horizon=2.88, stop_time=1.2, cost=1.0e6, flat_top=False)
    assert c_now > c_mid > c_far > 0.0
    assert math.isclose(c_far, 1.0e5, rel_tol=1e-6)

    cf_0 = contact_cost_of(0.2, horizon=2.88, stop_time=1.2, cost=1.0e6, flat_top=True)
    cf_1 = contact_cost_of(1.2, horizon=2.88, stop_time=1.2, cost=1.0e6, flat_top=True)
    cf_2 = contact_cost_of(2.04, horizon=2.88, stop_time=1.2, cost=1.0e6, flat_top=True)
    assert math.isclose(cf_0, 1.0e6, rel_tol=1e-6)
    assert math.isclose(cf_1, 1.0e6, rel_tol=1e-6)
    assert cf_2 < cf_1


def test_two_circle_carrying_footprint_clearance() -> None:
    """验证持箱双圆包络会同时计入躯干圆与前伸蓝箱圆，空手与持箱净空差异符合几何预期。"""
    la = LocalMPPIAvoidance()
    # 机器人位于原点朝 +x，障碍物位于正前方 x=0.65 m、半径 0.14 m
    pose = StandPose(x=0.0, y=0.0, yaw=0.0)
    obs = [CircleObstacle(x=0.65, y=0.0, radius=0.14, is_dynamic=False)]

    gap_empty = la.current_min_clearance(pose, obs, carrying=False)
    gap_carry = la.current_min_clearance(pose, obs, carrying=True)

    # 空手仅躯干：0.65 - (0.14 + 0.25) = 0.26 m
    assert math.isclose(gap_empty, 0.26, abs_tol=1e-6)
    # 持箱前伸蓝箱中心在 x=0.34：|0.34 - 0.65| - (0.14 + 0.24) = -0.07 m
    assert gap_carry < 0.0
    assert gap_carry < gap_empty


def test_static_detour_subgoal_prefers_open_corridor() -> None:
    """验证当静态障碍柱阻挡通道时，双切角绕行会避开料架一侧而选择开阔走廊侧并稳定锁存。"""
    la = LocalMPPIAvoidance(
        static_rects=[
            StaticRectObstacle(1.20, 0.0, 0.25, 0.50, name="rack"),
            StaticRectObstacle(0.0, -1.50, 0.45, 0.30, name="workbench"),
        ]
    )
    la.reset()
    pose = StandPose(x=0.42, y=-0.05, yaw=0.0)
    target = StandPose(x=0.0, y=-0.98, yaw=-0.5 * math.pi)
    obs = [CircleObstacle(x=0.44, y=-0.52, radius=0.14, is_dynamic=False)]

    subgoal, guided = la._compute_detour_subgoal(pose, target, obs, carrying=True)
    assert guided is True
    assert subgoal.x < obs[0].x, f"应绕向开阔的 -x 走廊侧，实际 subgoal=({subgoal.x:.2f}, {subgoal.y:.2f})"

    dec = la.compute_avoidance_cmd(pose, target, obs, sim_time_s=15.5, carrying=True)
    assert dec.active is True
    assert dec.force_stop is False
    assert dec.mode == "MPPI_DETOUR"


def test_dynamic_contact_stop_within_1_2s_window() -> None:
    """验证动态障碍物在 1.2 s 前瞻窗口内横穿路径时触发 CONTACT_STOP，清空通道后平稳恢复。"""
    la = LocalMPPIAvoidance()
    la.reset()
    pose = StandPose(x=0.0, y=0.0, yaw=-0.5 * math.pi)
    target = StandPose(x=0.0, y=-1.0, yaw=-0.5 * math.pi)

    # 动态行人正在前方 y=-0.45 m 处自左向右横穿，约 1 s 后经过正前方
    obs_crossing = [
        CircleObstacle(x=-0.30, y=-0.45, radius=0.14, vx=0.30, vy=0.0, is_dynamic=True, name="worker")
    ]
    dec_stop = la.compute_avoidance_cmd(pose, target, obs_crossing, sim_time_s=1.0, carrying=True)
    assert dec_stop.active is True
    assert dec_stop.force_stop is True
    assert dec_stop.mode == "CONTACT_STOP"
    assert dec_stop.v_des == 0.0 and dec_stop.vy_des == 0.0 and dec_stop.wz_des == 0.0

    # 行人完全通过并远离至 x=+1.10 m，且超过驻留保持时间后解除停车
    obs_clear = [
        CircleObstacle(x=1.10, y=-0.45, radius=0.14, vx=0.30, vy=0.0, is_dynamic=True, name="worker")
    ]
    dec_go = la.compute_avoidance_cmd(pose, target, obs_clear, sim_time_s=2.0, carrying=True)
    assert dec_go.force_stop is False
    assert dec_go.mode != "CONTACT_STOP"


def test_freebase_e2e_static_avoidance_zero_collision(tmp_path: Path) -> None:
    """全真物理自由浮动双足 + 纯视觉 + 静态走廊障碍柱端到端绕障闭环，验证零碰撞且精准落箱。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))

    ep_cfg = EpisodeConfig(
        trial_id=101,
        seed=0,
        run_set="demo",
        fixed_baseline=True,
        debug_gt=False,
        assistance_mode="none",
        record_video=False,
        evidence_dir=tmp_path / "avoid_static_e2e",
        physics_mode="freebase",
        avoidance_mode="static",
    )
    outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    rec = outcome.record
    checks = outcome.offline_checks

    assert outcome.final_state == TaskState.DONE, f"static 避障未完成 DONE: {outcome.final_state}, note={rec.note}"
    assert (rec.perception, rec.grasp, rec.transport, rec.place, rec.return_home) == ("SUCCESS",) * 5
    assert checks["avoidance_mode"] == "static"
    assert checks["avoidance_sensor"] == "head_lidar_livox_mid360"
    assert checks["lidar_scans_count"] > 100
    assert checks["lidar_pos_err_mean_m"] is not None and checks["lidar_pos_err_mean_m"] < 0.06
    assert checks["avoidance_active_ticks"] > 100
    assert checks["obstacle_collision_count"] == 0, f"发生碰撞: {checks['obstacle_collision_count']}"
    assert checks["place_gt_inside"] is True
    assert checks["place_gt_oob_m"] == 0.0


def test_freebase_e2e_dynamic_avoidance_zero_collision(tmp_path: Path) -> None:
    """全真物理自由浮动双足 + 纯视觉 + 动态横穿障碍端到端避让闭环，验证触发 1.2 s 停让且零碰撞。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))

    ep_cfg = EpisodeConfig(
        trial_id=102,
        seed=0,
        run_set="demo",
        fixed_baseline=True,
        debug_gt=False,
        assistance_mode="none",
        record_video=False,
        evidence_dir=tmp_path / "avoid_dynamic_e2e",
        physics_mode="freebase",
        avoidance_mode="dynamic",
    )
    outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    rec = outcome.record
    checks = outcome.offline_checks

    assert outcome.final_state == TaskState.DONE, f"dynamic 避障未完成 DONE: {outcome.final_state}, note={rec.note}"
    assert (rec.perception, rec.grasp, rec.transport, rec.place, rec.return_home) == ("SUCCESS",) * 5
    assert checks["avoidance_mode"] == "dynamic"
    assert checks["avoidance_sensor"] == "head_lidar_livox_mid360"
    assert checks["lidar_scans_count"] > 100
    assert checks["lidar_detected_dynamic_ticks"] > 100
    assert checks["avoidance_active_ticks"] > 100
    assert checks["contact_stop_ticks"] > 0, "动态横穿障碍应触发 CONTACT_STOP 让行"
    assert checks["obstacle_collision_count"] == 0, f"发生碰撞: {checks['obstacle_collision_count']}"
    assert checks["place_gt_inside"] is True
    assert checks["place_gt_oob_m"] == 0.0


def test_path_visualizer_renders_to_mujoco_scene_without_affecting_head_cam() -> None:
    """验证 MuJoCo 3D 全局/局部路径可视化可正常注入离屏场景，且不干扰 head_cam 原始像素。"""
    import numpy as np
    from scene.env import FactoryEnv
    from scene.path_visualizer import PathVisData, rollout_velocity_xy

    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(xml_path=ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        # 预热一次离屏 OpenGL 上下文，确保稳态下逐像素对比无首帧抗锯齿抖动
        env.get_camera("head_cam")
        head_before, _, _ = env.get_camera("head_cam")
        plain_view = env.render_free_view(width=320, height=240, path_vis=None)

        vis = PathVisData(
            global_path_xy=[(0.40, 0.0), (0.0, -0.98)],
            global_goal_xy=(0.0, -0.98),
            detour_path_xy=[(0.40, 0.0), (-0.20, -0.25), (-0.40, -0.60), (0.0, -0.98)],
            detour_waypoints_xy=[(-0.20, -0.25), (-0.40, -0.60)],
            local_best_xy=rollout_velocity_xy(StandPose(0.40, 0.0, -1.5), 0.22, 0.0, 0.15),
            local_candidates_xy=[
                rollout_velocity_xy(StandPose(0.40, 0.0, -1.5), 0.22, 0.05, 0.25),
                rollout_velocity_xy(StandPose(0.40, 0.0, -1.5), 0.22, -0.05, -0.10),
            ],
            avoid_mode="MPPI_DETOUR",
            robot_xy=(0.40, 0.0),
        )
        vis_view = env.render_free_view(width=320, height=240, path_vis=vis)
        head_after, _, _ = env.get_camera("head_cam")

        assert vis_view.shape == plain_view.shape
        vis_diff_max = int(np.max(np.abs(vis_view.astype(np.int16) - plain_view.astype(np.int16))))
        head_diff_max = int(np.max(np.abs(head_before.astype(np.int16) - head_after.astype(np.int16))))
        assert vis_diff_max > 40, f"叠加全局/局部路径后第三人称画面应可见明显变化: max_diff={vis_diff_max}"
        assert head_diff_max <= 1, f"路径可视化不应干扰 head_cam 视觉输入: max_diff={head_diff_max}"
    finally:
        env.close()


def test_kuavo4pro_head_lidar_scan_and_obstacle_tracker() -> None:
    """验证 Kuavo 4 Pro 头顶 Livox Mid-360 射线扫描、静态柱定位精度与动态目标多帧测速。"""
    import mujoco
    from perception.lidar_obstacle_tracker import LidarObstacleTracker
    from scene.env import FactoryEnv

    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(xml_path=ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        assert env.model is not None and env.data is not None
        sid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "head_lidar_site")
        assert sid >= 0, "Kuavo 4 Pro 头部应配置 head_lidar_site"

        tracker = LidarObstacleTracker.from_scene_config(scene_cfg)
        pose = env.get_robot_state()["base_pose"]

        # 1. 静态障碍柱：验证纯点云聚类圆心定位误差 < 0.05 m 且不误判为动态
        env.set_corridor_obstacle_pose(0.44, -0.52, 0.0)
        mujoco.mj_forward(env.model, env.data)
        for k in range(5):
            scan = env.get_head_lidar_scan(add_noise=True)
            assert scan["num_hits"] > 100
            res = tracker.update(scan["points_world"], scan["origin_world"], pose, sim_time_s=0.1 * k, carrying=False)
        assert len(res.obstacles) == 1
        obs_st = res.obstacles[0]
        err_st = math.hypot(obs_st.x - 0.44, obs_st.y - (-0.52))
        assert err_st < 0.05, f"静态障碍激光定位误差过大: {err_st:.3f} m"
        assert obs_st.is_dynamic is False

        # 2. 动态障碍（0.28 m/s 沿 +x 移动）：验证多帧跟踪在 0.5 s 内准确识别 is_dynamic 且估速方向正确
        tracker.reset()
        for k in range(6):
            t_s = 0.1 * k
            ox = -0.60 + 0.28 * t_s
            env.set_corridor_obstacle_pose(ox, -0.50, 0.0)
            mujoco.mj_forward(env.model, env.data)
            scan = env.get_head_lidar_scan(add_noise=True)
            res = tracker.update(scan["points_world"], scan["origin_world"], pose, sim_time_s=t_s, carrying=False)
        assert len(res.obstacles) == 1
        obs_dyn = res.obstacles[0]
        assert obs_dyn.is_dynamic is True, f"动态目标未被识别为动态: vx={obs_dyn.vx:.3f}, vy={obs_dyn.vy:.3f}"
        assert 0.14 < obs_dyn.vx < 0.42, f"动态目标 vx 估计异常: {obs_dyn.vx:.3f}"
    finally:
        env.close()


def test_global_grid_planner_cross_aisle_and_lidar_replan() -> None:
    """验证 2D 栅格 A* 全局规划器跨料架绕行南通道、避开南侧输送线，并支持激光雷达静态障碍重规划。"""
    from planning.global_planner import GlobalGridPlanner

    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    planner = GlobalGridPlanner.from_scene_config(scene_cfg)

    # 1. 西通道 (S-02) 到东工位 (ST-02)：必须经南横向通道 (y∈[-3.3, -2.0]) 绕过中央料架排且不穿南侧输送线
    wps = planner.plan_path(
        start=StandPose(-1.60, 2.00, 0.0),
        goal=StandPose(3.63, 0.20, 0.0),
        carrying=True,
        pre_dock_dist_m=0.65,
    )
    assert len(wps) >= 3, f"跨通道路径应包含南通道拐点与台前预对准点，实际: {wps}"
    assert any(wp.y < -1.85 for wp in wps), f"未绕行南横向通道: {wps}"
    assert all(wp.y > -3.55 for wp in wps), f"路径误入南侧输送线禁区: {wps}"
    assert math.hypot(wps[-1].x - 3.63, wps[-1].y - 0.20) < 1e-6

    # 2. 激光雷达感知到走廊正中大尺寸静态堆叠箱后，触发阻断判定并生成无碰撞绕行路径
    p_start = StandPose(-1.60, 1.50, -0.5 * math.pi)
    p_goal = StandPose(-1.60, -2.60, -0.5 * math.pi)
    static_obs = [CircleObstacle(x=-1.60, y=-0.40, radius=0.46, is_dynamic=False, name="lidar_box_stack")]
    assert planner.is_segment_blocked((p_start.x, p_start.y), (p_goal.x, p_goal.y), carrying=True, lidar_obstacles=static_obs)
    replan_wps = planner.plan_path(p_start, p_goal, carrying=True, lidar_obstacles=static_obs)
    assert len(replan_wps) >= 2
    assert any(abs(wp.x - (-1.60)) > 0.55 for wp in replan_wps), f"全局 A* 未绕开雷达静态障碍: {replan_wps}"

    # 3. 动态障碍物交由局部 MPPI 避让，不污染静态全局规划栅格
    dyn_obs = [CircleObstacle(x=-1.60, y=-0.40, radius=0.15, vx=0.28, is_dynamic=True, name="lidar_dyn")]
    assert not planner.is_segment_blocked((p_start.x, p_start.y), (p_goal.x, p_goal.y), carrying=True, lidar_obstacles=dyn_obs)


def test_freebase_e2e_random_scene_with_lidar_and_global_planner() -> None:
    """验证扩建车间多起点/多料架/红箱/跨通道工位与随机刚体障碍物全链路闭环（纯视觉+纯激光雷达+A*+MPPI，0 碰撞）。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))

    outcome = run_episode(
        scene_config=scene_cfg,
        control_config=ctrl_cfg,
        episode_cfg=EpisodeConfig(
            trial_id=903,
            seed=5,
            run_set="dev",
            fixed_baseline=False,
            physics_mode="freebase",
            start_id="S-03",
            rack_id="R-04",
            box_color="red",
            goal_id="ST-01",
            num_obstacles=2,
            avoidance_mode="none",
        ),
        repo_root=ROOT,
    )
    assert outcome.final_state == TaskState.DONE, f"跨通道随机障碍场景未完成: {outcome.record.note}"
    assert outcome.record.perception == "SUCCESS"
    assert outcome.record.grasp == "SUCCESS"
    assert outcome.record.transport == "SUCCESS"
    assert outcome.record.place == "SUCCESS"
    assert outcome.record.return_home == "SUCCESS"
    assert outcome.offline_checks["place_gt_inside"] is True
    assert outcome.offline_checks["reset_info"]["active_rack_id"] == "R-04"
    assert outcome.offline_checks["reset_info"]["active_box_color"] == "red"
    assert outcome.offline_checks["reset_info"]["active_approach_side"] == "east"
    assert outcome.offline_checks["reset_info"]["active_obstacles_count"] == 2
    assert outcome.offline_checks["avoidance_sensor"] == "head_lidar_livox_mid360"
    assert outcome.offline_checks["lidar_scans_count"] > 100
    assert outcome.offline_checks["avoidance_active_ticks"] > 0
    assert outcome.offline_checks["obstacle_collision_count"] == 0



