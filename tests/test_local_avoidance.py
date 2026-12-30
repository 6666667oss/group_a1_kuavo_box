"""局部 MPPI 避障模块（移植自 RoboCup opl_dynamic_avoidance v2.1.0 核心底座）单元测试与自由浮动双足端到端测试。"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from control import robot_outline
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
    assert checks["collision_substeps"] == 0, f"500Hz 子步发生真实物理接触: {checks}"
    assert abs(checks["transport_net_yaw_deg"]) < 180.0, f"静态转运出现大角度绕圈: {checks['transport_net_yaw_deg']}"
    assert abs(checks["return_net_yaw_deg"]) < 180.0, f"静态返程出现大角度绕圈: {checks['return_net_yaw_deg']}"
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
    assert checks["collision_substeps"] == 0, f"500Hz 子步发生真实物理接触: {checks}"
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

    # 1. 西通道 (S-02) 到输送线东端工位 (ST-02)：必须经南横向通道 (y∈[-3.3, -2.0]) 绕过中央料架排且不穿南侧输送线
    wps = planner.plan_path(
        start=StandPose(-1.60, 2.00, 0.0),
        goal=StandPose(4.16, -3.28, -0.5 * math.pi),
        carrying=True,
        pre_dock_dist_m=0.65,
    )
    assert len(wps) >= 3, f"跨通道路径应包含南通道拐点与台前预对准点，实际: {wps}"
    assert any(wp.y < -1.85 for wp in wps[:-2]), f"未绕行南横向通道: {wps}"
    assert all(wp.y > -3.55 for wp in wps), f"路径误入南侧输送线禁区: {wps}"
    # 先到桌前预对准点，再沿 -Y 直线进位，终点与 ST-01 的站位同高。
    assert math.hypot(wps[-2].x - 4.16, wps[-2].y + 2.63) < 1e-6
    assert math.hypot(wps[-1].x - 4.16, wps[-1].y + 3.28) < 1e-6
    assert math.isclose(wps[-1].yaw, -0.5 * math.pi, abs_tol=1e-6)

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
    assert outcome.offline_checks["collision_substeps"] == 0


def test_legacy_two_circle_clearance_unchanged() -> None:
    """验证历史双圆代理净空契约（0.26 m）保持兼容，同时内部安全净空取自统一外形表。"""
    la = LocalMPPIAvoidance()
    assert math.isclose(la.cfg.torso_radius_m, 0.25, abs_tol=1e-9)
    assert math.isclose(la.cfg.box_forward_offset_m, 0.34, abs_tol=1e-9)
    assert math.isclose(la.cfg.box_radius_m, 0.24, abs_tol=1e-9)

    pose = StandPose(x=0.0, y=0.0, yaw=0.0)
    obs = [CircleObstacle(x=0.65, y=0.0, radius=0.14, is_dynamic=False)]
    assert math.isclose(la.current_min_clearance(pose, obs, carrying=False), 0.26, abs_tol=1e-6)
    safe_empty = la.current_safety_clearance(pose, obs, carrying=False, arm_raised=False)
    assert math.isclose(safe_empty, 0.65 - 0.14 - robot_outline.reach_table("empty", 0.96)[0], abs_tol=1e-6)
    safe_carry = la.current_safety_clearance(pose, obs, carrying=True)
    assert math.isclose(safe_carry, 0.65 - 0.14 - robot_outline.reach_table("carrying", 0.96)[0], abs_tol=1e-6)


def test_corridor_collision_latched_at_500hz() -> None:
    """验证 FactoryEnv 在 500 Hz 物理子步锁存走廊障碍接触，不遗漏 10 ms 周期内的瞬态碰障。"""
    from scene.env import FactoryEnv

    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(xml_path=ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        stats0 = env.get_corridor_collision_stats()
        assert stats0["collision_substeps"] == 0 and stats0["collision_events"] == 0
        env.set_corridor_obstacle_pose(0.0, 0.0, 0.0)
        env.step_freebase_control(0.0, 0.0, 0.0, 1.0)
        stats1 = env.get_corridor_collision_stats()
        assert env.has_corridor_obstacle_collision(latched=True) is True
        assert stats1["collision_substeps"] == 5
        assert stats1["collision_events"] >= 1
        assert stats1["first_contact_time_s"] is not None
        assert len(stats1["contact_geom_pairs"]) >= 1
    finally:
        env.close()


def test_arm_fade_sweep_detects_forearm_collision() -> None:
    """复现离线正运动学反例：在 (-0.10, -0.63, -90deg) 处垂臂必撞静态柱，扫掠预检查必须拦截。"""
    from control.local_mppi_avoidance import ArmSweepChecker
    from experiments.runner import _FREEBASE_Q_RETREAT_14
    from scene.env import FactoryEnv

    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(xml_path=ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        assert env.model is not None and env.data is not None
        rm = scene_cfg["robot_model"]
        checker = ArmSweepChecker(
            model=env.model,
            left_arm_joints=rm["left_arm_joints"],
            right_arm_joints=rm["right_arm_joints"],
            arm_geom_names=tuple(rm["left_palm_geoms"]) + tuple(rm["right_palm_geoms"]),
        )
        obs = [CircleObstacle(x=0.44, y=-0.52, radius=0.14, is_dynamic=False)]
        bad = checker.check_arm_fade_trajectory(
            base_pose=StandPose(-0.10, -0.63, -0.5 * math.pi),
            base_z=0.87,
            q_arm_start_14=_FREEBASE_Q_RETREAT_14,
            obstacles=obs,
            base_qpos_template=env.data.qpos,
        )
        assert bad.safe is False
        assert bad.raw_min_clearance_m < 0.02

        good = checker.check_arm_fade_trajectory(
            base_pose=StandPose(-0.25, -0.76, -0.5 * math.pi),
            base_z=0.87,
            q_arm_start_14=_FREEBASE_Q_RETREAT_14,
            obstacles=obs,
            base_qpos_template=env.data.qpos,
        )
        assert good.safe is True
        assert good.conservative_clearance_m >= 0.05
    finally:
        env.close()


def test_arm_fade_repositions_before_lowering() -> None:
    """验证当退台位置垂臂扫掠不安全时，搜索器能找到避开工作台且满足垂臂净空的安全微移站位。"""
    from control.local_mppi_avoidance import ArmSweepChecker
    from experiments.runner import _FREEBASE_Q_RETREAT_14
    from scene.env import FactoryEnv

    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(xml_path=ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        assert env.model is not None and env.data is not None
        rm = scene_cfg["robot_model"]
        checker = ArmSweepChecker(
            model=env.model,
            left_arm_joints=rm["left_arm_joints"],
            right_arm_joints=rm["right_arm_joints"],
            arm_geom_names=tuple(rm["left_palm_geoms"]) + tuple(rm["right_palm_geoms"]),
        )
        obs = [CircleObstacle(x=0.44, y=-0.52, radius=0.14, is_dynamic=False)]
        rects = [
            StaticRectObstacle(1.20, 0.0, 0.25, 0.50, name="rack"),
            StaticRectObstacle(0.0, -1.50, 0.45, 0.30, name="workbench"),
        ]
        safe_pose = checker.find_safe_arm_fade_pose(
            base_pose=StandPose(0.088, -0.768, -0.5 * math.pi),
            base_z=0.87,
            q_arm_start_14=_FREEBASE_Q_RETREAT_14,
            obstacles=obs,
            static_rects=rects,
            base_qpos_template=env.data.qpos,
        )
        assert safe_pose is not None
        assert safe_pose.x < 0.0, f"应向 -x 开阔侧微移避开静态柱，实际 safe_pose={safe_pose}"
        recheck = checker.check_arm_fade_trajectory(
            base_pose=safe_pose,
            base_z=0.87,
            q_arm_start_14=_FREEBASE_Q_RETREAT_14,
            obstacles=obs,
            base_qpos_template=env.data.qpos,
        )
        assert recheck.safe is True
    finally:
        env.close()


def test_formal_feedback_excludes_box_ground_truth() -> None:
    """验证正式在线 GraspFeedback 不再携带 box_world_pos 真值字段，且 get_robot_state 提供 head_qd。"""
    from control.grasp_controller import GraspController
    from scene.env import FactoryEnv

    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(xml_path=ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        assert env.model is not None and env.data is not None
        rstate = env.get_robot_state()
        assert "head_qd" in rstate and len(rstate["head_qd"]) == 2

        rm = scene_cfg["robot_model"]
        gc = GraspController(control_config=ctrl_cfg)
        fb = gc.update_feedback(
            model=env.model,
            data=env.data,
            now_s=0.0,
            targets_reached=False,
            ik_converged=True,
            left_tracking_error_m=0.0,
            right_tracking_error_m=0.0,
            left_hand_geoms=rm["left_palm_geoms"],
            right_hand_geoms=rm["right_palm_geoms"],
            box_geoms=rm["box_geoms"],
            workbench_geoms=rm["workbench_geoms"],
            rack_box_init_z_m=None,
        )
        assert "box_world_pos" not in fb.extra
        assert "box_lift_height_m" not in fb.extra
    finally:
        env.close()


def test_no_normal_command_when_all_rollouts_infeasible() -> None:
    """验证所有候选轨迹均不满足硬可行性时，绝不输出普通运动模式（必须走 CONTACT_STOP / RECOVERY / FAIL_SAFE）。"""
    la = LocalMPPIAvoidance()
    la.reset()
    pose = StandPose(0.0, 0.0, 0.0)
    target = StandPose(1.5, 0.0, 0.0)
    trapped_obs = [
        CircleObstacle(0.45, 0.0, 0.20, is_dynamic=False, name="front"),
        CircleObstacle(-0.45, 0.0, 0.20, is_dynamic=False, name="back"),
        CircleObstacle(0.0, 0.45, 0.20, is_dynamic=False, name="left"),
        CircleObstacle(0.0, -0.45, 0.20, is_dynamic=False, name="right"),
    ]
    dec = la.compute_avoidance_cmd(pose, target, trapped_obs, sim_time_s=0.0, carrying=False, tick_index=0)
    assert dec.feasible_count == 0
    assert dec.mode not in ("MPPI_CLEAR", "MPPI_DETOUR", "MPPI_YIELD")
    assert dec.mode == "FAIL_SAFE"
    assert dec.force_stop is True
    assert dec.v_des == 0.0 and dec.vy_des == 0.0 and dec.wz_des == 0.0


def test_fused_command_rechecked_for_collision() -> None:
    """验证同伦融合与融合后动力学复核不会把左右绕行平均成直撞正前方障碍的指令。"""
    la = LocalMPPIAvoidance()
    la.reset()
    pose = StandPose(0.0, 0.0, 0.0)
    target = StandPose(1.4, 0.0, 0.0)
    obs = [CircleObstacle(0.65, 0.0, 0.16, is_dynamic=False, name="center_pillar")]
    dec = la.compute_avoidance_cmd(pose, target, obs, sim_time_s=0.0, carrying=False, tick_index=0)
    assert dec.active is True
    assert dec.mode in ("MPPI_DETOUR", "MPPI_CLEAR")
    u_seq = la._warm_u
    assert u_seq is not None
    px_s, py_s, yw_s, t_s, _, _, _ = la._rollout_trajectories(pose, u_seq[None, :, :], carrying=False)
    feas, min_gap, _, _, _ = la._evaluate_trajectories_safety(
        pose, px_s, py_s, yw_s, t_s, obs, carrying=False, arm_raised=False, obs_eff_dyn={"center_pillar": False}
    )
    assert bool(feas[0]) is True
    assert float(min_gap[0]) >= la.cfg.static_hard_margin_m - 1e-6


def test_dynamic_obstacle_stopping_preserves_safety() -> None:
    """验证动态障碍到达终点速度归零后不瞬间丢失停让锁存，且继续按硬可行性防线阻断碰撞。"""
    la = LocalMPPIAvoidance()
    la.reset()
    pose = StandPose(0.0, 0.0, -0.5 * math.pi)
    target = StandPose(0.0, -1.0, -0.5 * math.pi)
    obs_mov = [CircleObstacle(-0.20, -0.45, 0.14, vx=0.28, vy=0.0, is_dynamic=True, name="worker")]
    d1 = la.compute_avoidance_cmd(pose, target, obs_mov, sim_time_s=1.00, carrying=True, tick_index=100)
    assert d1.mode == "CONTACT_STOP" and d1.force_stop is True

    obs_stopped = [CircleObstacle(0.0, -0.45, 0.14, vx=0.0, vy=0.0, is_dynamic=False, name="worker")]
    d2 = la.compute_avoidance_cmd(pose, target, obs_stopped, sim_time_s=1.05, carrying=True, tick_index=105)
    assert d2.mode == "CONTACT_STOP" and d2.force_stop is True, "动态障碍刚停下不得瞬间丢弃停让锁存"


def test_safe_yield_pose_before_crossing() -> None:
    """验证 7.5 s 横穿预测在进入危险扫掠带前即择优停让，且当前站位不安全时主动移入安全候车区。"""
    rects = [
        StaticRectObstacle(1.20, 0.0, 0.25, 0.50, name="rack"),
        StaticRectObstacle(0.0, -1.75, 0.45, 0.30, name="workbench"),
    ]
    la = LocalMPPIAvoidance(static_rects=rects)
    la.reset()
    dec_tr = la.compute_avoidance_cmd(
        pose=StandPose(0.40, 0.0, 0.0),
        target=StandPose(0.0, -0.98, -0.5 * math.pi),
        obstacles=[CircleObstacle(-0.25, -0.70, 0.14, vx=0.28, vy=0.0, is_dynamic=True, name="worker")],
        sim_time_s=14.0,
        carrying=True,
        tick_index=1400,
    )
    assert dec_tr.mode == "CONTACT_STOP" and dec_tr.force_stop is True

    la.reset()
    dec_ret = la.compute_avoidance_cmd(
        pose=StandPose(0.0, -0.73, -0.5 * math.pi),
        target=StandPose(0.0, 0.0, 0.0),
        obstacles=[CircleObstacle(0.85, -0.26, 0.14, vx=-0.28, vy=0.0, is_dynamic=True, name="worker")],
        sim_time_s=38.0,
        carrying=False,
        tick_index=3800,
    )
    assert dec_ret.active is True
    assert dec_ret.mode != "CONTACT_STOP", "不安全候车位不得锁死原地停车"
    assert dec_ret.best_traj_xy and dec_ret.best_traj_xy[-1][1] < -0.82, (
        f"应主动避入工作台前安全口袋 (y < -0.82 m)，实际 traj_end={dec_ret.best_traj_xy[-1] if dec_ret.best_traj_xy else None}"
    )


def test_near_dock_does_not_disable_safety() -> None:
    """验证距最终目标 < 0.30 m 泊入期内若障碍逼近，100 Hz 安全监控不关闭并保持避障保护。"""
    la = LocalMPPIAvoidance()
    la.reset()
    pose = StandPose(0.0, -0.85, -0.5 * math.pi)
    target = StandPose(0.0, -0.98, -0.5 * math.pi)
    obs_close = [CircleObstacle(0.0, -0.45, 0.14, vx=0.0, vy=-0.20, is_dynamic=True, name="intruder")]
    dec = la.compute_avoidance_cmd(pose, target, obs_close, sim_time_s=10.0, carrying=False, tick_index=1000)
    assert dec.active is True
    assert dec.mode != "PASSTHROUGH"


def test_cached_decision_refreshes_clearance() -> None:
    """验证 40 ms 规划周期内的缓存控制步仍按 100 Hz 实时刷新代理净空与内部安全净空，绝不返回过期值。"""
    la = LocalMPPIAvoidance()
    la.reset()
    pose = StandPose(0.0, 0.0, 0.0)
    target = StandPose(1.5, 0.0, 0.0)
    d0 = la.compute_avoidance_cmd(
        pose, target, [CircleObstacle(0.80, 0.60, 0.14, is_dynamic=False, name="p")],
        sim_time_s=1.00, carrying=False, tick_index=100,
    )
    assert d0.replan_executed is True
    d1 = la.compute_avoidance_cmd(
        pose, target, [CircleObstacle(0.82, 0.60, 0.14, is_dynamic=False, name="p")],
        sim_time_s=1.01, carrying=False, tick_index=101,
    )
    assert d1.replan_executed is False
    expected_gap = math.hypot(0.82, 0.60) - (0.14 + 0.25)
    expected_safe = float(robot_outline.gap_to_circle(0.0, 0.0, 0.0, 0.82, 0.60, 0.14, "empty", 0.96))
    assert math.isclose(d1.min_clearance_m, expected_gap, abs_tol=1e-6)
    assert math.isclose(d1.safety_clearance_m, expected_safe, abs_tol=1e-6)
    assert d1.min_clearance_m != d0.min_clearance_m


def test_integer_mppi_schedule() -> None:
    """验证 MPPI 按 40 ms（4 个 10 ms 整数 tick）严格定频求解，消除浮点时间比较抖动。"""
    la = LocalMPPIAvoidance()
    la.reset()
    pose = StandPose(0.0, 0.0, 0.0)
    target = StandPose(1.5, 0.0, 0.0)
    obs = [CircleObstacle(0.85, 0.65, 0.14, is_dynamic=False, name="p")]
    replan_ticks = []
    for k in range(12):
        dec = la.compute_avoidance_cmd(pose, target, obs, sim_time_s=k * 0.01, carrying=False, tick_index=k)
        if dec.replan_executed:
            replan_ticks.append(k)
    assert replan_ticks == [0, 4, 8], f"应严格按 4 tick 整数周期重规划，实际={replan_ticks}"


def test_detour_avoids_long_rotation() -> None:
    """验证持箱静态绕障离架先受控倒退清障（BACK_CLEAR），拉开安全半径后沿短角顺时针转至 -90°（消除 270° 绕圈）。"""
    rects = [
        StaticRectObstacle(1.20, 0.0, 0.25, 0.50, name="rack"),
        StaticRectObstacle(0.0, -1.50, 0.45, 0.30, name="workbench"),
    ]
    la = LocalMPPIAvoidance(static_rects=rects)
    la.reset()
    target = StandPose(0.0, -0.98, -0.5 * math.pi)
    obs = [CircleObstacle(0.44, -0.52, 0.14, is_dynamic=False, name="pillar")]

    d_back = la.compute_avoidance_cmd(StandPose(0.40, 0.0, 0.0), target, obs, sim_time_s=14.0, carrying=True, tick_index=1400)
    assert d_back.mode == "MPPI_DETOUR"
    assert d_back.v_des < -0.02, f"离架受阻时应先倒退建立转身空间，实际 dec={d_back}"
    assert d_back.wz_des <= 0.15, f"不应逆时针大角度甩头掉头，实际 wz={d_back.wz_des}"

    d_turn = la.compute_avoidance_cmd(StandPose(-0.25, 0.05, 0.0), target, obs, sim_time_s=16.0, carrying=True, tick_index=1600)
    assert d_turn.wz_des < -0.10, f"清障后应顺时针短角转向 -90°，实际 wz={d_turn.wz_des}"


def test_empty_return_short_reverse_and_turn() -> None:
    """验证空手返程面对工作台 (-90°) 且起点在身后时优先采用受控倒退 + 短角回正，而非原地 180° 掉头。"""
    rects = [
        StaticRectObstacle(1.20, 0.0, 0.25, 0.50, name="rack"),
        StaticRectObstacle(0.0, -1.50, 0.45, 0.30, name="workbench"),
    ]
    la = LocalMPPIAvoidance(static_rects=rects)
    la.reset()
    obs = [CircleObstacle(0.44, -0.52, 0.14, is_dynamic=False, name="pillar")]
    dec = la.compute_avoidance_cmd(
        pose=StandPose(-0.20, -0.75, -0.5 * math.pi),
        target=StandPose(0.0, 0.0, 0.0),
        obstacles=obs,
        sim_time_s=40.0,
        carrying=False,
        tick_index=4000,
    )
    assert dec.active is True
    assert dec.v_des < -0.04, f"空手返程应优先利用 smart_return 倒退通过走廊，实际 dec={dec}"



