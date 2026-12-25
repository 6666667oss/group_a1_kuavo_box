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
            trail_xy=[(0.0, 0.0), (0.40, 0.0)],
            avoid_mode="MPPI_DETOUR",
            robot_xy=(0.40, 0.0),
        )
        vis_view = env.render_free_view(width=320, height=240, path_vis=vis)
        head_after, _, _ = env.get_camera("head_cam")

        assert vis_view.shape == plain_view.shape
        assert not np.array_equal(vis_view, plain_view), "叠加全局/局部路径后第三人称画面应可见明显变化"
        assert np.array_equal(head_before, head_after), "路径可视化不应干扰 head_cam 视觉输入"
    finally:
        env.close()


def test_legacy_two_circle_clearance_unchanged() -> None:
    """验证历史双圆代理净空契约（0.26 m）保持兼容，同时内部安全包络正确计入空手前臂宽与持箱真实 OBB。"""
    la = LocalMPPIAvoidance()
    assert math.isclose(la.cfg.torso_radius_m, 0.25, abs_tol=1e-9)
    assert math.isclose(la.cfg.box_forward_offset_m, 0.34, abs_tol=1e-9)
    assert math.isclose(la.cfg.box_radius_m, 0.24, abs_tol=1e-9)

    pose = StandPose(x=0.0, y=0.0, yaw=0.0)
    obs = [CircleObstacle(x=0.65, y=0.0, radius=0.14, is_dynamic=False)]
    assert math.isclose(la.current_min_clearance(pose, obs, carrying=False), 0.26, abs_tol=1e-6)
    # 空手自然摆臂内部安全净空应按 0.345 m 计入前臂宽度：0.65 - (0.14 + 0.345) = 0.165 m
    safe_empty = la.current_safety_clearance(pose, obs, carrying=False, arm_raised=False)
    assert math.isclose(safe_empty, 0.165, abs_tol=1e-6)
    # 持箱前方 OBB 中心 0.295 m + 半深 0.14 m = 0.435 m，距 (0.65, r=0.14) 净空 0.075 m
    safe_carry = la.current_safety_clearance(pose, obs, carrying=True)
    assert math.isclose(safe_carry, 0.075, abs_tol=1e-6)


def test_corridor_collision_latched_at_500hz() -> None:
    """验证 FactoryEnv 在 500 Hz 物理子步锁存走廊障碍接触，不遗漏 10 ms 周期内的瞬态碰障。"""
    from scene.env import FactoryEnv

    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(xml_path=ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        # 初始无障碍，统计应全零
        stats0 = env.get_corridor_collision_stats()
        assert stats0["collision_substeps"] == 0 and stats0["collision_events"] == 0
        # 将走廊柱直接放到机器人躯干位置，推进 1 个 10 ms 控制周期（5 个 500 Hz 子步）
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
        # 危险站位 (-0.10, -0.63) 必须被拒绝
        bad = checker.check_arm_fade_trajectory(
            base_pose=StandPose(-0.10, -0.63, -0.5 * math.pi),
            base_z=0.87,
            q_arm_start_14=_FREEBASE_Q_RETREAT_14,
            obstacles=obs,
            base_qpos_template=env.data.qpos,
        )
        assert bad.safe is False
        assert bad.raw_min_clearance_m < 0.02

        # 安全站位 (-0.25, -0.76) 必须通过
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


