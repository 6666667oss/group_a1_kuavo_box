"""三层货架抓取与多面视觉定位综合测试（4 联货架 × 上/中/下三层 + 500 Hz 真物理下蹲 + 零真值泄漏巡检）。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from control.dual_arm_ik import DualArmIK
from control.pregrasp_check import PreGraspChecker, PreGraspCheckResult, points_box_gap
from experiments.runner import EpisodeConfig, _FREEBASE_Q_READY_LOW_14, _freebase_ready_q_for_tier, run_episode
from interfaces import BaseStatus, BoxDetection, GraspFeedback, StandPose
from planning.state_machine import TaskState, TaskStateMachine
from perception.box_detector import BoxDetector, MultiFrameBoxFilter, compute_head_gaze_for_world_point
from perception.camera_utils import compute_intrinsics_from_fovy
from perception.multi_tier_search import (
    MultiTierRackSearcher,
    get_recheck_dist_for_level,
    infer_rack_and_tier_from_detection,
)
from planning.stand_planner import wrap_angle_rad
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent


def _load_freebase_configs():
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    return scene_cfg, ctrl_cfg


def test_four_racks_three_tiers_spawn_and_random_level_coverage() -> None:
    """验证 4 联货架 (R-01~R-04) × 3 层 (low=0.44 / mid=0.82 / high=1.20) 全部可稳定刷新落稳，且随机模式覆盖全部三层。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    env = FactoryEnv(ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        assert env.model is not None
        expected_h = {"low": 0.44, "mid": 0.82, "high": 1.20}
        box_h = float(scene_cfg["blue_box"]["size_m"][2])

        # 验证 4 联货架的 3 层物理层板碰撞体全部存在
        for prefix in ("rack", "rack_2", "rack_3", "rack_4"):
            for suffix in ("lower_shelf", "pick_shelf", "upper_shelf"):
                gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_{suffix}")
                assert gid >= 0, f"缺少物理层板: {prefix}_{suffix}"
                assert int(env.model.geom_contype[gid]) != 0

        # 遍历全部 4 × 3 = 12 组货架×层高组合
        for rack_id in ("R-01", "R-02", "R-03", "R-04"):
            for level, shelf_z in expected_h.items():
                info = env.reset(
                    seed=0,
                    run_set="dev",
                    fixed_baseline=True,
                    rack_id=rack_id,
                    shelf_level=level,
                )
                assert info["settled"], f"{rack_id}/{level} 箱体未静置稳定"
                assert info["active_rack_id"] == rack_id
                assert info["active_shelf_level"] == level
                gt = env.get_ground_truth_for_eval()
                assert abs(float(gt["center_world"][2]) - (shelf_z + 0.5 * box_h)) < 0.015
                assert float(gt["tilt_deg"]) < 2.0

        # 验证随机模式 (fixed_baseline=False) 覆盖全部 3 层
        seen_levels: set[str] = set()
        for seed in range(1, 20):
            info = env.reset(seed=seed, run_set="dev", fixed_baseline=False)
            assert info["settled"]
            seen_levels.add(str(info["active_shelf_level"]))
        assert seen_levels == {"low", "mid", "high"}, f"随机层高未覆盖三层: {seen_levels}"
    finally:
        env.close()


def test_multiface_box_detector_accuracy_across_three_tiers_and_colors() -> None:
    """验证顶面+立面融合检测器在三层 (low/mid/high) × 三色 (blue/red/green) × 多偏航角下的定位精度及多帧滤波。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    env = FactoryEnv(ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    detector = BoxDetector(control_config=ctrl_cfg, scene_config=scene_cfg)
    try:
        assert env.model is not None and env.data is not None
        center_errs_mm: list[float] = []
        yaw_errs_deg: list[float] = []
        colors = ("blue", "red", "green")
        yaws_deg = (0.0, 12.0, -12.0)

        for lv_idx, (level, shelf_z) in enumerate((("low", 0.44), ("mid", 0.82), ("high", 1.20))):
            box_z = shelf_z + 0.5 * float(scene_cfg["blue_box"]["size_m"][2])
            for c_idx, color in enumerate(colors):
                for dyaw in yaws_deg:
                    env.reset(
                        seed=0,
                        run_set="dev",
                        fixed_baseline=True,
                        rack_id="R-01",
                        shelf_level=level,
                        box_color=color,
                    )
                    yaw_rad = math.radians(dyaw)
                    env.data.qpos[env._box_qpos_adr : env._box_qpos_adr + 7] = [
                        1.20,
                        0.0,
                        box_z,
                        math.cos(0.5 * yaw_rad),
                        0.0,
                        0.0,
                        math.sin(0.5 * yaw_rad),
                    ]
                    hy, hp = compute_head_gaze_for_world_point(0.0, 0.0, 0.0, 0.87, [1.20, 0.0, box_z])
                    env.data.qpos[env._head_qpos_adrs[0]] = hy
                    env.data.qpos[env._head_qpos_adrs[1]] = hp
                    mujoco.mj_forward(env.model, env.data)

                    rgb, depth_m, ext = env.get_camera("head_cam")
                    intr = compute_intrinsics_from_fovy(ext["width"], ext["height"], ext["fovy_deg"])
                    det = detector.detect(
                        rgb=rgb,
                        depth_m=depth_m,
                        intrinsics=intr,
                        R_world_cam=ext["R_world_cam"],
                        t_world_cam=ext["t_world_cam"],
                        frame_time_s=0.0,
                        camera_id="head_cam",
                        rack_forward_world=np.array([1.0, 0.0, 0.0]),
                    )
                    gt = env.get_ground_truth_for_eval()
                    assert det.valid, f"{level}/{color}/{dyaw}deg 检测失败: {detector.last_debug_info}"
                    assert det.source == "camera_vision"

                    c_err_mm = float(np.linalg.norm(det.center_world - gt["center_world"])) * 1000.0
                    y_err_deg = abs(math.degrees(wrap_angle_rad(det.yaw_world - gt["yaw_world"])))
                    center_errs_mm.append(c_err_mm)
                    yaw_errs_deg.append(y_err_deg)

                    # 验证纯视觉反推货架与层高完全匹配真值（零真值泄漏）
                    inferred = infer_rack_and_tier_from_detection(det, StandPose(0.0, 0.0, 0.0), scene_cfg)
                    assert inferred.rack_id == "R-01"
                    assert inferred.shelf_level == level
                    assert inferred.requires_squat is (level == "low")

        assert len(center_errs_mm) == 27
        assert float(np.mean(center_errs_mm)) <= 15.0, f"三层均值误差超标: {np.mean(center_errs_mm):.2f} mm"
        assert float(np.max(center_errs_mm)) <= 20.0, f"三层最大误差超标: {np.max(center_errs_mm):.2f} mm"
        assert float(np.max(yaw_errs_deg)) <= 5.0, f"三层偏航最大误差超标: {np.max(yaw_errs_deg):.2f} deg"

        # 验证 MultiFrameBoxFilter 离群剔除与融合精度
        filt = MultiFrameBoxFilter(max_frames=3, outlier_pos_m=0.05)
        for dx in (0.002, -0.002, 0.25):  # 第 3 帧为 25 cm 异常飞点，应被自动剔除
            filt.add(
                BoxDetection(
                    valid=True,
                    center_world=np.array([1.20 + dx, 0.0, 0.53], dtype=np.float64),
                    yaw_world=0.05,
                    box_size=np.array([0.34, 0.24, 0.18], dtype=np.float64),
                    confidence=0.92,
                    source="camera_vision",
                    frame_time_s=0.0,
                    camera_id="head_cam",
                )
            )
        fused = filt.fused()
        assert fused is not None and fused.valid
        assert abs(float(fused.center_world[0]) - 1.20) < 0.005
    finally:
        env.close()


def test_multi_tier_searcher_patrol_plan_and_zero_gt_inference() -> None:
    """先原地扫视，再逐个货架查看（4 联货架 × 3 层）；并验证无遮挡近距复测距离。"""
    scene_cfg, _ = _load_freebase_configs()
    searcher = MultiTierRackSearcher(scene_config=scene_cfg, home_pose=StandPose(0.0, 0.0, 0.0))
    assert searcher.is_scanning() and searcher.viewpoints[0].stand_pose == StandPose(0.0, 0.0, 0.0)
    n_scan = len(searcher.viewpoints[0].gaze_sequence)
    assert 1 <= n_scan <= 4
    patrol = searcher.viewpoints[1:]
    assert len(patrol) == 4 and patrol[0].rack_id == "R-01"
    for vp in patrol:
        assert len(vp.gaze_sequence) == 3

    # 扫视加 4×3=12 个视角都看完后才标记 exhausted
    steps = 1
    while True:
        _, exhausted = searcher.advance_gaze_or_viewpoint()
        if exhausted:
            break
        steps += 1
    assert steps == n_scan + 12
    # 扫视时没看到，先去看得最斜（最容易漏看）的货架
    assert searcher.viewpoints[1].rack_id == "R-03"

    # 近距复测距离按低/中/高逐级递增无遮挡余量
    assert get_recheck_dist_for_level("low") > get_recheck_dist_for_level("mid") > get_recheck_dist_for_level("high")

    # 验证东侧接近反推 facing_yaw == pi
    det_east = BoxDetection(
        valid=True,
        center_world=np.array([1.20, -1.20, 1.29], dtype=np.float64),
        yaw_world=math.pi,
        box_size=np.array([0.34, 0.24, 0.18], dtype=np.float64),
        confidence=0.95,
        source="camera_vision",
        frame_time_s=0.0,
        camera_id="head_cam",
    )
    inf_e = infer_rack_and_tier_from_detection(det_east, StandPose(2.40, -1.20, math.pi), scene_cfg)
    assert inf_e.rack_id == "R-04"
    assert inf_e.approach_side == "east"
    assert abs(inf_e.rack_facing_yaw - math.pi) < 1e-6
    assert inf_e.shelf_level == "high"


@pytest.mark.parametrize("pose", [(0.0, 0.0, 0.0), (-2.3, 1.3, 2.4), (2.4, -0.6, 0.0), (4.3, -2.5, 1.0), (2.2, 1.8, -1.6)])
def test_scan_from_start_covers_every_rack(pose) -> None:
    """不论起点朝哪：转身加转头后，每个货架的每一层都落在某一眼的画面里。"""
    scene_cfg, _ = _load_freebase_configs()
    home = StandPose(*pose)
    view = MultiTierRackSearcher(scene_config=scene_cfg, home_pose=home).viewpoints[0]
    assert (view.stand_pose.x, view.stand_pose.y) == (home.x, home.y)
    cam = np.array([home.x + 0.11 * math.cos(view.stand_pose.yaw), home.y + 0.11 * math.sin(view.stand_pose.yaw), 1.62])
    for rack in scene_cfg["pick_racks"]:
        for z in (0.53, 0.91, 1.29):
            dx, dy, dz = np.array([rack["position_world"][0], rack["position_world"][1], z]) - cam
            bearing = math.atan2(dy, dx) - view.stand_pose.yaw
            down = math.atan2(-dz, math.hypot(dx, dy))
            assert any(
                abs(math.remainder(bearing - yaw, 2 * math.pi)) < math.radians(34)
                and abs(down - pitch - math.radians(32)) < math.radians(29)
                for yaw, pitch in view.gaze_sequence
            ), (rack["id"], z)


def test_searcher_goes_straight_to_seen_rack_then_only_swaps_side() -> None:
    scene_cfg, _ = _load_freebase_configs()
    searcher = MultiTierRackSearcher(scene_config=scene_cfg, home_pose=StandPose(0.0, 0.0, 0.0))
    searcher.go_to_rack("R-02", 0.0, 0.53)
    vp = searcher.current_viewpoint()
    assert vp.rack_id == "R-02" and vp.approach_side == "west" and not searcher.is_scanning()
    assert vp.gaze_sequence[0][1] == max(g[1] for g in vp.gaze_sequence)  # 箱子在下层，先低头看下层
    # 这一侧走不过去：换到同一货架的另一侧，而不是去看别的货架；两侧都试过就不再换
    assert searcher.give_way(0.0)
    assert (searcher.current_viewpoint().rack_id, searcher.current_viewpoint().approach_side) == ("R-02", "east")
    assert not searcher.give_way(math.pi)


def test_freebase_squat_controller_500hz_squat_standup_and_rl_handoff() -> None:
    """验证 500 Hz 真物理双足下蹲控制器：平滑深蹲 (>=0.15 m) -> 持稳 -> 平滑起身 -> 无扰切回 AMP-RL 站立。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    env = FactoryEnv(ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True, shelf_level="low")
        h0 = float(env.get_robot_state()["base_height_m"])
        min_h = h0
        max_tilt = 0.0

        # 1. 1.2 s 平滑下蹲至 0.165 m
        for i in range(120):
            s = (i + 1) / 120.0
            s_q = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
            env.step_freebase_control(
                0.0, 0.0, 0.0, 1.0, (0.0, 0.2), _FREEBASE_Q_READY_LOW_14,
                squat_depth_m=0.165 * s_q,
            )
            rs = env.get_robot_state()
            min_h = min(min_h, float(rs["base_height_m"]))
            max_tilt = max(max_tilt, float(rs["base_tilt_deg"]))

        # 2. 0.5 s 持稳（带 1 kg 额外负载前馈）
        for _ in range(50):
            env.step_freebase_control(
                0.0, 0.0, 0.0, 1.0, (0.0, 0.2), _FREEBASE_Q_READY_LOW_14,
                squat_depth_m=0.165, extra_load_mass_kg=1.0,
            )
            rs = env.get_robot_state()
            min_h = min(min_h, float(rs["base_height_m"]))
            max_tilt = max(max_tilt, float(rs["base_tilt_deg"]))

        # 3. 1.2 s 平滑起身至 0.0 m
        for i in range(120):
            s = (i + 1) / 120.0
            s_q = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
            env.step_freebase_control(
                0.0, 0.0, 0.0, 1.0, (0.0, 0.2), _FREEBASE_Q_READY_LOW_14,
                squat_depth_m=0.165 * (1.0 - s_q), extra_load_mass_kg=1.0,
            )
            rs = env.get_robot_state()
            max_tilt = max(max_tilt, float(rs["base_tilt_deg"]))

        # 4. 切回 AMP-RL 站立保持 0.8 s（无倾倒、高度恢复）
        for _ in range(80):
            env.step_freebase_control(0.0, 0.0, 0.0, 1.0, (0.0, 0.0), _FREEBASE_Q_READY_LOW_14)
            rs = env.get_robot_state()
            max_tilt = max(max_tilt, float(rs["base_tilt_deg"]))

        h_end = float(env.get_robot_state()["base_height_m"])
        assert (h0 - min_h) >= 0.145, f"实际下蹲深度不足: {h0 - min_h:.3f} m"
        assert max_tilt < 12.0, f"下蹲起身过程机身倾角过大: {max_tilt:.2f} deg"
        assert h_end >= 0.82, f"切回 AMP-RL 后未能站稳恢复高度: {h_end:.3f} m"
    finally:
        env.close()


@pytest.mark.parametrize("shelf_level", ["low", "mid", "high"])
def test_freebase_e2e_three_tiers_pure_vision_pure_physics(shelf_level: str) -> None:
    """全真物理 500 Hz + 纯相机视觉（零真值泄漏）端到端闭环：验证下/中/上全部三层完赛 DONE。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    ep_cfg = EpisodeConfig(
        trial_id={"low": 701, "mid": 702, "high": 703}[shelf_level],
        seed=0,
        run_set="demo",
        fixed_baseline=True,
        debug_gt=False,
        assistance_mode="none",
        physics_mode="freebase",
        rack_id="R-01",
        shelf_level=shelf_level,
        goal_id="ST-01",
    )
    out = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    rec = out.record
    ck = out.offline_checks

    assert out.final_state == TaskState.DONE, f"tier={shelf_level} 未完赛: {rec.note}"
    assert rec.perception == "SUCCESS"
    assert rec.grasp == "SUCCESS"
    assert rec.transport == "SUCCESS"
    assert rec.place == "SUCCESS"
    assert rec.return_home == "SUCCESS"
    assert rec.observation_source == "camera_vision"
    assert rec.assistance == "none"

    assert ck["inferred_rack_id"] == "R-01"
    assert ck["inferred_shelf_level"] == shelf_level
    assert ck["used_squat"] is (shelf_level == "low")
    if shelf_level == "low":
        assert float(ck["max_squat_depth_m"]) >= 0.15
    assert float(ck["max_lift_height_m"]) >= 0.080
    assert ck["place_gt_inside"] is True
    assert float(ck["place_gt_oob_m"]) == 0.0
    assert float(ck["place_gt_tilt_deg"]) < 5.0
    assert len(out.perception_errors_m) >= 2
    assert max(out.perception_errors_m) <= 0.020


def test_freebase_e2e_autonomous_multi_rack_patrol_without_gt() -> None:
    """验证未知货架 (R-02 绿箱) 纯视觉自主巡检（从 R-01 巡检发现 R-02）全闭环 DONE。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    ep_cfg = EpisodeConfig(
        trial_id=704,
        seed=0,
        run_set="demo",
        fixed_baseline=True,
        debug_gt=False,
        assistance_mode="none",
        physics_mode="freebase",
        rack_id="R-02",
        shelf_level="mid",
        box_color="green",
        goal_id="ST-01",
    )
    out = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    ck = out.offline_checks

    assert out.final_state == TaskState.DONE, f"跨货架巡检未完赛: {out.record.note}"
    assert out.record.observation_source == "camera_vision"
    assert ck["inferred_rack_id"] == "R-02"
    assert ck["inferred_shelf_level"] == "mid"
    assert ck["place_gt_inside"] is True and float(ck["place_gt_oob_m"]) == 0.0


_HIGH_GRASP_STATES = ("PRE_GRASP", "GRASP_CLOSE", "LIFT_BOX", "CLEAR_RACK")


def _assert_high_tier_clean_done(out) -> None:
    """上层抓取通过标准：从预抱到离架手臂全程不碰货架（500 Hz 锁存），且全流程 DONE、箱体入框。"""
    ck = out.offline_checks
    assert out.final_state == TaskState.DONE, f"未完赛: {out.record.note}"
    assert ck["inferred_shelf_level"] == "high"
    assert ck["place_gt_inside"] is True
    hits = {k: v for k, v in ck["arm_rack_contact_max_n"].items() if k in _HIGH_GRASP_STATES}
    assert hits == {}, f"抓取阶段手臂碰到货架 (N): {hits}"
    assert ck["lift_end_ik_error_mm"] is not None and float(ck["lift_end_ik_error_mm"]) <= 30.0


@pytest.mark.parametrize(
    "offset",
    [(0.0, 0.0, 10.0), (0.0, 0.0, -10.0), (0.025, -0.075, 12.0), (-0.025, 0.075, -12.0)],
    ids=["yaw_pos", "yaw_neg", "shift_yaw_pos", "shift_yaw_neg"],
)
def test_freebase_e2e_high_tier_with_yaw_and_lateral_offsets(offset) -> None:
    """回归：上层箱体正/负转角及横移+转角组合下，前臂不碰层板并完成全流程。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    ep_cfg = EpisodeConfig(
        seed=0,
        run_set="demo",
        custom_offset=offset,
        assistance_mode="none",
        physics_mode="freebase",
        rack_id="R-01",
        shelf_level="high",
        box_color="red",
        start_id="S-01",
        goal_id="ST-01",
        num_obstacles=0,
    )
    _assert_high_tier_clean_done(
        run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    )


def test_freebase_e2e_high_tier_seed_13239_regression() -> None:
    """回归：seed=13239（上层红箱 + 横移转角 + 3 障碍 + 动态行人）曾在 CLEAR_RACK 掉箱。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    ep_cfg = EpisodeConfig(
        seed=13239,
        run_set="demo",
        assistance_mode="none",
        physics_mode="freebase",
        randomize_start=True,
        randomize_goal=True,
        dynamic_pedestrian=True,
    )
    out = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    assert out.offline_checks["reset_info"]["active_shelf_level"] == "high"
    _assert_high_tier_clean_done(out)


def test_points_box_gap_matches_analytic_values() -> None:
    """采样点-长方体间隙：外侧、棱边与穿透三种情形与解析值一致。"""
    pts = np.array([[0.0, 0.0, 0.10], [0.23, 0.0, 0.05], [0.0, 0.0, 0.03]])
    gaps = points_box_gap(pts, np.full(3, 0.04), np.zeros(3), np.eye(3), np.array([0.2, 0.5, 0.01]))
    assert gaps == pytest.approx([0.05, 0.01, -0.02], abs=1e-9)


_TIER_BOX_Z = {"low": 0.53, "mid": 0.91, "high": 1.29}


def _box_detection(tier: str = "high", yaw_rad: float = 0.0) -> BoxDetection:
    return BoxDetection(
        valid=True,
        center_world=np.array([1.20, 0.0, _TIER_BOX_Z[tier]]),
        yaw_world=yaw_rad,
        box_size=np.array([0.34, 0.24, 0.18]),
        confidence=0.95,
        source="camera_vision",
        frame_time_s=0.0,
        camera_id="head_cam",
    )


@pytest.mark.parametrize("tier", ["low", "mid", "high"])
def test_pre_grasp_checker_flags_too_close_and_too_far_stands(tier: str) -> None:
    """抓取前预演（三层共用）：标称站距通过；站得过近/过远时判不合格，并给出方向正确的站距修正。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    env = FactoryEnv(ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="dev", fixed_baseline=True, rack_id="R-01", shelf_level=tier, num_obstacles=0)
        gen = TaskStateMachine(control_config=ctrl_cfg, formal_mode=True, scene_config=scene_cfg).grasp_generator
        prof = gen.tier_profiles[tier]
        rm = scene_cfg["robot_model"]
        ik = DualArmIK(control_config=ctrl_cfg, left_joint_names=rm["left_arm_joints"], right_joint_names=rm["right_arm_joints"])
        checker = PreGraspChecker(
            env.model,
            ik,
            env._base_free_qpos_adr,
            env._left_leg_qpos_adrs + env._right_leg_qpos_adrs,
            **ctrl_cfg["planning"]["pre_grasp_check"],
        )
        q_ready = _freebase_ready_q_for_tier(tier, gen.tier_profiles)
        for _ in range(100):
            env.step_freebase_control(0.0, 0.0, 0.0, 1.0, external_arm_q_14=q_ready)
        det = _box_detection(tier, math.radians(10.0))
        adr = env._base_free_qpos_adr

        def _check(dist_m: float):
            base = StandPose(1.20 - dist_m, 0.0, 0.0)
            env.data.qpos[adr : adr + 2] = base.x, base.y
            env.data.qpos[adr + 3 : adr + 7] = 1.0, 0.0, 0.0, 0.0
            pre = gen.make_pre_grasp_targets(det)
            close = gen.make_close_targets(det)
            chain = [gen.make_pre_grasp_waypoint(det, pre), pre, close, gen.make_lift_targets(close, base_pose=base)]
            qpos_before = env.data.qpos.copy()
            res = checker.evaluate(env.data, chain, q_ready[:7], q_ready[7:], squat_depth_m=prof["squat_depth_m"])
            assert np.array_equal(qpos_before, env.data.qpos), "预演不得改动仿真状态"
            return res

        stand = 0.5 * sum(prof["stand_dist_range_m"])
        nominal, near, far = _check(stand), _check(0.28), _check(stand + 0.20)
        assert nominal.ok, nominal
        assert (not near.ok) and near.blocking and near.stand_dist_correction_m > 0.0, near
        assert (not far.ok) and far.blocking and far.stand_dist_correction_m < 0.0, far
    finally:
        env.close()


def _fsm_at_recheck(scene_cfg, ctrl_cfg, check):
    fsm = TaskStateMachine(control_config=ctrl_cfg, formal_mode=True, scene_config=scene_cfg)
    fsm.pre_grasp_check = check
    fsm.step(0.0)
    fsm.step(0.1, detection=_box_detection())
    return fsm


def _drive_to_recheck(fsm, now_s: float) -> StandPose:
    fsm.step(now_s)
    stand = fsm.get_command().base_target
    fsm.step(now_s + 0.1, base_status=BaseStatus(True, False, stand, 0.0, 0.0))
    assert fsm.state == TaskState.RECHECK
    return stand


def test_fsm_pre_grasp_check_retries_then_blocks_or_proceeds() -> None:
    """预演不合格先调整站距重新靠架；次数用尽后，预测会碰撞则停机，仅余量偏小则继续抓取。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    det = _box_detection()
    for blocking, final_state in ((True, TaskState.FAIL_SAFE), (False, TaskState.PRE_GRASP)):
        bad = PreGraspCheckResult(False, 0.004, 0.0, 0.03, "间隙不足", blocking)
        fsm = _fsm_at_recheck(scene_cfg, ctrl_cfg, lambda chain: bad)
        t, stands = 1.0, []
        for _ in range(fsm.max_pre_grasp_retries):
            stands.append(_drive_to_recheck(fsm, t))
            assert fsm.step(t + 0.2, detection=det) == TaskState.PLAN_STAND
            t += 1.0
        stands.append(_drive_to_recheck(fsm, t))
        assert fsm.step(t + 0.2, detection=det) == final_state
        # 每次重试都按修正量站得更远
        assert np.allclose(np.diff([s.x for s in stands]), -0.03, atol=1e-6)
        fsm.reset(0.0)
        assert fsm.stand_planner.stand_dist_correction_m == 0.0


@pytest.mark.parametrize("ik_error_m, expected", [(0.005, TaskState.CLEAR_RACK), (0.063, TaskState.FAIL_SAFE)])
def test_fsm_blocks_clear_rack_when_lift_ik_error_is_large(ik_error_m: float, expected: TaskState) -> None:
    """抬箱结束时手臂 IK 误差过大（旧版 63 mm 仍放行后掉箱）不得进入离架。"""
    scene_cfg, ctrl_cfg = _load_freebase_configs()
    fsm = _fsm_at_recheck(scene_cfg, ctrl_cfg, None)
    _drive_to_recheck(fsm, 1.0)
    assert fsm.step(1.2, detection=_box_detection()) == TaskState.PRE_GRASP

    def _fb(err: float = 0.0) -> GraspFeedback:
        return GraspFeedback(True, True, True, True, False, True, err, 0.0, extra={"box_lift_height_m": 0.12})

    assert fsm.step(2.0, grasp_feedback=_fb()) == TaskState.GRASP_CLOSE
    assert fsm.step(3.0, grasp_feedback=_fb()) == TaskState.LIFT_BOX
    assert fsm.step(4.0, grasp_feedback=_fb(ik_error_m)) == expected
