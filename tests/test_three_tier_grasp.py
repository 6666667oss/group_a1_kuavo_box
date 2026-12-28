"""三层货架抓取与多面视觉定位综合测试（4 联货架 × 上/中/下三层 + 500 Hz 真物理下蹲 + 零真值泄漏巡检）。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from experiments.runner import EpisodeConfig, _FREEBASE_Q_READY_LOW_14, run_episode
from interfaces import BoxDetection, StandPose
from planning.state_machine import TaskState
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
    """验证 MultiTierRackSearcher 就近巡检全部 4 联货架 × 3 层扫描序列及无遮挡近距复测距离。"""
    scene_cfg, _ = _load_freebase_configs()
    searcher = MultiTierRackSearcher(scene_config=scene_cfg, home_pose=StandPose(0.0, 0.0, 0.0))
    assert len(searcher.viewpoints) == 4
    assert searcher.viewpoints[0].rack_id == "R-01"
    for vp in searcher.viewpoints:
        assert len(vp.gaze_sequence) == 3

    # 遍历完所有 4×3=12 个视角后才标记 exhausted
    steps = 1
    while True:
        _, exhausted = searcher.advance_gaze_or_viewpoint()
        if exhausted:
            break
        steps += 1
    assert steps == 12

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
