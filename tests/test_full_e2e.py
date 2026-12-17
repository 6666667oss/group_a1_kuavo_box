"""M5：真实 Kuavo biped_s45 纯相机视觉 + 纯物理双臂抱运与 gated_weld 兜底全 18 状态端到端测试。"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from experiments.runner import EpisodeConfig, run_episode
from planning.state_machine import TaskState

ROOT = Path(__file__).resolve().parent.parent


def test_full_end_to_end_pure_vision_pure_physics(tmp_path: Path) -> None:
    """在真实 Kuavo 产线场景中跑通固定基准位全 18 状态闭环（严禁真值、未启用 weld 辅助）。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))

    ev_dir = tmp_path / "e2e_fixed"
    ep_cfg = EpisodeConfig(
        trial_id=1,
        seed=0,
        run_set="demo",
        fixed_baseline=True,
        debug_gt=False,
        assistance_mode="none",
        record_video=False,
        evidence_dir=ev_dir,
    )
    outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    rec = outcome.record

    assert outcome.final_state == TaskState.DONE, f"未正常完成 DONE: state={outcome.final_state}, note={rec.note}"
    assert rec.perception == "SUCCESS"
    assert rec.grasp == "SUCCESS"
    assert rec.transport == "SUCCESS"
    assert rec.place == "SUCCESS"
    assert rec.return_home == "SUCCESS"
    assert rec.observation_source == "camera_vision"
    assert rec.assistance == "none"

    checks = outcome.offline_checks
    assert checks["max_lift_height_m"] >= 0.10, f"离架高度不足: {checks}"
    assert checks["place_gt_inside"] is True and checks["place_gt_oob_m"] == 0.0
    assert checks["place_gt_tilt_deg"] < 10.0
    assert checks["return_pos_err_m"] <= 0.05
    assert checks["return_yaw_err_deg"] <= 5.0
    assert len(outcome.perception_errors_m) >= 2
    assert max(outcome.perception_errors_m) <= 0.020

    assert (ev_dir / "events.json").exists()
    assert (ev_dir / "trajectory.csv").exists()
    assert (ev_dir / "frames" / "perceive_box_r0_mask.png").exists()
    assert (ev_dir / "frames" / "perceive_box_r0_meta.json").exists()
    assert (ev_dir / "frames" / "verify_overlay.png").exists()

    payload = json.loads((ev_dir / "events.json").read_text(encoding="utf-8"))
    for prec in payload["perception_records"]:
        if prec["valid"]:
            assert prec["left_grasp_err_m"] is not None
            assert prec["right_grasp_err_m"] is not None


def test_full_end_to_end_gated_weld_lifecycle(tmp_path: Path) -> None:
    """在带偏航偏移工况下验证 gated_weld 辅助先闭合接触启用、落台承重后完整解除的全闭环。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))

    ev_dir = tmp_path / "e2e_gated_weld"
    ep_cfg = EpisodeConfig(
        trial_id=2,
        seed=888,
        run_set="dev",
        fixed_baseline=False,
        debug_gt=False,
        assistance_mode="gated_weld",
        record_video=False,
        evidence_dir=ev_dir,
        custom_offset=(0.0, 0.08, 15.0),
    )
    outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    rec = outcome.record

    assert outcome.final_state == TaskState.DONE, f"gated_weld 闭环未完成: state={outcome.final_state}, note={rec.note}"
    assert rec.perception == "SUCCESS"
    assert rec.grasp == "SUCCESS"
    assert rec.transport == "SUCCESS"
    assert rec.place == "SUCCESS"
    assert rec.return_home == "SUCCESS"
    assert rec.assistance == "gated_weld"
    assert rec.observation_source == "camera_vision"

    checks = outcome.offline_checks
    assert checks["max_lift_height_m"] >= 0.10, f"gated_weld 抬升不足: {checks}"
    assert checks["place_gt_inside"] is True and checks["place_gt_oob_m"] == 0.0
    assert checks["place_gt_tilt_deg"] < 10.0
    assert checks["return_pos_err_m"] <= 0.05

    payload = json.loads((ev_dir / "events.json").read_text(encoding="utf-8"))
    actions = [str(ev["action"]).upper() for ev in payload["assist_events"]]
    assert "ENABLE" in actions and "RELEASE" in actions, f"辅助事件不完整: {payload['assist_events']}"
