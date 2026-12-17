"""M5：环境自定义扰动、正式种子锁定门禁、续跑编号、曲线绘制与 Yhand 统计测试。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from experiments.analyze_results import (
    compute_summary,
    export_report_and_plots,
    load_trial_rows,
    plot_episode_curves,
)
from experiments.analyze_yhand import compute_yhand_summary, export_yhand_report, load_yhand_rows
from experiments.run_batch_trials import TRIAL_CSV_FIELDS, get_next_trial_id, validate_seed_config
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent


def test_env_custom_offset_and_safety_guard() -> None:
    """验证 FactoryEnv.reset(custom_offset=...) 精准落位与超界安全防护。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(ROOT / "scene" / "factory_scene.xml", scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        info = env.reset(seed=7, run_set="dev", custom_offset=(0.025, -0.10, 15.0))
        assert info["pose_is_safe"] is True
        assert info["custom_offset"] == [0.025, -0.10, 15.0]
        rx, ry = scene_cfg["rack"]["position_world"][:2]
        bx, by, _, byaw = info["init_box_pose"]
        assert abs(bx - (rx + 0.025)) < 0.005
        assert abs(by - (ry - 0.10)) < 0.005
        assert abs(byaw - 15.0 * 3.141592653589793 / 180.0) < 0.02

        with pytest.raises(ValueError):
            env.reset(seed=7, run_set="dev", custom_offset=(0.18, 0.0, 0.0))
    finally:
        env.close()


def test_formal_seed_lock_gate_and_rerun_numbering(tmp_path: Path) -> None:
    """验证未锁定正式种子被强制拦截、--allow-unlocked 可放行以及续跑编号连续递增。"""
    formal_cfg = yaml.safe_load((ROOT / "configs" / "eval_seeds.yaml").read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError):
        validate_seed_config(formal_cfg, allow_unlocked=False)

    # 显式预演参数可通过，且 dev 集不触发正式门禁
    validate_seed_config(formal_cfg, allow_unlocked=True)
    dev_cfg = yaml.safe_load((ROOT / "configs" / "dev_seeds.yaml").read_text(encoding="utf-8"))
    validate_seed_config(dev_cfg, allow_unlocked=False)

    csv_path = tmp_path / "rerun_trials.csv"
    assert get_next_trial_id(csv_path, overwrite=False) == 1
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=TRIAL_CSV_FIELDS)
        w.writeheader()
        for tid in (1, 2, 3):
            row = {k: "" for k in TRIAL_CSV_FIELDS}
            row["trial_id"] = str(tid)
            w.writerow(row)
    assert get_next_trial_id(csv_path, overwrite=False) == 4
    assert get_next_trial_id(csv_path, overwrite=True) == 1


def test_analyze_results_and_curve_plotting(tmp_path: Path) -> None:
    """验证表 B.1 汇总（含空分母 N/A、视觉/物理指标聚合）及控制诊断曲线导出。"""
    ev1 = tmp_path / "ev1"
    ev1.mkdir(parents=True)
    (ev1 / "events.json").write_text(
        json.dumps(
            {
                "perception_records": [
                    {
                        "state": "PERCEIVE_BOX",
                        "valid": True,
                        "center_err_m": 0.008,
                        "yaw_err_deg": 0.5,
                        "left_grasp_err_m": 0.009,
                        "right_grasp_err_m": 0.010,
                    },
                    {
                        "state": "RECHECK",
                        "valid": True,
                        "center_err_m": 0.003,
                        "yaw_err_deg": 0.2,
                        "left_grasp_err_m": 0.004,
                        "right_grasp_err_m": 0.004,
                    },
                ],
                "offline_checks": {
                    "max_lift_height_m": 0.135,
                    "place_gt_oob_m": 0.0,
                    "place_gt_tilt_deg": 0.1,
                    "return_pos_err_m": 0.002,
                    "return_yaw_err_deg": 0.1,
                },
            }
        ),
        encoding="utf-8",
    )
    with (ev1 / "trajectory.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "time_s",
                "state",
                "base_x",
                "base_y",
                "base_yaw",
                "left_ik_err_m",
                "right_ik_err_m",
                "left_force_n",
                "right_force_n",
                "gt_box_x",
                "gt_box_y",
                "gt_box_z",
                "gt_box_tilt_deg",
            ]
        )
        w.writerow([0.0, "INIT", 0.0, 0.0, 0.0, 0.001, 0.001, 0.0, 0.0, 1.2, 0.0, 0.91, 0.0])
        w.writerow([1.0, "LIFT_BOX", 0.72, 0.0, 0.0, 0.002, 0.002, 8.5, 8.4, 1.2, 0.0, 1.04, 0.3])

    curve_path = plot_episode_curves(ev1)
    assert curve_path.exists() and curve_path.stat().st_size > 0

    csv_path = tmp_path / "sample_b1.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=TRIAL_CSV_FIELDS)
        w.writeheader()
        w.writerow(
            {
                "trial_id": "1",
                "seed": "101",
                "init_box_pose": "1.20;0.00;0.91;0.00",
                "run_set": "dev",
                "version": "abc",
                "perception": "SUCCESS",
                "grasp": "SUCCESS",
                "transport": "SUCCESS",
                "place": "SUCCESS",
                "return_home": "SUCCESS",
                "duration_s": "27.10",
                "human_intervention": "0",
                "fail_stage": "NONE",
                "note": "completed",
                "assistance": "none",
                "evidence_dir": str(ev1),
                "observation_source": "camera_vision",
            }
        )
        w.writerow(
            {
                "trial_id": "2",
                "seed": "102",
                "init_box_pose": "1.22;0.05;0.91;0.10",
                "run_set": "dev",
                "version": "abc",
                "perception": "FAILED",
                "grasp": "NOT_EXECUTED",
                "transport": "NOT_EXECUTED",
                "place": "NOT_EXECUTED",
                "return_home": "NOT_EXECUTED",
                "duration_s": "5.20",
                "human_intervention": "0",
                "fail_stage": "PERCEIVE_BOX",
                "note": "timeout",
                "assistance": "none",
                "evidence_dir": "",
                "observation_source": "camera_vision",
            }
        )

    rows = load_trial_rows(csv_path)
    summary = compute_summary(rows)
    assert summary["n_total"] == 2
    assert summary["autonomous_success_count"] == 1
    assert summary["stage_stats"]["perception"]["stage_success_rate"] == pytest.approx(0.5)
    assert summary["detailed_metrics"]["perception_near"]["center_err_mean_mm"] == pytest.approx(3.0)

    out_dir = tmp_path / "report"
    export_report_and_plots(rows, summary, out_dir)
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "stage_rates.png").exists()
    assert (out_dir / "perception_errors.png").exists()
    assert (out_dir / "representative_control_curves.png").exists()


def test_analyze_yhand_empty_and_simulated(tmp_path: Path) -> None:
    """验证真实空表不崩溃，且 20 行模拟表 C.1 可准确输出四组对比分析与图表。"""
    real_rows = load_yhand_rows(ROOT / "yhand_exp" / "yhand_trials.csv")
    real_sum = compute_yhand_summary(real_rows)
    assert real_sum["n_total"] == 0

    sim_csv = tmp_path / "sim_yhand.csv"
    fields = [
        "trial_id",
        "date_slot",
        "device_id",
        "operator",
        "object_name",
        "grasp_strategy",
        "grasped",
        "held_3s",
        "moved_10cm",
        "placed_in_tray",
        "duration_s",
        "dropped_or_assisted",
        "fail_stage_and_adjustment",
        "media_id",
    ]
    with sim_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        tid = 1
        groups = [
            ("小纸盒", "整手包络握持", [True, True, True, True, True]),
            ("小纸盒", "三指捏取", [True, False, True, True, False]),
            ("柱状物", "环抱握持", [True, True, True, False, True]),
            ("带提手模型", "抓提手握持", [True, True, False, True, True]),
        ]
        for obj, strat, outcomes in groups:
            for ok in outcomes:
                w.writerow(
                    {
                        "trial_id": tid,
                        "date_slot": "Day11",
                        "device_id": "Yhand-1",
                        "operator": "M1",
                        "object_name": obj,
                        "grasp_strategy": strat,
                        "grasped": "1",
                        "held_3s": "1" if ok else "0",
                        "moved_10cm": "1" if ok else "0",
                        "placed_in_tray": "1" if ok else "0",
                        "duration_s": "8.5",
                        "dropped_or_assisted": "0" if ok else "1",
                        "fail_stage_and_adjustment": "NONE" if ok else "保持3s滑落",
                        "media_id": f"M-{tid:03d}",
                    }
                )
                tid += 1

    sim_rows = load_yhand_rows(sim_csv)
    sim_sum = compute_yhand_summary(sim_rows)
    assert sim_sum["n_total"] == 20
    assert sim_sum["independent_success_total"] == 16
    assert sim_sum["paper_box_comparison"] is not None
    assert sim_sum["paper_box_comparison"]["whole_hand"]["independent_success_count"] == 5
    assert sim_sum["paper_box_comparison"]["three_finger_pinch"]["independent_success_count"] == 3

    out_dir = tmp_path / "yhand_report"
    export_yhand_report(sim_rows, sim_sum, out_dir)
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "yhand_comparison.png").exists()
