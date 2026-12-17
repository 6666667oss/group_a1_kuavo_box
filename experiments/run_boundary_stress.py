"""M5：确定性极限边界工况压测与门控抓取辅助验证脚本。"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import yaml

from experiments.analyze_results import compute_summary, load_trial_rows
from experiments.run_batch_trials import append_trial_record
from experiments.runner import EpisodeConfig, EpisodeOutcome, run_episode


@dataclass(frozen=True)
class BoundaryCase:
    name: str
    custom_offset: Tuple[float, float, float]  # (dx_m, dy_m, dyaw_deg)
    assistance_mode: str


BOUNDARY_CASES: List[BoundaryCase] = [
    BoundaryCase("B01_baseline_zero", (0.0, 0.0, 0.0), "none"),
    BoundaryCase("B02_max_dx_pos", (0.06, 0.0, 0.0), "none"),
    BoundaryCase("B03_max_dx_neg", (-0.06, 0.0, 0.0), "none"),
    BoundaryCase("B04_max_dy_pos", (0.0, 0.12, 0.0), "none"),
    BoundaryCase("B05_max_dy_neg", (0.0, -0.12, 0.0), "none"),
    BoundaryCase("B06_max_yaw_pos", (0.0, 0.0, 20.0), "none"),
    BoundaryCase("B07_max_yaw_neg", (0.0, 0.0, -20.0), "none"),
    BoundaryCase("B08_corner_pos_yaw_pos", (0.015, 0.11, 20.0), "none"),
    BoundaryCase("B09_corner_neg_yaw_neg", (-0.015, -0.11, -20.0), "none"),
    BoundaryCase("B10_gated_weld_check", (0.0, 0.08, 15.0), "gated_weld"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kuavo 确定性极限边界与门控辅助压测")
    parser.add_argument("--config", type=Path, default=Path("configs/scene_config.yaml"), help="场景配置文件")
    parser.add_argument("--control-config", type=Path, default=Path("configs/control_config.yaml"), help="控制配置文件")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/results/boundary_stress"),
        help="边界压测输出根目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load(args.control_config.read_text(encoding="utf-8"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pure_csv = args.output_dir / "boundary_pure_physics.csv"
    weld_csv = args.output_dir / "boundary_gated_weld.csv"
    for p in (pure_csv, weld_csv):
        if p.exists():
            p.unlink()

    results_rows: List[Tuple[BoundaryCase, EpisodeOutcome]] = []
    for idx, case in enumerate(BOUNDARY_CASES, start=1):
        ev_dir = args.output_dir / "evidence" / case.name
        ep_cfg = EpisodeConfig(
            trial_id=idx,
            seed=9000 + idx,
            run_set="dev",
            fixed_baseline=False,
            debug_gt=False,
            assistance_mode=case.assistance_mode,
            record_video=False,
            evidence_dir=ev_dir,
            custom_offset=case.custom_offset,
            rerun_note=f"boundary_case={case.name}, offset={case.custom_offset}",
        )
        outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg)
        target_csv = pure_csv if case.assistance_mode == "none" else weld_csv
        append_trial_record(target_csv, outcome.record)
        results_rows.append((case, outcome))

        rec = outcome.record
        print(
            f"[{case.name} | assist={case.assistance_mode}] offset={case.custom_offset} | "
            f"state={outcome.final_state.value} | "
            f"P:{rec.perception} G:{rec.grasp} T:{rec.transport} Pl:{rec.place} R:{rec.return_home} | "
            f"t={rec.duration_s:.2f}s | lift={outcome.offline_checks['max_lift_height_m']:.4f}m | fail={rec.fail_stage}"
        )

    pure_summary = compute_summary(load_trial_rows(pure_csv))
    report_dir = args.output_dir / "boundary_report"
    report_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# 确定性极限边界与门控辅助验证报告",
        "",
        "> **声明**：前 9 项（`B01`–`B09`）为纯物理无辅助（`assistance_mode=none` + `camera_vision`）确定性极限边界；"
        "第 10 项（`B10`）单独验证 `gated_weld` 触发与解除机制，不混入纯物理成功率统计。",
        "",
        f"- 纯物理边界（`B01`–`B09`，n={pure_summary.get('n_total', 0)}）自主成功：`{pure_summary.get('autonomous_success_count', 0)}` / `9` "
        f"（`{pure_summary.get('autonomous_success_rate', 0.0) * 100:.1f}%`）",
        "",
        "| 工况编号 | 偏移 (dx, dy, dyaw°) | 模式 | 终态 | 耗时 (s) | 最大抬高 (m) | 落台越界/倾角 | 返程偏差 | 视觉误差 (mm) | 备注 |",
        "|---|---|---|---|---:|---:|---|---|---|---|",
    ]
    for case, outcome in results_rows:
        chk = outcome.offline_checks
        rec = outcome.record
        errs = [round(e * 1000.0, 2) for e in outcome.perception_errors_m]
        extra = rec.fail_stage if rec.fail_stage != "NONE" else "ok"
        if case.assistance_mode == "gated_weld" and outcome.events_path and outcome.events_path.exists():
            ev_data = json.loads(outcome.events_path.read_text(encoding="utf-8"))
            a_evs = ev_data.get("assist_events", [])
            extra = "assist_events=" + ",".join(f"{e['action']}@{e['time_s']:.2f}s" for e in a_evs)
        lines.append(
            f"| {case.name} | `{case.custom_offset}` | `{case.assistance_mode}` | {outcome.final_state.value} | "
            f"{rec.duration_s:.2f} | {chk['max_lift_height_m']:.4f} | "
            f"{chk['place_gt_oob_m']:.4f}m / {chk['place_gt_tilt_deg']:.2f}° | "
            f"{chk['return_pos_err_m']:.4f}m / {chk['return_yaw_err_deg']:.2f}° | "
            f"`{errs}` | {extra} |"
        )

    (report_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[run_boundary_stress] 纯物理成功 {pure_summary.get('autonomous_success_count')}/9 | 报告已保存至 {report_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
