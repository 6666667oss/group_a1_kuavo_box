"""M5：10 次随机种子自动化试验与逐回合写盘入口（表 B.1）。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

from experiments.analyze_results import compute_summary, load_trial_rows
from experiments.runner import EpisodeConfig, run_episode
from interfaces import TrialRecord

TRIAL_CSV_FIELDS = [
    "trial_id",
    "seed",
    "init_box_pose",
    "run_set",
    "version",
    "perception",
    "grasp",
    "transport",
    "place",
    "return_home",
    "duration_s",
    "human_intervention",
    "fail_stage",
    "note",
    "assistance",
    "evidence_dir",
    "observation_source",
]


def append_trial_record(csv_path: Path, record: TrialRecord) -> None:
    """每次试验结束后立即追加写入 CSV，确保异常中断不丢数据。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    row = asdict(record)
    row["init_box_pose"] = ";".join(f"{v:.4f}" for v in record.init_box_pose)
    with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def summarize_placeholder(records: Iterable[TrialRecord]) -> int:
    return sum(1 for _ in records)


def _extract_seed_entries(seed_cfg: Dict[str, Any]) -> tuple[str, List[tuple[str, int]]]:
    run_set = str(seed_cfg.get("run_set", "dev"))
    entries: List[tuple[str, int]] = []
    if "seeds" in seed_cfg:
        for i, s in enumerate(seed_cfg["seeds"], start=1):
            entries.append((f"trial_{i:02d}_seed_{int(s)}", int(s)))
    elif "dev_cases" in seed_cfg:
        for i, item in enumerate(seed_cfg["dev_cases"], start=1):
            s = int(item["seed"])
            name = str(item.get("name", f"case_{i:02d}"))
            entries.append((f"trial_{i:02d}_{name}_seed_{s}", s))
    else:
        raise ValueError("种子 YAML 中缺少 seeds 或 dev_cases 字段")
    return run_set, entries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kuavo 随机扰动批量仿真试验入口")
    parser.add_argument("--config", type=Path, default=Path("configs/scene_config.yaml"), help="场景配置文件")
    parser.add_argument("--control-config", type=Path, default=Path("configs/control_config.yaml"), help="控制配置文件")
    parser.add_argument("--seeds", type=Path, default=Path("configs/dev_seeds.yaml"), help="种子配置文件")
    parser.add_argument("--output", type=Path, default=Path("experiments/results/dev_trials.csv"), help="表 B.1 输出路径")
    parser.add_argument(
        "--evidence-root",
        type=Path,
        default=Path("experiments/results/dev_trials_evidence"),
        help="逐回合证据存放根目录",
    )
    parser.add_argument("--assistance", choices=("none", "gated_weld"), default=None, help="覆盖抓取辅助模式")
    parser.add_argument("--max-trials", type=int, default=None, help="仅执行前 N 个种子（用于快速冒烟）")
    parser.add_argument("--record-video-first", action="store_true", help="为第 1 个试验录制演示视频")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有的 CSV（默认追加前不删除）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load(args.control_config.read_text(encoding="utf-8"))
    seed_cfg = yaml.safe_load(args.seeds.read_text(encoding="utf-8"))

    run_set, entries = _extract_seed_entries(seed_cfg)
    if args.max_trials is not None:
        entries = entries[: int(args.max_trials)]

    if args.overwrite and args.output.exists():
        args.output.unlink()

    for idx, (label, seed) in enumerate(entries, start=1):
        ev_dir = args.evidence_root / label
        ep_cfg = EpisodeConfig(
            trial_id=idx,
            seed=seed,
            run_set=run_set,
            fixed_baseline=False,
            debug_gt=False,  # 批跑正式/开发验收强制使用纯相机视觉
            assistance_mode=args.assistance,
            record_video=(args.record_video_first and idx == 1),
            evidence_dir=ev_dir,
        )
        outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg)
        append_trial_record(args.output, outcome.record)
        rec = outcome.record
        print(
            f"[{idx}/{len(entries)}] seed={seed} | state={outcome.final_state.value} | "
            f"P:{rec.perception} G:{rec.grasp} T:{rec.transport} Pl:{rec.place} R:{rec.return_home} | "
            f"t={rec.duration_s:.2f}s | fail={rec.fail_stage}"
        )

    summary = compute_summary(load_trial_rows(args.output))
    print(f"[batch_summary] {summary}")


if __name__ == "__main__":
    main()
