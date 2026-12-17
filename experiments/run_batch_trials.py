"""M5：10 次随机种子自动化试验与逐回合写盘入口（表 B.1）。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kuavo 10 次随机扰动批跑入口")
    parser.add_argument("--seeds", type=Path, default=Path("configs/eval_seeds.yaml"), help="种子配置文件")
    parser.add_argument("--output", type=Path, default=Path("experiments/results/formal_trials.csv"), help="表 B.1 输出路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[run_batch_trials] 骨架已就绪 | seeds={args.seeds} | output={args.output}")
    raise NotImplementedError("M5 待接入主闭环后在此循环执行 10 个种子并调用 append_trial_record()")


if __name__ == "__main__":
    main()
