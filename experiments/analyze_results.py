"""M5：按任务书 §3.5 A 统计口径自动汇总表 B.1、成功率与耗时。"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

STAGES = ("perception", "grasp", "transport", "place", "return_home")


def load_trial_rows(csv_path: Path) -> List[Dict[str, str]]:
    """读取表 B.1 CSV 原始行。"""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compute_summary(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    """按任务书 §3.5 A 统一口径计算阶段成功率、累计通过率、完整自主成功率与耗时统计。"""
    n_total = len(rows)
    if n_total == 0:
        return {"n_total": 0}

    stage_stats: Dict[str, Dict[str, Any]] = {}
    continuous_pass = [True] * n_total

    for stage in STAGES:
        entered = [r for r in rows if r.get(stage) in ("SUCCESS", "FAILED")]
        succeeded = [r for r in entered if r.get(stage) == "SUCCESS"]
        for i, r in enumerate(rows):
            if r.get(stage) != "SUCCESS":
                continuous_pass[i] = False

        entered_n = len(entered)
        succ_n = len(succeeded)
        stage_stats[stage] = {
            "entered": entered_n,
            "success": succ_n,
            "stage_success_rate": (succ_n / entered_n) if entered_n > 0 else None,
            "cumulative_pass_rate": sum(continuous_pass) / n_total,
        }

    autonomous_success_rows = [
        r
        for r in rows
        if all(r.get(s) == "SUCCESS" for s in STAGES) and int(r.get("human_intervention", "0")) == 0
    ]

    all_durations = [float(r["duration_s"]) for r in rows if r.get("duration_s")]
    succ_durations = [float(r["duration_s"]) for r in autonomous_success_rows if r.get("duration_s")]

    def _mean_std(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0, "mean": None, "std": None}
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / len(vals)
        return {"n": len(vals), "mean": mean, "std": math.sqrt(var)}

    fail_counts = Counter(r.get("fail_stage", "NONE") for r in rows if r.get("fail_stage", "NONE") != "NONE")

    return {
        "n_total": n_total,
        "autonomous_success_count": len(autonomous_success_rows),
        "autonomous_success_rate": len(autonomous_success_rows) / n_total,
        "stage_stats": stage_stats,
        "all_duration_stats": _mean_std(all_durations),
        "autonomous_success_duration_stats": _mean_std(succ_durations),
        "fail_stage_counts": dict(fail_counts),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总表 B.1 成功率与耗时统计")
    parser.add_argument("--input", type=Path, required=True, help="表 B.1 CSV 文件路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_trial_rows(args.input)
    summary = compute_summary(rows)
    print(summary)


if __name__ == "__main__":
    main()
