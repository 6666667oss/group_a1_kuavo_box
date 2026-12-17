"""M5：按任务书 §3.5 A 统计口径自动汇总表 B.1、成功率、耗时与分析图表。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

STAGES = ("perception", "grasp", "transport", "place", "return_home")
STAGE_LABELS = {
    "perception": "识别",
    "grasp": "抓取",
    "transport": "搬运",
    "place": "放置",
    "return_home": "返程",
}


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
    place_success_count = sum(1 for r in rows if r.get("place") == "SUCCESS")
    return_fail_count = sum(1 for r in rows if r.get("return_home") == "FAILED")
    total_interventions = sum(int(r.get("human_intervention", "0") or 0) for r in rows)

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
        "place_success_count": place_success_count,
        "return_fail_count": return_fail_count,
        "total_human_interventions": total_interventions,
        "stage_stats": stage_stats,
        "all_duration_stats": _mean_std(all_durations),
        "autonomous_success_duration_stats": _mean_std(succ_durations),
        "fail_stage_counts": dict(fail_counts),
    }


def export_report_and_plots(rows: List[Dict[str, str]], summary: Dict[str, Any], out_dir: Path) -> None:
    """导出 summary.json、summary.md 及成功率/耗时柱状图（使用 Agg 无界面后端）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成 Markdown 报告表
    lines = [
        "# 表 B.1 批跑实验统计摘要",
        "",
        f"- 总试验次数：`{summary.get('n_total', 0)}`",
        f"- 完整自主成功次数：`{summary.get('autonomous_success_count', 0)}`（自主成功率 `{summary.get('autonomous_success_rate', 0.0) * 100:.1f}%`）",
        f"- 放置通过数：`{summary.get('place_success_count', 0)}` | 返程失败数：`{summary.get('return_fail_count', 0)}` | 人工干预总次数：`{summary.get('total_human_interventions', 0)}`",
        "",
        "| 阶段 | 进入数 | 成功数 | 阶段成功率 | 累计通过率 |",
        "|---|---:|---:|---:|---:|",
    ]
    stage_stats = summary.get("stage_stats", {})
    for s in STAGES:
        st = stage_stats.get(s, {})
        sr = "N/A" if st.get("stage_success_rate") is None else f"{st['stage_success_rate']*100:.1f}%"
        cr = f"{st.get('cumulative_pass_rate', 0.0)*100:.1f}%"
        lines.append(f"| {s} ({STAGE_LABELS[s]}) | {st.get('entered', 0)} | {st.get('success', 0)} | {sr} | {cr} |")

    all_d = summary.get("all_duration_stats", {})
    succ_d = summary.get("autonomous_success_duration_stats", {})
    lines.extend(
        [
            "",
            f"- 全回合耗时（n={all_d.get('n', 0)}）：mean={all_d.get('mean')} s, std={all_d.get('std')} s",
            f"- 自主成功耗时（n={succ_d.get('n', 0)}）：mean={succ_d.get('mean')} s, std={succ_d.get('std')} s",
            f"- 首个失败阶段分布：`{summary.get('fail_stage_counts', {})}`",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 绘制各阶段成功率与累计通过率图（英文标签避免字体缺字）
    if summary.get("n_total", 0) > 0:
        x_idx = list(range(len(STAGES)))
        sr_vals = [
            0.0 if stage_stats[s]["stage_success_rate"] is None else stage_stats[s]["stage_success_rate"] * 100.0
            for s in STAGES
        ]
        cr_vals = [stage_stats[s]["cumulative_pass_rate"] * 100.0 for s in STAGES]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        width = 0.36
        ax.bar([i - width / 2 for i in x_idx], sr_vals, width, label="Stage Success Rate (%)")
        ax.bar([i + width / 2 for i in x_idx], cr_vals, width, label="Cumulative Pass Rate (%)")
        ax.set_xticks(x_idx)
        ax.set_xticklabels(STAGES)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Rate (%)")
        ax.set_title(f"A1 Kuavo Box Handling Stage Rates (n={summary['n_total']})")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "stage_rates.png", dpi=150)
        plt.close(fig)

        durations = [float(r["duration_s"]) for r in rows if r.get("duration_s")]
        if durations:
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            ax2.hist(durations, bins=min(10, max(3, len(durations))), edgecolor="black", alpha=0.75)
            ax2.set_xlabel("Episode Duration (s)")
            ax2.set_ylabel("Count")
            ax2.set_title("Episode Duration Distribution")
            ax2.grid(axis="y", linestyle="--", alpha=0.4)
            fig2.tight_layout()
            fig2.savefig(out_dir / "duration_hist.png", dpi=150)
            plt.close(fig2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总表 B.1 成功率与耗时统计")
    parser.add_argument("--input", type=Path, required=True, help="表 B.1 CSV 文件路径")
    parser.add_argument("--out-dir", type=Path, default=None, help="可选：导出 summary.json/md 及图表的目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_trial_rows(args.input)
    summary = compute_summary(rows)
    print(summary)
    if args.out_dir is not None:
        export_report_and_plots(rows, summary, args.out_dir)
        print(f"[analyze_results] 报告与图表已导出到 {args.out_dir}")


if __name__ == "__main__":
    main()
