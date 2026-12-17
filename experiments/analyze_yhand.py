"""M5：1 号 Yhand Mini 真实灵巧手实验（表 C.1）统计与对比分析脚本。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def parse_bool_cell(val: str) -> Optional[bool]:
    """解析 CSV 布尔/状态单元格（支持 1/0、true/false、yes/no、是/否、成功/失败）。"""
    s = (val or "").strip().lower()
    if not s:
        return None
    if s in ("1", "true", "yes", "y", "是", "成功", "pass", "passed", "success", "ok"):
        return True
    if s in ("0", "false", "no", "n", "否", "失败", "fail", "failed"):
        return False
    return None


def load_yhand_rows(csv_path: Path) -> List[Dict[str, str]]:
    """读取表 C.1 CSV 原始记录。"""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _mean_std(vals: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not vals:
        return None, None
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / len(vals)
    return mean, math.sqrt(var)


def compute_yhand_summary(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    """汇总 3 类物体 × 5 次与纸盒三指捏取对照 × 5 次的成功率和失败阶段。"""
    n_total = len(rows)
    if n_total == 0:
        return {
            "n_total": 0,
            "groups": {},
            "paper_box_comparison": None,
            "note": "yhand_trials.csv 当前尚无实测行（仅含表头），待线下完成 1 号 Yhand Mini 实验后填入并重跑本脚本。",
        }

    grouped_rows: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for r in rows:
        obj = (r.get("object_name") or "未命名物体").strip()
        strat = (r.get("grasp_strategy") or "未命名策略").strip()
        grouped_rows.setdefault((obj, strat), []).append(r)

    groups_out: Dict[str, Dict[str, Any]] = {}
    for (obj, strat), items in grouped_rows.items():
        n = len(items)
        grasped_ok = sum(1 for r in items if parse_bool_cell(r.get("grasped", "")) is True)
        held_ok = sum(1 for r in items if parse_bool_cell(r.get("held_3s", "")) is True)
        moved_ok = sum(1 for r in items if parse_bool_cell(r.get("moved_10cm", "")) is True)
        placed_ok = sum(1 for r in items if parse_bool_cell(r.get("placed_in_tray", "")) is True)
        dropped_n = sum(1 for r in items if parse_bool_cell(r.get("dropped_or_assisted", "")) is True)

        indep_succ = sum(
            1
            for r in items
            if (
                parse_bool_cell(r.get("grasped", "")) is True
                and parse_bool_cell(r.get("held_3s", "")) is True
                and parse_bool_cell(r.get("moved_10cm", "")) is True
                and parse_bool_cell(r.get("placed_in_tray", "")) is True
                and parse_bool_cell(r.get("dropped_or_assisted", "")) is False
            )
        )
        durs = [float(r["duration_s"]) for r in items if (r.get("duration_s") or "").strip()]
        dur_mean, dur_std = _mean_std(durs)
        fail_notes = Counter(
            (r.get("fail_stage_and_adjustment") or "").strip()
            for r in items
            if (r.get("fail_stage_and_adjustment") or "").strip()
            not in ("", "NONE", "none", "无", "-")
        )
        key = f"{obj} | {strat}"
        groups_out[key] = {
            "object_name": obj,
            "grasp_strategy": strat,
            "n_trials": n,
            "grasped_ok": grasped_ok,
            "held_3s_ok": held_ok,
            "moved_10cm_ok": moved_ok,
            "placed_in_tray_ok": placed_ok,
            "dropped_or_assisted_count": dropped_n,
            "independent_success_count": indep_succ,
            "independent_success_rate": indep_succ / n,
            "duration_mean_s": dur_mean,
            "duration_std_s": dur_std,
            "fail_notes": dict(fail_notes),
        }

    # 自动识别小纸盒“整手包络 vs 三指捏取”对照两组
    whole_hand_group = None
    tri_pinch_group = None
    for g in groups_out.values():
        obj = g["object_name"]
        st = g["grasp_strategy"]
        if "纸盒" in obj or "box" in obj.lower():
            if "整手" in st or "包络" in st or "whole" in st.lower():
                whole_hand_group = g
            elif "三指" in st or "捏" in st or "pinch" in st.lower():
                tri_pinch_group = g

    comparison = None
    if whole_hand_group is not None or tri_pinch_group is not None:
        comparison = {
            "whole_hand": whole_hand_group,
            "three_finger_pinch": tri_pinch_group,
            "sample_size_caveat": "每组仅 n=5 次小样本对照，仅反映当前工位下的定性/初步定量趋势，不做显著性外推。",
        }

    total_indep = sum(g["independent_success_count"] for g in groups_out.values())
    return {
        "n_total": n_total,
        "independent_success_total": total_indep,
        "independent_success_rate_total": total_indep / n_total,
        "groups": groups_out,
        "paper_box_comparison": comparison,
    }


def export_yhand_report(rows: List[Dict[str, str]], summary: Dict[str, Any], out_dir: Path) -> None:
    """导出表 C.1 汇总 JSON、Markdown 报告与组间对比图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    n_total = summary.get("n_total", 0)
    if n_total == 0:
        lines = [
            "# 1 号 Yhand Mini 实物抓放实验统计摘要（表 C.1）",
            "",
            "> 当前 CSV 仅有表头，尚未填入实测记录。",
            "",
            f"- 说明：{summary.get('note', '')}",
        ]
        (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    lines = [
        "# 1 号 Yhand Mini 实物抓放实验统计摘要（表 C.1）",
        "",
        f"- 总试验次数：`{n_total}`",
        f"- 独立完成总次数：`{summary.get('independent_success_total', 0)}`（总独立成功率 `{summary.get('independent_success_rate_total', 0.0)*100:.1f}%`）",
        "",
        "## 各实验组阶段通过与独立成功率汇总",
        "",
        "| 实验物体 | 抓握策略 | 次数 | 抓住 | 保持 3 s | 移 10 cm | 放托盘 | 掉落/扶正 | 独立成功数 | 独立成功率 | 耗时均值±标准差 (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    groups = summary.get("groups", {})
    for g in groups.values():
        dm = g["duration_mean_s"]
        ds = g["duration_std_s"]
        dur_str = "N/A" if dm is None else f"{dm:.2f} ± {ds:.2f}"
        lines.append(
            f"| {g['object_name']} | {g['grasp_strategy']} | {g['n_trials']} | "
            f"{g['grasped_ok']} | {g['held_3s_ok']} | {g['moved_10cm_ok']} | {g['placed_in_tray_ok']} | "
            f"{g['dropped_or_assisted_count']} | {g['independent_success_count']} | "
            f"{g['independent_success_rate']*100:.1f}% | {dur_str} |"
        )

    comp = summary.get("paper_box_comparison")
    if comp is not None:
        lines.extend(["", "## 小纸盒单一变量策略对照（整手包络 vs 三指捏取）", ""])
        for label, g in (("整手包络握持", comp.get("whole_hand")), ("三指捏取", comp.get("three_finger_pinch"))):
            if g is not None:
                lines.append(
                    f"- **{label}**：独立成功 `{g['independent_success_count']}/{g['n_trials']}` "
                    f"（`{g['independent_success_rate']*100:.1f}%`），掉落/扶正 `{g['dropped_or_assisted_count']}` 次，"
                    f"典型异常：`{g['fail_notes']}`"
                )
        lines.append(f"- **样本量声明**：{comp.get('sample_size_caveat')}")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 绘制对比柱状图（英文标签防止缺字）
    g_list = list(groups.values())
    if g_list:
        labels = [f"G{i+1} (n={g['n_trials']})" for i, g in enumerate(g_list)]
        indep_rates = [g["independent_success_rate"] * 100.0 for g in g_list]
        hold_rates = [g["held_3s_ok"] / g["n_trials"] * 100.0 for g in g_list]
        place_rates = [g["placed_in_tray_ok"] / g["n_trials"] * 100.0 for g in g_list]

        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        x = list(range(len(labels)))
        w = 0.25
        ax.bar([i - w for i in x], hold_rates, w, label="Hold 3s Rate (%)")
        ax.bar(x, place_rates, w, label="Placed in Tray Rate (%)")
        ax.bar([i + w for i in x], indep_rates, w, label="Independent Success (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Rate (%)")
        ax.set_title("Yhand Mini Grasp-Place Trials by Group (n=" + str(n_total) + ")")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "yhand_comparison.png", dpi=150)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="1 号 Yhand Mini 实物实验（表 C.1）统计与出图脚本")
    parser.add_argument("--input", type=Path, default=Path("yhand_exp/yhand_trials.csv"), help="表 C.1 CSV 路径")
    parser.add_argument("--out-dir", type=Path, default=Path("yhand_exp/report"), help="统计报告与图表输出目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_yhand_rows(args.input)
    summary = compute_yhand_summary(rows)
    export_yhand_report(rows, summary, args.out_dir)
    print(f"[analyze_yhand] n_total={summary.get('n_total')} -> 输出目录 {args.out_dir}")


if __name__ == "__main__":
    main()
