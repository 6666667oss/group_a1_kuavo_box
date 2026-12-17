"""M5：按任务书 §3.5 A 统计口径自动汇总表 B.1、控制轨迹诊断图、感知误差与耗时图表。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _resolve_evidence_dir(ev_str: str, repo_root: Optional[Path] = None) -> Optional[Path]:
    """解析表 B.1 记录中的证据目录路径。"""
    raw = (ev_str or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        return p
    if repo_root is not None:
        candidate = repo_root / raw
        if candidate.exists():
            return candidate
    return None


def _calc_stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / len(vals)
    return {
        "n": len(vals),
        "mean": mean,
        "std": math.sqrt(var),
        "min": min(vals),
        "max": max(vals),
    }


def _aggregate_perception_bucket(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid_recs = [r for r in records if r.get("valid")]
    invalid_n = sum(1 for r in records if not r.get("valid"))
    center_mm = [float(r["center_err_m"]) * 1000.0 for r in valid_recs if r.get("center_err_m") is not None]
    yaw_deg = [float(r["yaw_err_deg"]) for r in valid_recs if r.get("yaw_err_deg") is not None]
    left_mm = [float(r["left_grasp_err_m"]) * 1000.0 for r in valid_recs if r.get("left_grasp_err_m") is not None]
    right_mm = [float(r["right_grasp_err_m"]) * 1000.0 for r in valid_recs if r.get("right_grasp_err_m") is not None]

    def _mean_max(arr: List[float]) -> Tuple[Optional[float], Optional[float]]:
        if not arr:
            return None, None
        return sum(arr) / len(arr), max(arr)

    c_mean, c_max = _mean_max(center_mm)
    y_mean, y_max = _mean_max(yaw_deg)
    l_mean, l_max = _mean_max(left_mm)
    r_mean, r_max = _mean_max(right_mm)
    return {
        "valid_count": len(valid_recs),
        "invalid_count": invalid_n,
        "center_err_mean_mm": c_mean,
        "center_err_max_mm": c_max,
        "yaw_err_mean_deg": y_mean,
        "yaw_err_max_deg": y_max,
        "left_grasp_err_mean_mm": l_mean,
        "left_grasp_err_max_mm": l_max,
        "right_grasp_err_mean_mm": r_mean,
        "right_grasp_err_max_mm": r_max,
        "_center_samples_mm": center_mm,
        "_left_samples_mm": left_mm,
        "_right_samples_mm": right_mm,
    }


def compute_summary(rows: List[Dict[str, str]], repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """按任务书 §3.5 A 统一口径计算阶段成功率、累计通过率、完整自主成功率、耗时及离线精细指标。"""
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
        if all(r.get(s) == "SUCCESS" for s in STAGES) and int(r.get("human_intervention", "0") or 0) == 0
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

    # 聚合每回合 events.json 中的视觉精度、抬升、落台与返程精细指标
    far_recs: List[Dict[str, Any]] = []
    near_recs: List[Dict[str, Any]] = []
    lift_heights: List[float] = []
    place_oobs: List[float] = []
    place_tilts: List[float] = []
    ret_pos_errs: List[float] = []
    ret_yaw_errs: List[float] = []
    ev_loaded = 0

    for r in rows:
        ev_dir = _resolve_evidence_dir(r.get("evidence_dir", ""), repo_root=repo_root)
        if ev_dir is None:
            continue
        ev_json = ev_dir / "events.json"
        if not ev_json.exists():
            continue
        try:
            payload = json.loads(ev_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        ev_loaded += 1
        for prec in payload.get("perception_records", []):
            st = str(prec.get("state", ""))
            if st == "PERCEIVE_BOX":
                far_recs.append(prec)
            elif st == "RECHECK":
                near_recs.append(prec)
        off = payload.get("offline_checks", {})
        if off.get("max_lift_height_m") is not None:
            lift_heights.append(float(off["max_lift_height_m"]))
        if off.get("place_gt_oob_m") is not None:
            place_oobs.append(float(off["place_gt_oob_m"]))
        if off.get("place_gt_tilt_deg") is not None:
            place_tilts.append(float(off["place_gt_tilt_deg"]))
        if off.get("return_pos_err_m") is not None:
            ret_pos_errs.append(float(off["return_pos_err_m"]))
        if off.get("return_yaw_err_deg") is not None:
            ret_yaw_errs.append(float(off["return_yaw_err_deg"]))

    far_bucket = _aggregate_perception_bucket(far_recs)
    near_bucket = _aggregate_perception_bucket(near_recs)

    detailed_metrics = {
        "events_loaded": ev_loaded,
        "perception_far": {k: v for k, v in far_bucket.items() if not k.startswith("_")},
        "perception_near": {k: v for k, v in near_bucket.items() if not k.startswith("_")},
        "lift_height_m": _calc_stats(lift_heights),
        "place_gt_oob_m": _calc_stats(place_oobs),
        "place_gt_tilt_deg": _calc_stats(place_tilts),
        "return_pos_err_m": _calc_stats(ret_pos_errs),
        "return_yaw_err_deg": _calc_stats(ret_yaw_errs),
        "_raw_samples": {
            "far": {
                "center_mm": far_bucket["_center_samples_mm"],
                "left_mm": far_bucket["_left_samples_mm"],
                "right_mm": far_bucket["_right_samples_mm"],
            },
            "near": {
                "center_mm": near_bucket["_center_samples_mm"],
                "left_mm": near_bucket["_left_samples_mm"],
                "right_mm": near_bucket["_right_samples_mm"],
            },
        },
    }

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
        "detailed_metrics": detailed_metrics,
    }


def plot_episode_curves(evidence_dir: Path, out_path: Optional[Path] = None) -> Path:
    """绘制单回合 2x2 控制、接触力、箱体高度/倾角及底盘平面轨迹诊断图（英文标签）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    traj_csv = evidence_dir / "trajectory.csv"
    if not traj_csv.exists():
        raise FileNotFoundError(f"未找到轨迹文件: {traj_csv}")

    with traj_csv.open("r", newline="", encoding="utf-8-sig") as f:
        trows = list(csv.DictReader(f))
    if not trows:
        raise ValueError(f"轨迹文件为空: {traj_csv}")

    t = [float(r["time_s"]) for r in trows]
    bx = [float(r["base_x"]) for r in trows]
    by = [float(r["base_y"]) for r in trows]
    l_err_mm = [float(r["left_ik_err_m"]) * 1000.0 for r in trows]
    r_err_mm = [float(r["right_ik_err_m"]) * 1000.0 for r in trows]
    l_force = [float(r["left_force_n"]) for r in trows]
    r_force = [float(r["right_force_n"]) for r in trows]
    box_z = [float(r["gt_box_z"]) for r in trows]
    box_tilt = [float(r["gt_box_tilt_deg"]) for r in trows]

    events_json = evidence_dir / "events.json"
    title_suffix = evidence_dir.name
    if events_json.exists():
        try:
            ev_payload = json.loads(events_json.read_text(encoding="utf-8"))
            rec = ev_payload.get("record", {})
            title_suffix = (
                f"seed={rec.get('seed')} | state={ev_payload.get('final_state')} | "
                f"assist={rec.get('assistance')} | dur={rec.get('duration_s')}s"
            )
        except Exception:
            pass

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"Kuavo Episode Control & Trajectory Diagnostics ({title_suffix})", fontsize=12)

    # (0, 0) 双臂 DLS-IK 位置跟踪误差
    ax00 = axes[0, 0]
    ax00.plot(t, l_err_mm, label="Left EE Pos Err (mm)", color="#1f77b4", linewidth=1.3)
    ax00.plot(t, r_err_mm, label="Right EE Pos Err (mm)", color="#ff7f0e", linewidth=1.3, alpha=0.85)
    ax00.set_title("Dual-Arm DLS-IK Tracking Error")
    ax00.set_xlabel("Sim Time (s)")
    ax00.set_ylabel("Position Error (mm)")
    ax00.grid(True, linestyle="--", alpha=0.4)
    ax00.legend(loc="upper right", fontsize=8)

    # (0, 1) 左右掌-箱体接触力
    ax01 = axes[0, 1]
    ax01.plot(t, l_force, label="Left Palm Force (N)", color="#2ca02c", linewidth=1.3)
    ax01.plot(t, r_force, label="Right Palm Force (N)", color="#d62728", linewidth=1.3, alpha=0.85)
    ax01.axhline(1.0, color="gray", linestyle=":", linewidth=1.0, label="Contact Threshold (1.0 N)")
    ax01.set_title("Left / Right Palm-Box Normal Contact Force")
    ax01.set_xlabel("Sim Time (s)")
    ax01.set_ylabel("Force (N)")
    ax01.grid(True, linestyle="--", alpha=0.4)
    ax01.legend(loc="upper right", fontsize=8)

    # (1, 0) 箱体中心高度与倾角（双 Y 轴）
    ax10 = axes[1, 0]
    ln1 = ax10.plot(t, box_z, label="Box Center Z (m)", color="#1f77b4", linewidth=1.5)
    ax10.axhline(0.91, color="#7f7f7f", linestyle="--", linewidth=0.9, label="Rack Init Z (~0.91 m)")
    ax10.axhline(1.01, color="#9467bd", linestyle=":", linewidth=0.9, label="Min +0.10 m Lift Target")
    ax10.set_title("Box Center Height & Tilt Angle")
    ax10.set_xlabel("Sim Time (s)")
    ax10.set_ylabel("Box Center Z (m)", color="#1f77b4")
    ax10.grid(True, linestyle="--", alpha=0.4)
    ax10_r = ax10.twinx()
    ln2 = ax10_r.plot(t, box_tilt, label="Box Tilt (deg)", color="#e377c2", linewidth=1.1, alpha=0.8)
    ax10_r.set_ylabel("Tilt (deg)", color="#e377c2")
    lns = ln1 + ln2
    labels = [l.get_label() for l in lns]
    ax10.legend(lns, labels, loc="upper right", fontsize=8)

    # (1, 1) 底盘 2D 平面轨迹 + 起点/料架/工作台框
    ax11 = axes[1, 1]
    rack_rect = patches.Rectangle((1.00, -0.50), 0.40, 1.00, linewidth=1.2, edgecolor="#8c564b", facecolor="#f5e6dc", label="Rack")
    wb_rect = patches.Rectangle((-0.23, -1.68), 0.46, 0.36, linewidth=1.2, edgecolor="#bcbd22", facecolor="#fcf8d5", label="Target Zone")
    ax11.add_patch(rack_rect)
    ax11.add_patch(wb_rect)
    ax11.plot(bx, by, color="#17becf", linewidth=1.8, label="Base Path")
    ax11.scatter([bx[0]], [by[0]], color="green", s=45, zorder=5, label="Home/Start")
    ax11.set_title("Base Planar Trajectory (World XY)")
    ax11.set_xlabel("World X (m)")
    ax11.set_ylabel("World Y (m)")
    ax11.set_aspect("equal", adjustable="datalim")
    ax11.grid(True, linestyle="--", alpha=0.4)
    ax11.legend(loc="best", fontsize=8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    target_path = out_path if out_path is not None else (evidence_dir / "control_curves.png")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_path, dpi=150)
    plt.close(fig)
    return target_path


def _fmt_num(val: Optional[float], digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def export_report_and_plots(
    rows: List[Dict[str, str]],
    summary: Dict[str, Any],
    out_dir: Path,
    repo_root: Optional[Path] = None,
) -> None:
    """导出 summary.json、summary.md 及成功率/耗时/视觉误差/代表控制曲线图表。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # 剥离内部采样列表再写入 summary.json
    clean_summary = json.loads(json.dumps(summary, ensure_ascii=False))
    dm_clean = clean_summary.get("detailed_metrics", {})
    raw_samples = dm_clean.pop("_raw_samples", {}) if isinstance(dm_clean, dict) else {}
    (out_dir / "summary.json").write_text(json.dumps(clean_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. 基础摘要与五阶段表
    lines = [
        "# 表 B.1 批跑实验统计摘要",
        "",
        f"- 总试验次数：`{summary.get('n_total', 0)}`",
        f"- 完整自主成功次数：`{summary.get('autonomous_success_count', 0)}`（自主成功率 `{summary.get('autonomous_success_rate', 0.0) * 100:.1f}%`）",
        f"- 放置通过数：`{summary.get('place_success_count', 0)}` | 返程失败数：`{summary.get('return_fail_count', 0)}` | 人工干预总次数：`{summary.get('total_human_interventions', 0)}`",
        "",
        "## 各阶段成功率与累计通过率",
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
            f"- 全回合耗时（n={all_d.get('n', 0)}）：mean={_fmt_num(all_d.get('mean'), 3)} s, std={_fmt_num(all_d.get('std'), 3)} s",
            f"- 自主成功耗时（n={succ_d.get('n', 0)}）：mean={_fmt_num(succ_d.get('mean'), 3)} s, std={_fmt_num(succ_d.get('std'), 3)} s",
            f"- 首个失败阶段分布：`{summary.get('fail_stage_counts', {})}`",
        ]
    )

    # 2. M2 视觉定位与左右抓点误差统计表
    dm = summary.get("detailed_metrics", {})
    if dm.get("events_loaded", 0) > 0:
        pf = dm.get("perception_far", {})
        pn = dm.get("perception_near", {})
        lines.extend(
            [
                "",
                "## M2 视觉定位与左右抓点误差汇总（离线独立核验）",
                "",
                "| 观测距离 | 有效帧 | 无效帧 | 中心误差均值 (mm) | 中心误差最大 (mm) | 偏航误差均值 (°) | 偏航误差最大 (°) | 左抓点误差均值/最大 (mm) | 右抓点误差均值/最大 (mm) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                (
                    f"| 起点远距 (PERCEIVE_BOX) | {pf.get('valid_count', 0)} | {pf.get('invalid_count', 0)} | "
                    f"{_fmt_num(pf.get('center_err_mean_mm'))} | {_fmt_num(pf.get('center_err_max_mm'))} | "
                    f"{_fmt_num(pf.get('yaw_err_mean_deg'))} | {_fmt_num(pf.get('yaw_err_max_deg'))} | "
                    f"{_fmt_num(pf.get('left_grasp_err_mean_mm'))} / {_fmt_num(pf.get('left_grasp_err_max_mm'))} | "
                    f"{_fmt_num(pf.get('right_grasp_err_mean_mm'))} / {_fmt_num(pf.get('right_grasp_err_max_mm'))} |"
                ),
                (
                    f"| 架前近距 (RECHECK) | {pn.get('valid_count', 0)} | {pn.get('invalid_count', 0)} | "
                    f"{_fmt_num(pn.get('center_err_mean_mm'))} | {_fmt_num(pn.get('center_err_max_mm'))} | "
                    f"{_fmt_num(pn.get('yaw_err_mean_deg'))} | {_fmt_num(pn.get('yaw_err_max_deg'))} | "
                    f"{_fmt_num(pn.get('left_grasp_err_mean_mm'))} / {_fmt_num(pn.get('left_grasp_err_max_mm'))} | "
                    f"{_fmt_num(pn.get('right_grasp_err_mean_mm'))} / {_fmt_num(pn.get('right_grasp_err_max_mm'))} |"
                ),
            ]
        )

        # 3. 物理操作关键指标汇总表
        lh = dm.get("lift_height_m", {})
        oob = dm.get("place_gt_oob_m", {})
        tilt = dm.get("place_gt_tilt_deg", {})
        rp = dm.get("return_pos_err_m", {})
        ry = dm.get("return_yaw_err_deg", {})
        lines.extend(
            [
                "",
                "## M4/M5 物理操作关键离线指标",
                "",
                "| 指标 | 样本数 | 均值 | 最小值 | 最大值 | 组内验收参考 |",
                "|---|---:|---:|---:|---:|---|",
                f"| 最大抬升离架高度 (m) | {lh.get('n', 0)} | {_fmt_num(lh.get('mean'), 4)} | {_fmt_num(lh.get('min'), 4)} | {_fmt_num(lh.get('max'), 4)} | [0.10, 0.15] m |",
                f"| 放置目标框越界量 (m) | {oob.get('n', 0)} | {_fmt_num(oob.get('mean'), 4)} | {_fmt_num(oob.get('min'), 4)} | {_fmt_num(oob.get('max'), 4)} | == 0.0000 m |",
                f"| 放置后倾角 (°) | {tilt.get('n', 0)} | {_fmt_num(tilt.get('mean'), 2)} | {_fmt_num(tilt.get('min'), 2)} | {_fmt_num(tilt.get('max'), 2)} | < 10.0° |",
                f"| 返程平面误差 (m) | {rp.get('n', 0)} | {_fmt_num(rp.get('mean'), 4)} | {_fmt_num(rp.get('min'), 4)} | {_fmt_num(rp.get('max'), 4)} | <= 0.0500 m |",
                f"| 返程航向误差 (°) | {ry.get('n', 0)} | {_fmt_num(ry.get('mean'), 2)} | {_fmt_num(ry.get('min'), 2)} | {_fmt_num(ry.get('max'), 2)} | <= 5.0° |",
            ]
        )

    # 4. 表 B.1 完整原始试验明细
    if rows:
        lines.extend(
            [
                "",
                "## 表 B.1 原始试验记录明细",
                "",
                "| 编号 | 种子 | 初始位姿 [x;y;z;yaw] | 识别 | 抓取 | 搬运 | 放置 | 返程 | 耗时 (s) | 人工干预 | 首个失败 | 辅助 | 来源 | 备注 |",
                "|---:|---:|---|---|---|---|---|---|---:|---:|---|---|---|---|",
            ]
        )
        for r in rows:
            lines.append(
                f"| {r.get('trial_id', '')} | {r.get('seed', '')} | `{r.get('init_box_pose', '')}` | "
                f"{r.get('perception', '')} | {r.get('grasp', '')} | {r.get('transport', '')} | "
                f"{r.get('place', '')} | {r.get('return_home', '')} | {r.get('duration_s', '')} | "
                f"{r.get('human_intervention', '0')} | {r.get('fail_stage', '')} | "
                f"{r.get('assistance', '')} | {r.get('observation_source', '')} | {r.get('note', '')} |"
            )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 绘制图表（全英文防止缺字）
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

        # 绘制远近距视觉中心及抓点误差对比图
        far_s = raw_samples.get("far", {})
        near_s = raw_samples.get("near", {})
        if far_s.get("center_mm") or near_s.get("center_mm"):
            groups = [
                ("Far Center", far_s.get("center_mm", [])),
                ("Far Left-Grip", far_s.get("left_mm", [])),
                ("Far Right-Grip", far_s.get("right_mm", [])),
                ("Near Center", near_s.get("center_mm", [])),
                ("Near Left-Grip", near_s.get("left_mm", [])),
                ("Near Right-Grip", near_s.get("right_mm", [])),
            ]
            labels_p = [g[0] for g in groups if g[1]]
            means_p = [sum(g[1]) / len(g[1]) for g in groups if g[1]]
            maxs_p = [max(g[1]) for g in groups if g[1]]
            if labels_p:
                fig3, ax3 = plt.subplots(figsize=(8.5, 4.5))
                px = list(range(len(labels_p)))
                w3 = 0.36
                ax3.bar([i - w3 / 2 for i in px], means_p, w3, label="Mean Error (mm)", color="#1f77b4")
                ax3.bar([i + w3 / 2 for i in px], maxs_p, w3, label="Max Error (mm)", color="#ff7f0e")
                ax3.axhline(15.0, color="green", linestyle="--", linewidth=1.1, label="Group Target Mean <= 15 mm")
                ax3.axhline(20.0, color="red", linestyle=":", linewidth=1.1, label="Group Target Max <= 20 mm")
                ax3.set_xticks(px)
                ax3.set_xticklabels(labels_p, rotation=15, ha="right")
                ax3.set_ylabel("3D Error (mm)")
                ax3.set_title("M2 Pure-Vision Center & Dual-Grasp Localization Error")
                ax3.legend(loc="upper right", fontsize=8)
                ax3.grid(axis="y", linestyle="--", alpha=0.4)
                fig3.tight_layout()
                fig3.savefig(out_dir / "perception_errors.png", dpi=150)
                plt.close(fig3)

        # 为首个包含 trajectory.csv 的有效回合生成代表控制诊断图
        for r in rows:
            ev_dir = _resolve_evidence_dir(r.get("evidence_dir", ""), repo_root=repo_root)
            if ev_dir is not None and (ev_dir / "trajectory.csv").exists():
                plot_episode_curves(ev_dir, out_path=out_dir / "representative_control_curves.png")
                break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总表 B.1 成功率、精细误差与耗时统计")
    parser.add_argument("--input", type=Path, required=True, help="表 B.1 CSV 文件路径")
    parser.add_argument("--out-dir", type=Path, default=None, help="可选：导出 summary.json/md 及图表的目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_trial_rows(args.input)
    repo_root = Path(__file__).resolve().parent.parent
    summary = compute_summary(rows, repo_root=repo_root)
    print({k: v for k, v in summary.items() if k != "detailed_metrics"})
    if args.out_dir is not None:
        export_report_and_plots(rows, summary, args.out_dir, repo_root=repo_root)
        print(f"[analyze_results] 报告与图表已导出到 {args.out_dir}")


if __name__ == "__main__":
    main()
