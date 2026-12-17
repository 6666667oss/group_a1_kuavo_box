"""M5：10 次随机种子自动化试验与逐回合写盘入口（表 B.1 + 正式集锁定门禁 + 续跑编号）。"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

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


def validate_seed_config(seed_cfg: Dict[str, Any], allow_unlocked: bool = False) -> None:
    """校验正式 10 种子集是否已确认并锁定，防止误用占位种子产生伪正式成绩。"""
    run_set = str(seed_cfg.get("run_set", "dev"))
    if run_set == "formal" and not allow_unlocked:
        locked = bool(seed_cfg.get("locked", False))
        confirmed = bool(seed_cfg.get("confirmed_with_teacher_and_a2", False))
        if not (locked and confirmed):
            raise RuntimeError(
                "正式 10 种子集尚未与教师和 A2 组确认锁定（locked=true 且 confirmed_with_teacher_and_a2=true），"
                "禁止直接运行正式批跑；如需演练请显式添加 --allow-unlocked。"
            )


def get_next_trial_id(csv_path: Path, overwrite: bool) -> int:
    """返回本次批跑起始 trial_id；追加续跑时紧接已有最大编号递增，不覆盖历史失败行。"""
    if overwrite or not csv_path.exists() or csv_path.stat().st_size == 0:
        return 1
    rows = load_trial_rows(csv_path)
    max_id = max((int(r["trial_id"]) for r in rows if r.get("trial_id")), default=0)
    return max_id + 1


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


def _extract_seed_entries(seed_cfg: Dict[str, Any]) -> tuple[str, List[Tuple[str, int, Optional[Tuple[float, float, float]]]]]:
    run_set = str(seed_cfg.get("run_set", "dev"))
    entries: List[Tuple[str, int, Optional[Tuple[float, float, float]]]] = []
    if "seeds" in seed_cfg:
        for i, s in enumerate(seed_cfg["seeds"], start=1):
            entries.append((f"seed_{int(s)}_{i:02d}", int(s), None))
    elif "dev_cases" in seed_cfg:
        for i, item in enumerate(seed_cfg["dev_cases"], start=1):
            s = int(item["seed"])
            name = str(item.get("name", f"case_{i:02d}"))
            offset: Optional[Tuple[float, float, float]] = None
            if any(k in item for k in ("dx_m", "dy_m", "dyaw_deg")):
                offset = (
                    float(item.get("dx_m", 0.0)),
                    float(item.get("dy_m", 0.0)),
                    float(item.get("dyaw_deg", 0.0)),
                )
            entries.append((f"{name}_seed_{s}", s, offset))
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
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有的 CSV（默认追加前不删除，续跑独立编号）")
    parser.add_argument("--allow-unlocked", action="store_true", help="允许对未锁定的 formal 配置执行预演")
    parser.add_argument("--rerun-note", type=str, default="", help="补跑或续跑原因说明（将写入 CSV note 列）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load(args.control_config.read_text(encoding="utf-8"))
    seed_cfg = yaml.safe_load(args.seeds.read_text(encoding="utf-8"))

    validate_seed_config(seed_cfg, allow_unlocked=bool(args.allow_unlocked))
    run_set, entries = _extract_seed_entries(seed_cfg)
    if args.max_trials is not None:
        entries = entries[: int(args.max_trials)]

    start_id = get_next_trial_id(args.output, overwrite=bool(args.overwrite))
    if args.overwrite and args.output.exists():
        args.output.unlink()

    for idx_offset, (label, seed, custom_offset) in enumerate(entries):
        trial_id = start_id + idx_offset
        ev_dir = args.evidence_root / f"trial_{trial_id:02d}_{label}"
        ep_cfg = EpisodeConfig(
            trial_id=trial_id,
            seed=seed,
            run_set=run_set,
            fixed_baseline=False,
            debug_gt=False,  # 批跑正式/开发验收强制使用纯相机视觉
            assistance_mode=args.assistance,
            record_video=(args.record_video_first and idx_offset == 0),
            evidence_dir=ev_dir,
            custom_offset=custom_offset,
            rerun_note=str(args.rerun_note),
        )
        outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg)
        append_trial_record(args.output, outcome.record)
        rec = outcome.record
        print(
            f"[trial={trial_id} | {idx_offset+1}/{len(entries)}] seed={seed} | state={outcome.final_state.value} | "
            f"P:{rec.perception} G:{rec.grasp} T:{rec.transport} Pl:{rec.place} R:{rec.return_home} | "
            f"t={rec.duration_s:.2f}s | fail={rec.fail_stage}"
        )

    summary = compute_summary(load_trial_rows(args.output))
    print(f"[batch_summary] {{'n_total': {summary.get('n_total')}, 'autonomous_success_rate': {summary.get('autonomous_success_rate')}}}")


if __name__ == "__main__":
    main()
