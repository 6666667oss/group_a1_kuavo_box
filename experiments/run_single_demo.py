"""M5：单次完整任务演示与录屏入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from experiments.runner import EpisodeConfig, run_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kuavo 周转箱搬运单次演示")
    parser.add_argument("--config", type=Path, default=Path("configs/scene_config.yaml"), help="场景配置文件路径")
    parser.add_argument("--control-config", type=Path, default=Path("configs/control_config.yaml"), help="控制配置文件路径")
    parser.add_argument("--seed", type=int, default=0, help="随机种子（固定位默认 0）")
    parser.add_argument("--fixed-baseline", action="store_true", help="使用固定基准箱位（零扰动）")
    parser.add_argument("--debug-gt", action="store_true", help="开发模式：允许使用仿真真值（禁止用于正式验收）")
    parser.add_argument(
        "--assistance",
        choices=("none", "gated_weld"),
        default=None,
        help="覆盖配置中的抓取辅助模式（none 纯物理 / gated_weld 门控辅助）",
    )
    parser.add_argument("--record-video", action="store_true", help="保存第三人称+head_cam画中画演示视频 demo.mp4")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/results/single_demo"),
        help="单次演示证据输出目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load(args.control_config.read_text(encoding="utf-8"))

    ep_cfg = EpisodeConfig(
        trial_id=1,
        seed=int(args.seed),
        run_set="demo",
        fixed_baseline=bool(args.fixed_baseline),
        debug_gt=bool(args.debug_gt),
        assistance_mode=args.assistance,
        record_video=bool(args.record_video),
        evidence_dir=args.output_dir,
    )
    outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg)
    rec = outcome.record
    print(
        f"[run_single_demo] state={outcome.final_state.value} | "
        f"stages=(P:{rec.perception}, G:{rec.grasp}, T:{rec.transport}, Pl:{rec.place}, R:{rec.return_home}) | "
        f"duration={rec.duration_s:.2f}s | assist={rec.assistance} | obs={rec.observation_source}"
    )
    print(f"[offline_checks] {outcome.offline_checks}")
    print(f"[evidence] dir={args.output_dir} | video={outcome.video_path}")


if __name__ == "__main__":
    main()
