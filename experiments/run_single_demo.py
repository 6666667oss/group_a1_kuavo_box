"""M5：单次完整任务演示、自定义极限扰动复现与控制曲线导出入口。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml

from experiments.analyze_results import plot_episode_curves
from experiments.runner import EpisodeConfig, run_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kuavo 周转箱搬运单次演示")
    parser.add_argument(
        "--physics-mode",
        choices=("freebase", "planar"),
        default="freebase",
        help="物理仿真模式（freebase：真物理自由浮动底座 + AMP-RL；planar：平面 3-DOF 底座兼容基线）",
    )
    parser.add_argument("--config", type=Path, default=None, help="场景配置文件路径（默认随 --physics-mode 自动选用）")
    parser.add_argument("--control-config", type=Path, default=None, help="控制配置文件路径（默认随 --physics-mode 自动选用）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（默认每次自动随机；传具体整数可复现）")
    parser.add_argument("--fixed-baseline", action="store_true", help="使用固定基准箱位（零扰动、无随机障碍）")
    parser.add_argument("--dx", type=float, default=None, help="确定性自定义箱体 X 偏移 (m)")
    parser.add_argument("--dy", type=float, default=None, help="确定性自定义箱体 Y 偏移 (m)")
    parser.add_argument("--dyaw", type=float, default=None, help="确定性自定义箱体偏航角偏移 (deg)")
    parser.add_argument("--rack-id", type=str, default=None, help="指定料箱所在货架（R-01~R-04；默认随机）")
    parser.add_argument(
        "--shelf-level",
        choices=("low", "mid", "high"),
        default=None,
        help="指定料箱所在货架层（low=下层L1 / mid=中层L2 / high=上层L3；默认在随机模式全三层随机）",
    )
    parser.add_argument("--box-color", choices=("red", "blue", "green"), default=None, help="指定料箱颜色（默认随机）")
    parser.add_argument("--start-id", type=str, default=None, help="指定机器人初始待机位（S-01~S-04；默认通道连续随机）")
    parser.add_argument("--goal-id", type=str, default=None, help="指定目标放箱工位（ST-01 / ST-02；默认随机）")
    parser.add_argument("--random-start", action="store_true", help="兼容参数（默认已开启连续随机起点）")
    parser.add_argument("--random-goal", action="store_true", help="兼容参数（默认已开启随机终点）")
    parser.add_argument("--obstacles", type=int, default=None, help="随机静态障碍物数量（0~4，默认自动随机 2~4 个）")
    parser.add_argument("--no-pedestrian", action="store_true", help="关闭车间随机路径动态行人（默认在随机车间模式开启）")
    parser.add_argument(
        "--pedestrian-speed",
        type=float,
        default=0.35,
        help="车间随机路径动态行人行走速度 m/s（默认 0.35，建议 0.25~0.60）",
    )
    parser.add_argument("--debug-gt", action="store_true", help="开发模式：允许使用仿真真值（禁止用于正式验收）")
    parser.add_argument(
        "--assistance",
        choices=("none", "gated_weld"),
        default=None,
        help="覆盖配置中的抓取辅助模式（none 纯物理 / gated_weld 门控辅助）",
    )
    parser.add_argument(
        "--avoidance",
        choices=("none", "static", "dynamic"),
        default="none",
        help="额外走廊演示柱模式（默认 none：仅启用随机静态障碍纯激光雷达避障，不含动态行人）",
    )
    parser.add_argument("--record-video", action="store_true", help="保存第三人称+head_cam画中画演示视频 demo.mp4")
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="启动 MuJoCo 3D 实时交互可视化窗口观看全流程（支持 R/Backspace 键重新开始、Space/P 键暂停/继续）",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="实时窗口播放倍速（默认 1.0 倍速）")
    parser.add_argument(
        "--hold-end",
        type=float,
        default=None,
        help="任务结束后窗口停留秒数（--viewer 模式默认 -1 一直保留，无窗口模式默认 0）",
    )
    parser.add_argument("--no-plot-curves", action="store_true", help="跳过自动生成 control_curves.png 诊断图")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/results/single_demo"),
        help="单次演示证据输出目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    has_custom = any(v is not None for v in (args.dx, args.dy, args.dyaw))
    if args.fixed_baseline and has_custom:
        raise ValueError("--fixed-baseline 与 --dx/--dy/--dyaw 互斥，请仅选择其一")

    custom_offset = (
        (float(args.dx or 0.0), float(args.dy or 0.0), float(args.dyaw or 0.0))
        if has_custom
        else None
    )

    scene_cfg_path = args.config or (
        Path("configs/scene_freebase_config.yaml")
        if args.physics_mode == "freebase"
        else Path("configs/scene_config.yaml")
    )
    ctrl_cfg_path = args.control_config or (
        Path("configs/control_freebase_config.yaml")
        if args.physics_mode == "freebase"
        else Path("configs/control_config.yaml")
    )

    scene_cfg = yaml.safe_load(scene_cfg_path.read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load(ctrl_cfg_path.read_text(encoding="utf-8"))

    use_fixed = bool(args.fixed_baseline)
    seed_val = int(args.seed) if args.seed is not None else (0 if use_fixed else random.randint(1, 99999))
    rand_start = (not use_fixed) and (args.start_id is None)
    rand_goal = (not use_fixed) and (args.goal_id is None)
    use_pedestrian = (not use_fixed) and (not bool(args.no_pedestrian)) and (str(args.avoidance) == "none")
    hold_end_s = float(args.hold_end) if args.hold_end is not None else (-1.0 if args.viewer else 0.0)
    print(
        f"[run_single_demo] seed={seed_val} | fixed_baseline={use_fixed} | "
        f"shelf_level={args.shelf_level or ('mid' if use_fixed else 'random')} | "
        f"random_start={rand_start} | random_goal={rand_goal} | "
        f"pedestrian={use_pedestrian} ({float(args.pedestrian_speed):.2f} m/s) | avoidance={args.avoidance}",
        flush=True,
    )

    ep_cfg = EpisodeConfig(
        trial_id=1,
        seed=seed_val,
        run_set="demo",
        fixed_baseline=use_fixed,
        debug_gt=bool(args.debug_gt),
        assistance_mode=args.assistance,
        record_video=bool(args.record_video),
        evidence_dir=args.output_dir,
        custom_offset=custom_offset,
        physics_mode=str(args.physics_mode),
        live_viewer=bool(args.viewer),
        realtime_scale=float(args.speed),
        hold_at_end_s=hold_end_s,
        avoidance_mode=str(args.avoidance),
        rack_id=args.rack_id,
        shelf_level=args.shelf_level,
        box_color=args.box_color,
        start_id=args.start_id,
        goal_id=args.goal_id,
        randomize_start=rand_start,
        randomize_goal=rand_goal,
        num_obstacles=args.obstacles,
        dynamic_pedestrian=use_pedestrian,
        dynamic_pedestrian_speed_mps=float(args.pedestrian_speed),
    )
    outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg)
    rec = outcome.record
    print(
        f"[run_single_demo] state={outcome.final_state.value} | "
        f"stages=(P:{rec.perception}, G:{rec.grasp}, T:{rec.transport}, Pl:{rec.place}, R:{rec.return_home}) | "
        f"duration={rec.duration_s:.2f}s | assist={rec.assistance} | obs={rec.observation_source}"
    )
    print(f"[offline_checks] {outcome.offline_checks}")

    curves_path = None
    if not args.no_plot_curves and (args.output_dir / "trajectory.csv").exists():
        curves_path = plot_episode_curves(args.output_dir, args.output_dir / "control_curves.png")
    print(f"[evidence] dir={args.output_dir} | video={outcome.video_path} | curves={curves_path}")


if __name__ == "__main__":
    main()
