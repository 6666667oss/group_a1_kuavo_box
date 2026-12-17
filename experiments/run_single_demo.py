"""M5：单次完整任务演示与录屏入口。"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kuavo 周转箱搬运单次演示")
    parser.add_argument("--config", type=Path, default=Path("configs/scene_config.yaml"), help="场景配置文件路径")
    parser.add_argument("--control-config", type=Path, default=Path("configs/control_config.yaml"), help="控制配置文件路径")
    parser.add_argument("--seed", type=int, default=0, help="随机种子（固定位默认 0）")
    parser.add_argument("--debug-gt", action="store_true", help="开发模式：允许使用仿真真值（禁止用于正式验收）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mode = "debug_gt" if args.debug_gt else "camera_vision (formal)"
    print(f"[run_single_demo] 骨架已就绪 | seed={args.seed} | mode={mode} | config={args.config}")
    raise NotImplementedError("M5 待接入各模块完成后在此串联主控制循环与视频录制")


if __name__ == "__main__":
    main()
