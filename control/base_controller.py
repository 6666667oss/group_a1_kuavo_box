"""M1：Kuavo 本体移动非阻塞控制器（支持官方步态 / 教师整体移动接口切换）。

工程红线：
- 严禁在 move_base_to() 内部阻塞式推进仿真循环！
- 本类只负责设置目标与计算单步控制量，由外层主循环按统一周期调用 compute_step_ctrl()，
  从而保证移动过程中 M4 双臂控制器与 M3 异常监测持续运行。
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from interfaces import BaseStatus, StandPose


class BaseController:
    """非阻塞机器人基座移动控制器骨架。"""

    def __init__(self, mode: str = "official_gait") -> None:
        self.mode = mode
        self.target_pose: Optional[StandPose] = None
        self._active: bool = False

    def set_target(self, target: StandPose) -> None:
        """设置新的平面站位目标 (x, y, yaw)，非阻塞立即返回。"""
        self.target_pose = target
        self._active = True

    def stop(self) -> None:
        """立即清零速度/步态指令并保持当前站立平衡。"""
        self._active = False

    def compute_step_ctrl(self, current_pose: StandPose, dt_s: float) -> np.ndarray:
        """根据当前位姿与目标计算本周期下肢/底盘关节控制量。"""
        raise NotImplementedError("M1 待实现：仅写入约定好的底盘/下肢关节索引，不得覆盖双臂控制")

    def get_status(self, current_pose: StandPose, elapsed_s: float) -> BaseStatus:
        """返回当前到位、误差与超时反馈。"""
        raise NotImplementedError("M1 待实现：计算平面距离误差与航向角误差")
