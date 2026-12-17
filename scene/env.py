"""M1：MuJoCo 仿真环境封装（load / reset(seed) / step / get_camera）。

数据隔离原则：
- 感知与规划路径只能调用 get_camera() 与 get_robot_state()。
- get_ground_truth_for_eval() 仅限离线评测记录初始位姿与回合误差，或开发期显式开启 debug_gt 时使用。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


class FactoryEnv:
    """Kuavo 周转箱搬运产线 MuJoCo 环境封装骨架。"""

    def __init__(self, xml_path: str | Path, scene_config: Optional[Dict[str, Any]] = None) -> None:
        self.xml_path = Path(xml_path)
        self.scene_config = scene_config or {}
        self.model = None
        self.data = None
        self.sim_time_s: float = 0.0
        self._loaded: bool = False

    def load(self) -> None:
        """加载 MJCF 模型与仿真数据结构（Day 2 接入实际 Kuavo + 产线模型）。"""
        raise NotImplementedError("M1 待实现：使用 mujoco.MjModel.from_xml_path 加载场景并初始化渲染器")

    def reset(self, seed: int, run_set: str = "dev") -> Dict[str, Any]:
        """按随机种子完整复位场景并施加料架安全区扰动。

        必须完成：
        1. mj_resetData；
        2. 使用 np.random.default_rng(seed) 生成 dx, dy, dyaw 并检查料架净空与防穿插；
        3. 清空控制积分器、辅助约束、视觉缓存；
        4. 前向步进直至箱体静止，记录实际初始位姿与起点。
        """
        raise NotImplementedError("M1 待实现：完整物理复位、安全区扰动与静置校验")

    def step(self, ctrl: np.ndarray) -> float:
        """写入控制量并推进一个控制周期，返回当前仿真时间（s）。"""
        raise NotImplementedError("M1 待实现：写入关节控制量并调用 mj_step")

    def get_camera(self, camera_id: str = "head_cam") -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """返回指定相机的同帧 (rgb, depth_m, extrinsics) 数据。"""
        raise NotImplementedError("M1 待实现：渲染 RGB 与线性深度图并返回 R_world_cam, t_world_cam, fovy")

    def get_robot_state(self) -> Dict[str, Any]:
        """返回机器人自身位姿（world->base）、关节角、末端 site 与接触状态。"""
        raise NotImplementedError("M1 待实现：读取机器人本体反馈与手-箱接触反馈")

    def get_ground_truth_for_eval(self) -> Dict[str, Any]:
        """仅用于评测端或 debug_gt 模式：读取箱体真实位姿 [x, y, z, yaw] 与离架高度。"""
        raise NotImplementedError("M1 待实现：仅在评测记录或 debug_gt 下读取箱体真值")
