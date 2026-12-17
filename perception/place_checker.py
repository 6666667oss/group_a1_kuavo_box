"""M2：工作台放置区域视觉核验与调试叠图保存。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class PlaceCheckResult:
    """放置核验结果。"""

    passed: bool
    tilt_deg: float
    out_of_bounds_m: float
    reason: str


class PlaceChecker:
    """静置 1 s 后使用机载相机检查箱体是否稳妥落在工作台目标框内。"""

    def __init__(self, scene_config: Optional[Dict[str, Any]] = None) -> None:
        self.scene_config = scene_config or {}

    def verify_placement(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        R_world_cam: np.ndarray,
        t_world_cam: np.ndarray,
    ) -> PlaceCheckResult:
        """根据顶面法向（计算倾角）与点云投影边界（检查是否入框）评估放置稳定性。

        注：不能由偏航角推断倾斜，必须从顶面法向或多面几何判断。
        """
        raise NotImplementedError("M2 待实现：放置后顶面法向与目标框越界量核验")

    @staticmethod
    def save_debug_overlay(
        rgb: np.ndarray,
        output_path: str | Path,
        pred_center_uv: Optional[tuple[int, int]] = None,
        gt_center_uv: Optional[tuple[int, int]] = None,
    ) -> None:
        """在输出副本图层绘制预测中心、抓点与评测真值（标记绝不回传给识别输入）。"""
        raise NotImplementedError("M2 待实现：保存视觉调试叠图")
