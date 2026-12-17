"""M2：蓝色周转箱视觉检测与三维中心/偏航估计。"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from interfaces import BoxDetection
from perception.camera_utils import CameraIntrinsics


class BoxDetector:
    """基于 HSV 蓝色分割、深度反投影与顶面矩形拟合的周转箱识别器骨架。"""

    def __init__(self, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.config = control_config or {}

    def detect(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: CameraIntrinsics,
        R_world_cam: np.ndarray,
        t_world_cam: np.ndarray,
        frame_time_s: float,
        camera_id: str,
        rack_forward_world: Optional[np.ndarray] = None,
    ) -> BoxDetection:
        """执行单帧蓝色周转箱检测，返回 source="camera_vision" 的 BoxDetection。

        实现步骤（M2 在 feat/m2-perception 分支完成）：
        1. RGB -> HSV，按蓝色阈值生成掩膜并开闭运算去噪；
        2. 取面积最大连通域，校验有效像素数；
        3. 反投影掩膜深度并用 optical_to_world() 转换到 world 系；
        4. 剔除边缘深度跳变离群点；
        5. 在水平面拟合顶面最小外接矩形，推算箱体中心；
        6. 以长边与料架正面方向消除 180° 歧义，输出 BoxDetection。
        """
        raise NotImplementedError("M2 待实现：蓝箱分割与三维位姿估计")
