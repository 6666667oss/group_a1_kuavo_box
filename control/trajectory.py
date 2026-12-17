"""M4：末端轨迹时间插值工具（余弦平滑与五次多项式）。

用于预抱 -> 抱紧（约 1.2 s）与抬升（约 1.0 s）等关键动作，避免参考位姿突变将箱子拍飞。
"""

from __future__ import annotations

import math


def _clamp_phase(t_s: float, duration_s: float) -> float:
    if duration_s <= 0.0:
        return 1.0
    if t_s <= 0.0:
        return 0.0
    if t_s >= duration_s:
        return 1.0
    return t_s / duration_s


def cosine_interp(t_s: float, duration_s: float) -> float:
    """余弦平滑插值因子 s ∈ [0, 1]，起止速度均为 0。"""
    u = _clamp_phase(t_s, duration_s)
    return 0.5 * (1.0 - math.cos(math.pi * u))


def quintic_interp(t_s: float, duration_s: float) -> float:
    """五次多项式平滑插值因子 s ∈ [0, 1]，起止位置/速度/加速度连续。"""
    u = _clamp_phase(t_s, duration_s)
    u3 = u * u * u
    return u3 * (10.0 + u * (-15.0 + 6.0 * u))
