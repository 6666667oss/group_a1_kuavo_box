"""M4：末端 SE(3) 位姿平滑插值与 SO(3) 姿态误差工具。

用于预抱 -> 抱紧（约 1.2 s）、抬升（约 1.0 s）与落台等关键动作，
通过余弦或五次多项式插值避免参考位姿突变将箱子拍飞。
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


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


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """将 3x3 旋转矩阵转换为单位四元数 [w, x, y, z]（兼容 MuJoCo 顺序）。"""
    M = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (M[2, 1] - M[1, 2]) / s
        y = (M[0, 2] - M[2, 0]) / s
        z = (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
        w = (M[2, 1] - M[1, 2]) / s
        x = 0.25 * s
        y = (M[0, 1] + M[1, 0]) / s
        z = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
        w = (M[0, 2] - M[2, 0]) / s
        x = (M[0, 1] + M[1, 0]) / s
        y = 0.25 * s
        z = (M[1, 2] + M[2, 1]) / s
    else:
        s = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
        w = (M[1, 0] - M[0, 1]) / s
        x = (M[0, 2] + M[2, 0]) / s
        y = (M[1, 2] + M[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """将单位四元数 [w, x, y, z] 转换为 3x3 旋转矩阵。"""
    q_arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q_arr))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q_arr / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    """单位四元数球面线性插值（自动沿最短弧路径）。"""
    qa = np.asarray(q0, dtype=np.float64).reshape(4)
    qb = np.asarray(q1, dtype=np.float64).reshape(4)
    qa = qa / max(float(np.linalg.norm(qa)), 1e-12)
    qb = qb / max(float(np.linalg.norm(qb)), 1e-12)

    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot

    s_clamped = max(0.0, min(1.0, float(s)))
    if dot > 0.9995:
        res = qa + s_clamped * (qb - qa)
        return res / max(float(np.linalg.norm(res)), 1e-12)

    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * s_clamped
    w0 = math.sin(theta_0 - theta) / sin_theta_0
    w1 = math.sin(theta) / sin_theta_0
    res = w0 * qa + w1 * qb
    return res / max(float(np.linalg.norm(res)), 1e-12)


def rotation_error_vec(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """计算将当前姿态 R_cur 旋转至目标姿态 R_des 的世界系轴角误差向量 e_rot（rad）。"""
    R_err = np.asarray(R_des, dtype=np.float64).reshape(3, 3) @ np.asarray(R_cur, dtype=np.float64).reshape(3, 3).T
    q = rotmat_to_quat(R_err)
    if q[0] < 0.0:
        q = -q
    v = q[1:]
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-10:
        return np.zeros(3, dtype=np.float64)
    theta = 2.0 * math.atan2(v_norm, float(q[0]))
    return (theta / v_norm) * v


def interpolate_pose(T_start: np.ndarray, T_end: np.ndarray, s: float) -> np.ndarray:
    """在 4x4 齐次位姿矩阵 T_start 与 T_end 之间按比例 s ∈ [0, 1] 做 SE(3) 平滑插值。"""
    Ta = np.asarray(T_start, dtype=np.float64).reshape(4, 4)
    Tb = np.asarray(T_end, dtype=np.float64).reshape(4, 4)
    u = max(0.0, min(1.0, float(s)))

    T_out = np.eye(4, dtype=np.float64)
    T_out[:3, 3] = (1.0 - u) * Ta[:3, 3] + u * Tb[:3, 3]
    q0 = rotmat_to_quat(Ta[:3, :3])
    q1 = rotmat_to_quat(Tb[:3, :3])
    T_out[:3, :3] = quat_to_rotmat(quat_slerp(q0, q1, u))
    return T_out


class DualArmTrajectory:
    """双臂 SE(3) 同步平滑轨迹插值器。"""

    def __init__(
        self,
        T_left_start: np.ndarray,
        T_right_start: np.ndarray,
        T_left_end: np.ndarray,
        T_right_end: np.ndarray,
        start_time_s: float,
        duration_s: float,
        profile: str = "quintic",
    ) -> None:
        self.T_left_start = np.asarray(T_left_start, dtype=np.float64).reshape(4, 4).copy()
        self.T_right_start = np.asarray(T_right_start, dtype=np.float64).reshape(4, 4).copy()
        self.T_left_end = np.asarray(T_left_end, dtype=np.float64).reshape(4, 4).copy()
        self.T_right_end = np.asarray(T_right_end, dtype=np.float64).reshape(4, 4).copy()
        self.start_time_s = float(start_time_s)
        self.duration_s = float(duration_s)
        self.profile = profile

    def sample(self, now_s: float) -> Tuple[np.ndarray, np.ndarray, bool]:
        """采样当前时刻 (T_left, T_right, finished)。"""
        elapsed = float(now_s) - self.start_time_s
        if self.profile == "cosine":
            s = cosine_interp(elapsed, self.duration_s)
        else:
            s = quintic_interp(elapsed, self.duration_s)
        finished = elapsed >= self.duration_s - 1e-9
        return (
            interpolate_pose(self.T_left_start, self.T_left_end, s),
            interpolate_pose(self.T_right_start, self.T_right_end, s),
            finished,
        )
