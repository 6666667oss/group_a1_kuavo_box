"""机器人外形的唯一定义：全局规划、局部避障和各任务阶段的距离判断都从这里读取。

外形是一张实测表：机身中心朝某个方向伸出多远（含步态晃动、摆臂和手持箱），按姿态与高度分层。
数据来自自由浮动双足仿真中对全部碰撞体的逐帧统计（6 个完整回合，取 99 分位，左右取较大者）。
障碍越高，会碰到的身体部位越多：障碍高度以下的各层取最大值。
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

EMPTY = "empty"        # 空手行走（含摆臂）
CARRYING = "carrying"  # 抱箱行走
RAISED = "raised"      # 双臂前伸或张开

# 各高度层的下沿（米）：腿脚 / 手与前臂 / 上身
LAYER_BOTTOM_M: Tuple[float, ...] = (0.0, 0.48, 0.85)
# 机身坐标系方向：正前方 0 度 -> 正侧方 90 度 -> 正后方 180 度，每 15 度一个值
_BEARINGS_RAD = np.radians(np.arange(0.0, 181.0, 15.0))
_REACH_M: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    EMPTY: (
        (0.37, 0.39, 0.38, 0.35, 0.30, 0.26, 0.23, 0.23, 0.27, 0.30, 0.32, 0.32, 0.29),
        (0.43, 0.49, 0.52, 0.51, 0.47, 0.41, 0.43, 0.46, 0.47, 0.46, 0.44, 0.39, 0.32),
        (0.31, 0.38, 0.42, 0.44, 0.43, 0.40, 0.41, 0.42, 0.41, 0.40, 0.36, 0.30, 0.23),
    ),
    CARRYING: (
        (0.34, 0.36, 0.36, 0.34, 0.30, 0.27, 0.23, 0.22, 0.24, 0.27, 0.28, 0.28, 0.25),
        (0.21, 0.23, 0.25, 0.25, 0.25, 0.23, 0.20, 0.18, 0.16, 0.15, 0.14, 0.12, 0.10),
        (0.44, 0.47, 0.47, 0.43, 0.37, 0.35, 0.39, 0.41, 0.40, 0.37, 0.33, 0.29, 0.22),
    ),
    RAISED: (
        (0.31, 0.32, 0.32, 0.31, 0.29, 0.25, 0.21, 0.21, 0.23, 0.24, 0.24, 0.22, 0.19),
        (0.29, 0.36, 0.40, 0.41, 0.45, 0.50, 0.52, 0.51, 0.48, 0.41, 0.32, 0.22, 0.12),
        (0.50, 0.56, 0.58, 0.56, 0.51, 0.45, 0.47, 0.47, 0.44, 0.38, 0.32, 0.25, 0.17),
    ),
}

# 外形之外再留的余量。规划必须比避障留得多，否则规划给出的路会被避障否决
HARD_CLEARANCE_M = 0.02  # 避障：任何动作都不允许比这更近
PLAN_CLEARANCE_M = 0.07  # 规划：另含栅格取整、障碍估计与跟踪误差


def posture_of(carrying: bool, arm_raised: bool = False) -> str:
    return CARRYING if carrying else (RAISED if arm_raised else EMPTY)


@lru_cache(maxsize=512)
def reach_table(posture: str, obstacle_height_m: float) -> np.ndarray:
    """面对给定高度的障碍时，各方向的伸出距离。"""
    layers = [row for z0, row in zip(LAYER_BOTTOM_M, _REACH_M[posture]) if z0 < max(obstacle_height_m, 1e-3)]
    return np.max(np.array(layers, dtype=np.float64), axis=0)


@lru_cache(maxsize=512)
def turning_radius_m(posture: str, obstacle_height_m: float) -> float:
    """原地转身需要的半径（所有方向中最远的伸出）。"""
    return float(np.max(reach_table(posture, obstacle_height_m)))


def passing_half_width_m(posture: str, obstacle_height_m: float) -> float:
    """正着走过去需要的半宽：正侧方的伸出，并计入行走时身体左右偏转 15 度以内。"""
    return float(np.max(reach_table(posture, obstacle_height_m)[5:8]))


class RobotBody:
    """供全局规划使用：面对某高度的障碍，机身中心至少要离多远。"""

    def clearances_m(self, carrying: bool, height_m: float) -> Tuple[float, ...]:
        """从宽到窄三档：可以原地转身 / 正着走过去 / 没有别的路时刚好挤过去。"""
        posture = posture_of(carrying)
        return (
            turning_radius_m(posture, height_m) + PLAN_CLEARANCE_M,
            passing_half_width_m(posture, height_m) + PLAN_CLEARANCE_M,
            float(reach_table(posture, height_m)[6]) + HARD_CLEARANCE_M,
        )


# ---------- 距离计算：机身轮廓与障碍轮廓都按“各方向最远伸到哪里”描述，两者之间的最大间隔就是净空 ----------
_ALL_DIRS = np.radians(np.arange(0.0, 360.0, 15.0))
_COS, _SIN, _DIR_IDX = np.cos(_ALL_DIRS), np.sin(_ALL_DIRS), np.arange(24)
_FOLD = np.minimum(np.arange(24), 24 - np.arange(24))  # 左右对称，展开成整圈


class SeenShape:
    """雷达看到的障碍真实轮廓：一组格子中心及各格高度。"""

    _BINS = 120

    def __init__(self, cells_xy: np.ndarray, tops_m: np.ndarray, half_cell_m: float) -> None:
        self.cells_xy = np.asarray(cells_xy, dtype=np.float64)
        self.tops_m = np.asarray(tops_m, dtype=np.float64)
        ang = np.arange(self._BINS + 1) * (2.0 * math.pi / self._BINS)
        nrm = np.stack([np.cos(ang), np.sin(ang)])
        # 每个高度层一张表：该层里的格子在各世界方向上最远伸到哪里
        self._extent = []
        for z0 in LAYER_BOTTOM_M:
            cells = self.cells_xy[self.tops_m > z0]
            self._extent.append(np.max(cells @ nrm, axis=0) + half_cell_m if len(cells) else None)

    def layers(self):
        return [(i, e) for i, e in enumerate(self._extent) if e is not None]

    def near_side_fn(self, extent: np.ndarray, yaw: np.ndarray):
        """返回函数：沿机身第 k 个方向看过去，障碍最近一侧的坐标（查表并线性插值）。"""
        u = ((np.asarray(yaw) + math.pi) % (2.0 * math.pi)) * (self._BINS / (2.0 * math.pi))
        base = np.minimum(u.astype(np.int64), self._BINS - 1)
        f = u - base
        per_dir = self._BINS // len(_ALL_DIRS)
        table = np.concatenate([extent[:-1], extent])  # 展开两圈，免去取模

        def near_side(nx, ny, k) -> np.ndarray:
            b, w = (base[..., None], f[..., None]) if np.ndim(k) else (base, f)
            idx = b + k * per_dir
            return (w - 1.0) * table[idx] - w * table[idx + 1]

        return near_side


_FAR_M = 0.5  # 比这远时不必细算，直接用偏保守的估计


def _separation(px, py, yaw, reach: np.ndarray, near_side) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    if np.size(px) <= 64:  # 少量位置：24 个方向一次算完
        e = (..., None)
        nx = c[e] * _COS - s[e] * _SIN
        ny = s[e] * _COS + c[e] * _SIN
        return np.max(near_side(nx, ny, _DIR_IDX) - px[e] * nx - py[e] * ny - reach[_FOLD], axis=-1)
    best = None
    for k in range(len(_ALL_DIRS)):
        nx, ny = c * _COS[k] - s * _SIN[k], s * _COS[k] + c * _SIN[k]
        g = near_side(nx, ny, k) - px * nx - py * ny - reach[_FOLD[k]]
        best = g if best is None else np.maximum(best, g, out=best)
    return best


def _exact_where_near(px, py, yaw, rough: np.ndarray, exact) -> np.ndarray:
    """rough 是偏保守的粗略净空；只有可能靠近障碍的位置才用 exact 细算。"""
    px, py, yaw, rough = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (px, py, yaw, rough)))
    if px.size <= 64:
        return exact(px, py, yaw)
    near = rough < _FAR_M
    out = rough.copy()
    if np.any(near):
        out[near] = exact(px[near], py[near], yaw[near])
    return out


def gap_to_circle(px, py, yaw, ox, oy, radius: float, posture: str, height_m: float) -> np.ndarray:
    """机身表面到圆形障碍（行人、尚未看清的障碍）的距离，负值表示侵入。"""
    # 圆心可能随时间移动：换到以圆心为原点的坐标里算
    dx, dy = np.asarray(px, dtype=np.float64) - ox, np.asarray(py, dtype=np.float64) - oy
    reach = reach_table(posture, height_m)
    return _exact_where_near(
        dx, dy, yaw, np.hypot(dx, dy) - radius - turning_radius_m(posture, height_m),
        lambda x, y, w: _separation(x, y, w, reach, lambda nx, ny, _: -radius),
    )


def gap_to_rect(px, py, yaw, rect, posture: str) -> np.ndarray:
    """机身表面到固定矩形物体（货架、工作台、输送线）的距离，负值表示侵入。"""
    dx, dy = np.asarray(px, dtype=np.float64) - rect.cx, np.asarray(py, dtype=np.float64) - rect.cy
    reach = reach_table(posture, rect.z_max)
    rough = np.hypot(np.maximum(np.abs(dx) - rect.hx, 0.0), np.maximum(np.abs(dy) - rect.hy, 0.0))
    return _exact_where_near(
        dx, dy, yaw, rough - turning_radius_m(posture, rect.z_max),
        lambda x, y, w: _separation(x, y, w, reach, lambda nx, ny, _: -np.abs(nx) * rect.hx - np.abs(ny) * rect.hy),
    )


def gap_to_shape(px, py, yaw, shape: SeenShape, posture: str) -> np.ndarray:
    """机身表面到雷达所见轮廓的距离：各高度层分别比较，矮的部分只与腿脚比，高的部分才与手臂比。"""
    px, py, yaw = (np.asarray(v, dtype=np.float64) for v in (px, py, yaw))
    best = None
    for layer, extent in shape.layers():
        reach = np.array(_REACH_M[posture][layer], dtype=np.float64)
        g = _separation(px, py, yaw, reach, shape.near_side_fn(extent, yaw))
        best = g if best is None else np.minimum(best, g)
    return best


def gap_to_obstacle(px, py, yaw, obs, posture: str, ox=None, oy=None) -> np.ndarray:
    """机身表面到任一障碍的距离；ox/oy 给出行人在未来时刻的预测位置。"""
    if getattr(obs, "shape", None) is None:
        return gap_to_circle(px, py, yaw, obs.x if ox is None else ox, obs.y if oy is None else oy, obs.radius, posture, obs.z_max)
    rough = np.hypot(np.asarray(px) - obs.x, np.asarray(py) - obs.y) - obs.radius - turning_radius_m(posture, obs.z_max)
    return _exact_where_near(px, py, yaw, rough, lambda x, y, w: gap_to_shape(x, y, w, obs.shape, posture))


def nearest_gap(pose, obstacles, posture: str) -> float:
    """机器人站在 pose 时，到最近障碍的距离；没有障碍时为无穷大。"""
    return min((float(gap_to_obstacle(pose.x, pose.y, pose.yaw, o, posture)) for o in obstacles), default=math.inf)


def slide_until_clear(pose, obstacles, posture: str, direction_xy: Tuple[float, float], min_gap_m: float):
    """沿给定方向（可正可负）挪动最小的距离，使 pose 与障碍保持 min_gap_m；做不到时取空隙最大的位置。"""
    best, best_gap = pose, -math.inf
    for shift in sorted(np.arange(-0.60, 0.601, 0.05), key=abs):
        cand = type(pose)(x=pose.x + float(shift) * direction_xy[0], y=pose.y + float(shift) * direction_xy[1], yaw=pose.yaw)
        gap = nearest_gap(cand, obstacles, posture)
        if gap >= min_gap_m:
            return cand
        if gap > best_gap + 0.01:
            best, best_gap = cand, gap
    return best
