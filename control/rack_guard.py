"""货架护栏：行走途中机身即将贴近货架时，修正速度指令把机身推离，防止上臂/手碰到层板端头与立柱。

全局规划和 MPPI 给出的路径本身已避开货架，但双足步态在转身时会侧漂 0.3 m 以上；
护栏按实测速度预测短时间后的货架间距，在末端对最终指令做一次修正。
只使用已知的货架位置和机器人自身状态估计。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from control.local_mppi_avoidance import StaticRectObstacle
from interfaces import StandPose


@dataclass
class RackGuardConfig:
    limit_carrying_m: float = 0.42      # 机身中心到货架外沿的下限：持箱时肘部外缘 0.39 m
    limit_empty_m: float = 0.48         # 空手摆臂外缘约 0.45 m
    min_limit_m: float = 0.30           # 目标点本身离货架较近时，下限随之放宽，但不低于该值
    lookahead_s: float = 0.50
    push_gain: float = 1.5
    push_max_mps: float = 0.22
    turn_zone_m: float = 0.95           # 持箱时在该距离内限制转身速度，减小转身侧漂
    turn_max_wz_rps: float = 0.40
    steer_wz_rps: float = 0.28          # 贴近货架时让机头朝外偏的角速度（持箱时横移指令响应很弱，靠朝外前行离开）
    steer_outward_sin: float = 0.35     # 机头朝外偏到约 20° 后不再继续转
    vx_range: Tuple[float, float] = (-0.22, 0.30)
    vy_max: float = 0.24


def _rack_gap_and_normal(x: float, y: float, rect: StaticRectObstacle) -> Tuple[float, float, float]:
    """返回 (到货架外沿距离, 由货架指向机身的单位法向)。"""
    px = min(max(x, rect.cx - rect.hx), rect.cx + rect.hx)
    py = min(max(y, rect.cy - rect.hy), rect.cy + rect.hy)
    gap = math.hypot(x - px, y - py)
    if gap < 1e-6:
        return 0.0, (1.0 if x >= rect.cx else -1.0), 0.0
    return gap, (x - px) / gap, (y - py) / gap


def guard_rack_clearance(
    pose: StandPose,
    cmd: Tuple[float, float, float],
    body_vel_xy: Tuple[float, float],
    racks: Sequence[StaticRectObstacle],
    carrying: bool,
    target: Optional[StandPose] = None,
    cfg: Optional[RackGuardConfig] = None,
) -> Tuple[float, float, float]:
    """修正机身系速度指令 (vx, vy, wz)，使预测的货架间距不低于下限；间距充足时原样返回。"""
    c = cfg or RackGuardConfig()
    cy, sy = math.cos(pose.yaw), math.sin(pose.yaw)
    vx, vy, wz = (float(v) for v in cmd)
    changed = False
    for rect in racks:
        gap, nx, ny = _rack_gap_and_normal(pose.x, pose.y, rect)
        if gap > 1.5:
            continue
        limit = c.limit_carrying_m if carrying else c.limit_empty_m
        if target is not None:
            limit = min(limit, max(c.min_limit_m, _rack_gap_and_normal(target.x, target.y, rect)[0] - 0.02))
        if carrying and gap < c.turn_zone_m:
            wz = float(np.clip(wz, -c.turn_max_wz_rps, c.turn_max_wz_rps))
        # 货架外法向在机身系下的分量
        bx, by = cy * nx + sy * ny, -sy * nx + cy * ny
        v_out = body_vel_xy[0] * bx + body_vel_xy[1] * by
        gap_pred = gap + min(0.0, v_out) * c.lookahead_s
        if gap_pred >= limit:
            if carrying and gap < c.turn_zone_m and bx < 0.0:
                # 刚离架、仍面向货架转身：不允许朝货架前进；若机身正在后漂，则放行用来抵消后漂的前进指令
                deficit = -0.6 * v_out - (vx * bx + vy * by)
                if deficit > 0.0:
                    vx, vy = vx + deficit * bx, vy + deficit * by
                    changed = True
            continue
        if bx < c.steer_outward_sin:
            turn_dir = 1.0 if by >= 0.0 else -1.0
            wz = turn_dir * max(c.steer_wz_rps, turn_dir * wz)
        need = min(c.push_max_mps, c.push_gain * (limit - gap_pred))
        deficit = need - (vx * bx + vy * by)
        if deficit > 0.0:
            vx, vy = vx + deficit * bx, vy + deficit * by
            changed = True
    if changed:
        vx = float(np.clip(vx, *c.vx_range))
        vy = float(np.clip(vy, -c.vy_max, c.vy_max))
    return vx, vy, wz
