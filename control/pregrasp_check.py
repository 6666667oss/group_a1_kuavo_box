"""抓取前运动学预演：用机器人自身关节/机身位姿与已知货架几何，检查全身能否不碰货架地完成抓取。

三层共用：先按该层的下蹲深度摆好腿和躯干，再依次走完“伸手 -> 合拢 -> 抬箱”，
逐步检查手臂、双手、躯干和腿与各层层板、立柱的间隙。
只使用本体状态、视觉箱位生成的双手目标和固定货架几何，不读取箱体或障碍真值。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

import mujoco
import numpy as np

from control.dual_arm_ik import DualArmIK
from control.squat_controller import FreebaseSquatController
from control.trajectory import interpolate_pose
from interfaces import DualArmTargets

_RACK_GEOM_RE = re.compile(r"^rack(_\d+)?_(\w*shelf|post_\w+)$")


@dataclass
class PreGraspCheckResult:
    """预演结果；stand_dist_correction_m > 0 表示应站远一些，< 0 表示应站近一些。

    ok=False 且 blocking=False 表示没有预测到碰撞，只是间隙小于期望余量。
    """

    ok: bool
    clearance_m: float
    ik_error_m: float
    stand_dist_correction_m: float = 0.0
    reason: str = "ok"
    blocking: bool = False


def _geom_sample_points(geom_type: int, size: np.ndarray) -> tuple[np.ndarray, float]:
    """把一个碰撞体换成“若干采样点 + 膨胀半径”（局部系）。"""
    G = mujoco.mjtGeom
    if geom_type in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
        half = size[1] if geom_type == G.mjGEOM_CAPSULE else max(size[1] - size[0], 0.0)
        return np.linspace(-half, half, 21)[:, None] * np.array([0.0, 0.0, 1.0]), float(size[0])
    if geom_type == G.mjGEOM_SPHERE:
        return np.zeros((1, 3)), float(size[0])
    if geom_type == G.mjGEOM_BOX:
        grid = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
        return np.array(grid, dtype=np.float64) * size, 0.0
    if geom_type == G.mjGEOM_ELLIPSOID:
        az, el = np.meshgrid(np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False), np.linspace(-math.pi / 2, math.pi / 2, 9))
        unit = np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], axis=-1).reshape(-1, 3)
        return unit * size, 0.0
    raise ValueError(f"不支持的机身碰撞体类型: {geom_type}")


def points_box_gap(points: np.ndarray, radii: np.ndarray, box_pos: np.ndarray, box_mat: np.ndarray, box_half: np.ndarray) -> np.ndarray:
    """各采样点（带膨胀半径）到长方体的有符号间隙（米，负值为穿透）。

    MuJoCo 3.2.7 的 mj_geomDistance 在胶囊-长方体组合下会返回错误值，故不使用。
    """
    q = np.abs((points - box_pos) @ box_mat) - box_half
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0) - radii


class PreGraspChecker:
    """在独立 MjData 上预演抓取全过程，返回全身与货架的最小间隙和 IK 误差。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        ik: DualArmIK,
        base_free_qpos_adr: int,
        leg_qpos_adrs: Sequence[int],
        min_clearance_m: float,
        max_ik_error_m: float,
        reach_back_m: float = 0.0,
        lift_sway_m: float = 0.0,
        stand_correction_m: float = 0.03,
    ) -> None:
        self.model = model
        self.ik = ik
        self.base_adr = int(base_free_qpos_adr)
        self.leg_adrs = [int(a) for a in leg_qpos_adrs]
        self.min_clearance_m = float(min_clearance_m)
        self.max_ik_error_m = float(max_ik_error_m)
        self.reach_back_m = float(reach_back_m)
        self.lift_sway_m = float(lift_sway_m)
        self.stand_correction_m = float(stand_correction_m)
        self._data = mujoco.MjData(model)

        base_joint = int(np.flatnonzero(model.jnt_qposadr == self.base_adr)[0])
        robot_root = int(model.body_rootid[model.jnt_bodyid[base_joint]])
        names = [model.geom(i).name for i in range(model.ngeom)]
        self._robot_geoms: List[int] = [
            i for i in range(model.ngeom) if model.body_rootid[model.geom_bodyid[i]] == robot_root and (model.geom_contype[i] or model.geom_conaffinity[i])
        ]
        self._robot_names = [names[i] or f"geom{i}" for i in self._robot_geoms]
        pts, radii, owner = [], [], []
        for k, i in enumerate(self._robot_geoms):
            p, r = _geom_sample_points(int(model.geom_type[i]), model.geom_size[i])
            pts.append(p)
            radii.append(np.full(len(p), r))
            owner.append(np.full(len(p), k))
        self._local_pts, self._radii, self._owner = np.concatenate(pts), np.concatenate(radii), np.concatenate(owner)
        self._rack_geoms: List[int] = [i for i, n in enumerate(names) if _RACK_GEOM_RE.match(n)]
        if not self._rack_geoms:
            raise ValueError("MJCF 中未找到货架层板/立柱几何体")
        self._rack_names = {i: names[i] for i in self._rack_geoms}

    def _rack_gap(self) -> tuple[float, str]:
        """当前姿态下全身与货架的最小间隙，以及是哪个部位离哪块板最近。"""
        m, d = self.model, self._data
        g = np.asarray(self._robot_geoms)[self._owner]
        world = d.geom_xpos[g] + np.einsum("nij,nj->ni", d.geom_xmat[g].reshape(-1, 3, 3), self._local_pts)
        base_xy = d.qpos[self.base_adr : self.base_adr + 2]
        best, who = math.inf, ""
        for r in self._rack_geoms:
            if float(np.linalg.norm(d.geom_xpos[r][:2] - base_xy)) > 1.8:
                continue
            gaps = points_box_gap(world, self._radii, d.geom_xpos[r], d.geom_xmat[r].reshape(3, 3), m.geom_size[r])
            k = int(np.argmin(gaps))
            if gaps[k] < best:
                best, who = float(gaps[k]), f"{self._robot_names[self._owner[k]]} 与 {self._rack_names[r]}"
        return best, who

    def _apply_squat(self, yaw: float, depth_m: float) -> None:
        """把腿和躯干摆成下蹲 depth_m 后的姿态，与下蹲控制器同一套公式。"""
        d = self._data
        q = d.qpos[self.leg_adrs]
        stand = [0.5 * float(q[2 + j] + q[8 + j]) for j in range(3)]
        q_h, q_k, q_a = FreebaseSquatController.squat_leg_angles(stand, depth_m)
        lean = FreebaseSquatController.squat_lean_rad(depth_m)
        for side in (0, 6):
            q[side + 2 : side + 5] = q_h - lean, q_k, q_a
        d.qpos[self.leg_adrs] = q
        d.qpos[self.base_adr + 2] -= depth_m
        cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(lean / 2), math.sin(lean / 2)
        d.qpos[self.base_adr + 3 : self.base_adr + 7] = cy * cp, -sy * sp, cy * sp, sy * cp

    def evaluate(
        self,
        data: mujoco.MjData,
        targets: Sequence[DualArmTargets],
        q_seed_left: Optional[Sequence[float]] = None,
        q_seed_right: Optional[Sequence[float]] = None,
        com_shift_fwd_m: float = 0.0,
        squat_depth_m: float = 0.0,
    ) -> PreGraspCheckResult:
        """依次预演各阶段双手目标；不合格时再试站近、站远一步，给出更好的方向。

        reach_back_m、lift_sway_m 为伸臂和抬起箱体时骨盆为保持平衡而后移的实测量；com_shift_fwd_m 为站姿主动前移重心的指令量。
        """

        def _at(back_m: float) -> tuple[float, str, float, float]:
            back_total_m = self.reach_back_m - float(com_shift_fwd_m)
            gap, who, err = self._rehearse(data, targets, q_seed_left, q_seed_right, back_total_m, float(squat_depth_m), back_m)
            return gap, who, err, max(err - self.max_ik_error_m, 0.0) + max(self.min_clearance_m - gap, 0.0)

        gap, who, err, shortfall = _at(0.0)
        if shortfall <= 0.0:
            return PreGraspCheckResult(True, gap, err)
        step = self.stand_correction_m
        correction = step if _at(step)[3] <= _at(-step)[3] else -step
        if err > self.max_ik_error_m:
            return PreGraspCheckResult(False, gap, err, correction, f"双臂无法到达抓取位姿（IK 误差 {1000 * err:.0f} mm）", True)
        return PreGraspCheckResult(False, gap, err, correction, f"{who} 间隙不足（{1000 * gap:.0f} mm）", gap < 0.0)

    def _rehearse(
        self,
        data: mujoco.MjData,
        targets: Sequence[DualArmTargets],
        q_seed_left: Optional[Sequence[float]],
        q_seed_right: Optional[Sequence[float]],
        reach_back_m: float,
        squat_depth_m: float,
        stand_back_m: float,
    ) -> tuple[float, str, float]:
        """从比当前站位再靠后 stand_back_m 处走完整个抓取过程，返回（最小间隙, 是哪两处, 最大 IK 误差）。"""
        d = self._data
        d.qpos[:] = data.qpos[:]
        w, x, y, z = d.qpos[self.base_adr + 3 : self.base_adr + 7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        left_b, right_b, _ = self.ik._ensure_bound(self.model)
        ql = np.array(d.qpos[left_b.qpos_indices] if q_seed_left is None else q_seed_left, dtype=np.float64)
        qr = np.array(d.qpos[right_b.qpos_indices] if q_seed_right is None else q_seed_right, dtype=np.float64)
        d.qpos[left_b.qpos_indices], d.qpos[right_b.qpos_indices] = ql, qr
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        d.qpos[self.base_adr : self.base_adr + 2] -= stand_back_m * fwd
        if squat_depth_m > 0.0:
            self._apply_squat(yaw, squat_depth_m)
        mujoco.mj_kinematics(self.model, d)

        def _site_pose(site_id: int) -> np.ndarray:
            T = np.eye(4)
            T[:3, :3] = d.site_xmat[site_id].reshape(3, 3)
            T[:3, 3] = d.site_xpos[site_id]
            return T

        way_l = [_site_pose(left_b.site_id)] + [t.T_frame_left for t in targets]
        way_r = [_site_pose(right_b.site_id)] + [t.T_frame_right for t in targets]
        x0, y0 = float(d.qpos[self.base_adr]), float(d.qpos[self.base_adr + 1])
        (gap, who), err = self._rack_gap(), 0.0
        for seg in range(len(targets)):
            n_steps = 8 if seg == 0 else 4
            for k in range(1, n_steps + 1):
                s = k / n_steps
                back = reach_back_m * (s if seg == 0 else 1.0) + (self.lift_sway_m * s if targets[seg].phase == "LIFT_BOX" else 0.0)
                d.qpos[self.base_adr : self.base_adr + 2] = np.array([x0, y0]) - back * fwd
                T_l = interpolate_pose(way_l[seg], way_l[seg + 1], s)
                T_r = interpolate_pose(way_r[seg], way_r[seg + 1], s)
                res = self.ik.solve(self.model, d, T_l, T_r, q_seed_left=ql, q_seed_right=qr)
                ql, qr = res.q_left, res.q_right
                d.qpos[left_b.qpos_indices], d.qpos[right_b.qpos_indices] = ql, qr
                mujoco.mj_kinematics(self.model, d)
                now = self._rack_gap()
                if now[0] < gap:
                    gap, who = now
                if k == n_steps:
                    err = max(err, float(res.left_pos_err_m), float(res.right_pos_err_m))
        return gap, who, err
