"""抓取前运动学预演：用机器人自身关节/机身位姿与已知货架几何，检查手臂能否不碰层板地到达抓取位姿。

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
from control.trajectory import interpolate_pose
from interfaces import DualArmTargets

ARM_GEOM_NAMES = ("l_upperarm_col", "l_forearm_col", "left_wrist_col", "r_upperarm_col", "r_forearm_col", "right_wrist_col")
_UPPER_RACK_GEOM_RE = re.compile(r"^rack(_\d+)?_(upper_shelf|post_\w+)$")


@dataclass
class PreGraspCheckResult:
    """预演结果；stand_dist_correction_m > 0 表示应站远一些，< 0 表示应站近一些。

    ok=False 且 blocking=False 表示没有预测到碰撞，只是间隙小于期望余量。
    """

    ok: bool
    arm_clearance_m: float
    ik_error_m: float
    stand_dist_correction_m: float = 0.0
    reason: str = "ok"
    blocking: bool = False


def capsule_box_gap(
    p_center: np.ndarray, axis: np.ndarray, half_len: float, radius: float, box_pos: np.ndarray, box_mat: np.ndarray, box_half: np.ndarray
) -> float:
    """胶囊与长方体的有符号间隙（米，负值为穿透）。

    沿胶囊轴线密集采样；MuJoCo 3.2.7 的 mj_geomDistance 在该组合下会返回错误值，故不使用。
    """
    pts = p_center + np.linspace(-half_len, half_len, 41)[:, None] * axis
    q = np.abs((pts - box_pos) @ box_mat) - box_half
    dist = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
    return float(dist.min() - radius)


class PreGraspChecker:
    """在独立 MjData 上预演“当前姿态 → 预抱 → 合拢 → 抬箱”，返回手臂-货架最小间隙与 IK 误差。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        ik: DualArmIK,
        base_free_qpos_adr: int,
        min_clearance_m: float,
        max_ik_error_m: float,
        reach_back_m: float = 0.0,
        stand_correction_m: float = 0.03,
        hands_fwd_ref_m: float = 0.56,
    ) -> None:
        self.model = model
        self.ik = ik
        self.base_adr = int(base_free_qpos_adr)
        self.min_clearance_m = float(min_clearance_m)
        self.max_ik_error_m = float(max_ik_error_m)
        self.reach_back_m = float(reach_back_m)
        self.stand_correction_m = float(stand_correction_m)
        self.hands_fwd_ref_m = float(hands_fwd_ref_m)
        self._data = mujoco.MjData(model)

        names = [model.geom(i).name for i in range(model.ngeom)]
        self._arm_geoms: List[int] = [names.index(n) for n in ARM_GEOM_NAMES]
        self._rack_geoms: List[int] = [i for i, n in enumerate(names) if _UPPER_RACK_GEOM_RE.match(n)]
        if not self._rack_geoms:
            raise ValueError("MJCF 中未找到上层货架层板/立柱几何体")

    def _arm_rack_gap(self) -> float:
        m, d = self.model, self._data
        gap = math.inf
        for a in self._arm_geoms:
            center, axis = d.geom_xpos[a], d.geom_xmat[a].reshape(3, 3)[:, 2]
            radius, half_len = float(m.geom_size[a][0]), float(m.geom_size[a][1])
            for r in self._rack_geoms:
                if float(np.linalg.norm(d.geom_xpos[r] - center)) > float(np.linalg.norm(m.geom_size[r])) + half_len + radius + 0.10:
                    continue
                gap = min(
                    gap,
                    capsule_box_gap(center, axis, half_len, radius, d.geom_xpos[r], d.geom_xmat[r].reshape(3, 3), m.geom_size[r]),
                )
        return gap

    def evaluate(
        self,
        data: mujoco.MjData,
        targets: Sequence[DualArmTargets],
        q_seed_left: Optional[Sequence[float]] = None,
        q_seed_right: Optional[Sequence[float]] = None,
        com_shift_fwd_m: float = 0.0,
    ) -> PreGraspCheckResult:
        """依次预演各阶段双手目标。

        reach_back_m 为伸臂时骨盆为保持平衡而后移的经验量；com_shift_fwd_m 为站姿主动前移重心的指令量。
        """
        d = self._data
        d.qpos[:] = data.qpos[:]
        w, x, y, z = d.qpos[self.base_adr + 3 : self.base_adr + 7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        left_b, right_b, _ = self.ik._ensure_bound(self.model)
        ql = np.array(d.qpos[left_b.qpos_indices] if q_seed_left is None else q_seed_left, dtype=np.float64)
        qr = np.array(d.qpos[right_b.qpos_indices] if q_seed_right is None else q_seed_right, dtype=np.float64)
        d.qpos[left_b.qpos_indices], d.qpos[right_b.qpos_indices] = ql, qr
        mujoco.mj_kinematics(self.model, d)

        def _site_pose(site_id: int) -> np.ndarray:
            T = np.eye(4)
            T[:3, :3] = d.site_xmat[site_id].reshape(3, 3)
            T[:3, 3] = d.site_xpos[site_id]
            return T

        way_l = [_site_pose(left_b.site_id)] + [t.T_frame_left for t in targets]
        way_r = [_site_pose(right_b.site_id)] + [t.T_frame_right for t in targets]
        x0, y0 = float(d.qpos[self.base_adr]), float(d.qpos[self.base_adr + 1])
        gap, err = math.inf, 0.0
        for seg in range(len(targets)):
            n_steps = 8 if seg == 0 else 4
            for k in range(1, n_steps + 1):
                s = k / n_steps
                back = (self.reach_back_m - float(com_shift_fwd_m)) * (s if seg == 0 else 1.0)
                d.qpos[self.base_adr] = x0 - back * math.cos(yaw)
                d.qpos[self.base_adr + 1] = y0 - back * math.sin(yaw)
                res = self.ik.solve(
                    self.model,
                    d,
                    interpolate_pose(way_l[seg], way_l[seg + 1], s),
                    interpolate_pose(way_r[seg], way_r[seg + 1], s),
                    q_seed_left=ql,
                    q_seed_right=qr,
                )
                ql, qr = res.q_left, res.q_right
                d.qpos[left_b.qpos_indices], d.qpos[right_b.qpos_indices] = ql, qr
                mujoco.mj_kinematics(self.model, d)
                gap = min(gap, self._arm_rack_gap())
                if k == n_steps:
                    err = max(err, res.left_pos_err_m, res.right_pos_err_m)

        # IK 不可达优先于间隙不足：此时手臂已到极限位形，间隙没有参考意义。按双手前向距离判断该站近还是站远
        if err > self.max_ik_error_m:
            hands_mid = 0.5 * (targets[0].T_frame_left[:2, 3] + targets[0].T_frame_right[:2, 3])
            hands_fwd_m = float((hands_mid - np.array([x0, y0])) @ np.array([math.cos(yaw), math.sin(yaw)]))
            sign = 1.0 if hands_fwd_m < self.hands_fwd_ref_m else -1.0
            return PreGraspCheckResult(
                False, gap, err, sign * self.stand_correction_m, f"双臂无法到达抓取位姿（IK 误差 {1000 * err:.0f} mm）", True
            )
        if gap < self.min_clearance_m:
            return PreGraspCheckResult(
                False, gap, err, self.stand_correction_m, f"前臂与货架间隙不足（{1000 * gap:.0f} mm）", gap < 0.0
            )
        return PreGraspCheckResult(True, gap, err)
