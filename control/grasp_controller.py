"""M4：双臂抱紧控制、持箱基座随动更新、真实 MuJoCo 双侧接触校验与门控辅助管理。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from control.trajectory import rotmat_to_quat
from interfaces import GraspFeedback


@dataclass
class AssistanceEvent:
    """抓取辅助（如门控 weld）启用或解除的审计记录，用于报告与日志披露。"""

    time_s: float
    action: str  # "ENABLE" 或 "RELEASE"
    mode: str
    eq_name: str
    reason: str


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_mul(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = qa
    w2, x2, y2, z2 = qb
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


class GraspController:
    """双臂物理抱取、持箱基座随动与门控辅助控制器。"""

    def __init__(self, control_config: Optional[Dict[str, Any]] = None) -> None:
        self.config = control_config or {}
        ctrl_cfg = self.config.get("control", {})
        self.assistance_mode: str = str(ctrl_cfg.get("assistance_mode", "none"))
        self.weld_eq_name: str = str(ctrl_cfg.get("weld_eq_name", "box_grasp_weld"))
        self.min_contact_hold_s: float = float(ctrl_cfg.get("min_contact_hold_s", 0.3))
        self.contact_force_thresh_n: float = float(ctrl_cfg.get("contact_force_thresh_n", 1.0))
        self.force_check = bool(ctrl_cfg.get("force_check", False))
        self.pad_force_thresh_n = float(ctrl_cfg.get("pad_force_thresh_n", self.contact_force_thresh_n))
        if self.force_check and (not math.isfinite(self.pad_force_thresh_n) or self.pad_force_thresh_n <= 0.):
            raise ValueError("指垫法向力门槛必须为有限正数")
        self.table_support_force_thresh_n: float = float(ctrl_cfg.get("table_support_force_thresh_n", 2.0))
        self.table_support_hold_s: float = float(ctrl_cfg.get("table_support_hold_s", 0.08))
        self.base_level_alpha: float = float(ctrl_cfg.get("base_level_alpha", 0.25))

        self.T_base_left_hold: Optional[np.ndarray] = None
        self.T_base_right_hold: Optional[np.ndarray] = None
        self._filtered_base_z: Optional[float] = None
        self._both_contact_since_s: Optional[float] = None
        self._table_support_since_s: Optional[float] = None
        self._assistance_active: bool = False
        self.assist_events: List[AssistanceEvent] = []

    def reset(self) -> None:
        """复位持箱相对位姿、接触计时器与辅助状态。"""
        self.T_base_left_hold = None
        self.T_base_right_hold = None
        self._filtered_base_z = None
        self._both_contact_since_s = None
        self._table_support_since_s = None
        self._assistance_active = False
        self.assist_events = []

    def make_level_base_frame(self, T_world_base: np.ndarray) -> np.ndarray:
        """剥离基座起伏与俯仰/侧倾，构造平滑水平基座参考系（任务书 §3.4）。"""
        T_raw = np.asarray(T_world_base, dtype=np.float64).reshape(4, 4)
        yaw = math.atan2(float(T_raw[1, 0]), float(T_raw[0, 0]))
        c, s = math.cos(yaw), math.sin(yaw)

        z_raw = float(T_raw[2, 3])
        if self._filtered_base_z is None:
            self._filtered_base_z = z_raw
        else:
            a = max(0.0, min(1.0, self.base_level_alpha))
            self._filtered_base_z = (1.0 - a) * self._filtered_base_z + a * z_raw

        T_level = np.eye(4, dtype=np.float64)
        T_level[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_level[0, 3] = T_raw[0, 3]
        T_level[1, 3] = T_raw[1, 3]
        T_level[2, 3] = self._filtered_base_z
        return T_level

    def latch_hold_poses(
        self,
        T_world_base: np.ndarray,
        T_world_left: np.ndarray,
        T_world_right: np.ndarray,
    ) -> None:
        """在抬升稳定时保存左右手相对平滑水平基座的目标位姿。"""
        self._filtered_base_z = float(np.asarray(T_world_base, dtype=np.float64)[2, 3])
        T_level = self.make_level_base_frame(T_world_base)
        T_base_world = np.linalg.inv(T_level)
        self.T_base_left_hold = T_base_world @ np.asarray(T_world_left, dtype=np.float64).reshape(4, 4)
        self.T_base_right_hold = T_base_world @ np.asarray(T_world_right, dtype=np.float64).reshape(4, 4)

    def compute_hold_targets(self, T_world_base: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """持箱转运期间每周期更新：T_world_hand(t) = T_level_base(t) @ T_base_hand_hold。"""
        if self.T_base_left_hold is None or self.T_base_right_hold is None:
            raise RuntimeError("尚未调用 latch_hold_poses() 记录持箱相对位姿")
        T_level = self.make_level_base_frame(T_world_base)
        return T_level @ self.T_base_left_hold, T_level @ self.T_base_right_hold

    @staticmethod
    def _resolve_geom_ids(model: mujoco.MjModel, geom_names: Iterable[str]) -> set[int]:
        ids: set[int] = set()
        for name in geom_names:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid < 0:
                raise ValueError(f"MJCF 中未找到碰撞体 geom: {name}")
            ids.add(int(gid))
        return ids

    def evaluate_mujoco_contacts(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        left_hand_geoms: Sequence[str],
        right_hand_geoms: Sequence[str],
        box_geoms: Sequence[str],
        workbench_geoms: Sequence[str] = (),
    ) -> Dict[str, float]:
        """遍历 data.contact 并调用 mj_contactForce 统计左掌、右掌与台面接触法向力（N）。"""
        left_ids = self._resolve_geom_ids(model, left_hand_geoms)
        right_ids = self._resolve_geom_ids(model, right_hand_geoms)
        box_ids = self._resolve_geom_ids(model, box_geoms)
        wb_ids = self._resolve_geom_ids(model, workbench_geoms)

        left_force = 0.0
        right_force = 0.0
        left_pad = right_pad = 0.
        table_force = 0.0
        force_buf = np.zeros(6, dtype=np.float64)

        for i in range(int(data.ncon)):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            involves_box = (g1 in box_ids) or (g2 in box_ids)
            if not involves_box:
                continue

            other = g2 if g1 in box_ids else g1
            mujoco.mj_contactForce(model, data, i, force_buf)
            normal_n = float(abs(force_buf[0]))
            # 只对目标箱和指垫的实际有效接触计数。保留全手力用于原有脱手和松手检测。
            if self.force_check and c.efc_address >= 0 and c.dist <= 0. and np.isfinite(normal_n):
                if other in left_ids or other in right_ids:
                    name = model.geom(other).name
                    if name.endswith(("_index_col", "_middle_col", "_ring_col", "_pinky_col")):
                        if other in left_ids:
                            left_pad += normal_n
                        elif other in right_ids:
                            right_pad += normal_n

            if other in left_ids:
                left_force += normal_n
            elif other in right_ids:
                right_force += normal_n
            elif other in wb_ids:
                table_force += normal_n

        values = {
            "left_force_n": left_force,
            "right_force_n": right_force,
            "table_support_force_n": table_force,
        }
        if self.force_check:
            values.update(left_pad_force_n=left_pad, right_pad_force_n=right_pad)
        return values

    def update_feedback(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        now_s: float,
        targets_reached: bool,
        ik_converged: bool,
        left_tracking_error_m: float,
        right_tracking_error_m: float,
        left_hand_geoms: Sequence[str],
        right_hand_geoms: Sequence[str],
        box_geoms: Sequence[str],
        workbench_geoms: Sequence[str] = (),
        box_body_name: str = "blue_box",
        rack_box_init_z_m: Optional[float] = None,
    ) -> GraspFeedback:
        """汇总真实 MuJoCo 接触力、持续保持时间与箱体抬升高度，生成 GraspFeedback。"""
        forces = self.evaluate_mujoco_contacts(
            model=model,
            data=data,
            left_hand_geoms=left_hand_geoms,
            right_hand_geoms=right_hand_geoms,
            box_geoms=box_geoms,
            workbench_geoms=workbench_geoms,
        )
        left_ok = forces["left_force_n"] >= self.contact_force_thresh_n
        right_ok = forces["right_force_n"] >= self.contact_force_thresh_n
        table_raw_ok = forces["table_support_force_n"] >= self.table_support_force_thresh_n

        contact_ok = left_ok and right_ok
        if self.force_check:
            contact_ok = (contact_ok and forces["left_pad_force_n"] >= self.pad_force_thresh_n
                          and forces["right_pad_force_n"] >= self.pad_force_thresh_n)
        if contact_ok:
            if self._both_contact_since_s is None:
                self._both_contact_since_s = float(now_s)
            both_stable = (float(now_s) - self._both_contact_since_s) >= self.min_contact_hold_s
        else:
            self._both_contact_since_s = None
            both_stable = False

        if table_raw_ok:
            if self._table_support_since_s is None:
                self._table_support_since_s = float(now_s)
            table_confirmed = (float(now_s) - self._table_support_since_s) >= (self.table_support_hold_s - 1e-9)
        else:
            self._table_support_since_s = None
            table_confirmed = False

        extra: Dict[str, Any] = {
            **forces,
            "table_support_raw": table_raw_ok,
            "table_support_confirmed": table_confirmed,
        }
        if self.force_check:
            extra.update(pad_force_thresh_n=self.pad_force_thresh_n,
                         pad_hold_s=(float(now_s) - self._both_contact_since_s
                                     if self._both_contact_since_s is not None else 0.))

        if rack_box_init_z_m is not None:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, box_body_name)
            if bid >= 0:
                box_pos = data.xpos[bid]
                extra["box_lift_height_m"] = float(box_pos[2] - rack_box_init_z_m)

        return GraspFeedback(
            targets_reached=targets_reached,
            left_contact=left_ok,
            right_contact=right_ok,
            both_contact_stable=both_stable,
            box_slip_detected=False,
            ik_converged=ik_converged,
            left_tracking_error_m=float(left_tracking_error_m),
            right_tracking_error_m=float(right_tracking_error_m),
            assistance_active=self._assistance_active,
            extra=extra,
        )

    def try_enable_assistance(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        now_s: float,
        feedback: GraspFeedback,
        anchor_body_name: str,
        box_body_name: str = "blue_box",
    ) -> bool:
        """门控启用抓取辅助（仅 assistance_mode == 'gated_weld' 且双侧接触已稳定时允许）。"""
        if self.assistance_mode != "gated_weld":
            return False
        if not feedback.both_contact_stable:
            return False

        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, self.weld_eq_name)
        if eq_id < 0:
            raise ValueError(f"MJCF 中未找到 equality 约束: {self.weld_eq_name}")

        anchor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, anchor_body_name)
        box_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, box_body_name)
        if anchor_id < 0 or box_id < 0:
            raise ValueError(f"未找到锚点或箱体刚体: {anchor_body_name}, {box_body_name}")

        # 计算当前世界系下 box 相对 anchor 的真实相对位姿，写入 eq_data 防止瞬移拉扯
        p1 = data.xpos[anchor_id]
        R1 = data.xmat[anchor_id].reshape(3, 3)
        q1 = rotmat_to_quat(R1)

        p2 = data.xpos[box_id]
        R2 = data.xmat[box_id].reshape(3, 3)
        q2 = rotmat_to_quat(R2)

        # MuJoCo weld relpose = inv(T1) * T2 -> (p_rel, q_rel)
        p_rel = R1.T @ (p2 - p1)
        q_rel = _quat_mul(_quat_conjugate(q1), q2)

        # MuJoCo eq_data[eq_id]: [anchor(0:3), relpose_pos(3:6), relpose_quat(6:10), ...]
        model.eq_data[eq_id, 0:3] = 0.0
        model.eq_data[eq_id, 3:6] = p_rel
        model.eq_data[eq_id, 6:10] = q_rel

        data.eq_active[eq_id] = 1
        self._assistance_active = True
        self.assist_events.append(
            AssistanceEvent(
                time_s=float(now_s),
                action="ENABLE",
                mode=self.assistance_mode,
                eq_name=self.weld_eq_name,
                reason="双侧手-箱接触稳定后按门控开启辅助约束",
            )
        )
        return True

    def release_assistance(self, model: mujoco.MjModel, data: mujoco.MjData, now_s: float) -> bool:
        """解除抓取辅助约束并记录审计事件。"""
        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, self.weld_eq_name)
        if eq_id >= 0:
            data.eq_active[eq_id] = 0
        was_active = self._assistance_active
        self._assistance_active = False
        if was_active:
            self.assist_events.append(
                AssistanceEvent(
                    time_s=float(now_s),
                    action="RELEASE",
                    mode=self.assistance_mode,
                    eq_name=self.weld_eq_name,
                    reason="台面承重确认后解除辅助约束",
                )
            )
        return True

    def evaluate_contacts(self, robot_state: Dict[str, Any]) -> GraspFeedback:
        """兼容离线字典输入的轻量接口（在线 MuJoCo 仿真优先使用 update_feedback）。"""
        left_ok = bool(robot_state.get("left_contact", False))
        right_ok = bool(robot_state.get("right_contact", False))
        return GraspFeedback(
            targets_reached=bool(robot_state.get("targets_reached", False)),
            left_contact=left_ok,
            right_contact=right_ok,
            both_contact_stable=(left_ok and right_ok),
            box_slip_detected=bool(robot_state.get("box_slip_detected", False)),
            ik_converged=bool(robot_state.get("ik_converged", True)),
            assistance_active=self._assistance_active,
        )
