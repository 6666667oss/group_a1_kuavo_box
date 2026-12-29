"""M3：箱体局部系 -> 世界系左右手抓点与阶段目标生成。

已锁定的局部坐标系契约（configs/scene_config.yaml）：
- 箱体局部系 box：+X 短边前向 (W=0.24 m)，+Y 长边左向 (L=0.34 m)，+Z 顶面向上 (H=0.18 m)。
- 左手末端 ee_left：位于箱体 +Y 侧，掌心法向为 -Y_ee（与 box 同向对齐时掌心正对箱面）。
- 右手末端 ee_right：位于箱体 -Y 侧，掌心法向为 +Y_ee（与 box 同向对齐时掌心正对箱面）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from interfaces import BoxDetection, DualArmTargets, StandPose


def rot_z(yaw_rad: float) -> np.ndarray:
    """绕 Z 轴旋转 yaw_rad（弧度）的 3x3 旋转矩阵。"""
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def rot_y(pitch_rad: float) -> np.ndarray:
    """绕 Y 轴旋转 pitch_rad（弧度）的 3x3 旋转矩阵。"""
    c = math.cos(pitch_rad)
    s = math.sin(pitch_rad)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )


def make_transform(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    """由 3x3 旋转矩阵与 3D 平移向量构建 4x4 齐次变换矩阵。"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def pose_to_transform(x: float, y: float, z: float, yaw_rad: float) -> np.ndarray:
    """由平面位姿 (x, y, z, yaw) 构建 4x4 齐次变换矩阵 T_world_frame。"""
    return make_transform(rot_z(yaw_rad), [x, y, z])


class GraspPointGenerator:
    """生成预抱、闭合、抬升、调向、落台、撤臂与安全收臂阶段的 DualArmTargets。"""

    def __init__(
        self,
        scene_config: Optional[Dict[str, Any]] = None,
        control_config: Optional[Dict[str, Any]] = None,
        R_ee_left_offset: Optional[np.ndarray] = None,
        R_ee_right_offset: Optional[np.ndarray] = None,
    ) -> None:
        self.scene_config = scene_config or {}
        self.control_config = control_config or {}

        frame_cfg = self.scene_config.get("frame_conventions", {})
        self.grasp_span_axis: str = str(frame_cfg.get("grasp_span_axis", "L")).upper()

        plan_cfg = self.control_config.get("planning", {})
        ctrl_cfg = self.control_config.get("control", {})
        self.pre_grasp_offset_m: float = float(plan_cfg.get("pre_grasp_offset_m", 0.08))
        self.palm_contact_offset_m: float = float(plan_cfg.get("palm_contact_offset_m", 0.005))
        self.grasp_squeeze_m: float = float(plan_cfg.get("grasp_squeeze_m", 0.008))
        self.grasp_x_offset_m: float = float(plan_cfg.get("grasp_x_offset_m", 0.0))
        self.grasp_z_offset_m: float = float(plan_cfg.get("grasp_z_offset_m", 0.0))
        self.grasp_pitch_deg: float = float(plan_cfg.get("grasp_pitch_deg", 0.0))
        self.grasp_toe_in_deg: float = float(plan_cfg.get("grasp_toe_in_deg", 0.0))
        self.lift_height_m: float = float(plan_cfg.get("lift_height_m", 0.12))
        self.place_hover_height_m: float = float(plan_cfg.get("place_hover_height_m", 0.10))
        self.release_retreat_offset_m: float = float(plan_cfg.get("release_retreat_offset_m", 0.10))
        safe_xyz = plan_cfg.get("safe_posture_base_xyz", [0.28, 0.28, 0.98])
        self.safe_posture_base_xyz = [float(safe_xyz[0]), float(safe_xyz[1]), float(safe_xyz[2])]
        self.close_duration_s: float = float(ctrl_cfg.get("interp_close_duration_s", 1.2))
        self.lift_duration_s: float = float(ctrl_cfg.get("interp_lift_duration_s", 1.0))
        self._custom_rot_override: bool = (R_ee_left_offset is not None) or (R_ee_right_offset is not None)

        # 三层自适应抓姿参数（中层保持原基线不变，下层微下俯配合下蹲，上层微上仰适配肩高）
        default_tier_profiles = {
            "low": {
                "grasp_pitch_deg": 20.0,
                "grasp_x_offset_m": -0.024,
                "grasp_z_offset_m": 0.055,
                "lift_height_m": 0.120,
            },
            "mid": {
                "grasp_pitch_deg": self.grasp_pitch_deg,
                "grasp_x_offset_m": self.grasp_x_offset_m,
                "grasp_z_offset_m": self.grasp_z_offset_m,
                "lift_height_m": self.lift_height_m,
            },
            "high": {
                "grasp_pitch_deg": -28.0,
                "grasp_x_offset_m": -0.024,
                "grasp_z_offset_m": 0.030,
                "lift_height_m": 0.130,
            },
        }
        cfg_tiers = plan_cfg.get("tier_grasp_profiles", {})
        self.tier_profiles: Dict[str, Dict[str, Any]] = {}
        for k, v in default_tier_profiles.items():
            merged: Dict[str, Any] = dict(v)
            if isinstance(cfg_tiers.get(k), dict):
                for pk, pv in cfg_tiers[k].items():
                    if isinstance(pv, (int, float)):
                        merged[pk] = float(pv)
                    else:
                        merged[pk] = pv
            self.tier_profiles[k] = merged
        self._last_pick_lift_m: float = self.lift_height_m
        # 仅在调用方显式启用箱沿测量时切换。下层和上层仍使用试验过的关节姿态。
        self.adaptive_grasp = bool(plan_cfg.get("adaptive_grasp", False))
        if self.adaptive_grasp:
            mid = self.tier_profiles["mid"]
            mid.update(grasp_x_offset_m=-.020, grasp_toe_in_deg=24.,
                       grasp_squeeze_m=.030, grip_above_rim_m=.009, place_pitch_deg=mid["grasp_pitch_deg"])
            mid.update(plan_cfg.get("adaptive_mid_profile", {}))
        self._place_squeeze_m: Optional[float] = None
        # 抬箱后箱体至少要离开层板这么高，才算真的抬起来了；上方空间小的层可单独配置
        self._lift_verify_default_m: float = float(plan_cfg.get("lift_verify_range_m", [0.10, 0.15])[0])
        self.lift_verify_min_m: float = self._lift_verify_default_m
        self._last_pick_lift_back_m: float = 0.0
        self._last_pick_lift_min_box_dist_m: float = 0.0
        self._last_place_x_comp_m: float = 0.0
        self._last_place_kwargs: Dict[str, Optional[float]] = {}
        self._last_place_x_offset_m: float = self.grasp_x_offset_m

        # 若未显式传入末端偏置矩阵，则根据可选的指尖内收与手腕俯仰配置构造（两角为0时严格退化为单位阵）
        R_l_default = rot_z(-math.radians(self.grasp_toe_in_deg)) @ rot_y(math.radians(self.grasp_pitch_deg))
        R_r_default = rot_z(math.radians(self.grasp_toe_in_deg)) @ rot_y(math.radians(self.grasp_pitch_deg))
        self.R_ee_left_offset = (
            R_l_default
            if R_ee_left_offset is None
            else np.asarray(R_ee_left_offset, dtype=np.float64).reshape(3, 3)
        )
        self.R_ee_right_offset = (
            R_r_default
            if R_ee_right_offset is None
            else np.asarray(R_ee_right_offset, dtype=np.float64).reshape(3, 3)
        )

    def classify_box_tier(self, box_center_z_m: float) -> str:
        """按箱体中心高度分类上/中/下三层（low < 0.72m / mid ∈ [0.72, 1.10]m / high > 1.10m）。"""
        z = float(box_center_z_m)
        if z < 0.72:
            return "low"
        if z > 1.10:
            return "high"
        return "mid"

    def _profile_for_box_z(self, box_center_z_m: float) -> Dict[str, float]:
        tier = self.classify_box_tier(box_center_z_m)
        return self.tier_profiles[tier]

    def _pick_profile(self, detection: BoxDetection) -> Dict[str, Any]:
        """将分层基准手位转为相对于实测箱口的高度。与箱心无关的俯仰和避障参数保持不变。"""
        profile = self._profile_for_box_z(float(detection.center_world[2]))
        if not self.adaptive_grasp:
            return profile
        size = np.asarray(detection.box_size, dtype=float)
        if not detection.valid or size.shape != (3,) or not np.all(np.isfinite(size) & (size > 0)):
            raise ValueError("自适应抓取要求有效的实测长宽高")
        # 低/高层配置以原 180 mm 标准箱为基准，保持相同的手腕至上沿间距。
        above = float(profile.get("grip_above_rim_m", profile["grasp_z_offset_m"] - .090))
        # 中层上方有第三层板。120 mm 抬升时为拇指保留净空，超高仍由抓前预演否决。
        if profile is self.tier_profiles["mid"]:
            above = min(above, .169 - float(size[2]))
        return dict(profile, grasp_z_offset_m=float(size[2])/2 + above)

    def ee_rot_offsets_for_pitch(
        self,
        pitch_deg: float,
        toe_in_deg: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self._custom_rot_override:
            return self.R_ee_left_offset, self.R_ee_right_offset
        toe_rad = math.radians(self.grasp_toe_in_deg if toe_in_deg is None else float(toe_in_deg))
        R_l = rot_z(-toe_rad) @ rot_y(math.radians(float(pitch_deg)))
        R_r = rot_z(toe_rad) @ rot_y(math.radians(float(pitch_deg)))
        return R_l, R_r

    def _span_half_width(self, box_size: Sequence[float]) -> float:
        """返回沿抓握夹持方向的箱体半宽（m）。box_size 为 [L, W, H]。"""
        length_l = float(box_size[0])
        width_w = float(box_size[1])
        span = length_l if self.grasp_span_axis == "L" else width_w
        return 0.5 * span

    def _box_pair_world(
        self,
        center_world: Sequence[float],
        yaw_world: float,
        box_size: Sequence[float],
        lateral_offset_m: float,
        z_offset_m: Optional[float] = None,
        x_offset_m: Optional[float] = None,
        pitch_deg: Optional[float] = None,
        toe_in_deg: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """在指定箱体位姿两侧生成世界系左右手末端目标位姿矩阵。"""
        T_world_box = pose_to_transform(
            float(center_world[0]),
            float(center_world[1]),
            float(center_world[2]),
            float(yaw_world),
        )
        half_span = self._span_half_width(box_size)
        x_off = self.grasp_x_offset_m if x_offset_m is None else float(x_offset_m)
        z_off = self.grasp_z_offset_m if z_offset_m is None else float(z_offset_m)
        y_dist = half_span + lateral_offset_m

        if pitch_deg is None:
            R_l, R_r = self.R_ee_left_offset, self.R_ee_right_offset
        else:
            R_l, R_r = self.ee_rot_offsets_for_pitch(pitch_deg, toe_in_deg)

        T_box_left = make_transform(R_l, [x_off, y_dist, z_off])
        T_box_right = make_transform(R_r, [x_off, -y_dist, z_off])
        return T_world_box @ T_box_left, T_world_box @ T_box_right

    def make_pre_grasp_targets(self, detection: BoxDetection) -> DualArmTargets:
        """根据箱体位姿与所在层高生成双侧外偏的预抱目标（掌心相向）。"""
        prof = self._pick_profile(detection)
        pre_off = float(prof.get("pre_grasp_offset_m", self.pre_grasp_offset_m))
        T_left, T_right = self._box_pair_world(
            center_world=detection.center_world,
            yaw_world=detection.yaw_world,
            box_size=detection.box_size,
            lateral_offset_m=pre_off,
            z_offset_m=prof["grasp_z_offset_m"],
            x_offset_m=prof["grasp_x_offset_m"],
            pitch_deg=prof["grasp_pitch_deg"],
            toe_in_deg=prof.get("grasp_toe_in_deg"),
        )
        return DualArmTargets(
            phase="PRE_GRASP",
            frame="world",
            T_frame_left=T_left,
            T_frame_right=T_right,
            duration_s=1.0,
        )

    def make_pre_grasp_waypoint(self, detection: BoxDetection, pre_targets: DualArmTargets) -> Optional[DualArmTargets]:
        """生成预抱前的过渡目标：双手先在箱体近侧张开到预抱宽度，再沿箱体前向伸入，避免斜插时手指扫到箱体近侧角。

        仅对配置了 pre_grasp_retract_m 的层生效，否则返回 None。
        """
        retract_m = float(self._profile_for_box_z(float(detection.center_world[2])).get("pre_grasp_retract_m", 0.0))
        if retract_m <= 0.0:
            return None
        back = -retract_m * np.array([math.cos(detection.yaw_world), math.sin(detection.yaw_world), 0.0], dtype=np.float64)
        T_left, T_right = pre_targets.T_frame_left.copy(), pre_targets.T_frame_right.copy()
        T_left[:3, 3] += back
        T_right[:3, 3] += back
        return DualArmTargets(phase="PRE_GRASP", frame="world", T_frame_left=T_left, T_frame_right=T_right, duration_s=0.6)

    def make_close_targets(self, detection: BoxDetection) -> DualArmTargets:
        """生成同步合拢至箱体左右接触面的目标（按层高自适应俯仰与压紧量）。"""
        prof = self._pick_profile(detection)
        self._last_pick_lift_m = float(prof["lift_height_m"])
        self.lift_verify_min_m = float(prof.get("lift_verify_min_m", self._lift_verify_default_m))
        self._last_pick_lift_back_m = float(prof.get("lift_back_m", 0.0))
        self._last_pick_lift_min_box_dist_m = float(prof.get("lift_min_box_dist_m", 0.0))
        self._last_place_x_comp_m = float(prof.get("place_x_comp_m", 0.0))
        # 该层配置了 place_pitch_deg 时，放箱沿用抓取时的手-箱相对位置（掌面牢固贴合、箱体随腕转动），否则用通用放箱姿态
        self._last_place_kwargs = (
            {
                "z_offset_m": prof["grasp_z_offset_m"],
                "pitch_deg": prof["place_pitch_deg"],
                "toe_in_deg": prof.get("grasp_toe_in_deg"),
            }
            if "place_pitch_deg" in prof
            else {}
        )
        self._last_place_x_offset_m = float(
            prof["grasp_x_offset_m"] if "place_pitch_deg" in prof else self.grasp_x_offset_m
        )
        squeeze_m = float(prof.get("grasp_squeeze_m", self.grasp_squeeze_m))
        if self.adaptive_grasp:
            self._place_squeeze_m = float(prof.get("place_squeeze_m", self.grasp_squeeze_m))
        lateral = self.palm_contact_offset_m - squeeze_m
        T_left, T_right = self._box_pair_world(
            center_world=detection.center_world,
            yaw_world=detection.yaw_world,
            box_size=detection.box_size,
            lateral_offset_m=lateral,
            z_offset_m=prof["grasp_z_offset_m"],
            x_offset_m=prof["grasp_x_offset_m"],
            pitch_deg=prof["grasp_pitch_deg"],
            toe_in_deg=prof.get("grasp_toe_in_deg"),
        )
        return DualArmTargets(
            phase="GRASP_CLOSE",
            frame="world",
            T_frame_left=T_left,
            T_frame_right=T_right,
            duration_s=self.close_duration_s,
        )

    def make_lift_targets(
        self,
        close_targets: DualArmTargets,
        lift_m: Optional[float] = None,
        base_pose: Optional[StandPose] = None,
    ) -> DualArmTargets:
        """生成沿世界系 +Z 抬升 10–14 cm 的双手目标（保持合拢压紧，兼顾上层隔板净空）。

        配置了 lift_back_m 的层在抬升同时向机身侧收回少许，避免高位伸臂时肘部伸直进入奇异位形；
        收回后双手与机身的前向距离不小于 lift_min_box_dist_m，防止站得较近时双手被收到胸前过近处。
        """
        dz = self._last_pick_lift_m if lift_m is None else float(lift_m)
        T_left = np.array(close_targets.T_frame_left, dtype=np.float64, copy=True)
        T_right = np.array(close_targets.T_frame_right, dtype=np.float64, copy=True)
        T_left[2, 3] += dz
        T_right[2, 3] += dz
        if base_pose is not None and self._last_pick_lift_back_m > 0.0:
            fwd = np.array([math.cos(base_pose.yaw), math.sin(base_pose.yaw)], dtype=np.float64)
            hands_mid = 0.5 * (T_left[:2, 3] + T_right[:2, 3])
            hands_fwd_m = float((hands_mid - np.array([base_pose.x, base_pose.y])) @ fwd)
            back_m = max(0.0, min(self._last_pick_lift_back_m, hands_fwd_m - self._last_pick_lift_min_box_dist_m))
            T_left[:2, 3] -= back_m * fwd
            T_right[:2, 3] -= back_m * fwd
        return DualArmTargets(
            phase="LIFT_BOX",
            frame=close_targets.frame,
            T_frame_left=T_left,
            T_frame_right=T_right,
            duration_s=self.lift_duration_s,
        )

    def make_align_place_targets(
        self,
        target_center_world: Sequence[float],
        target_yaw_world: float,
        box_size: Sequence[float],
        hover_height_m: Optional[float] = None,
    ) -> DualArmTargets:
        """生成工作台目标区上方悬停并调正长边方向的目标。"""
        hover = self.place_hover_height_m if hover_height_m is None else float(hover_height_m)
        box_h = float(box_size[2])
        box_center = [
            float(target_center_world[0]),
            float(target_center_world[1]),
            float(target_center_world[2]) + 0.5 * box_h + hover,
        ]
        lateral = self.palm_contact_offset_m - (
            self.grasp_squeeze_m if self._place_squeeze_m is None else self._place_squeeze_m)
        T_left, T_right = self._box_pair_world(
            center_world=box_center,
            yaw_world=target_yaw_world,
            box_size=box_size,
            lateral_offset_m=lateral,
            x_offset_m=self._last_place_x_offset_m + self._last_place_x_comp_m,
            **self._last_place_kwargs,
        )
        return DualArmTargets(
            phase="ALIGN_PLACE",
            frame="world",
            T_frame_left=T_left,
            T_frame_right=T_right,
            duration_s=1.2,
        )

    def make_lower_targets(
        self,
        target_center_world: Sequence[float],
        target_yaw_world: float,
        box_size: Sequence[float],
        surface_z_m: float,
    ) -> DualArmTargets:
        """生成平稳落台至桌面支撑箱底的目标（保留轻微向下余量避免悬空）。"""
        box_h = float(box_size[2])
        box_center = [
            float(target_center_world[0]),
            float(target_center_world[1]),
            float(surface_z_m) + 0.5 * box_h,
        ]
        lateral = self.palm_contact_offset_m - (
            self.grasp_squeeze_m if self._place_squeeze_m is None else self._place_squeeze_m)
        T_left, T_right = self._box_pair_world(
            center_world=box_center,
            yaw_world=target_yaw_world,
            box_size=box_size,
            lateral_offset_m=lateral,
            x_offset_m=self._last_place_x_offset_m + self._last_place_x_comp_m,
            **self._last_place_kwargs,
        )
        return DualArmTargets(
            phase="LOWER_BOX",
            frame="world",
            T_frame_left=T_left,
            T_frame_right=T_right,
            duration_s=1.2,
        )

    def make_release_targets(
        self,
        lower_targets: DualArmTargets,
        retreat_offset_m: Optional[float] = None,
    ) -> DualArmTargets:
        """松手撤臂：沿各自局部抓握方向对称向外张开并略微上提脱离碰撞。"""
        offset = self.release_retreat_offset_m if retreat_offset_m is None else float(retreat_offset_m)
        T_left = np.array(lower_targets.T_frame_left, dtype=np.float64, copy=True)
        T_right = np.array(lower_targets.T_frame_right, dtype=np.float64, copy=True)

        # 左右手连线从右手指向左手即 +Y_box 方向，即使带旋转也稳健
        span_vec = T_left[:3, 3] - T_right[:3, 3]
        norm = float(np.linalg.norm(span_vec))
        axis = span_vec / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

        T_left[:3, 3] += axis * offset
        T_right[:3, 3] -= axis * offset
        return DualArmTargets(
            phase="RELEASE_RETREAT",
            frame=lower_targets.frame,
            T_frame_left=T_left,
            T_frame_right=T_right,
            duration_s=0.8,
        )

    def make_safe_posture_targets(self, T_world_base: np.ndarray) -> DualArmTargets:
        """生成空手返程与收尾安全收臂姿态（基于当前基座水平投影构建，确保高度恒定安全）。"""
        T_wb_raw = np.asarray(T_world_base, dtype=np.float64).reshape(4, 4)
        yaw = math.atan2(float(T_wb_raw[1, 0]), float(T_wb_raw[0, 0]))
        T_wb_ground = pose_to_transform(float(T_wb_raw[0, 3]), float(T_wb_raw[1, 3]), 0.0, yaw)
        sx, sy, sz = self.safe_posture_base_xyz
        T_base_left = make_transform(self.R_ee_left_offset, [sx, sy, sz])
        T_base_right = make_transform(self.R_ee_right_offset, [sx, -sy, sz])
        return DualArmTargets(
            phase="SAFE_POSTURE",
            frame="world",
            T_frame_left=T_wb_ground @ T_base_left,
            T_frame_right=T_wb_ground @ T_base_right,
            duration_s=1.0,
        )
