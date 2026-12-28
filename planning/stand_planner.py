"""M3：料架前与工作台前站位规划、可达性筛查及目标框几何校验。"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from interfaces import BoxDetection, StandPose
from planning.grasp_points import GraspPointGenerator, pose_to_transform


def wrap_angle_rad(angle_rad: float) -> float:
    """将角度归一化至 (-pi, pi]。"""
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi else wrapped


def check_box_in_target_zone(
    box_center_xy: Sequence[float],
    box_yaw_rad: float,
    box_size_xy: Sequence[float],
    target_center_xy: Sequence[float],
    target_yaw_rad: float,
    target_size_xy: Sequence[float],
) -> Tuple[bool, float]:
    """核验箱底四个角点是否完全落入工作台目标框内（任务书 §3.3 放置余量判据）。

    Args:
        box_center_xy: 箱体中心平面坐标 [x, y] (m)
        box_yaw_rad: 箱体偏航角 (rad)
        box_size_xy: 箱体平面尺寸 [sx, sy] (m)，沿箱体局部 X/Y 轴的长度
        target_center_xy: 目标区中心 [x, y] (m)
        target_yaw_rad: 目标区朝向 (rad)
        target_size_xy: 目标框尺寸 [tx, ty] (m)，沿目标框局部 X/Y 轴的长度

    Returns:
        (is_inside, max_out_of_bounds_m): 全部角点入框返回 (True, 0.0)；
        否则返回 (False, 最大越界距离 m)。
    """
    hx, hy = 0.5 * float(box_size_xy[0]), 0.5 * float(box_size_xy[1])
    tx_half, ty_half = 0.5 * float(target_size_xy[0]), 0.5 * float(target_size_xy[1])

    local_corners = np.array(
        [[hx, hy], [hx, -hy], [-hx, hy], [-hx, -hy]],
        dtype=np.float64,
    )
    cb, sb = math.cos(box_yaw_rad), math.sin(box_yaw_rad)
    R_world_box = np.array([[cb, -sb], [sb, cb]], dtype=np.float64)
    world_corners = local_corners @ R_world_box.T + np.asarray(box_center_xy[:2], dtype=np.float64)

    ct, st = math.cos(target_yaw_rad), math.sin(target_yaw_rad)
    R_target_world = np.array([[ct, st], [-st, ct]], dtype=np.float64)
    rel = world_corners - np.asarray(target_center_xy[:2], dtype=np.float64)
    target_corners = rel @ R_target_world.T

    over_x = np.abs(target_corners[:, 0]) - tx_half
    over_y = np.abs(target_corners[:, 1]) - ty_half
    max_over = float(max(np.max(over_x), np.max(over_y), 0.0))
    return (max_over <= 1e-9), max_over


class StandPlanner:
    """根据箱体位姿和工作台目标区域计算机器人可达且无碰撞的站位与转运路径。"""

    def __init__(
        self,
        scene_config: Optional[Dict[str, Any]] = None,
        control_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.scene_config = scene_config or {}
        self.control_config = control_config or {}
        self.last_rejected_reasons: List[str] = []

        rack_cfg = self.scene_config.get("rack", {})
        self.rack_pos = [float(v) for v in rack_cfg.get("position_world", [1.20, 0.0, 0.0])]
        self.rack_facing_yaw: float = float(rack_cfg.get("facing_yaw_rad", 0.0))
        self.rack_front_edge_x: float = float(rack_cfg.get("front_edge_x_m", 0.90))
        self.rack_half_width_y: float = float(rack_cfg.get("half_width_y_m", 0.50))
        self.rack_pillar_margin: float = float(rack_cfg.get("pillar_margin_m", 0.08))
        self.clear_rack_dist_m: float = float(rack_cfg.get("clear_rack_dist_m", 0.38))
        # 身后空旷时，离架终点到货架前缘希望达到的间距（0 表示只按 clear_rack_dist_m 后退）
        self.clear_rack_roomy_gap_m: float = float(rack_cfg.get("clear_rack_roomy_gap_m", 0.0))

        wb_cfg = self.scene_config.get("workbench", {})
        self.wb_pos = [float(v) for v in wb_cfg.get("position_world", [0.0, -1.50, 0.0])]
        self.wb_facing_yaw: float = float(wb_cfg.get("facing_yaw_rad", -0.5 * math.pi))
        self.wb_stand_dist_m: float = float(wb_cfg.get("stand_dist_m", 0.48))
        self.wb_retreat_dist_m: float = float(wb_cfg.get("retreat_dist_m", 0.25))
        self.wb_surface_height_m: float = float(wb_cfg.get("surface_height_m", 0.78))
        self.wb_target_size_xy = [float(v) for v in wb_cfg.get("target_zone_size_m", [0.46, 0.36])]

        ws_cfg = self.scene_config.get("robot_workspace", {})
        home_raw = ws_cfg.get("home_pose", [0.0, 0.0, 0.0])
        self.home_pose = StandPose(float(home_raw[0]), float(home_raw[1]), float(home_raw[2]))
        self.min_torso_rack_clearance: float = float(ws_cfg.get("min_torso_rack_clearance_m", 0.28))
        self.shoulder_half_width: float = float(ws_cfg.get("shoulder_half_width_m", 0.22))
        self.reach_x_range = [float(v) for v in ws_cfg.get("reach_x_range_m", [0.22, 0.65])]
        self.reach_y_abs_max: float = float(ws_cfg.get("reach_y_abs_max_m", 0.48))
        self.reach_z_range = [float(v) for v in ws_cfg.get("reach_z_range_m", [0.55, 1.25])]

        plan_cfg = self.control_config.get("planning", {})
        self.stand_dist_range = [float(v) for v in plan_cfg.get("stand_dist_range_m", [0.42, 0.52])]
        # 抓取前预演不合格、重新靠架时叠加的站距修正（正值站远、负值站近），每回合清零
        self.stand_dist_correction_m: float = 0.0
        self.stand_yaw_follow: float = float(plan_cfg.get("stand_yaw_follow", 1.0))
        self._grasp_gen = GraspPointGenerator(scene_config=self.scene_config, control_config=self.control_config)

    def update_active_rack(self, rack_pos: Sequence[float], facing_yaw_rad: float) -> None:
        """在纯视觉发现目标箱所在货架与接近方向后，动态更新当前目标货架参考。"""
        self.rack_pos = [float(rack_pos[0]), float(rack_pos[1]), float(rack_pos[2]) if len(rack_pos) >= 3 else 0.0]
        self.rack_facing_yaw = float(facing_yaw_rad)
        rack_half_depth = 0.20
        self.rack_front_edge_x = self.rack_pos[0] - rack_half_depth * math.cos(self.rack_facing_yaw)

    def _check_stand_feasibility(self, pose: StandPose, detection: BoxDetection) -> Tuple[bool, str]:
        """校验候选站位的躯干防碰、立柱净空、双臂可达性与退出空间。"""
        # 1. 沿料架正面对向方向的躯干前后净空（兼容西向 +X 与东向 -X 双向接近；下层深蹲额外留足膝盖净空）
        tier = self._grasp_gen.classify_box_tier(float(detection.center_world[2]))
        fwd_x = math.cos(self.rack_facing_yaw)
        fwd_y = math.sin(self.rack_facing_yaw)
        rack_half_depth = abs(self.rack_pos[0] - self.rack_front_edge_x) if abs(fwd_x) > 0.5 else 0.20
        front_edge_proj = (self.rack_pos[0] * fwd_x + self.rack_pos[1] * fwd_y) - rack_half_depth
        pose_proj = pose.x * fwd_x + pose.y * fwd_y
        min_clr = max(self.min_torso_rack_clearance, 0.220) if tier == "low" else self.min_torso_rack_clearance
        if front_edge_proj - pose_proj < min_clr:
            return False, f"躯干/膝部距料架前缘净空不足 ({front_edge_proj - pose_proj:.3f} m < {min_clr:.3f} m)"

        # 2. 料架左右立柱与肘部横向净空检查
        lat_x, lat_y = -fwd_y, fwd_x
        lat_offset = (pose.x - self.rack_pos[0]) * lat_x + (pose.y - self.rack_pos[1]) * lat_y
        safe_lat_limit = self.rack_half_width_y - self.rack_pillar_margin - 0.04
        if abs(lat_offset) > safe_lat_limit:
            return False, f"站位横向偏移 {lat_offset:.3f} m 靠近立柱危险区"

        # 3. 预抱左右抓点在候选 base 局部系下的双臂可达性检查
        pre_targets = self._grasp_gen.make_pre_grasp_targets(detection)
        T_world_base = pose_to_transform(pose.x, pose.y, 0.0, pose.yaw)
        T_base_world = np.linalg.inv(T_world_base)
        tier_prof = self._grasp_gen.tier_profiles.get(tier, {})
        reach_x_max = float(tier_prof.get("reach_x_max_m", self.reach_x_range[1]))

        for side_name, T_world_hand in (
            ("left", pre_targets.T_frame_left),
            ("right", pre_targets.T_frame_right),
        ):
            p_world = T_world_hand[:3, 3]
            if not (self.reach_z_range[0] <= p_world[2] <= self.reach_z_range[1]):
                return False, f"{side_name} 抓点高度 {p_world[2]:.3f} m 超出双臂 Z 范围"

            p_base = (T_base_world @ np.append(p_world, 1.0))[:3]
            if not (self.reach_x_range[0] <= p_base[0] <= reach_x_max):
                return False, f"{side_name} 抓点前向 {p_base[0]:.3f} m 超出可达范围 [{self.reach_x_range[0]}, {reach_x_max}]"
            if abs(p_base[1]) > self.reach_y_abs_max:
                return False, f"{side_name} 抓点横向 {p_base[1]:.3f} m 超出可达范围"

        # 4. 检查左右手在机器人局部系未交叉（left.y > right.y）
        p_left_base = (T_base_world @ np.append(pre_targets.T_frame_left[:3, 3], 1.0))[:3]
        p_right_base = (T_base_world @ np.append(pre_targets.T_frame_right[:3, 3], 1.0))[:3]
        if p_left_base[1] <= p_right_base[1]:
            return False, "候选站位导致左右抓点交叉"

        return True, "ok"

    def plan_rack_stand_candidates(self, detection: BoxDetection) -> List[StandPose]:
        """生成并排序料架前候选站位（按上/中/下三层自适应距离范围，剔除超限与撞架候选）。"""
        self.last_rejected_reasons = []
        tier = self._grasp_gen.classify_box_tier(float(detection.center_world[2]))
        tier_prof = self._grasp_gen.tier_profiles.get(tier, {})
        tier_range = tier_prof.get("stand_dist_range_m")
        if isinstance(tier_range, (list, tuple)) and len(tier_range) >= 2:
            d_min, d_max = float(tier_range[0]), float(tier_range[1])
        else:
            d_min, d_max = self.stand_dist_range[0], self.stand_dist_range[1]
        d_min, d_max = d_min + self.stand_dist_correction_m, d_max + self.stand_dist_correction_m
        d_mid = 0.5 * (d_min + d_max)
        distances = [d_mid, d_mid - 0.020, d_mid + 0.020, d_min, d_max]

        # 候选朝向：优先对准箱体偏航（限幅在料架正前方 ±22° 内），其次严格正对料架
        yaw_diff = wrap_angle_rad(float(detection.yaw_world) - self.rack_facing_yaw)
        # 机身只跟随箱体转角的一部分：跟得太多，外侧前臂会探到立柱或层板前缘
        yaw_diff *= self.stand_yaw_follow
        yaw_clamped = wrap_angle_rad(self.rack_facing_yaw + max(-math.radians(22.0), min(math.radians(22.0), yaw_diff)))
        yaw_candidates = [yaw_clamped]
        if abs(wrap_angle_rad(yaw_clamped - self.rack_facing_yaw)) > 1e-3:
            yaw_candidates.append(self.rack_facing_yaw)

        cx, cy = float(detection.center_world[0]), float(detection.center_world[1])
        scored: List[Tuple[float, StandPose]] = []

        for yaw in yaw_candidates:
            for dist in distances:
                # 优先沿料架法向从箱中心后退 dist（离立柱更远），其次沿机身朝向后退
                for anchor_yaw in (self.rack_facing_yaw, yaw):
                    sx = cx - dist * math.cos(anchor_yaw)
                    sy = cy - dist * math.sin(anchor_yaw)
                    pose = StandPose(x=sx, y=sy, yaw=yaw)
                    ok, reason = self._check_stand_feasibility(pose, detection)
                    if ok:
                        score = abs(dist - d_mid) + 0.25 * abs(wrap_angle_rad(yaw - float(detection.yaw_world)))
                        scored.append((score, pose))
                    else:
                        self.last_rejected_reasons.append(f"({sx:.3f},{sy:.3f},{math.degrees(yaw):.1f}deg): {reason}")

        scored.sort(key=lambda item: item[0])
        unique_poses: List[StandPose] = []
        for _, pose in scored:
            if not any(
                math.hypot(pose.x - p.x, pose.y - p.y) < 0.005 and abs(wrap_angle_rad(pose.yaw - p.yaw)) < 0.02
                for p in unique_poses
            ):
                unique_poses.append(pose)
        return unique_poses

    def plan_clear_rack_pose(self, stand_pose: StandPose, extra_m: float = 0.0) -> StandPose:
        """抬箱后沿料架正面法向直退安全距离，保持姿态不变直至肘部与箱体离开料架。"""
        nx = -math.cos(self.rack_facing_yaw)
        ny = -math.sin(self.rack_facing_yaw)
        dist = self.clear_rack_dist_m + extra_m
        return StandPose(
            x=stand_pose.x + dist * nx,
            y=stand_pose.y + dist * ny,
            yaw=stand_pose.yaw,
        )

    def roomy_clear_rack_poses(self, stand_pose: StandPose) -> List[StandPose]:
        """比基本离架距离退得更远的候选终点（由远到近）；由执行层按身后障碍挑选，都不合适时仍用基本距离。"""
        nx, ny = -math.cos(self.rack_facing_yaw), -math.sin(self.rack_facing_yaw)
        gap_now = (stand_pose.x - self.rack_pos[0]) * nx + (stand_pose.y - self.rack_pos[1]) * ny - 0.20
        extra = self.clear_rack_roomy_gap_m - gap_now - self.clear_rack_dist_m
        return [self.plan_clear_rack_pose(stand_pose, k * extra) for k in (1.0, 0.67, 0.34)] if extra > 0.02 else []

    def plan_workbench_stand(self) -> StandPose:
        """按工作台目标区中心与面对朝向计算落台前站位。"""
        wx, wy = self.wb_pos[0], self.wb_pos[1]
        sx = wx - self.wb_stand_dist_m * math.cos(self.wb_facing_yaw)
        sy = wy - self.wb_stand_dist_m * math.sin(self.wb_facing_yaw)
        return StandPose(x=sx, y=sy, yaw=self.wb_facing_yaw)

    def plan_workbench_retreat_pose(self, wb_stand: StandPose) -> StandPose:
        """工作台放稳松手后沿台面法向直退，避免后续转向或复核蹭箱。"""
        return StandPose(
            x=wb_stand.x - self.wb_retreat_dist_m * math.cos(wb_stand.yaw),
            y=wb_stand.y - self.wb_retreat_dist_m * math.sin(wb_stand.yaw),
            yaw=wb_stand.yaw,
        )

    def plan_transport_waypoints(self, clear_pose: StandPose, wb_stand: StandPose) -> List[StandPose]:
        """生成退架后经主物流通道前往工作台的无碰撞平滑路径点。

        长距离转运时先在工作台正前方预对准点（退后 0.65 m）收正，再沿台面法向直进落位，
        避免斜向大角度逼近时蹭碰工作台前角。
        """
        dist = math.hypot(wb_stand.x - clear_pose.x, wb_stand.y - clear_pose.y)
        if dist > 1.8:
            pre_dock = StandPose(
                x=wb_stand.x - 0.75 * math.cos(wb_stand.yaw),
                y=wb_stand.y - 0.75 * math.sin(wb_stand.yaw),
                yaw=wb_stand.yaw,
            )
            return [pre_dock, wb_stand]
        return [wb_stand]

    def plan_return_waypoints(self, from_pose: StandPose, home_pose: Optional[StandPose] = None) -> List[StandPose]:
        """生成空手从工作台返回起点的安全路径点（先退离台沿，再经主通道直返待命位）。"""
        home = self.home_pose if home_pose is None else home_pose
        retreat = self.plan_workbench_retreat_pose(from_pose)
        return [retreat, home]
