"""M3：料架前与工作台前站位规划、可达性筛查及目标框几何校验。"""

from __future__ import annotations

import heapq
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
        self.pick_racks = list(self.scene_config.get("pick_racks", []))
        self.goal_stations = list(self.scene_config.get("goal_stations", []))
        self.static_obstacles: List[Tuple[float, float, float, float]] = []
        self._grasp_gen = GraspPointGenerator(scene_config=self.scene_config, control_config=self.control_config)

    def set_static_obstacles(self, obstacles: Sequence[Dict[str, Any]]) -> None:
        """注册当前回合真实车间中的静态随机障碍物（堆叠箱/静止轮式机器人），供全局走廊路由避让。"""
        parsed: List[Tuple[float, float, float, float]] = []
        for o in obstacles:
            pos = o.get("pos")
            if pos is None or len(pos) < 2:
                continue
            parsed.append(
                (
                    float(pos[0]),
                    float(pos[1]),
                    float(o.get("radius_m", 0.45)),
                    float(o.get("z_max", 0.96)),
                )
            )
        self.static_obstacles = parsed

    def _static_rect_boxes(self) -> List[Tuple[float, float, float, float, bool]]:
        """返回全车间静态货架与工作台矩形 (cx, cy, hx, hy, is_rack)。"""
        rects: List[Tuple[float, float, float, float, bool]] = []
        if self.pick_racks:
            for rk in self.pick_racks:
                rp = rk["position_world"]
                rects.append((float(rp[0]), float(rp[1]), 0.24, float(self.rack_half_width_y) + 0.02, True))
        else:
            rects.append((float(self.rack_pos[0]), float(self.rack_pos[1]), 0.24, float(self.rack_half_width_y) + 0.02, True))
        if self.goal_stations:
            for gs in self.goal_stations:
                gp = gs["position_world"]
                gyaw = float(gs.get("facing_yaw_rad", -0.5 * math.pi))
                hx, hy = (0.30, 0.45) if abs(math.cos(gyaw)) > 0.5 else (0.45, 0.30)
                rects.append((float(gp[0]), float(gp[1]), hx, hy, False))
        else:
            hx, hy = (0.30, 0.45) if abs(math.cos(self.wb_facing_yaw)) > 0.5 else (0.45, 0.30)
            rects.append((float(self.wb_pos[0]), float(self.wb_pos[1]), hx, hy, False))
        return rects

    @staticmethod
    def _rect_gap(x: float, y: float, cx: float, cy: float, hx: float, hy: float) -> float:
        dx = abs(x - cx) - hx
        dy = abs(y - cy) - hy
        return math.hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0)

    def _point_clearance(
        self,
        x: float,
        y: float,
        rects: Sequence[Tuple[float, float, float, float, bool]],
        obs_clear_high: float = 0.42,
        obs_clear_low: float = 0.38,
        rect_pad: float = 0.34,
    ) -> float:
        """评估平面点相对厂房墙体、货架/工作台与静态车间障碍物的最小净空（>=0 为合法）。"""
        min_gap = min(x - (-4.40), 5.95 - x, y - (-5.35), 3.08 - y)
        if min_gap < 0.0:
            return min_gap
        for cx, cy, hx, hy, is_rack in rects:
            pad_r = (rect_pad + 0.08) if is_rack else rect_pad
            g_r = self._rect_gap(x, y, cx, cy, hx, hy) - pad_r
            if g_r < min_gap:
                min_gap = g_r
        for ox, oy, r_obs, z_max in self.static_obstacles:
            pad_o = obs_clear_high if z_max >= 0.85 else obs_clear_low
            g_o = math.hypot(x - ox, y - oy) - (r_obs + pad_o)
            if g_o < min_gap:
                min_gap = g_o
        return min_gap

    def _segment_clear(
        self,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        rects: Sequence[Tuple[float, float, float, float, bool]],
        obs_clear_high: float = 0.42,
        obs_clear_low: float = 0.38,
        rect_pad: float = 0.34,
        step_m: float = 0.12,
    ) -> bool:
        dist = math.hypot(bx - ax, by - ay)
        n = max(2, int(math.ceil(dist / max(step_m, 0.05))))
        for i in range(1, n):
            u = i / float(n)
            px = ax + u * (bx - ax)
            py = ay + u * (by - ay)
            if self._point_clearance(px, py, rects, obs_clear_high, obs_clear_low, rect_pad) < 0.0:
                return False
        return True

    def _plan_grid_astar(self, start_pose: StandPose, end_pose: StandPose) -> List[StandPose]:
        """在 0.15 m 车间栅格上运行 8 邻域 A* + 视线拉直，自动绕开 4 联货架排与多静态障碍 U 型夹角。"""
        rects = self._static_rect_boxes()
        x0, y0, res = -4.35, -5.25, 0.15
        nx, ny = 69, 56  # [-4.35, 5.85] x [-5.25, 3.00]

        def to_grid(wx: float, wy: float) -> Tuple[int, int]:
            ix = max(0, min(nx - 1, int(round((wx - x0) / res))))
            iy = max(0, min(ny - 1, int(round((wy - y0) / res))))
            return ix, iy

        def to_world(ix: int, iy: int) -> Tuple[float, float]:
            return x0 + ix * res, y0 + iy * res

        sx, sy = to_grid(start_pose.x, start_pose.y)
        gx, gy = to_grid(end_pose.x, end_pose.y)
        dirs = [
            (1, 0, res), (-1, 0, res), (0, 1, res), (0, -1, res),
            (1, 1, res * 1.41421356), (1, -1, res * 1.41421356),
            (-1, 1, res * 1.41421356), (-1, -1, res * 1.41421356),
        ]

        for obs_hi, obs_lo, r_pad in ((0.42, 0.38, 0.34), (0.35, 0.32, 0.28)):
            clearance_grid: List[List[float]] = [
                [self._point_clearance(x0 + ix * res, y0 + iy * res, rects, obs_hi, obs_lo, r_pad) for iy in range(ny)]
                for ix in range(nx)
            ]

            def nearest_free(cx: int, cy: int) -> Tuple[int, int]:
                if clearance_grid[cx][cy] >= 0.0:
                    return cx, cy
                best = (cx, cy)
                best_d = 1e9
                for r in range(1, 6):
                    for dx_i in range(-r, r + 1):
                        for dy_i in range(-r, r + 1):
                            tx, ty = cx + dx_i, cy + dy_i
                            if 0 <= tx < nx and 0 <= ty < ny and clearance_grid[tx][ty] >= 0.0:
                                d2 = dx_i * dx_i + dy_i * dy_i
                                if d2 < best_d:
                                    best_d = d2
                                    best = (tx, ty)
                    if best_d < 1e9:
                        return best
                return best

            s_node = nearest_free(sx, sy)
            g_node = nearest_free(gx, gy)
            if s_node == g_node:
                return []

            open_heap: List[Tuple[float, float, int, int]] = [(0.0, 0.0, s_node[0], s_node[1])]
            g_cost: Dict[Tuple[int, int], float] = {s_node: 0.0}
            parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
            found = False
            while open_heap:
                _, cur_g, cx, cy = heapq.heappop(open_heap)
                if cur_g > g_cost.get((cx, cy), 1e18) + 1e-9:
                    continue
                if (cx, cy) == g_node:
                    found = True
                    break
                for dx_i, dy_i, step_c in dirs:
                    nx_i, ny_i = cx + dx_i, cy + dy_i
                    if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                        continue
                    clr = clearance_grid[nx_i][ny_i]
                    if clr < 0.0:
                        continue
                    # 通道居中软代价：让全局路点自然贴合宽敞主过道，为局部 MPPI 留出充足机动余量
                    soft_pen = 0.25 * max(0.0, 0.40 - clr)
                    ng = cur_g + step_c + soft_pen
                    if ng + 1e-9 < g_cost.get((nx_i, ny_i), 1e18):
                        g_cost[(nx_i, ny_i)] = ng
                        parent[(nx_i, ny_i)] = (cx, cy)
                        h = math.hypot((g_node[0] - nx_i) * res, (g_node[1] - ny_i) * res)
                        heapq.heappush(open_heap, (ng + h, ng, nx_i, ny_i))
            if not found:
                continue

            raw_pts: List[Tuple[float, float]] = [(start_pose.x, start_pose.y)]
            cell_path: List[Tuple[int, int]] = []
            cur = g_node
            while cur != s_node:
                cell_path.append(cur)
                cur = parent[cur]
            cell_path.append(s_node)
            cell_path.reverse()
            for ix, iy in cell_path:
                raw_pts.append(to_world(ix, iy))
            raw_pts.append((end_pose.x, end_pose.y))

            # 贪心视线拉直（String-pulling），将栅格路径压缩为 1–4 个干净走廊转折点
            smooth_pts: List[Tuple[float, float]] = [raw_pts[0]]
            idx = 0
            while idx < len(raw_pts) - 1:
                best_j = idx + 1
                for j in range(len(raw_pts) - 1, idx, -1):
                    if self._segment_clear(
                        raw_pts[idx][0], raw_pts[idx][1],
                        raw_pts[j][0], raw_pts[j][1],
                        rects, obs_hi, obs_lo, r_pad,
                    ):
                        best_j = j
                        break
                smooth_pts.append(raw_pts[best_j])
                idx = best_j

            # 仅返回起终点之间的中间路点（过滤紧贴起终点的冗余点）
            mid_pts: List[Tuple[float, float]] = []
            for px, py in smooth_pts[1:-1]:
                if (
                    math.hypot(px - start_pose.x, py - start_pose.y) < 0.35
                    or math.hypot(px - end_pose.x, py - end_pose.y) < 0.35
                ):
                    continue
                if mid_pts and math.hypot(px - mid_pts[-1][0], py - mid_pts[-1][1]) < 0.35:
                    continue
                mid_pts.append((px, py))

            wps: List[StandPose] = []
            for i, (px, py) in enumerate(mid_pts):
                nx_p, ny_p = mid_pts[i + 1] if (i + 1 < len(mid_pts)) else (end_pose.x, end_pose.y)
                wps.append(StandPose(x=px, y=py, yaw=math.atan2(ny_p - py, nx_p - px)))
            return wps
        return []

    def _rack_row_bounds(self) -> Optional[Tuple[float, float, float, float]]:
        """返回多联货架排在世界系下的包围盒 (x_min, x_max, y_min, y_max)，单货架场景返回 None。"""
        if len(self.pick_racks) < 2:
            return None
        xs = [float(r["position_world"][0]) for r in self.pick_racks]
        ys = [float(r["position_world"][1]) for r in self.pick_racks]
        return (min(xs) - 0.25, max(xs) + 0.25, min(ys) - self.rack_half_width_y, max(ys) + self.rack_half_width_y)

    @staticmethod
    def _segment_intersects_aabb(
        ax: float,
        ay: float,
        bx: float,
        by: float,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
    ) -> bool:
        """2D 线段与轴对齐矩形相交检测（Liang-Barsky / Slab 法）。"""
        dx, dy = bx - ax, by - ay
        t0, t1 = 0.0, 1.0
        for p, q in ((-dx, ax - xmin), (dx, xmax - ax), (-dy, ay - ymin), (dy, ymax - ay)):
            if abs(p) < 1e-12:
                if q < 0.0:
                    return False
            else:
                r = q / p
                if p < 0.0:
                    if r > t1:
                        return False
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return False
                    if r < t1:
                        t1 = r
        return t0 <= t1

    def plan_corridor_route(self, start_pose: StandPose, end_pose: StandPose) -> List[StandPose]:
        """规划无碰撞全局走廊路点：多障碍车间启用 2D A* 避障+跨通道路由，无随机障碍时保持南过道跨架路由。"""
        if self.static_obstacles:
            rects = self._static_rect_boxes()
            if self._segment_clear(start_pose.x, start_pose.y, end_pose.x, end_pose.y, rects, 0.42, 0.38, 0.34):
                return []
            astar_wps = self._plan_grid_astar(start_pose, end_pose)
            if astar_wps:
                return astar_wps
        bounds = self._rack_row_bounds()
        if bounds is None:
            return []
        xmin, xmax, ymin, ymax = bounds
        pad = 0.34
        if not self._segment_intersects_aabb(
            start_pose.x, start_pose.y, end_pose.x, end_pose.y,
            xmin - pad, xmax + pad, ymin - pad, ymax + pad,
        ):
            return []

        x_mid = 0.5 * (xmin + xmax)
        x_west = xmin - 0.65
        x_east = xmax + 0.75
        y_south = ymin - 0.78  # R-04 南缘 (-1.70) 以南 0.78 m -> y=-2.48 m，与 ST-01 北缘 (-3.50) 之间留有宽敞通廊

        wps: List[StandPose] = []
        going_east = start_pose.x < x_mid and end_pose.x >= x_mid
        going_west = start_pose.x > x_mid and end_pose.x <= x_mid
        if going_east:
            if start_pose.y > y_south + 0.25:
                wps.append(StandPose(x=x_west, y=y_south, yaw=0.0))
            yaw_exit = math.atan2(end_pose.y - y_south, end_pose.x - x_east)
            if end_pose.y > y_south + 0.25 or not wps:
                wps.append(StandPose(x=x_east, y=y_south, yaw=yaw_exit))
        elif going_west:
            if start_pose.y > y_south + 0.25:
                wps.append(StandPose(x=x_east, y=y_south, yaw=math.pi))
            yaw_exit = math.atan2(end_pose.y - y_south, end_pose.x - x_west)
            if end_pose.y > y_south + 0.25 or not wps:
                wps.append(StandPose(x=x_west, y=y_south, yaw=yaw_exit))
        else:
            # 同侧起终点但因斜切擦过货架端角：在外侧走廊插入单个过渡点
            x_safe = x_west if start_pose.x < x_mid else x_east
            y_mid = 0.5 * (start_pose.y + end_pose.y)
            wps.append(StandPose(x=x_safe, y=y_mid, yaw=math.atan2(end_pose.y - y_mid, end_pose.x - x_safe)))
        return wps

    def plan_rack_vantage_pose(self, dist_m: float = 1.20) -> StandPose:
        """计算目标货架正前方 dist_m 处的纯视觉观测点（支持东西双向接近 R-01~R-04）。"""
        vx = float(self.rack_pos[0]) - float(dist_m) * math.cos(self.rack_facing_yaw)
        vy = float(self.rack_pos[1]) - float(dist_m) * math.sin(self.rack_facing_yaw)
        return StandPose(x=vx, y=vy, yaw=self.rack_facing_yaw)

    def _check_stand_feasibility(self, pose: StandPose, detection: BoxDetection) -> Tuple[bool, str]:
        """校验候选站位的躯干防碰、立柱净空、双臂可达性与退出空间。"""
        # 1. 沿料架正面对向方向的躯干前后净空（兼容西向 +X 与东向 -X 双向接近）
        fwd_x = math.cos(self.rack_facing_yaw)
        fwd_y = math.sin(self.rack_facing_yaw)
        rack_half_depth = abs(self.rack_pos[0] - self.rack_front_edge_x) if abs(fwd_x) > 0.5 else 0.20
        front_edge_proj = (self.rack_pos[0] * fwd_x + self.rack_pos[1] * fwd_y) - rack_half_depth
        pose_proj = pose.x * fwd_x + pose.y * fwd_y
        if front_edge_proj - pose_proj < self.min_torso_rack_clearance:
            return False, f"躯干距料架前缘净空不足 ({front_edge_proj - pose_proj:.3f} m)"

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

        for side_name, T_world_hand in (
            ("left", pre_targets.T_frame_left),
            ("right", pre_targets.T_frame_right),
        ):
            p_world = T_world_hand[:3, 3]
            if not (self.reach_z_range[0] <= p_world[2] <= self.reach_z_range[1]):
                return False, f"{side_name} 抓点高度 {p_world[2]:.3f} m 超出双臂 Z 范围"

            p_base = (T_base_world @ np.append(p_world, 1.0))[:3]
            if not (self.reach_x_range[0] <= p_base[0] <= self.reach_x_range[1]):
                return False, f"{side_name} 抓点前向 {p_base[0]:.3f} m 超出可达范围 {self.reach_x_range}"
            if abs(p_base[1]) > self.reach_y_abs_max:
                return False, f"{side_name} 抓点横向 {p_base[1]:.3f} m 超出可达范围"

        # 4. 检查左右手在机器人局部系未交叉（left.y > right.y）
        p_left_base = (T_base_world @ np.append(pre_targets.T_frame_left[:3, 3], 1.0))[:3]
        p_right_base = (T_base_world @ np.append(pre_targets.T_frame_right[:3, 3], 1.0))[:3]
        if p_left_base[1] <= p_right_base[1]:
            return False, "候选站位导致左右抓点交叉"

        return True, "ok"

    def plan_rack_stand_candidates(self, detection: BoxDetection) -> List[StandPose]:
        """生成并排序料架前候选站位（0.42–0.52 m 范围，剔除超限与撞架候选）。"""
        self.last_rejected_reasons = []
        d_min, d_max = self.stand_dist_range[0], self.stand_dist_range[1]
        d_mid = 0.5 * (d_min + d_max)
        distances = [d_mid, d_mid - 0.025, d_mid + 0.025, d_min, d_max]

        # 候选朝向：优先对准箱体偏航（限幅在料架正前方 ±22° 内），其次严格正对料架
        yaw_diff = wrap_angle_rad(float(detection.yaw_world) - self.rack_facing_yaw)
        yaw_clamped = wrap_angle_rad(self.rack_facing_yaw + max(-math.radians(22.0), min(math.radians(22.0), yaw_diff)))
        yaw_candidates = [yaw_clamped]
        if abs(wrap_angle_rad(yaw_clamped - self.rack_facing_yaw)) > 1e-3:
            yaw_candidates.append(self.rack_facing_yaw)

        cx, cy = float(detection.center_world[0]), float(detection.center_world[1])
        scored: List[Tuple[float, StandPose]] = []

        for yaw in yaw_candidates:
            for dist in distances:
                # 若对准箱体方向站位，则从箱中心沿 -yaw 方向后退 dist；同时再生成沿料架法向退 dist 的候选
                for anchor_yaw in (yaw, self.rack_facing_yaw):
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

    def plan_clear_rack_pose(self, stand_pose: StandPose) -> StandPose:
        """抬箱后沿料架正面法向直退安全距离，保持姿态不变直至肘部与箱体离开料架。"""
        nx = -math.cos(self.rack_facing_yaw)
        ny = -math.sin(self.rack_facing_yaw)
        return StandPose(
            x=stand_pose.x + self.clear_rack_dist_m * nx,
            y=stand_pose.y + self.clear_rack_dist_m * ny,
            yaw=stand_pose.yaw,
        )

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
        """生成退架后经主物流通道（含跨东西通道绕行货架排）前往工作台的无碰撞平滑路径点。

        长距离转运或跨通道时先在工作台正前方预对准点（退后 0.75 m）收正，再沿台面法向直进落位，
        避免斜向大角度逼近时蹭碰工作台前角。
        """
        pre_dock = StandPose(
            x=wb_stand.x - 0.75 * math.cos(wb_stand.yaw),
            y=wb_stand.y - 0.75 * math.sin(wb_stand.yaw),
            yaw=wb_stand.yaw,
        )
        pre_dock_clear = True
        if self.static_obstacles:
            rects = self._static_rect_boxes()
            if self._point_clearance(pre_dock.x, pre_dock.y, rects, 0.40, 0.36, 0.30) < 0.0:
                pre_dock_clear = False
        direct_dist = math.hypot(wb_stand.x - clear_pose.x, wb_stand.y - clear_pose.y)
        use_pre_dock = pre_dock_clear and (direct_dist > 1.8) and (
            math.hypot(pre_dock.x - clear_pose.x, pre_dock.y - clear_pose.y) > 0.35
        )
        if use_pre_dock:
            cross_wps = self.plan_corridor_route(clear_pose, pre_dock)
            return cross_wps + [pre_dock, wb_stand]
        cross_wps = self.plan_corridor_route(clear_pose, wb_stand)
        anchor = cross_wps[-1] if cross_wps else clear_pose
        if (
            pre_dock_clear
            and bool(cross_wps)
            and math.hypot(pre_dock.x - anchor.x, pre_dock.y - anchor.y) > 0.35
        ):
            return cross_wps + [pre_dock, wb_stand]
        return cross_wps + [wb_stand]

    def plan_return_waypoints(self, from_pose: StandPose, home_pose: Optional[StandPose] = None) -> List[StandPose]:
        """生成空手从工作台返回起点的安全路径点（先退离台沿，必要时经南过道跨通道绕行货架排）。"""
        home = self.home_pose if home_pose is None else home_pose
        retreat = self.plan_workbench_retreat_pose(from_pose)
        cross_wps = self.plan_corridor_route(retreat, home)
        return [retreat] + cross_wps + [home]
