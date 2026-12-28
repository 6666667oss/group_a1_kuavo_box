"""2D 栅格 A* 全局路径规划器（面向扩建多料架/双工位车间，支持激光雷达实时重规划）。

设计原则：
1. 静态先验地图仅编码已知厂房墙体、4 组料架（R-01~R-04）与双工位（ST-01/ST-02），
   绝不预先注入任何随机障碍物（obs_box_stack / obs_wheeled_robot）真值；
2. 仅接受头部 Livox Mid-360 激光雷达实时感知出的 `CircleObstacle` 叠加到规划栅格，
   在走廊被随机纸箱堆/轮式 AMR 阻挡时自动重规划绕行全局路径；
3. 8 邻域 A* + 离障软代价 + 视线拉直（Line-of-Sight String Pulling）生成平滑简洁路点。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from control.local_mppi_avoidance import CircleObstacle, StaticRectObstacle
from interfaces import StandPose


@dataclass
class GlobalPlannerConfig:
    """2D 栅格 A* 地图与膨胀参数。"""

    x_min: float = -4.20
    x_max: float = 5.75
    y_min: float = -4.60
    y_max: float = 3.20
    resolution_m: float = 0.15
    carrying_inflate_m: float = 0.36
    empty_inflate_m: float = 0.30
    workbench_inflate_m: float = 0.24
    # 多层货架高于手臂，按上身外形 + 步态晃动余量膨胀；窄处无解时退回上面的通用膨胀
    rack_carrying_inflate_m: float = 0.46
    rack_empty_inflate_m: float = 0.48
    # 工作台/输送线面高 0.80 m，空手摆动的手会扫到；从旁边或背后路过时同样留足余量
    workbench_wide_inflate_m: float = 0.44
    # 首选路径对随机障碍额外多留的余量（摆动的手指外缘约 0.45 m），走不通时去掉
    obstacle_extra_inflate_m: float = 0.10
    lidar_obs_extra_margin_m: float = 0.04
    replan_hysteresis_m: float = 0.10
    proximity_weight: float = 1.6


class GlobalGridPlanner:
    """纯 NumPy/Python 2D 栅格 A* 全局路径规划器（单次规划耗时 < 3 ms）。"""

    def __init__(
        self,
        rack_rects: Sequence[StaticRectObstacle],
        workbench_rects: Sequence[StaticRectObstacle],
        config: Optional[GlobalPlannerConfig] = None,
    ) -> None:
        self.cfg = config or GlobalPlannerConfig()
        self.rack_rects: List[StaticRectObstacle] = list(rack_rects)
        self.workbench_rects: List[StaticRectObstacle] = list(workbench_rects)

        self.nx = int(math.ceil((self.cfg.x_max - self.cfg.x_min) / self.cfg.resolution_m))
        self.ny = int(math.ceil((self.cfg.y_max - self.cfg.y_min) / self.cfg.resolution_m))

        xs = self.cfg.x_min + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.cfg.resolution_m
        ys = self.cfg.y_min + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.cfg.resolution_m
        self._grid_x, self._grid_y = np.meshgrid(xs, ys, indexing="ij")

        # 预计算静态基底占据栅格，键为 (持箱与否, 货架余量收紧, 工作台余量收紧)
        self._static_occ: Dict[Tuple[bool, bool, bool], np.ndarray] = {
            (c, tr, tb): self._build_static_grid(c, tr, tb) for c in (False, True) for tr in (False, True) for tb in (False, True)
        }

    @classmethod
    def from_scene_config(
        cls,
        scene_config: Dict[str, Any],
        config: Optional[GlobalPlannerConfig] = None,
    ) -> "GlobalGridPlanner":
        rack_rects: List[StaticRectObstacle] = []
        pick_racks = scene_config.get("pick_racks", [])
        if pick_racks:
            for item in pick_racks:
                rp = item.get("position_world", [1.20, 0.0, 0.0])
                rack_rects.append(StaticRectObstacle(float(rp[0]), float(rp[1]), 0.22, 0.52, name=str(item.get("id", "rack"))))
        else:
            rp = scene_config.get("rack", {}).get("position_world", [1.20, 0.0, 0.0])
            rack_rects.append(StaticRectObstacle(float(rp[0]), float(rp[1]), 0.22, 0.52, name="rack"))

        wb_rects: List[StaticRectObstacle] = []
        goal_stations = scene_config.get("goal_stations", [])
        if goal_stations:
            for gs in goal_stations:
                gp = gs.get("position_world", [-1.60, -3.80, 0.0])
                gyaw = float(gs.get("facing_yaw_rad", -0.5 * math.pi))
                hx, hy = (0.30, 0.45) if abs(math.cos(gyaw)) > 0.7 else (0.45, 0.30)
                wb_rects.append(StaticRectObstacle(float(gp[0]), float(gp[1]), hx, hy, name=str(gs.get("id", "workbench"))))
        else:
            gp = scene_config.get("workbench", {}).get("position_world", [-1.60, -3.80, 0.0])
            gyaw = float(scene_config.get("workbench", {}).get("facing_yaw_rad", -0.5 * math.pi))
            hx, hy = (0.30, 0.45) if abs(math.cos(gyaw)) > 0.7 else (0.45, 0.30)
            wb_rects.append(StaticRectObstacle(float(gp[0]), float(gp[1]), hx, hy, name="workbench"))

        # 南侧接驳输送线（x∈[-1.12, 3.68], y∈[-4.25, -3.53]）为车间固定产线，加入先验静态禁行区
        wb_rects.append(StaticRectObstacle(1.28, -3.88, 2.42, 0.36, name="south_conveyor"))

        return cls(rack_rects=rack_rects, workbench_rects=wb_rects, config=config)

    def _build_static_grid(self, carrying: bool, tight_rack: bool, tight_bench: bool) -> np.ndarray:
        occ = np.zeros((self.nx, self.ny), dtype=bool)
        if tight_rack:
            inf_rack = self.cfg.carrying_inflate_m if carrying else self.cfg.empty_inflate_m
        else:
            inf_rack = self.cfg.rack_carrying_inflate_m if carrying else self.cfg.rack_empty_inflate_m
        inf_wb = self.cfg.workbench_inflate_m if tight_bench else self.cfg.workbench_wide_inflate_m

        for rect in self.rack_rects:
            hit = (
                (np.abs(self._grid_x - rect.cx) <= (rect.hx + inf_rack))
                & (np.abs(self._grid_y - rect.cy) <= (rect.hy + inf_rack))
            )
            occ |= hit
        for rect in self.workbench_rects:
            hit = (
                (np.abs(self._grid_x - rect.cx) <= (rect.hx + inf_wb))
                & (np.abs(self._grid_y - rect.cy) <= (rect.hy + inf_wb))
            )
            occ |= hit
        return occ

    def _world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(math.floor((x - self.cfg.x_min) / self.cfg.resolution_m))
        iy = int(math.floor((y - self.cfg.y_min) / self.cfg.resolution_m))
        ix = max(0, min(self.nx - 1, ix))
        iy = max(0, min(self.ny - 1, iy))
        return ix, iy

    def _grid_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        return (
            self.cfg.x_min + (ix + 0.5) * self.cfg.resolution_m,
            self.cfg.y_min + (iy + 0.5) * self.cfg.resolution_m,
        )

    def _nearest_free_cell(
        self, occ: np.ndarray, solid: np.ndarray, xy: Tuple[float, float], max_radius: int = 8
    ) -> Optional[Tuple[int, int]]:
        """离 xy 最近、且中间没有实体阻隔的空格；没有则返回 None。"""
        sx, sy = self._world_to_grid(*xy)
        if not occ[sx, sy]:
            return sx, sy
        best = None
        best_d2 = 10**9
        for r in range(1, max_radius + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    nx_, ny_ = sx + dx, sy + dy
                    if (
                        0 <= nx_ < self.nx
                        and 0 <= ny_ < self.ny
                        and (not occ[nx_, ny_])
                        and self._line_is_free(solid, xy, self._grid_to_world(nx_, ny_))
                    ):
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nx_, ny_)
            if best is not None:
                return best
        return None

    def _line_is_free(self, occ: np.ndarray, p0: Tuple[float, float], p1: Tuple[float, float]) -> bool:
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n_samples = max(2, int(math.ceil(dist / (0.45 * self.cfg.resolution_m))))
        for k in range(1, n_samples):
            t = k / float(n_samples)
            x = p0[0] + t * (p1[0] - p0[0])
            y = p0[1] + t * (p1[1] - p0[1])
            ix, iy = self._world_to_grid(x, y)
            if occ[ix, iy]:
                return False
        return True

    def is_segment_blocked(
        self,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        carrying: bool,
        lidar_obstacles: Sequence[CircleObstacle] = (),
    ) -> bool:
        """检查两点间直线是否被静态工位或激光雷达已感知静态障碍真正侵入（带迟滞带宽防重规划震荡）。"""
        occ = self._build_occ_with_lidar(
            carrying=carrying,
            lidar_obstacles=lidar_obstacles,
            extra_margin_offset=-self.cfg.replan_hysteresis_m,
            tight_rack=True,
            tight_bench=True,
        )
        return not self._line_is_free(occ, p0, p1)

    def _build_occ_with_lidar(
        self,
        carrying: bool,
        lidar_obstacles: Sequence[CircleObstacle],
        extra_margin_offset: float = 0.0,
        tight_rack: bool = False,
        tight_bench: bool = False,
        wide_obstacles: bool = False,
    ) -> np.ndarray:
        occ = self._static_occ[(bool(carrying), bool(tight_rack), bool(tight_bench))].copy()
        base_inf = self.cfg.carrying_inflate_m if carrying else self.cfg.empty_inflate_m
        if wide_obstacles:
            base_inf += self.cfg.obstacle_extra_inflate_m
        inf_r = max(0.18, base_inf + self.cfg.lidar_obs_extra_margin_m + extra_margin_offset)
        for obs in lidar_obstacles:
            if obs.is_dynamic:
                continue
            r_eff = float(obs.radius) + inf_r
            hit = ((self._grid_x - float(obs.x)) ** 2 + (self._grid_y - float(obs.y)) ** 2) <= (r_eff * r_eff)
            occ |= hit
        return occ

    def rack_clearance(self, x: float, y: float) -> float:
        """机身中心到最近货架外沿的精确距离（米，不受栅格分辨率影响）。"""
        return min(
            (math.hypot(max(abs(x - r.cx) - r.hx, 0.0), max(abs(y - r.cy) - r.hy, 0.0)) for r in self.rack_rects),
            default=float("inf"),
        )

    def is_rack_clear(self, p0: Tuple[float, float], p1: Tuple[float, float], carrying: bool) -> bool:
        """直线 p0->p1 是否全程与货架保持上身余量；用于判断能否提前切向下一路点而不蹭到货架端头。

        起点已在余量带内时（如刚离架），只要求沿途不再靠近货架。
        """
        need = (self.cfg.rack_carrying_inflate_m if carrying else self.cfg.rack_empty_inflate_m) - 0.03
        need = min(need, self.rack_clearance(*p0) - 0.01, self.rack_clearance(*p1) - 0.01)
        n = max(2, int(math.ceil(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 0.04)))
        return all(
            self.rack_clearance(p0[0] + k / n * (p1[0] - p0[0]), p0[1] + k / n * (p1[1] - p0[1])) >= need for k in range(n + 1)
        )

    def plan_path(
        self,
        start: StandPose,
        goal: StandPose,
        carrying: bool = False,
        lidar_obstacles: Sequence[CircleObstacle] = (),
        pre_dock_dist_m: float = 0.0,
    ) -> Optional[List[StandPose]]:
        """规划从 start 到 goal 的平滑路点队列（末项恒为 goal）；没有路时返回 None。

        返回的每一段都保证不穿过货架、工作台、输送线和已知静止障碍的实体。
        """
        if math.hypot(goal.x - start.x, goal.y - start.y) < 0.20:
            return [goal]
        solid = self._build_solid_grid(lidar_obstacles)
        # 余量由宽到窄依次尝试：全部留足 -> 随机障碍收紧 -> 货架收紧 -> 全部最小余量
        for tight_rack, tight_bench, wide in (
            (False, False, True),
            (False, False, False),
            (True, False, False),
            (True, True, False),
        ):
            occ = self._build_occ_with_lidar(
                carrying=carrying,
                lidar_obstacles=lidar_obstacles,
                tight_rack=tight_rack,
                tight_bench=tight_bench,
                wide_obstacles=wide,
            )
            path = self._plan_on_grid(occ, solid, start, goal, pre_dock_dist_m)
            if path is not None and self._route_avoids_solid(solid, start, path):
                return path
        return None

    def _build_solid_grid(self, lidar_obstacles: Sequence[CircleObstacle]) -> np.ndarray:
        """实体本身占据的栅格（不含任何安全余量）：无论余量放多窄，路线都不允许穿过这里。"""
        solid = np.zeros((self.nx, self.ny), dtype=bool)
        for rect in (*self.rack_rects, *self.workbench_rects):
            solid |= (np.abs(self._grid_x - rect.cx) <= rect.hx) & (np.abs(self._grid_y - rect.cy) <= rect.hy)
        for obs in lidar_obstacles:
            if not obs.is_dynamic:
                # 雷达给出的是外接圆，实体按其内核计，避免把紧挨障碍站立的自身位置也算成实体
                core_r = 0.6 * float(obs.radius)
                solid |= (self._grid_x - float(obs.x)) ** 2 + (self._grid_y - float(obs.y)) ** 2 <= core_r * core_r
        return solid

    def _route_avoids_solid(self, solid: np.ndarray, start: StandPose, route: Sequence[StandPose]) -> bool:
        pts = [(start.x, start.y)] + [(w.x, w.y) for w in route]
        if solid[self._world_to_grid(*pts[-1])]:
            return False
        return all(self._line_is_free(solid, p, q) for p, q in zip(pts[:-1], pts[1:]))

    def _plan_on_grid(
        self,
        occ: np.ndarray,
        solid: np.ndarray,
        start: StandPose,
        goal: StandPose,
        pre_dock_dist_m: float,
    ) -> Optional[List[StandPose]]:
        """在给定占据栅格上做 A* + 视线拉直；没有路时返回 None。"""
        dist_direct = math.hypot(goal.x - start.x, goal.y - start.y)

        # 若指定台前预对准点（如进入工作台前 0.65 m 处），先规划至预对准点，再直线对正进位
        nav_goal = goal
        append_final_goal = False
        if pre_dock_dist_m > 0.15 and dist_direct > (pre_dock_dist_m + 0.65):
            px = goal.x - pre_dock_dist_m * math.cos(goal.yaw)
            py = goal.y - pre_dock_dist_m * math.sin(goal.yaw)
            pix, piy = self._world_to_grid(px, py)
            if not occ[pix, piy]:
                nav_goal = StandPose(x=px, y=py, yaw=goal.yaw)
                append_final_goal = True

        # 快速路径：若起终点直线本身完全无障碍，直接返回直达/预对准路点，不产生多余绕弯
        if self._line_is_free(occ, (start.x, start.y), (nav_goal.x, nav_goal.y)):
            return [nav_goal, goal] if append_final_goal else [goal]

        # 起终点落在安全余量内时，先退到最近的空格；退出去的这一小段同样不允许穿过实体
        s_cell = self._nearest_free_cell(occ, solid, (start.x, start.y))
        g_cell = self._nearest_free_cell(occ, solid, (nav_goal.x, nav_goal.y))
        if s_cell is None or g_cell is None:
            return None

        # 轻度离障软代价（远离占据格 1~2 格略优，避免贴料架/障碍物尖角摩擦）
        near_occ = np.zeros_like(occ)
        near_occ[1:, :] |= occ[:-1, :]
        near_occ[:-1, :] |= occ[1:, :]
        near_occ[:, 1:] |= occ[:, :-1]
        near_occ[:, :-1] |= occ[:, 1:]

        neighbors = (
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (-1, -1, math.sqrt(2.0)),
        )

        g_score: Dict[Tuple[int, int], float] = {s_cell: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, s_cell)]
        closed: set[Tuple[int, int]] = set()
        found = False

        while pq:
            _, cur = heapq.heappop(pq)
            if cur in closed:
                continue
            if cur == g_cell:
                found = True
                break
            closed.add(cur)
            cx, cy = cur
            base_g = g_score[cur]
            for dx, dy, step_c in neighbors:
                nx_, ny_ = cx + dx, cy + dy
                if not (0 <= nx_ < self.nx and 0 <= ny_ < self.ny):
                    continue
                if occ[nx_, ny_]:
                    continue
                # 禁止斜穿对角障碍缝隙
                if dx != 0 and dy != 0 and (occ[cx + dx, cy] or occ[cx, cy + dy]):
                    continue
                nxt = (nx_, ny_)
                if nxt in closed:
                    continue
                soft_pen = self.cfg.proximity_weight if near_occ[nx_, ny_] else 0.0
                ng = base_g + step_c + soft_pen
                if ng < g_score.get(nxt, float("inf")):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    # Octile 启发函数
                    hx = abs(nx_ - g_cell[0])
                    hy = abs(ny_ - g_cell[1])
                    h = max(hx, hy) + (math.sqrt(2.0) - 1.0) * min(hx, hy)
                    heapq.heappush(pq, (ng + h, nxt))

        if not found:
            return None

        # 回溯栅格路径
        raw_pts: List[Tuple[float, float]] = [(nav_goal.x, nav_goal.y)]
        if g_cell != self._world_to_grid(nav_goal.x, nav_goal.y):
            raw_pts.append(self._grid_to_world(*g_cell))
        cur = g_cell
        while cur in came_from:
            cur = came_from[cur]
            if cur != s_cell or s_cell != self._world_to_grid(start.x, start.y):
                raw_pts.append(self._grid_to_world(cur[0], cur[1]))
        raw_pts.append((start.x, start.y))
        raw_pts.reverse()

        # 视线拉直（Line-of-Sight String Pulling）：去除栅格锯齿
        smooth_pts: List[Tuple[float, float]] = [raw_pts[0]]
        idx = 0
        while idx < len(raw_pts) - 1:
            furthest = idx + 1
            for j in range(len(raw_pts) - 1, idx + 1, -1):
                if self._line_is_free(occ, raw_pts[idx], raw_pts[j]):
                    furthest = j
                    break
            smooth_pts.append(raw_pts[furthest])
            idx = furthest

        # 转成 StandPose 路点队列（去掉起点，保留中间拐点与终点）
        waypoints: List[StandPose] = []
        for i in range(1, len(smooth_pts)):
            px, py = smooth_pts[i]
            if i < len(smooth_pts) - 1:
                nx_p, ny_p = smooth_pts[i + 1]
                wyaw = math.atan2(ny_p - py, nx_p - px)
            else:
                wyaw = nav_goal.yaw
            if math.hypot(px - start.x, py - start.y) < 0.25 and i < len(smooth_pts) - 1 and self._line_is_free(occ, (start.x, start.y), smooth_pts[i + 1]):
                continue
            waypoints.append(StandPose(x=float(px), y=float(py), yaw=float(wyaw)))

        if not waypoints:
            waypoints = [nav_goal]
        if append_final_goal:
            waypoints.append(goal)
        return waypoints
