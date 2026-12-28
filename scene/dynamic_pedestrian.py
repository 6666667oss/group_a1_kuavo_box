"""车间随机路径动态巡检行人控制器（仅驱动仿真世界中的 mocap 行人运动，绝不向机器人泄露真值）。

设计要点：
1. 行人只在车间合法物流通道（东西主过道与南侧联络道）中随机巡游，利用独立 2D A* 避开
   货架、工作台、输送线及本局随机静态障碍物，绝不穿墙或穿箱；
2. 所有采样目标均位于头部 Livox Mid-360 有效工位感知范围内，机器人仅能通过自身 3D 激光雷达
   点云聚类与多帧速度估计自主感知行人并触发 MPPI 避让/停让；
3. 具备真人巡检员式基本安全礼仪：遇到正在货架/工作台前原地静立作业（抓取/放置）无法躲闪的
   机器人，或近距 (<0.72 m) 迎面碰撞风险时，行人主动礼让改道，正常通道交汇则匀速行走。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from control.local_mppi_avoidance import CircleObstacle
from interfaces import StandPose
from planning.global_planner import GlobalGridPlanner, GlobalPlannerConfig


def _wrap_angle(rad: float) -> float:
    return (float(rad) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class PedestrianState:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    speed_mps: float
    radius_m: float = 0.18
    waiting: bool = False


class _PedestrianBody:
    """行人（半径 0.18 m）规划路线时与物体保持的距离：平时 0.42 m，窄处 0.30 m。"""

    def clearances_m(self, carrying: bool, height_m: float) -> Tuple[float, ...]:
        return 0.42, 0.30, 0.30


class DynamicPedestrianController:
    """随机路径车间巡检行人控制器（100 Hz 步进，速度可配）。"""

    # 严格位于激光雷达有效工位内界 (-3.25..4.95, -3.38..3.10) 以内，保证无盲区外截断
    WALK_X_RANGE: Tuple[float, float] = (-2.95, 4.55)
    WALK_Y_RANGE: Tuple[float, float] = (-3.10, 2.55)

    def __init__(
        self,
        scene_config: Dict[str, Any],
        static_obstacles: Sequence[Dict[str, Any]] = (),
        robot_home_pose: Optional[StandPose] = None,
        seed: int = 0,
        speed_mps: float = 0.35,
        radius_m: float = 0.18,
    ) -> None:
        self.speed_mps = float(np.clip(speed_mps, 0.05, 1.50))
        self.radius_m = float(radius_m)
        self._rng = np.random.default_rng(int(seed) + 31337)

        # 行人自有空手无碰撞地图（与静态纸箱/AMR 留足 >=0.42 m 间距，既符合真人巡检习惯又避免激光点云粘连）
        ped_cfg = GlobalPlannerConfig(
            x_min=-3.20,
            x_max=4.85,
            y_min=-3.35,
            y_max=2.85,
            resolution_m=0.15,
        )
        self._planner = GlobalGridPlanner.from_scene_config(scene_config, config=ped_cfg, body=_PedestrianBody())
        self._static_obs: List[CircleObstacle] = [
            CircleObstacle(
                x=float(o["pos"][0]),
                y=float(o["pos"][1]),
                radius=float(o.get("radius_m", 0.45)),
                is_dynamic=False,
                name=str(o.get("body", "ws_obs")),
            )
            for o in static_obstacles
        ]
        self._occ = self._planner._build_occ_with_lidar(carrying=False, lidar_obstacles=self._static_obs)

        # 缓存所有可通行栅格中心，便于 O(1) 随机合法采样
        free_ix, free_iy = np.nonzero(~self._occ)
        self._free_pts: List[Tuple[float, float]] = []
        for ix, iy in zip(free_ix.tolist(), free_iy.tolist()):
            wx, wy = self._planner._grid_to_world(ix, iy)
            if (
                self.WALK_X_RANGE[0] <= wx <= self.WALK_X_RANGE[1]
                and self.WALK_Y_RANGE[0] <= wy <= self.WALK_Y_RANGE[1]
            ):
                self._free_pts.append((wx, wy))
        if not self._free_pts:
            self._free_pts = [(-1.80, -1.80), (2.60, -1.80)]

        # 挑选初始出生点：距离机器人初始位置 >= 1.85 m，优先在机器人同侧或邻近走廊
        hx = float(robot_home_pose.x) if robot_home_pose is not None else 0.0
        hy = float(robot_home_pose.y) if robot_home_pose is not None else 0.0
        sx, sy = self._sample_free_point(
            avoid_xy=(hx, hy),
            min_dist_avoid=1.85,
            prefer_near_xy=(hx, hy),
            max_prefer_dist=4.20,
        )
        self._x: float = sx
        self._y: float = sy
        self._yaw: float = 0.0
        self._vx: float = 0.0
        self._vy: float = 0.0
        self._waypoints: List[Tuple[float, float]] = []
        self._wp_idx: int = 0
        self._pause_until_s: float = 0.0
        self._yield_replan_cooldown_s: float = -10.0

        self._pick_new_random_route(avoid_xy=(hx, hy), min_goal_dist=2.0)

    def _sample_free_point(
        self,
        avoid_xy: Optional[Tuple[float, float]] = None,
        min_dist_avoid: float = 1.0,
        min_dist_self: float = 0.0,
        prefer_near_xy: Optional[Tuple[float, float]] = None,
        max_prefer_dist: float = 5.0,
    ) -> Tuple[float, float]:
        cur_x = getattr(self, "_x", 0.0)
        cur_y = getattr(self, "_y", 0.0)
        cands: List[Tuple[float, float]] = []
        fallback: List[Tuple[float, float]] = []
        for wx, wy in self._free_pts:
            if min_dist_self > 0.0 and math.hypot(wx - cur_x, wy - cur_y) < min_dist_self:
                continue
            if avoid_xy is not None and math.hypot(wx - avoid_xy[0], wy - avoid_xy[1]) < min_dist_avoid:
                continue
            fallback.append((wx, wy))
            if prefer_near_xy is None or math.hypot(wx - prefer_near_xy[0], wy - prefer_near_xy[1]) <= max_prefer_dist:
                cands.append((wx, wy))
        pool = cands if cands else (fallback if fallback else self._free_pts)
        idx = int(self._rng.integers(0, len(pool)))
        return pool[idx]

    def _pick_new_random_route(
        self,
        avoid_xy: Optional[Tuple[float, float]] = None,
        min_goal_dist: float = 2.0,
        avoid_robot_as_obs: bool = False,
    ) -> bool:
        """换一个能走到的随机目的地；周围暂时都走不通时返回 False，调用方原地等待后再试。"""
        cur_pose = StandPose(x=self._x, y=self._y, yaw=self._yaw)
        plan_obs = list(self._static_obs)
        if avoid_robot_as_obs and avoid_xy is not None:
            plan_obs.append(
                CircleObstacle(
                    x=float(avoid_xy[0]),
                    y=float(avoid_xy[1]),
                    radius=0.58,
                    is_dynamic=False,
                    name="yield_robot_zone",
                )
            )
        min_avoid = 1.65 if avoid_robot_as_obs else 1.10
        for _ in range(12):
            gx, gy = self._sample_free_point(
                avoid_xy=avoid_xy,
                min_dist_avoid=min_avoid,
                min_dist_self=min_goal_dist,
            )
            wps = self._planner.plan_path(
                cur_pose,
                StandPose(x=gx, y=gy, yaw=0.0),
                carrying=False,
                lidar_obstacles=plan_obs,
            )
            if wps is not None:
                self._waypoints = [(float(w.x), float(w.y)) for w in wps]
                self._wp_idx = 0
                dx = self._waypoints[0][0] - self._x
                dy = self._waypoints[0][1] - self._y
                if math.hypot(dx, dy) > 1e-3:
                    self._yaw = math.atan2(dy, dx)
                return True
        self._waypoints = []
        self._wp_idx = 0
        return False

    def _solid_gap(self, x: float, y: float) -> float:
        """行人身体表面到最近实体（货架、工作台、输送线、静止障碍）的距离；负值表示已侵入。"""
        gap = float("inf")
        for r in (*self._planner.rack_rects, *self._planner.workbench_rects):
            dx, dy = abs(x - r.cx) - r.hx, abs(y - r.cy) - r.hy
            gap = min(gap, math.hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0))
        for o in self._static_obs:
            gap = min(gap, math.hypot(x - o.x, y - o.y) - o.radius)
        return gap - self.radius_m

    def _wait(self, now_s: float) -> PedestrianState:
        self._vx, self._vy = 0.0, 0.0
        self._pause_until_s = now_s + 0.8
        return self.get_state()

    def get_state(self) -> PedestrianState:
        return PedestrianState(
            x=float(self._x),
            y=float(self._y),
            yaw=float(self._yaw),
            vx=float(self._vx),
            vy=float(self._vy),
            speed_mps=float(math.hypot(self._vx, self._vy)),
            radius_m=self.radius_m,
            waiting=(math.hypot(self._vx, self._vy) < 1e-3),
        )

    def step(
        self,
        dt_s: float,
        sim_time_s: float,
        robot_pose: StandPose,
        robot_is_stationary_work: bool = False,
    ) -> PedestrianState:
        """推进动态行人一步并更新世界位姿（含随机循环路径与真人式基础礼让）。"""
        dt = max(1e-4, float(dt_s))
        t_now = float(sim_time_s)

        if t_now < self._pause_until_s:
            self._vx, self._vy = 0.0, 0.0
            return self.get_state()

        if self._wp_idx >= len(self._waypoints) and not self._pick_new_random_route(
            avoid_xy=(robot_pose.x, robot_pose.y), min_goal_dist=2.0
        ):
            return self._wait(t_now)

        tx, ty = self._waypoints[self._wp_idx]
        dx = tx - self._x
        dy = ty - self._y
        dist_wp = math.hypot(dx, dy)
        if dist_wp <= max(0.10, self.speed_mps * dt * 1.2):
            self._wp_idx += 1
            if self._wp_idx >= len(self._waypoints):
                self._pause_until_s = t_now + float(self._rng.uniform(0.55, 1.15))
                self._vx, self._vy = 0.0, 0.0
                return self.get_state()
            tx, ty = self._waypoints[self._wp_idx]
            dx = tx - self._x
            dy = ty - self._y
            dist_wp = max(math.hypot(dx, dy), 1e-6)

        ux, uy = dx / max(dist_wp, 1e-6), dy / max(dist_wp, 1e-6)

        # 真人巡检员礼仪：若即将撞上正在原地作业（取/放箱）无法移动的机器人，或距离 < 0.78 m 迎面逼近，
        # 行人先礼让停步并主动改选远离机器人的随机巡游方向，防止 mocap 刚体硬撞静立机器人
        rx = float(robot_pose.x) - self._x
        ry = float(robot_pose.y) - self._y
        dist_robot = math.hypot(rx, ry)
        approaching_robot = (rx * ux + ry * uy) > 0.15 * max(dist_robot, 1e-6)
        personal_space = 1.10 if robot_is_stationary_work else 0.78
        if dist_robot < personal_space and approaching_robot:
            self._vx, self._vy = 0.0, 0.0
            if (t_now - self._yield_replan_cooldown_s) >= 0.80:
                self._yield_replan_cooldown_s = t_now
                # 将机器人当前位置视为临时绕行区，规划远离机器人的平滑新路线，杜绝迎面对视僵持
                self._pick_new_random_route(
                    avoid_xy=(robot_pose.x, robot_pose.y),
                    min_goal_dist=2.2,
                    avoid_robot_as_obs=True,
                )
            return self.get_state()

        # 正常匀速巡游，平滑转向行进方向
        step_d = min(dist_wp, self.speed_mps * dt)
        nx = self._x + ux * step_d
        ny = self._y + uy * step_d
        # 行人位置由程序直接设定，物理引擎挡不住它：每一步都确认不会走进实体，否则停下换路
        next_gap = self._solid_gap(nx, ny)
        if next_gap < 0.0 and next_gap < self._solid_gap(self._x, self._y):
            self._waypoints = []
            self._wp_idx = 0
            return self._wait(t_now)
        self._vx = (nx - self._x) / dt
        self._vy = (ny - self._y) / dt
        self._x = nx
        self._y = ny
        target_yaw = math.atan2(uy, ux)
        dyaw = _wrap_angle(target_yaw - self._yaw)
        max_dyaw = 2.8 * dt
        self._yaw = _wrap_angle(self._yaw + float(np.clip(dyaw, -max_dyaw, max_dyaw)))
        return self.get_state()
