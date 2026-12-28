"""Kuavo 4 Pro 头部 Livox Mid-360 3D 激光雷达障碍物聚类与多帧速度跟踪器（纯感知无真值泄漏）。

输入：仅接收 `FactoryEnv.get_head_lidar_scan()` 返回的原始 3D 点云与机器人自身位姿，
绝不读取 MuJoCo 障碍物真值坐标、速度或 geomid。

处理流水线：
1. 高度带滤波（去地面 z<0.15 m 与高空杂点 z>1.55 m）与工位内界裁剪（去厂房四周墙体与北侧输送线）；
2. 机身与手抱周转箱自遮挡滤波（在 base_link 坐标系下剔除自身躯干、双臂与持箱包络）；
3. 已知静态工位先验滤波（剔除静态料架与工作台已知占位，仅保留走廊未建图静态/动态障碍）；
4. 2D 欧氏连通聚类 + 单侧激光圆弧半径与中心补偿（修正激光只照到柱面迎光侧导致的中心前偏）；
5. 多帧最近邻数据关联 + 指数平滑速度估计 + 动/静态迟滞判定 + 短时遮挡外推；
6. 确认静止的目标写入 `ObstacleMap` 格子地图（按真实形状记忆），之后落在其上的点不再参与聚类；
   行人和刚看到、还没确认的目标仍按圆形输出。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from control.local_mppi_avoidance import CircleObstacle, StaticRectObstacle
from interfaces import StandPose
from perception.obstacle_map import ObstacleMap


@dataclass
class LidarTrackerConfig:
    """头部 Livox Mid-360 点云聚类与多帧跟踪参数。"""

    z_min_m: float = 0.06
    z_max_m: float = 1.55
    workcell_x_bounds: Tuple[float, float] = (-3.25, 4.95)
    workcell_y_bounds: Tuple[float, float] = (-3.38, 3.10)
    static_rect_pad_m: float = 0.09         # 已知料架/工作台外扩掩膜裕量
    cluster_eps_m: float = 0.28             # 欧氏聚类邻域阈值（覆盖单体纸箱堆/AMR 并避免与路过行人点云粘连）
    min_cluster_pts: int = 3                # 有效障碍最少命中点数
    min_radius_m: float = 0.15              # 最小障碍半径下限（含 1 cm 雷达单侧估距安全裕量）
    max_radius_m: float = 0.58              # 支持大尺寸堆叠纸箱与轮式搬运机器人外包半径
    default_radius_m: float = 0.15
    arc_center_comp_ratio: float = 0.54     # 单侧迎光面质心沿射线后推补偿系数
    assoc_gate_m: float = 0.45              # 帧间关联门限
    pos_alpha: float = 0.58                 # 位置平滑系数（抑制转头视角变化引起的质心抖动）
    vel_alpha: float = 0.38                 # 速度指数平滑系数
    max_speed_mps: float = 1.60
    dyn_enter_speed_mps: float = 0.18       # 判定为动态障碍的速度阈值（高于静态障碍视角变化引起的质心漂移）
    dyn_exit_speed_mps: float = 0.07        # 退出动态状态的迟滞阈值
    dyn_confirm_scans: int = 3              # 连续满足帧数（0.3 s）后确认动态状态
    dyn_min_disp_compact_m: float = 0.065   # 紧凑障碍（r<=0.22m，如动态柱）确认运动的滑窗最小净位移
    dyn_min_disp_wide_m: float = 0.30       # 宽体障碍（r>0.22m，如托盘纸箱堆/AMR）确认运动的滑窗最小净位移
    dyn_window_s: float = 0.90              # 滑窗位移统计时长（抑制静态大矩形物体因视角旋转产生的瞬时质心漂移）
    max_coast_s: float = 0.50               # 动态目标短暂遮挡下的航迹外推保持时长
    static_persist_s: float = 6.0           # 尚未写入地图的静态目标看不到时的保留时长
    static_confirm_hits: int = 10           # 累计命中 10 帧（约 1 s）且没有移动，确认为静止障碍并写入地图
    person_clear_m: float = 0.10            # 行人周围这一圈内的点不写入地图
    person_min_height_m: float = 1.35       # 又高又窄的目标按人处理：站着不动也不写入地图，随时可能走开
    person_max_radius_m: float = 0.36


@dataclass
class _LidarTrack:
    track_id: int
    x: float
    y: float
    radius: float
    z_max: float = 0.96
    vx: float = 0.0
    vy: float = 0.0
    is_dynamic: bool = False
    dyn_streak: int = 0
    static_streak: int = 0
    last_seen_s: float = 0.0
    hits: int = 1
    part_of_known: bool = False  # 紧挨已知障碍，等着并入地图
    history: List[Tuple[float, float, float]] = field(default_factory=list)


@dataclass
class LidarPerceptionResult:
    """单次 10 Hz 激光雷达感知输出结果。"""

    obstacles: List[CircleObstacle] = field(default_factory=list)
    obstacle_points_world: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    raw_hit_count: int = 0
    filtered_hit_count: int = 0
    scan_time_s: float = 0.0


class LidarObstacleTracker:
    """基于 Kuavo 4 Pro 头部 Livox Mid-360 原始点云的障碍物检测与速度跟踪器。"""

    def __init__(
        self,
        static_rects: Optional[Sequence[StaticRectObstacle]] = None,
        config: Optional[LidarTrackerConfig] = None,
    ) -> None:
        self.cfg = config or LidarTrackerConfig()
        self.static_rects: List[StaticRectObstacle] = list(static_rects or [])
        self._tracks: List[_LidarTrack] = []
        self.map = ObstacleMap()
        self._next_id: int = 1
        self._last_scan_time_s: float = -1.0
        self._last_result: LidarPerceptionResult = LidarPerceptionResult()

    @classmethod
    def from_scene_config(
        cls,
        scene_config: Dict[str, Any],
        config: Optional[LidarTrackerConfig] = None,
    ) -> "LidarObstacleTracker":
        rects: List[StaticRectObstacle] = []
        pick_racks = scene_config.get("pick_racks", [])
        if pick_racks:
            for item in pick_racks:
                rp = item.get("position_world", [1.20, 0.0, 0.0])
                rects.append(StaticRectObstacle(float(rp[0]), float(rp[1]), 0.24, 0.54, name=str(item.get("id", "rack"))))
        else:
            rack_pos = scene_config.get("rack", {}).get("position_world", [1.20, 0.0, 0.0])
            rects.append(StaticRectObstacle(float(rack_pos[0]), float(rack_pos[1]), 0.24, 0.54, name="rack"))

        goal_stations = scene_config.get("goal_stations", [])
        if goal_stations:
            for gs in goal_stations:
                gp = gs.get("position_world", [-1.60, -3.80, 0.0])
                gyaw = float(gs.get("facing_yaw_rad", -0.5 * math.pi))
                hx, hy = (0.34, 0.48) if abs(math.cos(gyaw)) > 0.7 else (0.48, 0.34)
                rects.append(StaticRectObstacle(float(gp[0]), float(gp[1]), hx, hy, name=str(gs.get("id", "workbench"))))
        else:
            wb_pos = scene_config.get("workbench", {}).get("position_world", [-1.60, -3.80, 0.0])
            rects.append(StaticRectObstacle(float(wb_pos[0]), float(wb_pos[1]), 0.48, 0.34, name="workbench"))

        return cls(static_rects=rects, config=config)

    def reset(self) -> None:
        self._tracks.clear()
        self.map.reset()
        self._next_id = 1
        self._last_scan_time_s = -1.0
        self._last_result = LidarPerceptionResult()

    def _filter_corridor_points(
        self,
        points_world: np.ndarray,
        robot_pose: StandPose,
        carrying: bool,
    ) -> np.ndarray:
        """仅依赖点云坐标、机器人自身位姿与已知工位地图，滤除地面、墙体、自身/持箱与固定工位。"""
        if points_world.size == 0:
            return np.zeros((0, 3), dtype=np.float64)

        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        cfg = self.cfg

        # 1. 高度带与工位内界过滤（去地面、墙体与北侧输送线）
        mask = (
            (pts[:, 2] >= cfg.z_min_m)
            & (pts[:, 2] <= cfg.z_max_m)
            & (pts[:, 0] >= cfg.workcell_x_bounds[0])
            & (pts[:, 0] <= cfg.workcell_x_bounds[1])
            & (pts[:, 1] >= cfg.workcell_y_bounds[0])
            & (pts[:, 1] <= cfg.workcell_y_bounds[1])
        )
        pts = pts[mask]
        if len(pts) == 0:
            return pts

        # 2. 机身与手抱周转箱自遮挡滤波（base_link 局部系）
        dx = pts[:, 0] - float(robot_pose.x)
        dy = pts[:, 1] - float(robot_pose.y)
        c = math.cos(float(robot_pose.yaw))
        s = math.sin(float(robot_pose.yaw))
        bx = c * dx + s * dy
        by = -s * dx + c * dy
        x_front_mask = 0.62 if carrying else 0.30
        in_self = (bx >= -0.28) & (bx <= x_front_mask) & (np.abs(by) <= 0.34)
        pts = pts[~in_self]
        if len(pts) == 0:
            return pts

        # 3. 已知静态工位先验滤波（料架/工作台及其上静置蓝箱）
        keep = np.ones(len(pts), dtype=bool)
        pad = cfg.static_rect_pad_m
        for rect in self.static_rects:
            in_rect = (
                (np.abs(pts[:, 0] - rect.cx) <= (rect.hx + pad))
                & (np.abs(pts[:, 1] - rect.cy) <= (rect.hy + pad))
            )
            keep &= ~in_rect
        return pts[keep]

    def _cluster_2d_obstacles(
        self,
        pts_world: np.ndarray,
        lidar_origin_world: np.ndarray,
    ) -> List[Tuple[float, float, float, float, np.ndarray]]:
        """2D 欧氏连通聚类并按单侧迎光圆弧几何补偿反推障碍圆心、半径与纯点云 3D 顶部高度 z_max。"""
        n = len(pts_world)
        if n < self.cfg.min_cluster_pts:
            return []

        xy = pts_world[:, :2]
        eps2 = float(self.cfg.cluster_eps_m) ** 2
        visited = np.zeros(n, dtype=bool)
        detections: List[Tuple[float, float, float, float, np.ndarray]] = []

        ox, oy = float(lidar_origin_world[0]), float(lidar_origin_world[1])

        for i in range(n):
            if visited[i]:
                continue
            queue = [i]
            visited[i] = True
            cluster_idx = [i]
            head = 0
            while head < len(queue):
                cur = queue[head]
                head += 1
                diff = xy - xy[cur]
                d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
                nbrs = np.nonzero((~visited) & (d2 <= eps2))[0]
                for nb in nbrs:
                    nb_i = int(nb)
                    visited[nb_i] = True
                    queue.append(nb_i)
                    cluster_idx.append(nb_i)

            if len(cluster_idx) < self.cfg.min_cluster_pts:
                continue

            c_xy = xy[cluster_idx]
            mean_xy = np.mean(c_xy, axis=0)
            ray = mean_xy - np.array([ox, oy], dtype=np.float64)
            ray_norm = float(np.hypot(ray[0], ray[1]))
            if ray_norm < 1e-4:
                continue
            u_ray = ray / ray_norm
            u_perp = np.array([-u_ray[1], u_ray[0]], dtype=np.float64)

            # 估算迎光弦宽与沿射线深度跨度：兼容细圆柱与大尺寸矩形托盘纸箱/轮式 AMR
            lat_proj = (c_xy - mean_xy) @ u_perp
            ray_proj = (c_xy - mean_xy) @ u_ray
            chord_w = float(np.max(lat_proj) - np.min(lat_proj))
            depth_w = float(np.max(ray_proj) - np.min(ray_proj))
            # 宽体障碍（如 0.72×0.64 m 托盘或轮式 AMR）以对角外接半径估计，额外 +4 cm 覆盖托盘底座外沿避免脚尖擦角
            extra_pad = 0.04 if chord_w > 0.34 else 0.02
            geom_r = 0.5 * math.hypot(chord_w, max(depth_w, 0.55 * chord_w if chord_w > 0.34 else 0.0)) + extra_pad
            est_r = float(
                np.clip(
                    max(geom_r, self.cfg.default_radius_m),
                    self.cfg.min_radius_m,
                    self.cfg.max_radius_m,
                )
            )
            # 仅对宽体多面物体（如托盘/AMR）按超出弧深的顶面深度减弱补偿，紧凑圆柱保持全额单侧弧补偿
            if est_r <= 0.22:
                comp_shift = self.cfg.arc_center_comp_ratio * est_r
            else:
                comp_shift = max(0.0, self.cfg.arc_center_comp_ratio * est_r - 0.42 * max(0.0, depth_w - 0.12))
            center_xy = mean_xy + comp_shift * u_ray
            # 纯点云估计障碍顶部高度（+4 cm 保守裕度补偿激光线束垂直间隔）
            est_z_max = float(np.clip(float(np.max(pts_world[cluster_idx, 2])) + 0.04, 0.35, 1.80))
            detections.append((float(center_xy[0]), float(center_xy[1]), est_r, est_z_max, pts_world[cluster_idx]))

        return detections

    def update(
        self,
        points_world: np.ndarray,
        lidar_origin_world: np.ndarray,
        robot_pose: StandPose,
        sim_time_s: float,
        carrying: bool,
    ) -> LidarPerceptionResult:
        """融合一帧新的头部激光雷达点云，更新障碍航迹并返回局部避障障碍列表。"""
        raw_count = int(len(points_world)) if points_world is not None else 0
        obs_pts = self._filter_corridor_points(points_world, robot_pose, carrying)
        t_now = float(sim_time_s)

        # 已知静止障碍上的点只用来刷新地图；剩下的才去聚类，行人贴着障碍走过时也不会和它粘成一团
        known = self.map.explains(obs_pts) if len(obs_pts) else np.zeros(0, dtype=bool)
        by_person = np.zeros(len(obs_pts), dtype=bool)
        for tr in self._tracks:
            if tr.is_dynamic and len(obs_pts):
                age = t_now - tr.last_seen_s
                by_person |= np.hypot(obs_pts[:, 0] - tr.x - tr.vx * age, obs_pts[:, 1] - tr.y - tr.vy * age) < (
                    tr.radius + self.cfg.person_clear_m
                )
        self.map.update(obs_pts[known & ~by_person], points_world, lidar_origin_world)
        detections = self._cluster_2d_obstacles(obs_pts[~known | by_person], lidar_origin_world)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # 贪心最近邻帧间关联（用外推位置做门限比对，提升动态目标跟踪稳定性）
        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            dt_t = max(0.0, t_now - tr.last_seen_s)
            px = tr.x + tr.vx * dt_t
            py = tr.y + tr.vy * dt_t
            for di, (dx, dy, *_) in enumerate(detections):
                dist = math.hypot(dx - px, dy - py)
                if dist <= self.cfg.assoc_gate_m:
                    pairs.append((dist, ti, di))
        pairs.sort(key=lambda item: item[0])

        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            tr = self._tracks[ti]
            mx, my, mr, mz, cluster_pts = detections[di]
            dt = t_now - tr.last_seen_s
            if dt >= 0.04:
                inst_vx = (mx - tr.x) / dt
                inst_vy = (my - tr.y) / dt
                spd_inst = math.hypot(inst_vx, inst_vy)
                if spd_inst > self.cfg.max_speed_mps:
                    scale = self.cfg.max_speed_mps / spd_inst
                    inst_vx *= scale
                    inst_vy *= scale
                if tr.hits == 1:
                    tr.vx, tr.vy = inst_vx, inst_vy
                else:
                    av = self.cfg.vel_alpha
                    tr.vx = (1.0 - av) * tr.vx + av * inst_vx
                    tr.vy = (1.0 - av) * tr.vy + av * inst_vy

                spd_filt = math.hypot(tr.vx, tr.vy)
                # 滑窗净位移核验：防止静止宽体托盘纸箱/AMR 因机器人绕行视角切换导致的质心漂移被误判为动态障碍
                tr.history.append((t_now, mx, my))
                cutoff_t = t_now - self.cfg.dyn_window_s
                while len(tr.history) > 2 and tr.history[0][0] < cutoff_t:
                    tr.history.pop(0)
                t0_h, x0_h, y0_h = tr.history[0]
                dt_h = max(t_now - t0_h, 1e-3)
                win_disp = math.hypot(mx - x0_h, my - y0_h)
                win_spd = win_disp / dt_h
                min_disp_req = (
                    self.cfg.dyn_min_disp_wide_m if tr.radius > 0.22 else self.cfg.dyn_min_disp_compact_m
                )
                enter_spd_req = (
                    max(self.cfg.dyn_enter_speed_mps, 0.22) if tr.radius > 0.22 else self.cfg.dyn_enter_speed_mps
                )
                if spd_filt >= enter_spd_req and win_spd >= enter_spd_req * 0.85 and win_disp >= min_disp_req:
                    tr.dyn_streak += 1
                    tr.static_streak = 0
                    if tr.dyn_streak >= self.cfg.dyn_confirm_scans:
                        tr.is_dynamic = True
                elif spd_filt <= self.cfg.dyn_exit_speed_mps or win_spd <= self.cfg.dyn_exit_speed_mps * 1.3:
                    tr.static_streak += 1
                    tr.dyn_streak = 0
                    if tr.static_streak >= self.cfg.dyn_confirm_scans:
                        tr.is_dynamic = False

            ap = self.cfg.pos_alpha
            tr.x = (1.0 - ap) * tr.x + ap * mx
            tr.y = (1.0 - ap) * tr.y + ap * my
            # 视角靠近时允许半径与高度快速放大以覆盖完整底盘/顶面；
            # 已确认静态刚体不会变小，擦肩侧向半遮挡时严禁快速缩水导致手指擦碰
            if mr >= tr.radius:
                tr.radius = 0.45 * tr.radius + 0.55 * mr
            elif tr.is_dynamic:
                tr.radius = 0.90 * tr.radius + 0.10 * mr
            else:
                tr.radius = 0.985 * tr.radius + 0.015 * mr
            if mz >= tr.z_max:
                tr.z_max = 0.40 * tr.z_max + 0.60 * mz
            elif tr.is_dynamic:
                tr.z_max = 0.92 * tr.z_max + 0.08 * mz
            else:
                tr.z_max = 0.985 * tr.z_max + 0.015 * mz
            tr.last_seen_s = t_now
            tr.hits += 1
            looks_like_person = tr.z_max >= self.cfg.person_min_height_m and tr.radius <= self.cfg.person_max_radius_m
            tr.part_of_known = not looks_like_person and not tr.is_dynamic and self.map.touches(cluster_pts)
            need_hits = 3 if tr.part_of_known else self.cfg.static_confirm_hits
            settled = tr.hits >= need_hits and not tr.is_dynamic and tr.dyn_streak == 0
            if settled and not looks_like_person:
                self.map.add(cluster_pts)
                tr.last_seen_s = -math.inf  # 已由地图接管

        # 新建未匹配聚类的航迹
        for di, (mx, my, mr, mz, cluster_pts) in enumerate(detections):
            if di in matched_dets:
                continue
            looks_like_person = mz >= self.cfg.person_min_height_m and mr <= self.cfg.person_max_radius_m
            self._tracks.append(
                _LidarTrack(
                    track_id=self._next_id,
                    x=mx,
                    y=my,
                    radius=mr,
                    z_max=mz,
                    last_seen_s=t_now,
                    part_of_known=not looks_like_person and self.map.touches(cluster_pts),
                    history=[(t_now, mx, my)],
                )
            )
            self._next_id += 1

        self._tracks = [tr for tr in self._tracks if t_now - tr.last_seen_s <= self._track_ttl_s(tr)]
        self._last_scan_time_s = t_now

        result = LidarPerceptionResult(
            obstacles=self.predict_obstacles(t_now),
            obstacle_points_world=obs_pts,
            raw_hit_count=raw_count,
            filtered_hit_count=int(len(obs_pts)),
            scan_time_s=t_now,
        )
        self._last_result = result
        return result

    def _track_ttl_s(self, tr: _LidarTrack) -> float:
        if tr.is_dynamic or tr.hits < 2:
            return self.cfg.max_coast_s
        return self.cfg.static_persist_s

    def predict_obstacles(self, sim_time_s: float) -> List[CircleObstacle]:
        """在两帧 10 Hz 雷达扫描之间，利用雷达自估计速度匀速外推当前障碍位置。"""
        t_now = float(sim_time_s)
        out: List[CircleObstacle] = list(self.map.objects)
        for tr in self._tracks:
            dt = max(0.0, t_now - tr.last_seen_s)
            if dt > self._track_ttl_s(tr) or tr.part_of_known:
                continue
            vx = tr.vx if tr.is_dynamic else 0.0
            vy = tr.vy if tr.is_dynamic else 0.0
            out.append(
                CircleObstacle(
                    x=float(tr.x + vx * dt),
                    y=float(tr.y + vy * dt),
                    radius=float(tr.radius),
                    vx=float(vx),
                    vy=float(vy),
                    is_dynamic=bool(tr.is_dynamic),
                    name=f"lidar_obs_{tr.track_id}",
                    z_min=0.0,
                    z_max=float(tr.z_max),
                )
            )
        return out
