"""M5：A1 组 Kuavo 搬运周转箱全链路闭环仿真执行器（严格视觉与真值隔离）。"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from control.base_controller import BaseController
from control.dual_arm_ik import DualArmIK
from control.freebase_navigator import FreebaseNavigator
from control.gait_controller import BipedalGaitController
from control.grasp_controller import GraspController
from control.local_mppi_avoidance import (
    ArmSweepChecker,
    AvoidanceDecision,
    CircleObstacle,
    LocalMPPIAvoidance,
    LocalMPPIConfig,
    StaticRectObstacle,
    compute_arm_fade_q,
)
from control.trajectory import DualArmTrajectory, quintic_interp
from interfaces import BoxDetection, GraspFeedback, StandPose, TrialRecord
from perception.box_detector import BoxDetector
from perception.camera_utils import compute_intrinsics_from_fovy, project_world_to_pixel
from perception.place_checker import PlaceChecker
from planning.grasp_points import rot_z
from planning.stand_planner import check_box_in_target_zone, wrap_angle_rad
from planning.state_machine import PlaceCheckInput, TaskState, TaskStateMachine
from scene.env import FactoryEnv
from scene.path_visualizer import PathVisData, draw_paths_to_mjv_scene, rollout_velocity_xy


@dataclass
class EpisodeConfig:
    """单回合仿真配置。"""

    trial_id: int = 1
    seed: int = 0
    run_set: str = "dev"
    fixed_baseline: bool = False
    debug_gt: bool = False
    assistance_mode: Optional[str] = None
    record_video: bool = False
    evidence_dir: Optional[Path] = None
    custom_offset: Optional[Tuple[float, float, float]] = None
    rerun_note: str = ""
    physics_mode: str = "planar"
    live_viewer: bool = False
    realtime_scale: float = 1.0
    hold_at_end_s: float = 5.0
    max_sim_time_s: float = 180.0
    avoidance_mode: str = "none"
    rack_id: Optional[str] = None
    box_color: Optional[str] = None
    start_id: Optional[str] = None
    goal_id: Optional[str] = None
    randomize_rack: Optional[bool] = None
    randomize_color: Optional[bool] = None
    randomize_start: bool = False
    randomize_goal: bool = False
    num_obstacles: Optional[int] = None


_FREEBASE_Q_READY_14 = np.array(
    [
        0.45, 0.16, -0.10, -2.05, 0.0, 0.0, 0.0,
        0.45, -0.16, 0.10, -2.05, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)
_FREEBASE_Q_RETREAT_14 = np.array(
    [
        0.15, 0.48, -0.15, -2.05, 0.0, 0.0, 0.0,
        0.15, -0.48, 0.15, -2.05, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)


@dataclass
class EpisodeOutcome:
    """单回合仿真结构化输出与离线复核结果。"""

    record: TrialRecord
    final_state: TaskState
    offline_checks: Dict[str, Any]
    perception_errors_m: List[float]
    events_path: Optional[Path]
    video_path: Optional[Path]


class _ViewerControl:
    """Thread-safe keyboard state for MuJoCo passive viewer (R/Backspace restart, Space/P pause)."""

    _GLFW_KEY_SPACE = 32
    _GLFW_KEY_BACKSPACE = 259
    _RESTART_KEYS = frozenset({ord("R"), ord("r"), _GLFW_KEY_BACKSPACE})
    _PAUSE_KEYS = frozenset({_GLFW_KEY_SPACE, ord("P"), ord("p")})

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._restart_requested = False
        self._paused = False

    def on_key(self, keycode: int) -> None:
        with self._lock:
            if keycode in self._RESTART_KEYS:
                self._restart_requested = True
                self._paused = False
                print("[live_viewer] 收到重新开始指令（R/Backspace），正在准备从头重置...", flush=True)
            elif keycode in self._PAUSE_KEYS:
                self._paused = not self._paused
                if self._paused:
                    print("[live_viewer] 已暂停（按 Space/P 继续，按 R 重新开始）", flush=True)
                else:
                    print("[live_viewer] 继续运行...", flush=True)

    @property
    def restart_requested(self) -> bool:
        with self._lock:
            return self._restart_requested

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def reset_for_run(self) -> None:
        with self._lock:
            self._restart_requested = False
            self._paused = False


def get_git_commit_short(repo_root: Path) -> str:
    """获取当前仓库短提交号，失败时返回 unknown。"""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _copy_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    return yaml.safe_load(yaml.safe_dump(d))


def update_head_settle_timer(
    head_pitch: float,
    head_pitch_vel: float,
    target_pitch: float,
    now_s: float,
    settled_since_s: Optional[float],
    pos_tol_rad: float = 0.025,
    vel_tol_rps: float = 0.10,
    hold_s: float = 0.08,
) -> Tuple[bool, Optional[float], bool]:
    """校验头部俯仰角与俯仰角速度连续收敛，任一帧离域或超速即清零计时。返回 (head_ready, new_since, is_settled)。"""
    head_ready = (
        abs(float(head_pitch) - float(target_pitch)) <= float(pos_tol_rad)
        and abs(float(head_pitch_vel)) <= float(vel_tol_rps)
    )
    if not head_ready:
        return False, None, False
    since = float(now_s) if settled_since_s is None else float(settled_since_s)
    return True, since, (float(now_s) - since) >= (float(hold_s) - 1e-9)


def _annotate_video_frame(
    third_rgb: np.ndarray,
    head_rgb: np.ndarray,
    state_name: str,
    sim_time_s: float,
    mode_label: str,
    extra_text: str = "",
) -> np.ndarray:
    """合成旁观主视图 + 右上角 head_cam 画中画 + 底部状态栏（返回 BGR 帧）。"""
    canvas = cv2.cvtColor(third_rgb, cv2.COLOR_RGB2BGR)
    h, w = canvas.shape[:2]

    # 右上角叠加 head_cam 实时第一视角缩略图
    pip_w, pip_h = 200, 150
    head_bgr = cv2.cvtColor(cv2.resize(head_rgb, (pip_w, pip_h)), cv2.COLOR_RGB2BGR)
    x0, y0 = w - pip_w - 10, 10
    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + pip_w + 2, y0 + pip_h + 2), (240, 240, 240), 2)
    canvas[y0 : y0 + pip_h, x0 : x0 + pip_w] = head_bgr
    cv2.putText(canvas, "head_cam", (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # 左上角绘制 3D 路径图例（对应 MuJoCo 地面彩色轨迹线）
    leg_overlay = canvas.copy()
    cv2.rectangle(leg_overlay, (8, 8), (222, 92), (18, 22, 28), -1)
    cv2.addWeighted(leg_overlay, 0.68, canvas, 0.32, 0.0, canvas)
    legend_items = [
        ((255, 200, 20), "Global Path (Cyan)"),
        ((76, 245, 30), "Local Path (Grn/Yel/Red)"),
        ((216, 64, 255), "Detour Guide (Magenta)"),
        ((235, 235, 240), "Walked Trail (White)"),
    ]
    for idx, (bgr, text) in enumerate(legend_items):
        ly = 24 + idx * 19
        cv2.line(canvas, (16, ly - 4), (34, ly - 4), bgr, 3)
        cv2.putText(canvas, text, (42, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1)

    # 底部半透明状态条
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, h - 46), (w, h), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
    status_str = f"State: {state_name} | t={sim_time_s:5.2f}s | {mode_label}"
    cv2.putText(canvas, status_str, (12, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    if extra_text:
        cv2.putText(canvas, extra_text, (12, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 230, 180), 1)
    return canvas


def run_episode(
    scene_config: Dict[str, Any],
    control_config: Dict[str, Any],
    episode_cfg: EpisodeConfig,
    repo_root: Optional[Path] = None,
) -> EpisodeOutcome:
    """运行单次完整搬运闭环并落盘原始帧、轨迹、状态转移与离线评测核验。"""
    root = repo_root or Path(__file__).resolve().parent.parent
    scene_cfg = _copy_dict(scene_config)
    ctrl_cfg = _copy_dict(control_config)
    if episode_cfg.assistance_mode is not None:
        ctrl_cfg.setdefault("control", {})["assistance_mode"] = str(episode_cfg.assistance_mode)

    assistance_mode = str(ctrl_cfg.get("control", {}).get("assistance_mode", "none"))
    formal_mode = not episode_cfg.debug_gt
    obs_source = "debug_gt" if episode_cfg.debug_gt else "camera_vision"

    xml_rel = scene_cfg.get("robot_model", {}).get("xml_path", "scene/factory_scene.xml")
    xml_path = root / xml_rel
    env = FactoryEnv(xml_path=xml_path, scene_config=scene_cfg, control_config=ctrl_cfg)

    evidence_dir = episode_cfg.evidence_dir
    frames_dir = (evidence_dir / "frames") if evidence_dir is not None else None
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        assert frames_dir is not None
        frames_dir.mkdir(parents=True, exist_ok=True)

    git_commit = get_git_commit_short(root)
    version_str = f"{git_commit}|{scene_cfg.get('version_tag', 'v0')}|{ctrl_cfg.get('version_tag', 'v0')}"

    env.load()
    assert env.model is not None and env.data is not None
    viewer: Any = None
    viewer_ctrl: Optional[_ViewerControl] = None
    active_video_writer: Optional[cv2.VideoWriter] = None

    def _release_video_writer() -> None:
        nonlocal active_video_writer
        if active_video_writer is not None:
            active_video_writer.release()
            active_video_writer = None

    def _execute_episode_once() -> Tuple[Optional[EpisodeOutcome], bool]:
        nonlocal active_video_writer
        if viewer_ctrl is not None:
            viewer_ctrl.reset_for_run()

        _release_video_writer()
        video_writer: Optional[cv2.VideoWriter] = None
        video_path: Optional[Path] = None
        restarted_mid_run = False

        reset_kwargs = dict(
            seed=episode_cfg.seed,
            run_set=episode_cfg.run_set,
            fixed_baseline=episode_cfg.fixed_baseline,
            custom_offset=episode_cfg.custom_offset,
            rack_id=episode_cfg.rack_id,
            box_color=episode_cfg.box_color,
            start_id=episode_cfg.start_id,
            goal_id=episode_cfg.goal_id,
            randomize_rack=episode_cfg.randomize_rack,
            randomize_color=episode_cfg.randomize_color,
            randomize_start=episode_cfg.randomize_start,
            randomize_goal=episode_cfg.randomize_goal,
            num_obstacles=episode_cfg.num_obstacles,
        )
        if viewer is not None:
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                reset_info = env.reset(**reset_kwargs)
            viewer.sync()
        else:
            reset_info = env.reset(**reset_kwargs)

        active_rack_pos = reset_info.get("active_rack_pos")
        if active_rack_pos is not None:
            scene_cfg.setdefault("rack", {})["position_world"] = list(active_rack_pos)
            scene_cfg["rack"]["facing_yaw_rad"] = (
                math.pi if reset_info.get("active_approach_side") == "east" else 0.0
            )
        active_goal = reset_info.get("active_goal_station")
        if active_goal is not None:
            scene_cfg.setdefault("workbench", {})["position_world"] = list(active_goal["position_world"])
            scene_cfg["workbench"]["facing_yaw_rad"] = float(active_goal["facing_yaw_rad"])
            scene_cfg["workbench"]["surface_height_m"] = float(active_goal["surface_height_m"])
            scene_cfg["workbench"]["target_zone_size_m"] = list(active_goal["target_zone_size_m"])
        if reset_info.get("active_box_color"):
            scene_cfg.setdefault("blue_box", {})["active_color"] = str(reset_info["active_box_color"])

        init_box_pose = list(reset_info["init_box_pose"])
        home_pose: StandPose = reset_info["home_pose"]
        init_box_z_m = float(init_box_pose[2])

        rm_cfg = scene_cfg.get("robot_model", {})
        left_joints = tuple(rm_cfg.get("left_arm_joints", []))
        right_joints = tuple(rm_cfg.get("right_arm_joints", []))
        left_palm_geoms = tuple(rm_cfg.get("left_palm_geoms", ("left_palm_geom",)))
        right_palm_geoms = tuple(rm_cfg.get("right_palm_geoms", ("right_palm_geom",)))
        box_geoms = tuple(rm_cfg.get("box_geoms", ("blue_box_geom",)))
        workbench_geoms = tuple(rm_cfg.get("workbench_geoms", ("workbench_top_geom",)))

        fsm = TaskStateMachine(control_config=ctrl_cfg, formal_mode=formal_mode, scene_config=scene_cfg)
        fsm.reset(now_s=0.0, home_pose=home_pose)

        base_ctrl: Optional[BaseController] = None
        freebase_nav: Optional[FreebaseNavigator] = None
        gait_ctrl: Optional[BipedalGaitController] = None
        if env.is_freebase:
            freebase_nav = FreebaseNavigator(control_config=ctrl_cfg)
            freebase_nav.reset(current_pose=home_pose)
        else:
            base_ctrl = BaseController(
                mode=str(ctrl_cfg.get("control", {}).get("base_mode", "planar_3dof_base")),
                control_config=ctrl_cfg,
            )
            base_ctrl.reset(current_pose=home_pose)
            gait_ctrl = BipedalGaitController(control_config=ctrl_cfg)
            gait_ctrl.reset()

        ik = DualArmIK(control_config=ctrl_cfg, left_joint_names=left_joints, right_joint_names=right_joints)
        gc = GraspController(control_config=ctrl_cfg)
        gc.reset()

        prev_base_pose: StandPose = home_pose

        detector = BoxDetector(control_config=ctrl_cfg, scene_config=scene_cfg)
        checker = PlaceChecker(scene_config=scene_cfg, control_config=ctrl_cfg)

        avoidance_mode = str(episode_cfg.avoidance_mode or "none").lower()
        avoid_cfg = LocalMPPIConfig.from_control_config(ctrl_cfg)
        release_retreat_lat_tol = float(ctrl_cfg.get("avoidance", {}).get("release_retreat_lateral_tol_m", 0.10))
        local_avoid: Optional[LocalMPPIAvoidance] = None
        arm_sweep_checker: Optional[ArmSweepChecker] = None
        avoid_static_rects: List[StaticRectObstacle] = []
        corridor_obs_x, corridor_obs_y = 10.0, 10.0
        corridor_obs_vx, corridor_obs_vy = 0.0, 0.0
        corridor_obs_radius = 0.14
        dyn_transport_started = False
        dyn_return_started = False
        obs_collision_count = 0
        min_obs_clearance_m = float("inf")
        min_arm_fade_clearance_m = float("inf")
        contact_stop_ticks = 0
        avoidance_active_ticks = 0
        last_avoid_mode = "PASSTHROUGH"
        walked_trail_xy: List[Tuple[float, float]] = [(float(home_pose.x), float(home_pose.y))]
        stage_global_path_xy: List[Tuple[float, float]] = []
        stage_global_goal_xy: Optional[Tuple[float, float]] = None
        vis_state_key: Optional[TaskState] = None
        last_mppi_decision: Optional[AvoidanceDecision] = None

        workshop_obs_list: List[Dict[str, Any]] = list(reset_info.get("active_obstacles", []) or [])
        has_workshop_obstacles = len(workshop_obs_list) > 0
        avoidance_enabled = (avoidance_mode in ("static", "dynamic")) or has_workshop_obstacles

        rack_cfg_active = scene_cfg.get("rack", {})
        rack_pos_active = [float(v) for v in rack_cfg_active.get("position_world", [1.20, 0.0, 0.0])]
        rack_yaw_active = float(rack_cfg_active.get("facing_yaw_rad", 0.0))
        rack_half_depth = abs(1.20 - float(rack_cfg_active.get("front_edge_x_m", 1.00)))
        rack_rf_x, rack_rf_y = math.cos(rack_yaw_active), math.sin(rack_yaw_active)
        rack_front_proj = (rack_pos_active[0] * rack_rf_x + rack_pos_active[1] * rack_rf_y) - rack_half_depth

        wb_cfg_active = scene_cfg.get("workbench", {})
        wb_pos_active = [float(v) for v in wb_cfg_active.get("position_world", [-1.60, -3.80, 0.0])]
        wb_yaw_active = float(wb_cfg_active.get("facing_yaw_rad", -0.5 * math.pi))
        wb_stand_dist_active = float(wb_cfg_active.get("stand_dist_m", 0.52))
        clear_est_x = rack_pos_active[0] - (0.41 + float(rack_cfg_active.get("clear_rack_dist_m", 0.42))) * rack_rf_x
        clear_est_y = rack_pos_active[1] - (0.41 + float(rack_cfg_active.get("clear_rack_dist_m", 0.42))) * rack_rf_y
        wb_dock_x = wb_pos_active[0] - wb_stand_dist_active * math.cos(wb_yaw_active)
        wb_dock_y = wb_pos_active[1] - wb_stand_dist_active * math.sin(wb_yaw_active)

        # 动态障碍通用通道几何：R-01+ST-01 保持原精准交汇坐标；ST-02/其他货架自动沿通道法向横穿
        dyn_corridor_dx = wb_dock_x - clear_est_x
        dyn_corridor_dy = wb_dock_y - clear_est_y
        dyn_corridor_len = max(math.hypot(dyn_corridor_dx, dyn_corridor_dy), 1e-6)
        dyn_is_legacy_south = abs(rack_yaw_active) < 0.5 and abs(wb_yaw_active + 0.5 * math.pi) < 0.5
        if dyn_is_legacy_south:
            dyn_cross_y = max(-0.68, 0.25 * (wb_pos_active[1] + wb_stand_dist_active))
            dyn_cross_x = 0.72 * clear_est_x + 0.28 * wb_pos_active[0]
            dyn_dir_x, dyn_dir_y = 1.0, 0.0
            dyn_ret_off_x, dyn_ret_off_y = 0.0, -0.80
        else:
            dyn_cross_x = 0.55 * clear_est_x + 0.45 * wb_dock_x
            dyn_cross_y = 0.55 * clear_est_y + 0.45 * wb_dock_y
            # 垂直于走廊方向横穿
            dyn_dir_x = -dyn_corridor_dy / dyn_corridor_len
            dyn_dir_y = dyn_corridor_dx / dyn_corridor_len
            dyn_ret_off_x = 0.20 * (wb_dock_x - clear_est_x)
            dyn_ret_off_y = 0.20 * (wb_dock_y - clear_est_y)
        dyn_progress_m = 0.0

        # 构建车间全量静态矩形障碍（含全部 4 联货架与全部工作台真实旋转外廓）
        if avoidance_enabled:
            pick_racks_cfg = list(scene_cfg.get("pick_racks", []))
            if pick_racks_cfg:
                for rk in pick_racks_cfg:
                    rp = rk["position_world"]
                    avoid_static_rects.append(
                        StaticRectObstacle(float(rp[0]), float(rp[1]), 0.25, 0.50, name=str(rk.get("id", "rack")))
                    )
            else:
                avoid_static_rects.append(
                    StaticRectObstacle(rack_pos_active[0], rack_pos_active[1], 0.25, 0.50, name="rack")
                )

            goal_stations_cfg = list(scene_cfg.get("goal_stations", []))
            if goal_stations_cfg:
                for gs in goal_stations_cfg:
                    gp = gs["position_world"]
                    gyaw = float(gs.get("facing_yaw_rad", -0.5 * math.pi))
                    hx_wb, hy_wb = (0.30, 0.45) if abs(math.cos(gyaw)) > 0.5 else (0.45, 0.30)
                    avoid_static_rects.append(
                        StaticRectObstacle(float(gp[0]), float(gp[1]), hx_wb, hy_wb, name=str(gs.get("id", "workbench")))
                    )
            else:
                hx_wb, hy_wb = (0.30, 0.45) if abs(math.cos(wb_yaw_active)) > 0.5 else (0.45, 0.30)
                avoid_static_rects.append(
                    StaticRectObstacle(wb_pos_active[0], wb_pos_active[1], hx_wb, hy_wb, name="workbench")
                )

            local_avoid = LocalMPPIAvoidance(
                config=avoid_cfg,
                static_rects=avoid_static_rects,
            )
            local_avoid.reset()
            if env.is_freebase:
                arm_sweep_checker = ArmSweepChecker(
                    model=env.model,
                    left_arm_joints=left_joints,
                    right_arm_joints=right_joints,
                    arm_geom_names=tuple(left_palm_geoms) + tuple(right_palm_geoms),
                    base_freejoint_name=str(rm_cfg.get("base_freejoint", "base_freejoint")),
                )

        if avoidance_mode in ("static", "dynamic"):
            mid_x = 0.55 * clear_est_x + 0.45 * wb_dock_x
            mid_y = 0.55 * clear_est_y + 0.45 * wb_dock_y
            if dyn_is_legacy_south:
                mid_x = 0.55 * 0.37 + 0.45 * wb_pos_active[0]
                mid_y = 0.45 * (wb_pos_active[1] + wb_stand_dist_active)
            if avoidance_mode == "static":
                corridor_obs_x, corridor_obs_y = mid_x, mid_y
                env.set_corridor_obstacle_pose(corridor_obs_x, corridor_obs_y, 0.0)
            else:
                corridor_obs_x = dyn_cross_x - 1.15 * dyn_dir_x
                corridor_obs_y = dyn_cross_y - 1.15 * dyn_dir_y
                env.set_corridor_obstacle_pose(corridor_obs_x, corridor_obs_y, 0.0)
        else:
            env.hide_corridor_obstacle()

        if workshop_obs_list:
            fsm.stand_planner.set_static_obstacles(workshop_obs_list)

        # 若初始待机位远离目标货架或背向货架（例如随机多货架 R-02~R-04 或自由空间随机起点），
        # 先在 PERCEIVE_BOX 阶段导航至目标货架正前方纯视觉观测位（仍严格纯相机识别箱体，不泄露箱体真值）
        perceive_vantage_wps: List[StandPose] = []
        perceive_vantage_idx: int = 0
        perceive_vantage_start_s: Optional[float] = None
        dx_r0 = rack_pos_active[0] - home_pose.x
        dy_r0 = rack_pos_active[1] - home_pose.y
        dist_r0 = math.hypot(dx_r0, dy_r0)
        lat_r0 = abs(-rack_rf_y * (home_pose.x - rack_pos_active[0]) + rack_rf_x * (home_pose.y - rack_pos_active[1]))
        ang_r0 = abs(wrap_angle_rad(math.atan2(dy_r0, dx_r0) - home_pose.yaw))
        same_side_r0 = (dx_r0 * rack_rf_x + dy_r0 * rack_rf_y) > 0.45
        if not (same_side_r0 and 0.65 <= dist_r0 <= 1.85 and lat_r0 <= 0.65 and ang_r0 <= 0.48):
            vantage_pose = fsm.stand_planner.plan_rack_vantage_pose(dist_m=1.12)
            # 若 1.12 m 观测位靠近随机障碍物，则在 [0.92, 1.25] m 内选择离障碍最远的合法观测位
            if workshop_obs_list:
                best_vp = vantage_pose
                best_vp_gap = -1e9
                for d_cand in (1.12, 1.00, 1.22, 0.92):
                    vp_c = fsm.stand_planner.plan_rack_vantage_pose(dist_m=d_cand)
                    g_c = min(
                        math.hypot(vp_c.x - float(o["pos"][0]), vp_c.y - float(o["pos"][1])) - float(o.get("radius_m", 0.45))
                        for o in workshop_obs_list
                    )
                    if g_c > best_vp_gap:
                        best_vp_gap = g_c
                        best_vp = vp_c
                vantage_pose = best_vp
            v_cross = fsm.stand_planner.plan_corridor_route(home_pose, vantage_pose)
            perceive_vantage_wps = v_cross + [vantage_pose]

        dt_s = float(ctrl_cfg.get("simulation", {}).get("control_dt_s", 0.01))
        gaze_cfg = ctrl_cfg.get("head_gaze", {})
        perceive_pitch = float(gaze_cfg.get("perceive_pitch_rad", 0.05))
        recheck_pitch = float(gaze_cfg.get("recheck_pitch_rad", 0.40))
        verify_pitch = float(gaze_cfg.get("verify_pitch_rad", 0.28))
        preaim_rack_dist_m = float(gaze_cfg.get("preaim_rack_dist_m", 0.25))
        preaim_verify_dist_m = float(gaze_cfg.get("preaim_verify_dist_m", 0.15))
        head_pos_tol_rad = float(gaze_cfg.get("settle_pos_tol_rad", 0.025))
        head_vel_tol_rps = float(gaze_cfg.get("settle_vel_tol_rps", 0.10))
        head_settle_hold_s = float(gaze_cfg.get("settle_hold_s", 0.08))

        rack_fwd = np.array(
            [
                math.cos(float(scene_cfg["rack"]["facing_yaw_rad"])),
                math.sin(float(scene_cfg["rack"]["facing_yaw_rad"])),
                0.0,
            ],
            dtype=np.float64,
        )

        if episode_cfg.record_video and evidence_dir is not None:
            video_path = evidence_dir / "demo.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (640, 480))
            active_video_writer = video_writer

        traj_rows: List[List[Any]] = []
        perception_errors_m: List[float] = []
        perception_records: List[Dict[str, Any]] = []
        offline_lift_heights: List[float] = []
        offline_transport_min_z: Optional[float] = None
        offline_transport_max_tilt_deg: float = 0.0
        min_base_height_m: float = float("inf")
        max_base_tilt_deg: float = 0.0
        transport_max_base_tilt_deg: float = 0.0
        foot_force_samples: List[float] = []
        transport_speeds_100hz: List[float] = []
        transport_yaws_rad: List[float] = []
        return_yaws_rad: List[float] = []
        min_safety_clearance_m: float = float("inf")
        mppi_failsafe_since_s: Optional[float] = None

        active_traj: Optional[DualArmTrajectory] = None
        last_traj_arm_ref: Optional[tuple[np.ndarray, np.ndarray]] = None
        last_state: Optional[TaskState] = None
        last_waypoint: Optional[StandPose] = None
        last_release_hold_latched = False
        perceive_settled_since: Optional[float] = None
        verify_settled_since: Optional[float] = None
        last_perceive_attempt_time: float = -1.0
        verify_done_sent: bool = False
        last_head_rgb: Optional[np.ndarray] = None

        last_ik_q_left: Optional[np.ndarray] = None
        last_ik_q_right: Optional[np.ndarray] = None
        rack_front_edge_x = float(scene_cfg.get("rack", {}).get("front_edge_x_m", 0.95))
        fb_approach_phase: str = "idle"
        fb_raise_start_s: float = 0.0
        fb_raise_q_start: Optional[np.ndarray] = None
        fb_approach_raise_walk_ticks: int = 0
        fb_tuck_active: bool = False
        fb_tuck_start_s: float = 0.0
        fb_tuck_duration_s: float = 1.00
        fb_tuck_progress: float = 0.0
        fb_tuck_contact_ok_since_s: Optional[float] = None
        fb_tuck_overlap_ticks: int = 0
        fb_tuck_bl0: Optional[np.ndarray] = None
        fb_tuck_br0: Optional[np.ndarray] = None
        fb_tuck_dx: float = 0.0
        fb_tuck_dy: float = 0.0
        fb_tuck_dz: float = 0.0
        fb_retreat_raise_active: bool = False
        fb_retreat_raise_start_s: float = 0.0
        fb_retreat_q_start: Optional[np.ndarray] = None
        fb_retreat_target_override: Optional[StandPose] = None
        fb_release_clear_since_s: Optional[float] = None
        fb_retreat_overlap_ticks: int = 0
        fb_arm_fade_active: bool = False
        fb_arm_fade_start_s: float = 0.0
        fb_arm_fade_q_start: Optional[np.ndarray] = None
        fb_arm_fade_reposition_pose: Optional[StandPose] = None
        fb_arm_fade_reposition_wait_only: bool = False

        max_ticks = int(episode_cfg.max_sim_time_s / dt_s)
        assert env.model is not None and env.data is not None

        step_wall_dt = dt_s / max(0.1, float(episode_cfg.realtime_scale))
        next_wall_s = time.perf_counter()

        for tick in range(max_ticks):
            if viewer is not None:
                if not viewer.is_running():
                    print("[live_viewer] 用户已关闭可视化窗口，停止本次演示。", flush=True)
                    break
                if viewer_ctrl is not None and viewer_ctrl.restart_requested:
                    restarted_mid_run = True
                    break
                if viewer_ctrl is not None and viewer_ctrl.paused:
                    while viewer.is_running() and viewer_ctrl.paused and not viewer_ctrl.restart_requested:
                        viewer.sync()
                        time.sleep(0.03)
                    next_wall_s = time.perf_counter()
                    if not viewer.is_running():
                        print("[live_viewer] 用户已关闭可视化窗口，停止本次演示。", flush=True)
                        break
                    if viewer_ctrl.restart_requested:
                        restarted_mid_run = True
                        break
            rstate = env.get_robot_state()
            now_s = float(rstate["sim_time_s"])
            cur_base: StandPose = rstate["base_pose"]
            base_h_m = float(rstate.get("base_height_m", 0.85))
            base_tilt_deg = float(rstate.get("base_tilt_deg", 0.0))
            foot_fz_n = float(rstate.get("foot_ground_force_n", 0.0))
            min_base_height_m = min(min_base_height_m, base_h_m)
            max_base_tilt_deg = max(max_base_tilt_deg, base_tilt_deg)
            if fsm.state in (TaskState.CLEAR_RACK, TaskState.TRANSPORT):
                transport_max_base_tilt_deg = max(transport_max_base_tilt_deg, base_tilt_deg)
            if env.is_freebase:
                foot_force_samples.append(foot_fz_n)
                if fsm.state not in (TaskState.DONE, TaskState.FAIL_SAFE) and (base_h_m < 0.55 or base_tilt_deg > 45.0):
                    fsm.trigger_fail_safe(
                        f"真物理双足失稳摔倒 (height={base_h_m:.3f}m, tilt={base_tilt_deg:.1f}deg)",
                        now_s,
                    )
            cmd = fsm.get_command()

            # 1. 头部主动注视俯仰角设置（进架末段与退台末段/静置期提前预瞄，正式识别与核验仍仅在原 FSM 状态采集新鲜帧）
            target_pitch = perceive_pitch
            if fsm.state == TaskState.APPROACH_RACK and cmd.base_target is not None:
                if math.hypot(cmd.base_target.x - cur_base.x, cmd.base_target.y - cur_base.y) <= preaim_rack_dist_m:
                    target_pitch = recheck_pitch
            elif fsm.state == TaskState.RECHECK:
                target_pitch = recheck_pitch
            elif fsm.state == TaskState.RELEASE_RETREAT and fsm._release_arms_done:
                if (
                    fsm.retreat_done_time_s is not None
                    or (
                        cmd.base_target is not None
                        and math.hypot(cmd.base_target.x - cur_base.x, cmd.base_target.y - cur_base.y)
                        <= preaim_verify_dist_m
                    )
                ):
                    target_pitch = verify_pitch
            elif fsm.state == TaskState.VERIFY_RESULT:
                target_pitch = verify_pitch
            if not env.is_freebase:
                env.set_head_ctrl(yaw=0.0, pitch=target_pitch)

            # 1b. 可选走廊演示障碍 + 真实车间随机障碍物状态汇总与 500 Hz 碰撞监测
            active_corridor_obstacles: List[CircleObstacle] = []
            for ws_o in workshop_obs_list:
                wpos = ws_o["pos"]
                active_corridor_obstacles.append(
                    CircleObstacle(
                        x=float(wpos[0]),
                        y=float(wpos[1]),
                        radius=float(ws_o.get("radius_m", 0.45)),
                        vx=0.0,
                        vy=0.0,
                        is_dynamic=False,
                        name=str(ws_o.get("body", "workshop_obs")),
                        z_min=0.0,
                        z_max=float(ws_o.get("z_max", 0.96)),
                    )
                )
            if avoidance_mode == "static":
                corridor_obs_vx, corridor_obs_vy = 0.0, 0.0
                env.set_corridor_obstacle_pose(corridor_obs_x, corridor_obs_y, 0.0)
                active_corridor_obstacles.append(
                    CircleObstacle(
                        x=corridor_obs_x,
                        y=corridor_obs_y,
                        radius=corridor_obs_radius,
                        vx=0.0,
                        vy=0.0,
                        is_dynamic=False,
                        name="corridor_static_pillar",
                    )
                )
            elif avoidance_mode == "dynamic":
                if fsm.state == TaskState.TRANSPORT and not dyn_transport_started:
                    dyn_transport_started = True
                    dyn_progress_m = -1.25
                    corridor_obs_x = dyn_cross_x + dyn_progress_m * dyn_dir_x
                    corridor_obs_y = dyn_cross_y + dyn_progress_m * dyn_dir_y
                if fsm.state == TaskState.RETURN_HOME and not dyn_return_started:
                    dyn_return_started = True
                    dyn_progress_m = 0.85
                    corridor_obs_x = dyn_cross_x + dyn_ret_off_x + dyn_progress_m * dyn_dir_x
                    corridor_obs_y = dyn_cross_y + dyn_ret_off_y + dyn_progress_m * dyn_dir_y

                if dyn_return_started:
                    if dyn_progress_m > -1.35:
                        dyn_spd = -0.28
                        dyn_progress_m = max(-1.35, dyn_progress_m + dyn_spd * dt_s)
                    else:
                        dyn_spd = 0.0
                    corridor_obs_x = dyn_cross_x + dyn_ret_off_x + dyn_progress_m * dyn_dir_x
                    corridor_obs_y = dyn_cross_y + dyn_ret_off_y + dyn_progress_m * dyn_dir_y
                    corridor_obs_vx = dyn_spd * dyn_dir_x
                    corridor_obs_vy = dyn_spd * dyn_dir_y
                elif dyn_transport_started:
                    if dyn_progress_m < 0.95:
                        dyn_spd = 0.28
                        dyn_progress_m = min(0.95, dyn_progress_m + dyn_spd * dt_s)
                    else:
                        dyn_spd = 0.0
                    corridor_obs_x = dyn_cross_x + dyn_progress_m * dyn_dir_x
                    corridor_obs_y = dyn_cross_y + dyn_progress_m * dyn_dir_y
                    corridor_obs_vx = dyn_spd * dyn_dir_x
                    corridor_obs_vy = dyn_spd * dyn_dir_y
                else:
                    corridor_obs_vx, corridor_obs_vy = 0.0, 0.0
                env.set_corridor_obstacle_pose(corridor_obs_x, corridor_obs_y, 0.0)
                active_corridor_obstacles.append(
                    CircleObstacle(
                        x=corridor_obs_x,
                        y=corridor_obs_y,
                        radius=corridor_obs_radius,
                        vx=corridor_obs_vx,
                        vy=corridor_obs_vy,
                        is_dynamic=abs(corridor_obs_vx) > 1e-3 or abs(corridor_obs_vy) > 1e-3,
                        name="corridor_dynamic_worker",
                    )
                )
            if avoidance_mode != "none" and env.has_corridor_obstacle_collision(latched=True):
                obs_collision_count += 1
            if has_workshop_obstacles and env.has_workshop_obstacle_collision(latched=True):
                obs_collision_count += 1

            # 1c. 若当前处于 PERCEIVE_BOX 且尚未到达目标货架前视觉观测位，先驱动底盘安全前往观测位
            in_perceive_vantage_walk = (
                fsm.state == TaskState.PERCEIVE_BOX
                and perceive_vantage_idx < len(perceive_vantage_wps)
            )
            if in_perceive_vantage_walk:
                if perceive_vantage_start_s is None:
                    perceive_vantage_start_s = now_s
                # 在合理赶路窗口 (65 s) 内保持视觉超时计时不误触发，到达观测位后再起算 6 s 识别时限
                if (now_s - perceive_vantage_start_s) < 65.0:
                    fsm.state_enter_time_s = now_s

            # 1d. TRANSPORT 预对准点 (pre_dock) 动态避堵跳过：若随机车间障碍挤占 pre_dock 或机器人绕障后已越过 pre_dock 且位于工作台前方，直接切入最终落台站位
            if (
                env.is_freebase
                and fsm.state == TaskState.TRANSPORT
                and len(fsm.waypoints) >= 2
                and fsm.waypoint_idx == len(fsm.waypoints) - 2
            ):
                wp_pre = fsm.waypoints[fsm.waypoint_idx]
                wp_fin = fsm.waypoints[-1]
                pre_blocked = False
                if local_avoid is not None and active_corridor_obstacles:
                    static_tr_obs = [o for o in active_corridor_obstacles if not o.is_dynamic]
                    if static_tr_obs:
                        pre_gap = local_avoid.current_safety_clearance(wp_pre, static_tr_obs, carrying=True, arm_raised=True)
                        if pre_gap < 0.08:
                            pre_blocked = True
                d_cur_fin = math.hypot(cur_base.x - wp_fin.x, cur_base.y - wp_fin.y)
                d_cur_pre = math.hypot(cur_base.x - wp_pre.x, cur_base.y - wp_pre.y)
                d_pre_fin = math.hypot(wp_pre.x - wp_fin.x, wp_pre.y - wp_fin.y)
                wb_front_proj = (
                    (wb_pos_active[0] - cur_base.x) * math.cos(wb_yaw_active)
                    + (wb_pos_active[1] - cur_base.y) * math.sin(wb_yaw_active)
                )
                already_past_pre = (d_cur_fin < max(d_pre_fin + 0.20, 1.15)) and (wb_front_proj > 0.35) and (
                    d_cur_fin < d_cur_pre + 0.15
                )
                if pre_blocked or already_past_pre:
                    fsm.waypoint_idx += 1
                    last_waypoint = None
                    cmd = fsm.get_command()

            # 2. 底座非阻塞控制与状态反馈
            fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
            fb_approach_arm_cmd: Optional[np.ndarray] = None
            last_mppi_decision = None
            planar_vx_body, planar_vy_body, planar_wz = 0.0, 0.0, 0.0
            if math.hypot(cur_base.x - walked_trail_xy[-1][0], cur_base.y - walked_trail_xy[-1][1]) >= 0.06:
                walked_trail_xy.append((float(cur_base.x), float(cur_base.y)))
            if fsm.state != vis_state_key or (not stage_global_path_xy and cmd.base_target is not None and not cmd.stop_base):
                vis_state_key = fsm.state
                if cmd.base_target is not None and not cmd.stop_base:
                    rem_wps = list(fsm.waypoints[fsm.waypoint_idx :]) if fsm.waypoints else [cmd.base_target]
                    stage_global_path_xy = [(float(cur_base.x), float(cur_base.y))] + [
                        (float(wp.x), float(wp.y)) for wp in rem_wps
                    ]
                    stage_global_goal_xy = (float(rem_wps[-1].x), float(rem_wps[-1].y))
                else:
                    stage_global_path_xy = []
                    stage_global_goal_xy = None
            if env.is_freebase:
                assert freebase_nav is not None
                body_vx_now = float(rstate.get("base_body_vx", 0.0))
                body_vy_now = float(rstate.get("base_body_vy", 0.0))
                if fsm.state == TaskState.TRANSPORT:
                    transport_speeds_100hz.append(math.hypot(body_vx_now, body_vy_now))
                    transport_yaws_rad.append(float(cur_base.yaw))
                elif fsm.state == TaskState.RETURN_HOME:
                    return_yaws_rad.append(float(cur_base.yaw))
                # 每 10 ms 周期无条件更新真实速度估计与急刹解除状态，避免冻结期间状态断层
                freebase_nav.update_motion_estimate(
                    current_pose=cur_base,
                    sim_time_s=now_s,
                    body_vx_mps=body_vx_now,
                    body_vy_mps=body_vy_now,
                    base_tilt_deg=base_tilt_deg,
                )
                if in_perceive_vantage_walk:
                    vp_tgt = perceive_vantage_wps[perceive_vantage_idx]
                    vp_is_final = perceive_vantage_idx >= len(perceive_vantage_wps) - 1
                    vp_p_tol = 0.20 if vp_is_final else 0.36
                    vp_y_tol = 0.22 if vp_is_final else 3.20
                    vp_hold = 0.12 if vp_is_final else 0.04
                    if last_waypoint is None or (
                        math.hypot(last_waypoint.x - vp_tgt.x, last_waypoint.y - vp_tgt.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - vp_tgt.yaw)) > 1e-4
                    ):
                        freebase_nav.set_target(
                            vp_tgt,
                            carrying=False,
                            arm_raised=False,
                            pos_tol_m=vp_p_tol,
                            yaw_tol_rad=vp_y_tol,
                            settle_hold_s=vp_hold,
                            dynamic_settle=vp_is_final,
                            max_settle_speed_mps=0.14,
                            max_settle_wz_rps=0.20,
                        )
                        last_waypoint = vp_tgt
                    used_vp_mppi = False
                    if local_avoid is not None and active_corridor_obstacles:
                        dec_vp = local_avoid.compute_avoidance_cmd(
                            pose=cur_base,
                            target=vp_tgt,
                            obstacles=active_corridor_obstacles,
                            sim_time_s=now_s,
                            carrying=False,
                            tick_index=tick,
                            body_vx=body_vx_now,
                            body_vy=body_vy_now,
                            body_wz=freebase_nav._wz_lp,
                            arm_raised=False,
                            is_final_waypoint=vp_is_final,
                        )
                        min_obs_clearance_m = min(min_obs_clearance_m, float(dec_vp.min_clearance_m))
                        min_safety_clearance_m = min(min_safety_clearance_m, float(dec_vp.safety_clearance_m))
                        last_mppi_decision = dec_vp
                        if dec_vp.active:
                            used_vp_mppi = True
                            avoidance_active_ticks += 1
                            if dec_vp.mode == "CONTACT_STOP":
                                contact_stop_ticks += 1
                            last_avoid_mode = dec_vp.mode
                            fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.filter_external_velocity_cmd(
                                v_des=dec_vp.v_des,
                                vy_des=dec_vp.vy_des,
                                wz_raw=dec_vp.wz_des,
                                current_pose=cur_base,
                                sim_time_s=now_s,
                                body_vx_mps=body_vx_now,
                                body_vy_mps=body_vy_now,
                                force_stop=dec_vp.force_stop,
                                base_tilt_deg=base_tilt_deg,
                            )
                        else:
                            last_avoid_mode = "PASSTHROUGH"
                    if not used_vp_mppi:
                        fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                            cur_base,
                            now_s,
                            body_vx_mps=body_vx_now,
                            body_vy_mps=body_vy_now,
                            base_tilt_deg=base_tilt_deg,
                        )
                    vp_st = freebase_nav.get_status(cur_base, now_s - (perceive_vantage_start_s or now_s))
                    vp_dist_now = math.hypot(vp_tgt.x - cur_base.x, vp_tgt.y - cur_base.y)
                    vp_yaw_now = abs(wrap_angle_rad(vp_tgt.yaw - cur_base.yaw))
                    vp_reached_now = vp_st.reached or (
                        (not vp_is_final and vp_dist_now <= 0.36)
                        or (
                            vp_is_final
                            and vp_dist_now <= 0.22
                            and vp_yaw_now <= 0.22
                            and math.hypot(body_vx_now, body_vy_now) <= 0.16
                        )
                    )
                    if vp_reached_now:
                        perceive_vantage_idx += 1
                        last_waypoint = None
                        if perceive_vantage_idx >= len(perceive_vantage_wps):
                            freebase_nav.stop(current_pose=cur_base)
                            fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                            fsm.state_enter_time_s = now_s
                elif cmd.stop_base or cmd.base_target is None:
                    freebase_nav.stop(current_pose=cur_base)
                    last_waypoint = None
                elif fsm.state == TaskState.APPROACH_RACK:
                    dist_app = math.hypot(cmd.base_target.x - cur_base.x, cmd.base_target.y - cur_base.y)
                    yaw_err_app = abs(wrap_angle_rad(cmd.base_target.yaw - cur_base.yaw))
                    # 双向通用料架前缘净空（西侧 +X 与东侧 -X 接近均严格为正距离）
                    rack_gap_app = rack_front_proj - (cur_base.x * rack_rf_x + cur_base.y * rack_rf_y)

                    # 检查进架走廊侧旁是否存在尚未越过的静态障碍（如静态柱），若路径过近则先横向绕开保持安全净空再切回目标站位
                    app_nav_target = cmd.base_target
                    static_obs_blocking_raise = False
                    if active_corridor_obstacles and rack_gap_app >= 0.32:
                        c_a, s_a = math.cos(cur_base.yaw), math.sin(cur_base.yaw)
                        for obs in active_corridor_obstacles:
                            if obs.is_dynamic:
                                continue
                            d_obs = math.hypot(obs.x - cur_base.x, obs.y - cur_base.y)
                            proj_fwd = (obs.x - cur_base.x) * c_a + (obs.y - cur_base.y) * s_a
                            if d_obs < 0.72 and proj_fwd > -0.02:
                                static_obs_blocking_raise = True
                            # 若经过静态障碍前/旁且目标 y 偏近障碍一侧 (< obs.radius + 0.36 m)，临时将行进通道横向抬离至安全净空侧 (obs.radius + 0.45 m)
                            if proj_fwd > -0.10 and d_obs < 0.78:
                                safe_sign = 1.0 if (cur_base.y >= obs.y) else -1.0
                                trigger_y = obs.y + safe_sign * (obs.radius + 0.36)
                                safe_y = obs.y + safe_sign * (obs.radius + 0.45)
                                if (safe_sign > 0.0 and cmd.base_target.y < trigger_y) or (
                                    safe_sign < 0.0 and cmd.base_target.y > trigger_y
                                ):
                                    app_nav_target = StandPose(
                                        x=cmd.base_target.x,
                                        y=safe_y,
                                        yaw=0.0 if abs(cmd.base_target.yaw) < 0.5 else cmd.base_target.yaw,
                                    )
                                    break

                    if fb_approach_phase == "idle":
                        fb_approach_phase = "walk"
                        freebase_nav.set_target(
                            app_nav_target,
                            carrying=False,
                            arm_raised=False,
                            pos_tol_m=0.055,
                            yaw_tol_rad=0.085,
                            settle_hold_s=0.18,
                            dynamic_settle=True,
                            max_settle_speed_mps=0.14,
                            max_settle_wz_rps=0.20,
                        )
                        last_waypoint = app_nav_target
                    elif last_waypoint is None or (
                        math.hypot(last_waypoint.x - app_nav_target.x, last_waypoint.y - app_nav_target.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - app_nav_target.yaw)) > 1e-4
                    ):
                        freebase_nav.set_target(
                            app_nav_target,
                            carrying=False,
                            arm_raised=(fb_approach_phase == "final"),
                            pos_tol_m=0.055,
                            yaw_tol_rad=0.085,
                            settle_hold_s=0.18,
                            dynamic_settle=True,
                            max_settle_speed_mps=0.14,
                            max_settle_wz_rps=0.20,
                        )
                        last_waypoint = app_nav_target

                    if fb_approach_phase == "walk":
                        # 距终点 <= 0.50 m 或距料架前缘 <= 0.56 m 且越过走廊静态障碍时提前边走边端臂，
                        # 不依赖目标终态偏航角差（斜放箱行走方位角与终态朝向反向约 30°），确保距架 0.39 m 前抬毕
                        want_raise = (dist_app <= 0.50) or (rack_gap_app <= 0.56)
                        if static_obs_blocking_raise:
                            want_raise = False
                        if want_raise:
                            fb_approach_phase = "raising"
                            fb_raise_start_s = now_s
                            fb_raise_q_start = np.concatenate(
                                [rstate["q_left_arm"], rstate["q_right_arm"]]
                            ).astype(np.float64)
                        else:
                            used_app_mppi = False
                            if local_avoid is not None and active_corridor_obstacles and dist_app > 0.60 and rack_gap_app > 0.60:
                                dec_app = local_avoid.compute_avoidance_cmd(
                                    pose=cur_base,
                                    target=app_nav_target,
                                    obstacles=active_corridor_obstacles,
                                    sim_time_s=now_s,
                                    carrying=False,
                                    tick_index=tick,
                                    body_vx=body_vx_now,
                                    body_vy=body_vy_now,
                                    body_wz=freebase_nav._wz_lp,
                                    arm_raised=False,
                                    is_final_waypoint=True,
                                )
                                min_obs_clearance_m = min(min_obs_clearance_m, float(dec_app.min_clearance_m))
                                min_safety_clearance_m = min(min_safety_clearance_m, float(dec_app.safety_clearance_m))
                                last_mppi_decision = dec_app
                                if dec_app.active:
                                    used_app_mppi = True
                                    avoidance_active_ticks += 1
                                    if dec_app.mode == "CONTACT_STOP":
                                        contact_stop_ticks += 1
                                    last_avoid_mode = dec_app.mode
                                    fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.filter_external_velocity_cmd(
                                        v_des=dec_app.v_des,
                                        vy_des=dec_app.vy_des,
                                        wz_raw=dec_app.wz_des,
                                        current_pose=cur_base,
                                        sim_time_s=now_s,
                                        body_vx_mps=body_vx_now,
                                        body_vy_mps=body_vy_now,
                                        force_stop=dec_app.force_stop,
                                        base_tilt_deg=base_tilt_deg,
                                    )
                            if not used_app_mppi:
                                fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                                    cur_base,
                                    now_s,
                                    body_vx_mps=body_vx_now,
                                    body_vy_mps=body_vy_now,
                                    base_tilt_deg=base_tilt_deg,
                                )

                    if fb_approach_phase == "raising":
                        assert fb_raise_q_start is not None
                        s_raise = quintic_interp(now_s - fb_raise_start_s, 0.80)
                        fb_approach_arm_cmd = fb_raise_q_start + s_raise * (_FREEBASE_Q_READY_14 - fb_raise_q_start)
                        freebase_nav.set_arm_raise_blend(s_raise)
                        # 安全回退：若在端臂达到 95% 前已逼近料架前缘 (<0.39 m，即 x>0.61 m)，立即原地立定端臂防指尖碰层板
                        if rack_gap_app < 0.39 and s_raise < 0.95:
                            freebase_nav.stop(current_pose=cur_base)
                            fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                        else:
                            if freebase_nav.stopped:
                                freebase_nav.stopped = False
                            freebase_nav.set_speed_caps(max_lin_vel_mps=0.13, max_wz_rps=0.20)
                            fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                                cur_base,
                                now_s,
                                body_vx_mps=body_vx_now,
                                body_vy_mps=body_vy_now,
                                base_tilt_deg=base_tilt_deg,
                            )
                            if fb_stance == 0.0:
                                fb_approach_raise_walk_ticks += 1
                        if (now_s - fb_raise_start_s) >= 0.80:
                            fb_approach_phase = "final"
                            freebase_nav.set_arm_raise_blend(1.0)
                            freebase_nav.set_speed_caps(None, None)
                    elif fb_approach_phase == "final":
                        fb_approach_arm_cmd = _FREEBASE_Q_READY_14.copy()
                        if freebase_nav.stopped:
                            freebase_nav.stopped = False
                        freebase_nav.set_speed_caps(None, None)
                        fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                            cur_base,
                            now_s,
                            body_vx_mps=body_vx_now,
                            body_vy_mps=body_vy_now,
                            base_tilt_deg=base_tilt_deg,
                        )
                elif fsm.state == TaskState.CLEAR_RACK and fb_tuck_active:
                    fb_tuck_progress = quintic_interp(now_s - fb_tuck_start_s, fb_tuck_duration_s)
                    tuck_forces = gc.evaluate_mujoco_contacts(
                        model=env.model,
                        data=env.data,
                        left_hand_geoms=left_palm_geoms,
                        right_hand_geoms=right_palm_geoms,
                        box_geoms=box_geoms,
                        workbench_geoms=workbench_geoms,
                    )
                    if tuck_forces["left_force_n"] >= 12.0 and tuck_forces["right_force_n"] >= 12.0:
                        if fb_tuck_contact_ok_since_s is None:
                            fb_tuck_contact_ok_since_s = now_s
                        tuck_contact_ok = (now_s - fb_tuck_contact_ok_since_s) >= 0.10
                    else:
                        fb_tuck_contact_ok_since_s = None
                        tuck_contact_ok = False

                    fb_tuck_retreat_allowed = (
                        fb_tuck_progress >= 0.70 and tuck_contact_ok and base_tilt_deg < 3.5
                    )
                    if fb_tuck_retreat_allowed:
                        if last_waypoint is None or (
                            math.hypot(last_waypoint.x - cmd.base_target.x, last_waypoint.y - cmd.base_target.y) > 1e-4
                            or abs(wrap_angle_rad(last_waypoint.yaw - cmd.base_target.yaw)) > 1e-4
                        ):
                            freebase_nav.set_target(
                                cmd.base_target,
                                carrying=True,
                                arm_raised=True,
                                pos_tol_m=0.095,
                                yaw_tol_rad=0.14,
                                back_only=True,
                            )
                            last_waypoint = cmd.base_target
                        if freebase_nav.stopped:
                            freebase_nav.stopped = False
                        # 收箱进度 >= 70% 且双掌承压稳定时允许 0.08 m/s 无转向轻柔直退，同时收箱插值继续运行至 100%
                        freebase_nav.set_speed_caps(max_lin_vel_mps=0.08, max_wz_rps=0.0)
                        fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                            cur_base,
                            now_s,
                            body_vx_mps=body_vx_now,
                            body_vy_mps=body_vy_now,
                            base_tilt_deg=base_tilt_deg,
                        )
                        if fb_stance == 0.0:
                            fb_tuck_overlap_ticks += 1
                    else:
                        freebase_nav.stop(current_pose=cur_base)
                        fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0

                    if fb_tuck_progress >= 1.0 - 1e-6:
                        fb_tuck_active = False
                        freebase_nav.set_speed_caps(None, None)
                        if last_waypoint is None or (
                            math.hypot(last_waypoint.x - cmd.base_target.x, last_waypoint.y - cmd.base_target.y) > 1e-4
                            or abs(wrap_angle_rad(last_waypoint.yaw - cmd.base_target.yaw)) > 1e-4
                        ):
                            freebase_nav.set_target(
                                cmd.base_target,
                                carrying=True,
                                arm_raised=True,
                                pos_tol_m=0.095,
                                yaw_tol_rad=0.14,
                                back_only=True,
                            )
                            last_waypoint = cmd.base_target
                elif fsm.state == TaskState.RELEASE_RETREAT and fb_retreat_raise_active:
                    s_ret_now = quintic_interp(now_s - fb_retreat_raise_start_s, 0.60)
                    ret_tgt = fb_retreat_target_override if fb_retreat_target_override is not None else cmd.base_target
                    if s_ret_now >= 0.70:
                        # 抬臂进度 >= 70%（双掌已脱离 0.08 s 且净空安全）时允许 <= 0.06 m/s 轻柔直退与末段抬臂重叠
                        if last_waypoint is None or (
                            math.hypot(last_waypoint.x - ret_tgt.x, last_waypoint.y - ret_tgt.y) > 1e-4
                            or abs(wrap_angle_rad(last_waypoint.yaw - ret_tgt.yaw)) > 1e-4
                        ):
                            freebase_nav.set_target(
                                ret_tgt,
                                carrying=False,
                                arm_raised=True,
                                pos_tol_m=0.105,
                                yaw_tol_rad=0.14,
                                back_only=False,
                                settle_hold_s=0.20,
                                lateral_tol_m=release_retreat_lat_tol,
                                force_near=True,
                                dynamic_settle=True,
                                max_settle_speed_mps=0.14,
                                max_settle_wz_rps=0.20,
                            )
                            last_waypoint = ret_tgt
                        if freebase_nav.stopped:
                            freebase_nav.stopped = False
                        freebase_nav.set_speed_caps(max_lin_vel_mps=0.06, max_wz_rps=0.0)
                        fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                            cur_base,
                            now_s,
                            body_vx_mps=body_vx_now,
                            body_vy_mps=body_vy_now,
                            base_tilt_deg=base_tilt_deg,
                        )
                        if fb_stance == 0.0:
                            fb_retreat_overlap_ticks += 1
                    else:
                        freebase_nav.stop(current_pose=cur_base)
                        fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0

                    if (now_s - fb_retreat_raise_start_s) >= 0.60:
                        fb_retreat_raise_active = False
                        freebase_nav.set_speed_caps(None, None)
                        if last_waypoint is None or (
                            math.hypot(last_waypoint.x - ret_tgt.x, last_waypoint.y - ret_tgt.y) > 1e-4
                            or abs(wrap_angle_rad(last_waypoint.yaw - ret_tgt.yaw)) > 1e-4
                        ):
                            freebase_nav.set_target(
                                ret_tgt,
                                carrying=False,
                                arm_raised=True,
                                pos_tol_m=0.105,
                                yaw_tol_rad=0.14,
                                back_only=False,
                                settle_hold_s=0.20,
                                lateral_tol_m=release_retreat_lat_tol,
                                force_near=True,
                                dynamic_settle=True,
                                max_settle_speed_mps=0.14,
                                max_settle_wz_rps=0.20,
                            )
                            last_waypoint = ret_tgt
                elif fsm.state == TaskState.RETURN_HOME and fb_arm_fade_reposition_pose is not None:
                    # 垂臂前扫掠不安全：维持双臂安全抬起姿态，先微移至开阔安全站位或等待动态障碍让出
                    q_arm_cur_14 = np.concatenate([rstate["q_left_arm"], rstate["q_right_arm"]]).astype(np.float64)
                    cur_sweep_ok = True
                    if arm_sweep_checker is not None and active_corridor_obstacles:
                        sweep_now = arm_sweep_checker.check_arm_fade_trajectory(
                            base_pose=cur_base,
                            base_z=base_h_m,
                            q_arm_start_14=q_arm_cur_14,
                            obstacles=active_corridor_obstacles,
                            duration_s=0.45,
                            tracking_margin_m=avoid_cfg.arm_sweep_tracking_margin_m,
                            required_margin_m=avoid_cfg.arm_sweep_margin_m,
                            base_qpos_template=env.data.qpos,
                        )
                        cur_sweep_ok = sweep_now.safe
                    rect_clear_ok = True
                    for rect in avoid_static_rects:
                        dx_r = abs(cur_base.x - rect.cx) - rect.hx
                        dy_r = abs(cur_base.y - rect.cy) - rect.hy
                        dist_r = math.hypot(max(dx_r, 0.0), max(dy_r, 0.0)) + min(max(dx_r, dy_r), 0.0)
                        if dist_r < 0.36:
                            rect_clear_ok = False
                            break
                    if cur_sweep_ok and rect_clear_ok:
                        fb_arm_fade_reposition_pose = None
                        fb_arm_fade_reposition_wait_only = False
                        fb_arm_fade_active = True
                        fb_arm_fade_start_s = now_s
                        fb_arm_fade_q_start = q_arm_cur_14
                        freebase_nav.stop(current_pose=cur_base)
                        fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                        last_waypoint = None
                    elif fb_arm_fade_reposition_wait_only:
                        freebase_nav.stop(current_pose=cur_base)
                        fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                    else:
                        rep_far = math.hypot(
                            fb_arm_fade_reposition_pose.x - cur_base.x,
                            fb_arm_fade_reposition_pose.y - cur_base.y,
                        ) > 0.75
                        if last_waypoint is None or (
                            math.hypot(
                                last_waypoint.x - fb_arm_fade_reposition_pose.x,
                                last_waypoint.y - fb_arm_fade_reposition_pose.y,
                            )
                            > 1e-4
                        ):
                            freebase_nav.set_target(
                                fb_arm_fade_reposition_pose,
                                carrying=False,
                                arm_raised=True,
                                pos_tol_m=(0.25 if rep_far else 0.055),
                                yaw_tol_rad=(0.60 if rep_far else 0.12),
                                back_only=False,
                                settle_hold_s=0.12,
                                force_near=(not rep_far),
                            )
                            last_waypoint = fb_arm_fade_reposition_pose
                        used_rep_mppi = False
                        if local_avoid is not None and active_corridor_obstacles and rep_far:
                            dec_rep = local_avoid.compute_avoidance_cmd(
                                pose=cur_base,
                                target=fb_arm_fade_reposition_pose,
                                obstacles=active_corridor_obstacles,
                                sim_time_s=now_s,
                                carrying=False,
                                tick_index=tick,
                                body_vx=body_vx_now,
                                body_vy=body_vy_now,
                                body_wz=freebase_nav._wz_lp,
                                arm_raised=True,
                                is_final_waypoint=False,
                            )
                            min_obs_clearance_m = min(min_obs_clearance_m, float(dec_rep.min_clearance_m))
                            min_safety_clearance_m = min(min_safety_clearance_m, float(dec_rep.safety_clearance_m))
                            last_mppi_decision = dec_rep
                            if dec_rep.active:
                                used_rep_mppi = True
                                avoidance_active_ticks += 1
                                if dec_rep.mode == "CONTACT_STOP":
                                    contact_stop_ticks += 1
                                last_avoid_mode = dec_rep.mode
                                fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.filter_external_velocity_cmd(
                                    v_des=dec_rep.v_des,
                                    vy_des=dec_rep.vy_des,
                                    wz_raw=dec_rep.wz_des,
                                    current_pose=cur_base,
                                    sim_time_s=now_s,
                                    body_vx_mps=body_vx_now,
                                    body_vy_mps=body_vy_now,
                                    force_stop=dec_rep.force_stop,
                                    base_tilt_deg=base_tilt_deg,
                                )
                        if not used_rep_mppi:
                            fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                                cur_base, now_s, body_vx_mps=body_vx_now, body_vy_mps=body_vy_now
                            )
                        rep_st = freebase_nav.get_status(cur_base, now_s - fsm.state_enter_time_s)
                        if rep_st.reached and cur_sweep_ok:
                            fb_arm_fade_reposition_pose = None
                            fb_arm_fade_reposition_wait_only = False
                            fb_arm_fade_active = True
                            fb_arm_fade_start_s = now_s
                            fb_arm_fade_q_start = q_arm_cur_14
                            freebase_nav.stop(current_pose=cur_base)
                            fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                            last_waypoint = None
                elif fsm.state == TaskState.RETURN_HOME and fb_arm_fade_active:
                    freebase_nav.stop(current_pose=cur_base)
                    fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                    if arm_sweep_checker is not None and active_corridor_obstacles:
                        arm_gap_now, _ = arm_sweep_checker.check_current_arm_clearance(
                            env.data, active_corridor_obstacles
                        )
                        min_arm_fade_clearance_m = min(min_arm_fade_clearance_m, float(arm_gap_now))
                    if (now_s - fb_arm_fade_start_s) >= 0.45:
                        fb_arm_fade_active = False
                        is_ret_final = fsm.waypoint_idx >= len(fsm.waypoints) - 1
                        freebase_nav.set_target(
                            cmd.base_target,
                            carrying=False,
                            arm_raised=False,
                            pos_tol_m=(0.036 if is_ret_final else 0.32),
                            yaw_tol_rad=(0.044 if is_ret_final else 0.85),
                            back_only=False,
                            settle_hold_s=(0.22 if is_ret_final else 0.04),
                            smart_return=is_ret_final,
                            dynamic_settle=is_ret_final,
                            max_settle_speed_mps=0.125,
                            max_settle_wz_rps=0.17,
                        )
                        last_waypoint = cmd.base_target
                else:
                    lat_tol_opt: Optional[float] = None
                    max_short_ex_opt: Optional[float] = None
                    dyn_settle_flag = False
                    settle_v_lim = 0.14
                    settle_wz_lim = 0.20
                    is_final_wp = (not fsm.waypoints) or (fsm.waypoint_idx >= len(fsm.waypoints) - 1)
                    if fsm.state == TaskState.CLEAR_RACK:
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = True, True, 0.095, 0.14, True, None, False
                        if active_corridor_obstacles:
                            lat_tol_opt = 0.12
                    elif fsm.state == TaskState.TRANSPORT and not is_final_wp:
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = True, True, 0.30, 3.20, False, 0.04, False
                    elif fsm.state in (TaskState.TRANSPORT, TaskState.ALIGN_PLACE):
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = True, True, 0.075, 0.12, False, 0.30, False
                        dyn_settle_flag = True
                    elif fsm.state == TaskState.RELEASE_RETREAT:
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = (
                            False,
                            True,
                            0.105,
                            0.14,
                            False,
                            0.20,
                            False,
                        )
                        lat_tol_opt = release_retreat_lat_tol if avoidance_enabled else 0.16
                        dyn_settle_flag = True
                    elif fsm.state == TaskState.RETURN_HOME and not is_final_wp:
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = False, False, 0.30, 3.20, False, 0.04, False
                    elif fsm.state == TaskState.RETURN_HOME:
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = False, False, 0.036, 0.044, False, 0.22, True
                        dyn_settle_flag = True
                        settle_v_lim = 0.125
                        settle_wz_lim = 0.17
                    else:
                        c_flag, r_flag, b_only, s_hold, sm_ret = False, False, False, None, False
                        p_tol = min(0.050, float(fsm.return_pos_tol_m) * 0.65)
                        y_tol = min(0.08, float(fsm.return_yaw_tol_rad) * 0.80)

                    if fsm.state == TaskState.CLEAR_RACK and active_corridor_obstacles and local_avoid is not None:
                        # 存在静态走廊障碍时，仅在直退离架目标真实侵占安全裕度（<0.015 m，或正偏航 <0.07 m）时执行两段式离架避让
                        static_obs_clr = [o for o in active_corridor_obstacles if not o.is_dynamic]
                        nav_tgt = cmd.base_target
                        if static_obs_clr:
                            clr_gap = local_avoid.current_safety_clearance(
                                cmd.base_target, static_obs_clr, carrying=True, arm_raised=True
                            )
                            if clr_gap < 0.015 or (clr_gap < 0.07 and wrap_angle_rad(cmd.base_target.yaw - rack_yaw_active) > 0.12):
                                nearest_so = min(
                                    static_obs_clr,
                                    key=lambda o: math.hypot(o.x - cmd.base_target.x, o.y - cmd.base_target.y),
                                )
                                safe_sign_c = 1.0 if (cmd.base_target.y >= nearest_so.y) else -1.0
                                safe_y_c = nearest_so.y + safe_sign_c * (nearest_so.radius + 0.52)
                                safe_yaw_c = rack_yaw_active if abs(wrap_angle_rad(cmd.base_target.yaw - rack_yaw_active)) < 0.5 else cmd.base_target.yaw
                                cur_proj_c = cur_base.x * rack_rf_x + cur_base.y * rack_rf_y
                                cur_rack_gap_c = rack_front_proj - cur_proj_c
                                if cur_rack_gap_c < 0.48:
                                    # Phase A：尚未退离货架立柱外缘 0.48 m，严格沿原 y 直线后退，严禁箱体未出架时斜移撞柱
                                    b_only = True
                                    tgt_proj_c = cmd.base_target.x * rack_rf_x + cmd.base_target.y * rack_rf_y
                                    stage_proj_c = rack_front_proj - 0.50
                                    stage_x_c = cmd.base_target.x + (stage_proj_c - tgt_proj_c) * rack_rf_x
                                    nav_tgt = StandPose(x=stage_x_c, y=cmd.base_target.y, yaw=safe_yaw_c)
                                else:
                                    # Phase B：已彻底清出货架立柱，安全横向避让至安全通道
                                    b_only = False
                                    dyn_settle_flag = True
                                    s_hold = 0.35
                                    nav_tgt = StandPose(x=cmd.base_target.x, y=safe_y_c, yaw=safe_yaw_c)
                    elif fsm.state == TaskState.RELEASE_RETREAT and fb_retreat_target_override is not None:
                        # 存在静态走廊障碍偏移撤退位时，先在工作台前安全带完成横向避让再后退，杜绝斜退擦碰走廊柱或触发 RECOVERY 震荡
                        c_r, s_r = math.cos(fb_retreat_target_override.yaw), math.sin(fb_retreat_target_override.yaw)
                        ey_ret = -s_r * (fb_retreat_target_override.x - cur_base.x) + c_r * (fb_retreat_target_override.y - cur_base.y)
                        ex_ret = c_r * (fb_retreat_target_override.x - cur_base.x) + s_r * (fb_retreat_target_override.y - cur_base.y)
                        if abs(ey_ret) > 0.12 and ex_ret < -0.14:
                            # 保持距离工作台 ~0.36 m 先纯侧移清出走廊柱横向投影
                            stage_ex = max(ex_ret, -0.14)
                            nav_tgt = StandPose(
                                x=cur_base.x + stage_ex * c_r - ey_ret * s_r,
                                y=cur_base.y + stage_ex * s_r + ey_ret * c_r,
                                yaw=fb_retreat_target_override.yaw,
                            )
                        else:
                            nav_tgt = fb_retreat_target_override
                    elif fsm.state == TaskState.TRANSPORT and is_final_wp:
                        # 仅在最终落台站位前向微偏 3.5 cm 抵消 7.5 cm 宽容差近端早停，中间预对准/跨通道点不加偏置
                        nav_tgt = StandPose(
                            x=cmd.base_target.x + 0.035 * math.cos(cmd.base_target.yaw),
                            y=cmd.base_target.y + 0.035 * math.sin(cmd.base_target.yaw),
                            yaw=cmd.base_target.yaw,
                        )
                    else:
                        nav_tgt = cmd.base_target
                    if last_waypoint is None or (
                        math.hypot(last_waypoint.x - nav_tgt.x, last_waypoint.y - nav_tgt.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - nav_tgt.yaw)) > 1e-4
                    ):
                        freebase_nav.set_target(
                            nav_tgt,
                            carrying=c_flag,
                            arm_raised=r_flag,
                            pos_tol_m=p_tol,
                            yaw_tol_rad=y_tol,
                            back_only=b_only,
                            settle_hold_s=s_hold,
                            smart_return=sm_ret,
                            lateral_tol_m=lat_tol_opt,
                            force_near=(fsm.state == TaskState.RELEASE_RETREAT or (fsm.state == TaskState.CLEAR_RACK and not b_only)),
                            dynamic_settle=dyn_settle_flag,
                            max_settle_speed_mps=settle_v_lim,
                            max_settle_wz_rps=settle_wz_lim,
                            max_short_ex_m=max_short_ex_opt,
                        )
                        last_waypoint = nav_tgt
                    used_mppi = False
                    use_mppi_state = fsm.state in (TaskState.TRANSPORT, TaskState.RETURN_HOME) or (
                        fsm.state == TaskState.RELEASE_RETREAT
                        and local_avoid is not None
                        and active_corridor_obstacles
                        and local_avoid.current_safety_clearance(
                            cur_base, active_corridor_obstacles, carrying=False, arm_raised=True
                        )
                        < 0.10
                    )
                    if local_avoid is not None and active_corridor_obstacles and use_mppi_state:
                        dec = local_avoid.compute_avoidance_cmd(
                            pose=cur_base,
                            target=cmd.base_target,
                            obstacles=active_corridor_obstacles,
                            sim_time_s=now_s,
                            carrying=c_flag,
                            tick_index=tick,
                            body_vx=body_vx_now,
                            body_vy=body_vy_now,
                            body_wz=freebase_nav._wz_lp,
                            arm_raised=r_flag,
                            is_final_waypoint=is_final_wp,
                        )
                        min_obs_clearance_m = min(min_obs_clearance_m, float(dec.min_clearance_m))
                        min_safety_clearance_m = min(min_safety_clearance_m, float(dec.safety_clearance_m))
                        last_mppi_decision = dec
                        if dec.active:
                            used_mppi = True
                            avoidance_active_ticks += 1
                            if dec.mode == "CONTACT_STOP":
                                contact_stop_ticks += 1
                            if dec.mode == "FAIL_SAFE":
                                if mppi_failsafe_since_s is None:
                                    mppi_failsafe_since_s = now_s
                                elif (now_s - mppi_failsafe_since_s) >= 1.5:
                                    fsm.trigger_fail_safe("局部避障持续无安全可行解（MPPI FAIL_SAFE）", now_s)
                            else:
                                mppi_failsafe_since_s = None
                            if dec.mode != last_avoid_mode:
                                print(
                                    f"[local_avoidance t={now_s:5.2f}s {fsm.state.value}] mode={dec.mode} "
                                    f"gap={dec.min_clearance_m:.2f}m safe={dec.safety_clearance_m:.2f}m "
                                    f"feas={dec.feasible_count} prim={dec.used_primitive}",
                                    flush=True,
                                )
                                last_avoid_mode = dec.mode
                            fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.filter_external_velocity_cmd(
                                v_des=dec.v_des,
                                vy_des=dec.vy_des,
                                wz_raw=dec.wz_des,
                                current_pose=cur_base,
                                sim_time_s=now_s,
                                body_vx_mps=body_vx_now,
                                body_vy_mps=body_vy_now,
                                force_stop=dec.force_stop,
                                base_tilt_deg=base_tilt_deg,
                            )
                        else:
                            mppi_failsafe_since_s = None
                            last_avoid_mode = "PASSTHROUGH"
                    if not used_mppi:
                        fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                            cur_base, now_s, body_vx_mps=body_vx_now, body_vy_mps=body_vy_now
                        )
            else:
                assert base_ctrl is not None and gait_ctrl is not None
                if in_perceive_vantage_walk:
                    vp_tgt = perceive_vantage_wps[perceive_vantage_idx]
                    if last_waypoint is None or (
                        math.hypot(last_waypoint.x - vp_tgt.x, last_waypoint.y - vp_tgt.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - vp_tgt.yaw)) > 1e-4
                    ):
                        base_ctrl.set_target(vp_tgt, carrying=False)
                        last_waypoint = vp_tgt
                    step_base = base_ctrl.compute_step_ctrl(cur_base, dt_s)
                    env.set_base_ctrl(step_base[0], step_base[1], step_base[2])
                    if base_ctrl.get_status(cur_base, now_s - (perceive_vantage_start_s or now_s)).reached:
                        perceive_vantage_idx += 1
                        last_waypoint = None
                        if perceive_vantage_idx >= len(perceive_vantage_wps):
                            base_ctrl.stop(current_pose=cur_base)
                            fsm.state_enter_time_s = now_s
                elif cmd.stop_base or cmd.base_target is None:
                    base_ctrl.stop(current_pose=cur_base)
                    last_waypoint = None
                else:
                    carrying_now = fsm.state in (TaskState.CLEAR_RACK, TaskState.TRANSPORT, TaskState.ALIGN_PLACE)
                    if last_waypoint is None or (
                        math.hypot(last_waypoint.x - cmd.base_target.x, last_waypoint.y - cmd.base_target.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - cmd.base_target.yaw)) > 1e-4
                    ):
                        base_ctrl.set_target(cmd.base_target, carrying=carrying_now)
                        last_waypoint = cmd.base_target
                    step_base = base_ctrl.compute_step_ctrl(cur_base, dt_s)
                    use_mppi_state = fsm.state in (TaskState.TRANSPORT, TaskState.RETURN_HOME) or (
                        fsm.state == TaskState.RELEASE_RETREAT
                        and local_avoid is not None
                        and active_corridor_obstacles
                        and local_avoid.current_safety_clearance(
                            cur_base, active_corridor_obstacles, carrying=False, arm_raised=True
                        )
                        < 0.10
                    )
                    if local_avoid is not None and active_corridor_obstacles and use_mppi_state:
                        dec_p = local_avoid.compute_avoidance_cmd(
                            pose=cur_base,
                            target=cmd.base_target,
                            obstacles=active_corridor_obstacles,
                            sim_time_s=now_s,
                            carrying=carrying_now,
                        )
                        min_obs_clearance_m = min(min_obs_clearance_m, float(dec_p.min_clearance_m))
                        last_mppi_decision = dec_p
                        if dec_p.active:
                            avoidance_active_ticks += 1
                            if dec_p.mode == "CONTACT_STOP":
                                contact_stop_ticks += 1
                            last_avoid_mode = dec_p.mode
                            if dec_p.force_stop:
                                step_base = np.array([cur_base.x, cur_base.y, cur_base.yaw], dtype=np.float64)
                            else:
                                c_p, s_p = math.cos(cur_base.yaw), math.sin(cur_base.yaw)
                                nx = cur_base.x + (dec_p.v_des * c_p - dec_p.vy_des * s_p) * dt_s
                                ny = cur_base.y + (dec_p.v_des * s_p + dec_p.vy_des * c_p) * dt_s
                                nyaw = wrap_angle_rad(cur_base.yaw + dec_p.wz_des * dt_s)
                                step_base = np.array([nx, ny, nyaw], dtype=np.float64)
                    env.set_base_ctrl(step_base[0], step_base[1], step_base[2])

                # 2b. 12-DOF 下肢无打滑步态规划与 6-DOF 腿部 IK 实时伺服
                vx_w = (cur_base.x - prev_base_pose.x) / dt_s if tick > 0 else 0.0
                vy_w = (cur_base.y - prev_base_pose.y) / dt_s if tick > 0 else 0.0
                wz = wrap_angle_rad(cur_base.yaw - prev_base_pose.yaw) / dt_s if tick > 0 else 0.0
                cy, sy = math.cos(cur_base.yaw), math.sin(cur_base.yaw)
                vx_body = cy * vx_w + sy * vy_w
                vy_body = -sy * vx_w + cy * vy_w
                planar_vx_body, planar_vy_body, planar_wz = vx_body, vy_body, wz
                q_leg_l, q_leg_r = gait_ctrl.step(
                    vx_body=vx_body,
                    vy_body=vy_body,
                    omega_z=wz,
                    dt_s=dt_s,
                    carrying=fsm.carrying_box,
                )
                env.set_leg_ctrl(q_leg_l, q_leg_r)
            prev_base_pose = cur_base

            base_status = None
            if cmd.base_target is not None:
                active_nav = freebase_nav if env.is_freebase else base_ctrl
                assert active_nav is not None
                if cmd.stop_base or last_waypoint is None:
                    base_status = active_nav.get_status(
                        current_pose=cur_base,
                        elapsed_s=(now_s - fsm.state_enter_time_s),
                        collision_detected=bool(rstate["collision_detected"]),
                    )
                else:
                    base_status = active_nav.get_status(
                        current_pose=cur_base,
                        elapsed_s=(now_s - fsm.state_enter_time_s),
                        collision_detected=bool(rstate["collision_detected"]),
                    )
                    # 防止刚切换路点时或自由浮动前期端臂/贴胸收紧期间误报 reached
                    if env.is_freebase and fsm.state == TaskState.CLEAR_RACK and active_corridor_obstacles and local_avoid is not None:
                        static_obs_clr = [o for o in active_corridor_obstacles if not o.is_dynamic]
                        expected_wp = cmd.base_target
                        if static_obs_clr:
                            clr_gap = local_avoid.current_safety_clearance(
                                cmd.base_target, static_obs_clr, carrying=True, arm_raised=True
                            )
                            if clr_gap < 0.015 or (clr_gap < 0.07 and wrap_angle_rad(cmd.base_target.yaw - rack_yaw_active) > 0.12):
                                nearest_so = min(
                                    static_obs_clr,
                                    key=lambda o: math.hypot(o.x - cmd.base_target.x, o.y - cmd.base_target.y),
                                )
                                safe_sign_c = 1.0 if (cmd.base_target.y >= nearest_so.y) else -1.0
                                safe_y_c = nearest_so.y + safe_sign_c * (nearest_so.radius + 0.52)
                                expected_wp = StandPose(
                                    x=cmd.base_target.x,
                                    y=safe_y_c,
                                    yaw=rack_yaw_active if abs(wrap_angle_rad(cmd.base_target.yaw - rack_yaw_active)) < 0.5 else cmd.base_target.yaw,
                                )
                    elif env.is_freebase and fsm.state == TaskState.RELEASE_RETREAT and fb_retreat_target_override is not None:
                        expected_wp = fb_retreat_target_override
                    elif env.is_freebase and fsm.state == TaskState.TRANSPORT and ((not fsm.waypoints) or (fsm.waypoint_idx >= len(fsm.waypoints) - 1)):
                        expected_wp = StandPose(
                            x=cmd.base_target.x + 0.035 * math.cos(cmd.base_target.yaw),
                            y=cmd.base_target.y + 0.035 * math.sin(cmd.base_target.yaw),
                            yaw=cmd.base_target.yaw,
                        )
                    else:
                        expected_wp = cmd.base_target
                    if (
                        math.hypot(last_waypoint.x - expected_wp.x, last_waypoint.y - expected_wp.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - expected_wp.yaw)) > 1e-4
                    ):
                        base_status.reached = False
                    elif (
                        env.is_freebase
                        and fsm.state in (TaskState.TRANSPORT, TaskState.RETURN_HOME)
                        and bool(fsm.waypoints)
                        and fsm.waypoint_idx < len(fsm.waypoints) - 1
                        and math.hypot(cmd.base_target.x - cur_base.x, cmd.base_target.y - cur_base.y) <= 0.30
                    ):
                        base_status.reached = True
                if env.is_freebase and fsm.state == TaskState.APPROACH_RACK and fb_approach_phase != "final":
                    base_status.reached = False
                if env.is_freebase and fsm.state == TaskState.CLEAR_RACK and fb_tuck_active:
                    base_status.reached = False
                if env.is_freebase and fsm.state == TaskState.RELEASE_RETREAT and fb_retreat_raise_active:
                    base_status.reached = False
                if env.is_freebase and fsm.state == TaskState.RETURN_HOME and (
                    fb_arm_fade_active or fb_arm_fade_reposition_pose is not None
                ):
                    base_status.reached = False

            # 3. 视觉感知 / 放置核验（仅在头部角度与角速度连续稳态后于正式 FSM 状态采集新鲜帧，严禁向在线通道泄漏真值）
            det: Optional[BoxDetection] = None
            place_input: Optional[PlaceCheckInput] = None
            head_pitch_now = float(rstate["head_q"][1])
            head_qd_arr = rstate.get("head_qd")
            head_pitch_vel_now = float(head_qd_arr[1]) if head_qd_arr is not None and len(head_qd_arr) >= 2 else 0.0

            if cmd.request_perception and not in_perceive_vantage_walk:
                _, perceive_settled_since, perceive_settled = update_head_settle_timer(
                    head_pitch=head_pitch_now,
                    head_pitch_vel=head_pitch_vel_now,
                    target_pitch=target_pitch,
                    now_s=now_s,
                    settled_since_s=perceive_settled_since,
                    pos_tol_rad=head_pos_tol_rad,
                    vel_tol_rps=head_vel_tol_rps,
                    hold_s=head_settle_hold_s,
                )
                if perceive_settled and (now_s - last_perceive_attempt_time) >= 0.20:
                    last_perceive_attempt_time = now_s
                    if episode_cfg.debug_gt:
                        gt_now = env.get_ground_truth_for_eval()
                        det = BoxDetection(
                            valid=True,
                            center_world=gt_now["center_world"].copy(),
                            yaw_world=float(gt_now["yaw_world"]),
                            box_size=np.array(scene_cfg["blue_box"]["size_m"], dtype=np.float64),
                            confidence=1.0,
                            source="debug_gt",
                            frame_time_s=now_s,
                            camera_id="debug_gt",
                        )
                    else:
                        cam_id = "aux_rack_cam" if (fsm.state == TaskState.PERCEIVE_BOX and fsm.perceive_retry_count >= 1) else "head_cam"
                        rgb, depth_m, ext = env.get_camera(cam_id)
                        last_head_rgb = rgb if cam_id == "head_cam" else last_head_rgb
                        intr = compute_intrinsics_from_fovy(ext["width"], ext["height"], ext["fovy_deg"])
                        det = detector.detect(
                            rgb=rgb,
                            depth_m=depth_m,
                            intrinsics=intr,
                            R_world_cam=ext["R_world_cam"],
                            t_world_cam=ext["t_world_cam"],
                            frame_time_s=now_s,
                            camera_id=cam_id,
                            rack_forward_world=rack_fwd,
                        )
                        # 离线独立记录视觉偏差并保存原始帧、掩膜、外参与叠图（绝不回传给在线识别）
                        gt_eval = env.get_ground_truth_for_eval()
                        box_lwh = scene_cfg["blue_box"]["size_m"]
                        half_span = 0.5 * float(box_lwh[0])
                        gt_center = gt_eval["center_world"]
                        gt_R = rot_z(float(gt_eval["yaw_world"]))
                        gt_left = gt_center + gt_R @ np.array([0.0, half_span, 0.0], dtype=np.float64)
                        gt_right = gt_center + gt_R @ np.array([0.0, -half_span, 0.0], dtype=np.float64)

                        err_m = float(np.linalg.norm(det.center_world - gt_center)) if det.valid else float("nan")
                        if det.valid:
                            perception_errors_m.append(err_m)
                            pred_R = rot_z(float(det.yaw_world))
                            pred_left = det.center_world + pred_R @ np.array([0.0, half_span, 0.0], dtype=np.float64)
                            pred_right = det.center_world + pred_R @ np.array([0.0, -half_span, 0.0], dtype=np.float64)
                            left_err_m = float(np.linalg.norm(pred_left - gt_left))
                            right_err_m = float(np.linalg.norm(pred_right - gt_right))
                        else:
                            pred_left = None
                            pred_right = None
                            left_err_m = float("nan")
                            right_err_m = float("nan")

                        yaw_err_deg = (
                            None
                            if not det.valid
                            else round(abs(math.degrees(wrap_angle_rad(det.yaw_world - gt_eval["yaw_world"]))), 3)
                        )
                        perception_records.append(
                            {
                                "state": fsm.state.value,
                                "time_s": round(now_s, 3),
                                "camera_id": cam_id,
                                "valid": det.valid,
                                "confidence": round(float(det.confidence), 4),
                                "center_err_m": None if not det.valid else round(err_m, 5),
                                "yaw_err_deg": yaw_err_deg,
                                "left_grasp_err_m": None if not det.valid else round(left_err_m, 5),
                                "right_grasp_err_m": None if not det.valid else round(right_err_m, 5),
                            }
                        )
                        if frames_dir is not None:
                            tag = f"{fsm.state.value.lower()}_r{fsm.perceive_retry_count}"
                            cv2.imwrite(str(frames_dir / f"{tag}_raw.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                            mask = detector.segment_blue_mask(rgb)
                            cv2.imwrite(str(frames_dir / f"{tag}_mask.png"), mask)

                            meta_payload = {
                                "state": fsm.state.value,
                                "camera_id": cam_id,
                                "frame_time_s": round(now_s, 4),
                                "intrinsics": {
                                    "fx": float(intr.fx),
                                    "fy": float(intr.fy),
                                    "cx": float(intr.cx),
                                    "cy": float(intr.cy),
                                    "width": int(intr.width),
                                    "height": int(intr.height),
                                },
                                "R_world_cam": np.asarray(ext["R_world_cam"], dtype=float).tolist(),
                                "t_world_cam": np.asarray(ext["t_world_cam"], dtype=float).tolist(),
                                "valid": bool(det.valid),
                                "confidence": float(det.confidence),
                                "pred_center_world": np.asarray(det.center_world, dtype=float).tolist() if det.valid else None,
                                "pred_yaw_world": float(det.yaw_world) if det.valid else None,
                                "pred_left_world": pred_left.tolist() if pred_left is not None else None,
                                "pred_right_world": pred_right.tolist() if pred_right is not None else None,
                            }
                            (frames_dir / f"{tag}_meta.json").write_text(
                                json.dumps(meta_payload, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )

                            pred_uv = project_world_to_pixel(det.center_world, intr, ext["R_world_cam"], ext["t_world_cam"]) if det.valid else None
                            gt_uv = project_world_to_pixel(gt_center, intr, ext["R_world_cam"], ext["t_world_cam"])
                            left_uv = project_world_to_pixel(pred_left, intr, ext["R_world_cam"], ext["t_world_cam"]) if pred_left is not None else None
                            right_uv = project_world_to_pixel(pred_right, intr, ext["R_world_cam"], ext["t_world_cam"]) if pred_right is not None else None
                            overlay_lines = (
                                [
                                    f"{fsm.state.value} valid={det.valid} err={err_m*1000:.1f}mm yaw={yaw_err_deg:.2f}deg",
                                    f"grasp L={left_err_m*1000:.1f}mm R={right_err_m*1000:.1f}mm",
                                ]
                                if det.valid
                                else [f"{fsm.state.value} valid=False"]
                            )
                            PlaceChecker.save_debug_overlay(
                                rgb=rgb,
                                output_path=frames_dir / f"{tag}_overlay.png",
                                pred_center_uv=pred_uv,
                                gt_center_uv=gt_uv,
                                grasp_left_uv=left_uv,
                                grasp_right_uv=right_uv,
                                text_lines=overlay_lines,
                            )
            else:
                perceive_settled_since = None

            if cmd.request_place_verify and not verify_done_sent:
                _, verify_settled_since, verify_settled = update_head_settle_timer(
                    head_pitch=head_pitch_now,
                    head_pitch_vel=head_pitch_vel_now,
                    target_pitch=target_pitch,
                    now_s=now_s,
                    settled_since_s=verify_settled_since,
                    pos_tol_rad=head_pos_tol_rad,
                    vel_tol_rps=head_vel_tol_rps,
                    hold_s=head_settle_hold_s,
                )
            else:
                verify_settled = False
                if not cmd.request_place_verify:
                    verify_settled_since = None

            if cmd.request_place_verify and not verify_done_sent and verify_settled:
                verify_done_sent = True
                if episode_cfg.debug_gt:
                    gt_wb = env.get_ground_truth_for_eval()
                    wb_pos = scene_cfg["workbench"]["position_world"][:2]
                    wb_yaw = float(scene_cfg["workbench"]["facing_yaw_rad"])
                    tz_raw = [float(v) for v in scene_cfg["workbench"]["target_zone_size_m"]]
                    b_lwh = [float(v) for v in scene_cfg["blue_box"]["size_m"]]
                    inside, over_m = check_box_in_target_zone(
                        gt_wb["center_world"][:2],
                        gt_wb["yaw_world"],
                        [b_lwh[1], b_lwh[0]],
                        wb_pos,
                        wb_yaw,
                        [min(tz_raw), max(tz_raw)],
                    )
                    max_tilt = float(ctrl_cfg["planning"]["place_max_tilt_deg"])
                    place_input = PlaceCheckInput(
                        passed=inside and gt_wb["tilt_deg"] < max_tilt,
                        tilt_deg=gt_wb["tilt_deg"],
                        out_of_bounds_m=over_m,
                        reason="debug_gt_check",
                    )
                else:
                    rgb, depth_m, ext = env.get_camera("head_cam")
                    last_head_rgb = rgb
                    intr = compute_intrinsics_from_fovy(ext["width"], ext["height"], ext["fovy_deg"])
                    vres = checker.verify_placement(rgb, depth_m, ext["R_world_cam"], ext["t_world_cam"], intrinsics=intr)
                    place_input = PlaceCheckInput(
                        passed=vres.passed,
                        tilt_deg=vres.tilt_deg,
                        out_of_bounds_m=vres.out_of_bounds_m,
                        reason=vres.reason,
                    )
                    if frames_dir is not None:
                        gt_wb = env.get_ground_truth_for_eval()
                        cv2.imwrite(str(frames_dir / "verify_raw.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        pred_uv = (
                            project_world_to_pixel(vres.estimated_center_world, intr, ext["R_world_cam"], ext["t_world_cam"])
                            if vres.estimated_center_world is not None
                            else None
                        )
                        gt_uv = project_world_to_pixel(gt_wb["center_world"], intr, ext["R_world_cam"], ext["t_world_cam"])
                        PlaceChecker.save_debug_overlay(
                            rgb=rgb,
                            output_path=frames_dir / "verify_overlay.png",
                            pred_center_uv=pred_uv,
                            gt_center_uv=gt_uv,
                            text_lines=[f"VERIFY passed={vres.passed} tilt={vres.tilt_deg:.2f}deg oob={vres.out_of_bounds_m:.3f}m"],
                        )
            elif not cmd.request_place_verify:
                verify_done_sent = False

            # 4. 双臂参考轨迹与持箱随动控制（严禁在底座移动中丢失双臂随动更新）
            if env.is_freebase and fsm.state in (TaskState.CLEAR_RACK, TaskState.TRANSPORT) and fb_tuck_active:
                if fb_tuck_bl0 is not None and fb_tuck_br0 is not None:
                    s_tuck = quintic_interp(now_s - fb_tuck_start_s, fb_tuck_duration_s)
                    fb_tuck_progress = s_tuck
                    T_bl_upd = fb_tuck_bl0.copy()
                    T_br_upd = fb_tuck_br0.copy()
                    T_bl_upd[0, 3] += s_tuck * fb_tuck_dx
                    T_br_upd[0, 3] += s_tuck * fb_tuck_dx
                    T_bl_upd[1, 3] += s_tuck * fb_tuck_dy
                    T_br_upd[1, 3] += s_tuck * fb_tuck_dy
                    T_bl_upd[2, 3] += s_tuck * fb_tuck_dz
                    T_br_upd[2, 3] += s_tuck * fb_tuck_dz
                    gc.T_base_left_hold = T_bl_upd
                    gc.T_base_right_hold = T_br_upd
                    if s_tuck >= 1.0 - 1e-6:
                        fb_tuck_active = False
                        if freebase_nav is not None:
                            freebase_nav.set_speed_caps(None, None)

            traj_finished = False
            ik_converged = True
            l_err = 0.0
            r_err = 0.0

            if env.is_freebase and fsm.state in (TaskState.RETURN_HOME, TaskState.SAFE_POSTURE):
                Tl_ref, Tr_ref = None, None
                traj_finished = True
            elif cmd.hold_mode and gc.T_base_left_hold is not None and gc.T_base_right_hold is not None:
                Tl_ref, Tr_ref = gc.compute_hold_targets(rstate["T_world_base"])
                traj_finished = True
            elif env.is_freebase and fsm.state == TaskState.VERIFY_RESULT and gc.T_base_left_hold is not None and gc.T_base_right_hold is not None:
                Tl_ref, Tr_ref = gc.compute_hold_targets(rstate["T_world_base"])
                traj_finished = True
            elif cmd.arm_targets is not None:
                if last_state != fsm.state or active_traj is None:
                    if last_traj_arm_ref is not None and fsm.state in (
                        TaskState.GRASP_CLOSE,
                        TaskState.LIFT_BOX,
                        TaskState.ALIGN_PLACE,
                        TaskState.LOWER_BOX,
                        TaskState.RELEASE_RETREAT,
                        TaskState.SAFE_POSTURE,
                    ):
                        Tl_start, Tr_start = last_traj_arm_ref
                    else:
                        Tl_start = rstate["T_world_ee_left"].copy()
                        Tr_start = rstate["T_world_ee_right"].copy()
                    active_traj = DualArmTrajectory(
                        T_left_start=Tl_start,
                        T_right_start=Tr_start,
                        T_left_end=cmd.arm_targets.T_frame_left,
                        T_right_end=cmd.arm_targets.T_frame_right,
                        start_time_s=now_s,
                        duration_s=cmd.arm_targets.duration_s,
                        profile="quintic",
                    )
                if (
                    env.is_freebase
                    and fsm.state == TaskState.LOWER_BOX
                    and last_traj_arm_ref is not None
                    and gc._table_support_since_s is not None
                ):
                    # 落台已触碰桌面进入 0.08 s 承重防抖时保持当前末端位姿，避免手臂继续下压刚性台面引发机身俯仰反冲
                    Tl_ref, Tr_ref = last_traj_arm_ref[0].copy(), last_traj_arm_ref[1].copy()
                    traj_finished = False
                else:
                    Tl_ref, Tr_ref, traj_finished = active_traj.sample(now_s)
            else:
                Tl_ref, Tr_ref = None, None

            ext_arm_q_14: Optional[np.ndarray] = None
            if env.is_freebase and fsm.state == TaskState.APPROACH_RACK and fb_approach_arm_cmd is not None:
                ext_arm_q_14 = fb_approach_arm_cmd.astype(np.float64)
                last_ik_q_left = ext_arm_q_14[:7].copy()
                last_ik_q_right = ext_arm_q_14[7:].copy()
            elif env.is_freebase and fsm.state == TaskState.RECHECK:
                ext_arm_q_14 = _FREEBASE_Q_READY_14.copy()
                last_ik_q_left = ext_arm_q_14[:7].copy()
                last_ik_q_right = ext_arm_q_14[7:].copy()
            elif env.is_freebase and fsm.state == TaskState.RELEASE_RETREAT and fsm._release_arms_done:
                if fb_retreat_raise_active and fb_retreat_q_start is not None:
                    s_ret = quintic_interp(now_s - fb_retreat_raise_start_s, 0.60)
                    ext_arm_q_14 = fb_retreat_q_start + s_ret * (_FREEBASE_Q_RETREAT_14 - fb_retreat_q_start)
                else:
                    ext_arm_q_14 = _FREEBASE_Q_RETREAT_14.copy()
                last_ik_q_left = ext_arm_q_14[:7].copy()
                last_ik_q_right = ext_arm_q_14[7:].copy()
                traj_finished = True
            elif env.is_freebase and fsm.state == TaskState.VERIFY_RESULT:
                ext_arm_q_14 = _FREEBASE_Q_RETREAT_14.copy()
                last_ik_q_left = ext_arm_q_14[:7].copy()
                last_ik_q_right = ext_arm_q_14[7:].copy()
                traj_finished = True
            elif env.is_freebase and fsm.state in (TaskState.RETURN_HOME, TaskState.SAFE_POSTURE):
                if fsm.state == TaskState.RETURN_HOME and fb_arm_fade_reposition_pose is not None:
                    ext_arm_q_14 = _FREEBASE_Q_RETREAT_14.copy()
                    last_ik_q_left = ext_arm_q_14[:7].copy()
                    last_ik_q_right = ext_arm_q_14[7:].copy()
                elif fsm.state == TaskState.RETURN_HOME and fb_arm_fade_active and fb_arm_fade_q_start is not None:
                    ext_arm_q_14 = compute_arm_fade_q(fb_arm_fade_q_start, now_s - fb_arm_fade_start_s, 0.45)
                else:
                    ext_arm_q_14 = None
            elif (cmd.arm_targets is not None or cmd.hold_mode) or (
                env.is_freebase and fsm.state == TaskState.VERIFY_RESULT and Tl_ref is not None
            ):
                assert Tl_ref is not None and Tr_ref is not None
                last_traj_arm_ref = (Tl_ref.copy(), Tr_ref.copy())
                ik_res = ik.solve(
                    env.model,
                    env.data,
                    Tl_ref,
                    Tr_ref,
                    q_seed_left=last_ik_q_left,
                    q_seed_right=last_ik_q_right,
                )
                ik_converged = ik_res.converged
                l_err = ik_res.left_pos_err_m
                r_err = ik_res.right_pos_err_m
                last_ik_q_left = ik_res.q_left.copy()
                last_ik_q_right = ik_res.q_right.copy()
                if env.is_freebase:
                    ext_arm_q_14 = np.concatenate([ik_res.q_left, ik_res.q_right]).astype(np.float64)
                else:
                    env.set_arm_ctrl(ik_res.q_left, ik_res.q_right)

            # 5. 在线接触与状态反馈（正式模式禁止写入离线箱高真值）
            grasp_fb: GraspFeedback = gc.update_feedback(
                model=env.model,
                data=env.data,
                now_s=now_s,
                targets_reached=traj_finished,
                ik_converged=ik_converged,
                left_tracking_error_m=l_err,
                right_tracking_error_m=r_err,
                left_hand_geoms=left_palm_geoms,
                right_hand_geoms=right_palm_geoms,
                box_geoms=box_geoms,
                workbench_geoms=workbench_geoms,
                box_body_name=str(rm_cfg.get("box_body", "blue_box")),
                rack_box_init_z_m=None,
            )

            # 持箱途中在线异常监测：若左右掌间距意外闭合至 <= 0.20 m（滑脱压扁），记为滑脱
            if fsm.carrying_box and not grasp_fb.assistance_active:
                hand_gap = float(np.linalg.norm(rstate["T_world_ee_left"][:3, 3] - rstate["T_world_ee_right"][:3, 3]))
                if hand_gap < 0.20 and fsm.state in (TaskState.CLEAR_RACK, TaskState.TRANSPORT):
                    grasp_fb.box_slip_detected = True

            # 在 GRASP_CLOSE 阶段要求双侧接触稳定保持 >= min_contact_hold_s
            if fsm.state == TaskState.GRASP_CLOSE and traj_finished and not grasp_fb.both_contact_stable:
                grasp_fb.targets_reached = False

            # 在 RELEASE_RETREAT 张开松手阶段要求双掌脱离箱体 (< 1.0 N) 连续 0.08 s 方可置 _release_arms_done
            if env.is_freebase and fsm.state == TaskState.RELEASE_RETREAT and not fsm._release_arms_done:
                lf_rel = float(grasp_fb.extra.get("left_force_n", 0.0))
                rf_rel = float(grasp_fb.extra.get("right_force_n", 0.0))
                if lf_rel < 1.0 and rf_rel < 1.0:
                    if fb_release_clear_since_s is None:
                        fb_release_clear_since_s = now_s
                    hands_detached = (now_s - fb_release_clear_since_s) >= 0.08
                else:
                    fb_release_clear_since_s = None
                    hands_detached = False
                if traj_finished and not hands_detached:
                    grasp_fb.targets_reached = False
            else:
                fb_release_clear_since_s = None

            # 6. 门控抓取辅助管理（仅在 assistance_mode=="gated_weld" 且状态机请求时触发）
            if cmd.request_assist_enable:
                gc.try_enable_assistance(
                    model=env.model,
                    data=env.data,
                    now_s=now_s,
                    feedback=grasp_fb,
                    anchor_body_name=str(rm_cfg.get("weld_anchor_body", "zarm_l7_link")),
                    box_body_name=str(rm_cfg.get("box_body", "blue_box")),
                )
                grasp_fb.assistance_active = gc._assistance_active
            if cmd.request_assist_release:
                gc.release_assistance(env.model, env.data, now_s=now_s)
                grasp_fb.assistance_active = gc._assistance_active

            # 7. 推进状态机
            prev_state = fsm.state
            fsm.step(
                now_s=now_s,
                detection=det,
                base_status=base_status,
                grasp_feedback=grasp_fb,
                place_check=place_input,
            )
            last_state = prev_state

            # 在状态转移瞬间锁存后续随动阶段的目标相对位姿
            if fsm.state != prev_state:
                active_traj = None
                last_release_hold_latched = False
                if prev_state == TaskState.APPROACH_RACK:
                    fb_approach_phase = "idle"
                if prev_state == TaskState.CLEAR_RACK:
                    fb_tuck_active = False
                    fb_tuck_contact_ok_since_s = None
                    if freebase_nav is not None:
                        freebase_nav.set_speed_caps(None, None)
                if prev_state == TaskState.RELEASE_RETREAT:
                    fb_retreat_raise_active = False
                    fb_retreat_target_override = None
                    fb_release_clear_since_s = None
                    if freebase_nav is not None:
                        freebase_nav.set_speed_caps(None, None)
                if prev_state == TaskState.RETURN_HOME:
                    fb_arm_fade_active = False
                    fb_arm_fade_reposition_pose = None
                    fb_arm_fade_reposition_wait_only = False
                if viewer is not None and fsm.transition_log:
                    print(
                        f"[t={now_s:5.2f}s] {prev_state.value} -> {fsm.state.value} | {fsm.transition_log[-1]['reason']}",
                        flush=True,
                    )
                if env.is_freebase and fsm.state == TaskState.PRE_GRASP:
                    last_ik_q_left = rstate["q_left_arm"].copy()
                    last_ik_q_right = rstate["q_right_arm"].copy()
                if fsm.state == TaskState.CLEAR_RACK and last_traj_arm_ref is not None:
                    gc.latch_hold_poses(rstate["T_world_base"], last_traj_arm_ref[0], last_traj_arm_ref[1])
                    if env.is_freebase:
                        fb_tuck_active = True
                        fb_tuck_start_s = now_s
                        fb_tuck_progress = 0.0
                        fb_tuck_contact_ok_since_s = None
                        assert gc.T_base_left_hold is not None and gc.T_base_right_hold is not None
                        fb_tuck_bl0 = gc.T_base_left_hold.copy()
                        fb_tuck_br0 = gc.T_base_right_hold.copy()
                        cur_xl = 0.5 * float(fb_tuck_bl0[0, 3] + fb_tuck_br0[0, 3])
                        cur_yl = 0.5 * float(fb_tuck_bl0[1, 3] + fb_tuck_br0[1, 3])
                        fb_tuck_dx = 0.25 - cur_xl
                        fb_tuck_dy = -cur_yl
                        fb_tuck_dz = -0.020
                        last_waypoint = None
                elif env.is_freebase and fsm.state == TaskState.TRANSPORT:
                    last_waypoint = None
                elif fsm.state == TaskState.RETURN_HOME:
                    if env.is_freebase:
                        # 仅跳过已在 RELEASE_RETREAT 完成的首个退台路点 (index 0)，保留跨通道绕行货架排的中间路点
                        if len(fsm.waypoints) > 1 and fsm.waypoint_idx == 0:
                            fsm.waypoint_idx = 1
                        q_fade_init = np.concatenate([rstate["q_left_arm"], rstate["q_right_arm"]]).astype(np.float64)
                        sweep_ok = True
                        if arm_sweep_checker is not None and active_corridor_obstacles:
                            sweep_res = arm_sweep_checker.check_arm_fade_trajectory(
                                base_pose=cur_base,
                                base_z=base_h_m,
                                q_arm_start_14=q_fade_init,
                                obstacles=active_corridor_obstacles,
                                duration_s=0.45,
                                tracking_margin_m=avoid_cfg.arm_sweep_tracking_margin_m,
                                required_margin_m=avoid_cfg.arm_sweep_margin_m,
                                base_qpos_template=env.data.qpos,
                            )
                            sweep_ok = sweep_res.safe
                            if not sweep_ok:
                                safe_pose = arm_sweep_checker.find_safe_arm_fade_pose(
                                    base_pose=cur_base,
                                    base_z=base_h_m,
                                    q_arm_start_14=q_fade_init,
                                    obstacles=active_corridor_obstacles,
                                    static_rects=avoid_static_rects,
                                    duration_s=0.45,
                                    tracking_margin_m=avoid_cfg.arm_sweep_tracking_margin_m,
                                    required_margin_m=avoid_cfg.arm_sweep_margin_m,
                                    base_qpos_template=env.data.qpos,
                                )
                                if safe_pose is not None:
                                    fb_arm_fade_reposition_pose = safe_pose
                                    fb_arm_fade_reposition_wait_only = False
                                else:
                                    has_dyn_near = any(
                                        o.is_dynamic
                                        and math.hypot(o.x - cur_base.x, o.y - cur_base.y) < (o.radius + 1.10)
                                        for o in active_corridor_obstacles
                                    )
                                    if has_dyn_near:
                                        fb_arm_fade_reposition_pose = cur_base
                                        fb_arm_fade_reposition_wait_only = True
                                    else:
                                        # 静态多障碍夹角内局部微移无解时，保持双臂安全抬起沿返航路点经 MPPI 驶入开阔走廊再自动垂臂，避免永久原地死锁
                                        ret_escape = fsm.waypoints[fsm.waypoint_idx] if fsm.waypoints else home_pose
                                        fb_arm_fade_reposition_pose = ret_escape
                                        fb_arm_fade_reposition_wait_only = False
                                fb_arm_fade_active = False
                        if sweep_ok:
                            fb_arm_fade_reposition_pose = None
                            fb_arm_fade_reposition_wait_only = False
                            fb_arm_fade_active = True
                            fb_arm_fade_start_s = now_s
                            fb_arm_fade_q_start = q_fade_init
                        last_waypoint = None
                    elif fsm.current_arm_targets is not None:
                        gc.latch_hold_poses(
                            rstate["T_world_base"],
                            fsm.current_arm_targets.T_frame_left,
                            fsm.current_arm_targets.T_frame_right,
                        )

            if fsm.state == TaskState.RELEASE_RETREAT and fsm._release_arms_done and not last_release_hold_latched:
                if env.is_freebase:
                    fb_retreat_raise_active = True
                    fb_retreat_raise_start_s = now_s
                    fb_retreat_q_start = np.concatenate(
                        [rstate["q_left_arm"], rstate["q_right_arm"]]
                    ).astype(np.float64)
                    # 在抬臂启动瞬间预先规划静态障碍垂臂安全撤退位，供 70% 重叠直退直接使用
                    fb_retreat_target_override = None
                    static_corridor_obs = [o for o in active_corridor_obstacles if not o.is_dynamic]
                    ret_nom = fsm.get_command().base_target
                    if arm_sweep_checker is not None and static_corridor_obs and ret_nom is not None:
                        nom_sweep = arm_sweep_checker.check_arm_fade_trajectory(
                            base_pose=ret_nom,
                            base_z=base_h_m,
                            q_arm_start_14=_FREEBASE_Q_RETREAT_14,
                            obstacles=static_corridor_obs,
                            duration_s=0.45,
                            tracking_margin_m=avoid_cfg.arm_sweep_tracking_margin_m,
                            required_margin_m=avoid_cfg.arm_sweep_margin_m,
                            base_qpos_template=env.data.qpos,
                        )
                        if not nom_sweep.safe:
                            safe_ret = arm_sweep_checker.find_safe_arm_fade_pose(
                                base_pose=ret_nom,
                                base_z=base_h_m,
                                q_arm_start_14=_FREEBASE_Q_RETREAT_14,
                                obstacles=static_corridor_obs,
                                static_rects=avoid_static_rects,
                                duration_s=0.45,
                                tracking_margin_m=avoid_cfg.arm_sweep_tracking_margin_m,
                                required_margin_m=avoid_cfg.arm_sweep_margin_m,
                                base_qpos_template=env.data.qpos,
                            )
                            if safe_ret is not None:
                                fb_retreat_target_override = safe_ret
                    last_waypoint = None
                    last_release_hold_latched = True
                elif last_traj_arm_ref is not None:
                    gc.latch_hold_poses(rstate["T_world_base"], last_traj_arm_ref[0], last_traj_arm_ref[1])
                    last_release_hold_latched = True

            # 8. 离线评测轨迹与视频帧采集
            gt_step = env.get_ground_truth_for_eval()
            if prev_state == TaskState.LIFT_BOX:
                offline_lift_heights.append(float(gt_step["lift_height_m"]))
            if fsm.state in (TaskState.CLEAR_RACK, TaskState.TRANSPORT):
                bz = float(gt_step["center_world"][2])
                offline_transport_min_z = bz if offline_transport_min_z is None else min(offline_transport_min_z, bz)
                offline_transport_max_tilt_deg = max(offline_transport_max_tilt_deg, float(gt_step["tilt_deg"]))

            if tick % 5 == 0:
                traj_rows.append(
                    [
                        round(now_s, 3),
                        fsm.state.value,
                        round(cur_base.x, 4),
                        round(cur_base.y, 4),
                        round(cur_base.yaw, 4),
                        round(l_err, 5),
                        round(r_err, 5),
                        round(float(grasp_fb.extra.get("left_force_n", 0.0)), 2),
                        round(float(grasp_fb.extra.get("right_force_n", 0.0)), 2),
                        round(float(gt_step["center_world"][0]), 4),
                        round(float(gt_step["center_world"][1]), 4),
                        round(float(gt_step["center_world"][2]), 4),
                        round(float(gt_step["tilt_deg"]), 2),
                        round(float(rstate["q_left_leg"][3]), 4),
                        round(float(rstate["q_right_leg"][3]), 4),
                        round(float(rstate["l_foot_sole_pos"][2]), 4),
                        round(float(rstate["r_foot_sole_pos"][2]), 4),
                    ]
                )

            need_video_frame = video_writer is not None and (tick % 4 == 0 or fsm.state in (TaskState.DONE, TaskState.FAIL_SAFE))
            need_viewer_sync = viewer is not None and (tick % 2 == 0 or fsm.state in (TaskState.DONE, TaskState.FAIL_SAFE))
            cur_path_vis: Optional[PathVisData] = None
            if need_video_frame or need_viewer_sync:
                local_best_xy: List[Tuple[float, float]] = []
                local_cands_xy: List[List[Tuple[float, float]]] = []
                detour_wps_xy: List[Tuple[float, float]] = []
                detour_path_xy: List[Tuple[float, float]] = []
                vis_avoid_mode = "PASSTHROUGH"
                if last_mppi_decision is not None and last_mppi_decision.active:
                    vis_avoid_mode = last_mppi_decision.mode
                    local_best_xy = list(last_mppi_decision.best_traj_xy)
                    local_cands_xy = [list(c) for c in last_mppi_decision.candidate_trajs_xy]
                    detour_wps_xy = list(last_mppi_decision.detour_waypoints_xy)
                    if detour_wps_xy and cmd.base_target is not None:
                        detour_path_xy = (
                            [(float(cur_base.x), float(cur_base.y))]
                            + detour_wps_xy
                            + [(float(cmd.base_target.x), float(cmd.base_target.y))]
                        )
                elif cmd.base_target is not None and not cmd.stop_base:
                    if env.is_freebase and fb_stance < 0.5:
                        v_vis = float(rstate.get("base_body_vx", 0.0))
                        vy_vis = float(rstate.get("base_body_vy", 0.0))
                        local_best_xy = rollout_velocity_xy(cur_base, v_vis, vy_vis, fb_wz, horizon_s=1.4, steps=8)
                    elif not env.is_freebase:
                        local_best_xy = rollout_velocity_xy(
                            cur_base, planar_vx_body, planar_vy_body, planar_wz, horizon_s=1.4, steps=8
                        )
                cur_path_vis = PathVisData(
                    global_path_xy=list(stage_global_path_xy),
                    global_goal_xy=stage_global_goal_xy,
                    detour_path_xy=detour_path_xy,
                    detour_waypoints_xy=detour_wps_xy,
                    local_best_xy=local_best_xy,
                    local_candidates_xy=local_cands_xy,
                    trail_xy=list(walked_trail_xy),
                    avoid_mode=vis_avoid_mode,
                    robot_xy=(float(cur_base.x), float(cur_base.y)),
                )

            if need_video_frame:
                assert video_writer is not None
                # 按当前工位与跨通道布局自适应第三人称旁观视角，确保东西双过道、4 联货架与随机障碍全貌入镜
                xs_scene = [home_pose.x, wb_pos_active[0]]
                ys_scene = [home_pose.y, rack_pos_active[1], wb_pos_active[1]]
                if max(xs_scene) > 2.0 and min(xs_scene) < 0.8:
                    # 跨东西通道场景：平滑跟随机器人并兼顾 4 联货架与双工位
                    cam_lookat = (0.50 * cur_base.x + 0.50 * 1.35, 0.50 * cur_base.y + 0.50 * (-1.15), 0.88)
                    cam_dist, cam_az, cam_el = 6.6, -55.0, -32.0
                elif min(xs_scene) > 1.5:
                    # 纯东侧通道（如 S-03/S-04 -> R-01..R-04 东面 -> ST-02），从东南无遮挡视角俯瞰东过道
                    cam_lookat = (2.65, 0.5 * (min(ys_scene) + max(ys_scene)) * 0.65, 0.88)
                    cam_dist, cam_az, cam_el = 5.8, 135.0, -28.0
                elif max(ys_scene) > 0.6:
                    # 西侧多货架（R-02/R-03 -> ST-01）与多障碍场景：后拉广角兼顾北货架与南工作台
                    cam_lookat = (-0.55, -1.05, 0.88)
                    cam_dist, cam_az, cam_el = 6.8, -38.0, -30.0
                else:
                    cam_lookat = (-0.25, -1.75, 0.85)
                    cam_dist, cam_az, cam_el = 5.7, -36.0, -23.0
                third_rgb = env.render_free_view(
                    lookat=cam_lookat,
                    distance=cam_dist,
                    azimuth=cam_az,
                    elevation=cam_el,
                    path_vis=cur_path_vis,
                )
                if last_head_rgb is None or tick % 8 == 0:
                    last_head_rgb, _, _ = env.get_camera("head_cam")
                extra_overlay = fsm.fail_reason if fsm.state == TaskState.FAIL_SAFE else ""
                if (not extra_overlay) and avoidance_enabled:
                    avoid_tag = avoidance_mode if avoidance_mode != "none" else f"workshop({len(workshop_obs_list)}obs)"
                    extra_overlay = (
                        f"avoid={avoid_tag} | mode={last_avoid_mode} | "
                        f"obs_col={obs_collision_count} | stop_ticks={contact_stop_ticks}"
                    )
                frame_bgr = _annotate_video_frame(
                    third_rgb=third_rgb,
                    head_rgb=last_head_rgb,
                    state_name=fsm.state.value,
                    sim_time_s=now_s,
                    mode_label=f"{obs_source} | assist={assistance_mode}",
                    extra_text=extra_overlay,
                )
                video_writer.write(frame_bgr)

            if need_viewer_sync:
                assert viewer is not None and cur_path_vis is not None
                with viewer.lock():
                    draw_paths_to_mjv_scene(viewer.user_scn, cur_path_vis, reset_scene=True)
                viewer.sync()

            if fsm.state in (TaskState.DONE, TaskState.FAIL_SAFE):
                break

            if env.is_freebase:
                env.step_freebase_control(
                    cmd_vx=fb_vx,
                    cmd_vy=fb_vy,
                    cmd_wz=fb_wz,
                    cmd_stance=fb_stance,
                    head_target=(0.0, target_pitch),
                    external_arm_q_14=ext_arm_q_14,
                )
            else:
                env.step()
            if viewer is not None:
                next_wall_s += step_wall_dt
                now_wall_s = time.perf_counter()
                if next_wall_s > now_wall_s:
                    time.sleep(next_wall_s - now_wall_s)
                elif (now_wall_s - next_wall_s) > 0.15:
                    next_wall_s = now_wall_s
        else:
            fsm.trigger_fail_safe("超过最大仿真总时长上限", env.sim_time_s)

        if restarted_mid_run and viewer is not None and viewer.is_running():
            _release_video_writer()
            return None, True

        if fsm.state == TaskState.FAIL_SAFE and frames_dir is not None:
            rgb_fail, _, _ = env.get_camera("head_cam")
            cv2.imwrite(str(frames_dir / "fail_frame.png"), cv2.cvtColor(rgb_fail, cv2.COLOR_RGB2BGR))

        # 9. 回合结束后独立离线评测核验（任务书 §3.5 A：如实核对离线物理真值）
        gt_final = env.get_ground_truth_for_eval()
        rstate_final = env.get_robot_state()
        stages = fsm.to_stage_results()
        fail_stage = fsm.fail_stage
        note_parts: List[str] = [fsm.fail_reason] if fsm.fail_reason else ["completed"]

        # 核验实际抬升离架高度
        max_lift_m = max(offline_lift_heights) if offline_lift_heights else float(gt_final["lift_height_m"])
        lift_min_req = float(ctrl_cfg["planning"]["lift_verify_range_m"][0])
        if stages["grasp"] == "SUCCESS" and max_lift_m < lift_min_req:
            stages["grasp"] = "FAILED"
            stages["transport"] = "NOT_EXECUTED"
            stages["place"] = "NOT_EXECUTED"
            stages["return_home"] = "NOT_EXECUTED"
            fail_stage = TaskState.LIFT_BOX.value
            note_parts.append(f"离线复核只抬手未抬箱或离架不足: {max_lift_m:.3f}m < {lift_min_req:.3f}m")

        # 核验搬运途中是否发生掉落或严重翻转（按首个实际失败阶段阻断后续通过计数）
        if stages["transport"] == "SUCCESS" and (
            (offline_transport_min_z is not None and offline_transport_min_z < 0.45)
            or offline_transport_max_tilt_deg >= 45.0
        ):
            stages["transport"] = "FAILED"
            stages["place"] = "NOT_EXECUTED"
            stages["return_home"] = "NOT_EXECUTED"
            fail_stage = TaskState.TRANSPORT.value
            note_parts.append(
                f"离线复核搬运异常: min_z={offline_transport_min_z}, max_tilt={offline_transport_max_tilt_deg:.2f}deg"
            )

        # 核验工作台最终放置真值（四角入框 + 倾角 < 10° + 台面高度）
        wb_pos = scene_cfg["workbench"]["position_world"][:2]
        wb_yaw = float(scene_cfg["workbench"]["facing_yaw_rad"])
        wb_h = float(scene_cfg["workbench"]["surface_height_m"])
        tz_raw = [float(v) for v in scene_cfg["workbench"]["target_zone_size_m"]]
        b_lwh = [float(v) for v in scene_cfg["blue_box"]["size_m"]]
        box_inside_gt, box_oob_gt = check_box_in_target_zone(
            gt_final["center_world"][:2],
            gt_final["yaw_world"],
            [b_lwh[1], b_lwh[0]],
            wb_pos,
            wb_yaw,
            [min(tz_raw), max(tz_raw)],
        )
        max_tilt = float(ctrl_cfg["planning"]["place_max_tilt_deg"])
        expected_box_z = wb_h + 0.5 * b_lwh[2]
        place_gt_ok = (
            box_inside_gt
            and gt_final["tilt_deg"] < max_tilt
            and abs(float(gt_final["center_world"][2]) - expected_box_z) <= 0.035
        )
        if stages["place"] == "SUCCESS" and not place_gt_ok:
            stages["place"] = "FAILED"
            stages["return_home"] = "NOT_EXECUTED"
            fail_stage = TaskState.VERIFY_RESULT.value
            note_parts.append(
                f"离线复核放置未达标: inside={box_inside_gt}, oob={box_oob_gt:.4f}m, tilt={gt_final['tilt_deg']:.2f}deg"
            )

        return_pos_err = math.hypot(rstate_final["base_pose"].x - home_pose.x, rstate_final["base_pose"].y - home_pose.y)
        return_yaw_err_deg = abs(math.degrees(wrap_angle_rad(rstate_final["base_pose"].yaw - home_pose.yaw)))
        return_pos_tol_m = float(ctrl_cfg["planning"].get("return_pos_tol_m", 0.05))
        return_yaw_tol_deg = float(ctrl_cfg["planning"].get("return_yaw_tol_deg", 5.0))
        if stages["return_home"] == "SUCCESS" and (
            return_pos_err > return_pos_tol_m or return_yaw_err_deg > return_yaw_tol_deg
        ):
            stages["return_home"] = "FAILED"
            fail_stage = TaskState.RETURN_HOME.value
            note_parts.append(f"离线复核返程超差: pos={return_pos_err:.4f}m, yaw={return_yaw_err_deg:.2f}deg")

        if episode_cfg.rerun_note.strip():
            note_parts.append(f"rerun_note={episode_cfg.rerun_note.strip()}")

        actual_assist = assistance_mode if len(gc.assist_events) > 0 else "none"
        record = TrialRecord(
            trial_id=int(episode_cfg.trial_id),
            seed=int(episode_cfg.seed),
            init_box_pose=[float(v) for v in init_box_pose],
            run_set=episode_cfg.run_set,  # type: ignore[arg-type]
            version=version_str,
            perception=stages["perception"],
            grasp=stages["grasp"],
            transport=stages["transport"],
            place=stages["place"],
            return_home=stages["return_home"],
            duration_s=round(float(env.sim_time_s), 3),
            human_intervention=0,
            fail_stage=fail_stage,
            note="; ".join(p for p in note_parts if p),
            assistance=actual_assist,
            evidence_dir=str(evidence_dir) if evidence_dir is not None else "",
            observation_source=obs_source,
        )

        transport_max_speed_100hz = max(transport_speeds_100hz) if transport_speeds_100hz else 0.0
        transport_max_speed_200ms = 0.0
        if len(transport_speeds_100hz) >= 20:
            arr_sp = np.asarray(transport_speeds_100hz, dtype=np.float64)
            kernel = np.ones(20, dtype=np.float64) / 20.0
            transport_max_speed_200ms = float(np.max(np.convolve(arr_sp, kernel, mode="valid")))
        elif transport_speeds_100hz:
            transport_max_speed_200ms = float(np.mean(transport_speeds_100hz))

        def _yaw_stats_deg(yaws: List[float]) -> Tuple[float, float]:
            if len(yaws) < 2:
                return 0.0, 0.0
            unw = np.unwrap(np.asarray(yaws, dtype=np.float64))
            net_d = float(math.degrees(unw[-1] - unw[0]))
            cum_d = float(math.degrees(np.sum(np.abs(np.diff(unw)))))
            return round(net_d, 2), round(cum_d, 2)

        tr_net_yaw_deg, tr_cum_yaw_deg = _yaw_stats_deg(transport_yaws_rad)
        ret_net_yaw_deg, ret_cum_yaw_deg = _yaw_stats_deg(return_yaws_rad)

        offline_checks = {
            "reset_info": {
                "seed": reset_info["seed"],
                "resample_count": reset_info["resample_count"],
                "settled": reset_info["settled"],
                "init_box_pose": init_box_pose,
            },
            "max_lift_height_m": round(max_lift_m, 4),
            "transport_min_box_z_m": None if offline_transport_min_z is None else round(offline_transport_min_z, 4),
            "transport_max_tilt_deg": round(offline_transport_max_tilt_deg, 2),
            "transport_max_speed_100hz_mps": round(transport_max_speed_100hz, 4),
            "transport_max_speed_200ms_mps": round(transport_max_speed_200ms, 4),
            "transport_net_yaw_deg": tr_net_yaw_deg,
            "transport_cum_abs_yaw_deg": tr_cum_yaw_deg,
            "return_net_yaw_deg": ret_net_yaw_deg,
            "return_cum_abs_yaw_deg": ret_cum_yaw_deg,
            "brake_trigger_count": int(freebase_nav.brake_trigger_count) if freebase_nav is not None else 0,
            "approach_raise_walk_ticks": int(fb_approach_raise_walk_ticks),
            "retreat_overlap_ticks": int(fb_retreat_overlap_ticks),
            "tuck_overlap_ticks": int(fb_tuck_overlap_ticks),
            "tuck_completed": bool(not fb_tuck_active and fb_tuck_progress >= 1.0 - 1e-6) if env.is_freebase else True,
            "place_gt_inside": box_inside_gt,
            "place_gt_oob_m": round(box_oob_gt, 5),
            "place_gt_tilt_deg": round(float(gt_final["tilt_deg"]), 3),
            "place_gt_center": [round(float(v), 4) for v in gt_final["center_world"]],
            "return_pos_err_m": round(return_pos_err, 4),
            "return_yaw_err_deg": round(return_yaw_err_deg, 3),
            "perception_errors_m": [round(e, 5) for e in perception_errors_m],
            "physics_mode": "freebase_amp_rl" if env.is_freebase else "planar_3dof_base",
            "min_base_height_m": round(min_base_height_m, 4) if min_base_height_m < float("inf") else None,
            "max_base_tilt_deg": round(max_base_tilt_deg, 2),
            "transport_max_base_tilt_deg": round(transport_max_base_tilt_deg, 2),
            "mean_foot_ground_force_n": round(float(np.mean(foot_force_samples)), 1) if foot_force_samples else 0.0,
        }
        if avoidance_enabled:
            col_stats = env.get_corridor_collision_stats()
            ws_stats = env.get_workshop_collision_stats()
            total_substeps = int(col_stats["collision_substeps"]) + int(ws_stats["workshop_collision_substeps"])
            total_events = int(col_stats["collision_events"]) + int(ws_stats["workshop_collision_events"])
            offline_checks.update(
                {
                    "avoidance_mode": avoidance_mode if avoidance_mode != "none" else "workshop_auto",
                    "active_obstacles_count": len(workshop_obs_list),
                    "obstacle_collision_count": int(obs_collision_count),
                    "collision_substeps": total_substeps,
                    "collision_events": total_events,
                    "first_contact_time_s": col_stats["first_contact_time_s"] or ws_stats["workshop_first_contact_time_s"],
                    "max_penetration_mm": max(float(col_stats["max_penetration_mm"]), float(ws_stats["workshop_max_penetration_mm"])),
                    "contact_geom_pairs": sorted(set(col_stats["contact_geom_pairs"]) | set(ws_stats["workshop_contact_geom_pairs"])),
                    "workshop_collision_substeps": int(ws_stats["workshop_collision_substeps"]),
                    "workshop_collision_events": int(ws_stats["workshop_collision_events"]),
                    "workshop_max_penetration_mm": ws_stats["workshop_max_penetration_mm"],
                    "workshop_contact_geom_pairs": ws_stats["workshop_contact_geom_pairs"],
                    "min_obstacle_clearance_m": (
                        round(min_obs_clearance_m, 4) if min_obs_clearance_m < float("inf") else None
                    ),
                    "min_safety_clearance_m": (
                        round(min_safety_clearance_m, 4) if min_safety_clearance_m < float("inf") else None
                    ),
                    "min_arm_fade_clearance_m": (
                        round(min_arm_fade_clearance_m, 4) if min_arm_fade_clearance_m < float("inf") else None
                    ),
                    "contact_stop_ticks": int(contact_stop_ticks),
                    "avoidance_active_ticks": int(avoidance_active_ticks),
                    "infeasible_normal_cmd_count": int(local_avoid.infeasible_normal_cmd_count) if local_avoid is not None else 0,
                }
            )

        events_path: Optional[Path] = None
        if evidence_dir is not None:
            traj_csv = evidence_dir / "trajectory.csv"
            with traj_csv.open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "time_s",
                        "state",
                        "base_x",
                        "base_y",
                        "base_yaw",
                        "left_ik_err_m",
                        "right_ik_err_m",
                        "left_force_n",
                        "right_force_n",
                        "gt_box_x",
                        "gt_box_y",
                        "gt_box_z",
                        "gt_box_tilt_deg",
                        "left_knee_rad",
                        "right_knee_rad",
                        "left_foot_z_m",
                        "right_foot_z_m",
                    ]
                )
                w.writerows(traj_rows)

            events_path = evidence_dir / "events.json"
            payload = {
                "record": asdict(record),
                "final_state": fsm.state.value,
                "offline_checks": offline_checks,
                "perception_records": perception_records,
                "assist_events": [asdict(ev) for ev in gc.assist_events],
                "transition_log": fsm.transition_log,
            }
            events_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        _release_video_writer()

        restart_after_hold = False
        if viewer is not None and viewer.is_running():
            viewer.sync()
            hold_s = float(episode_cfg.hold_at_end_s)
            if hold_s < 0.0:
                print(
                    f"[live_viewer] 全流程已完成（state={fsm.state.value}），按 R / Backspace 重新开始运动，关闭窗口退出...",
                    flush=True,
                )
                while viewer.is_running():
                    if viewer_ctrl is not None and viewer_ctrl.restart_requested:
                        restart_after_hold = True
                        break
                    viewer.sync()
                    time.sleep(0.03)
            elif hold_s > 0.0:
                print(
                    f"[live_viewer] 全流程已完成（state={fsm.state.value}），画面保留 {hold_s:.1f} s（按 R / Backspace 重新开始，可自由旋转查看或提前关闭）...",
                    flush=True,
                )
                hold_start = time.perf_counter()
                while viewer.is_running() and (time.perf_counter() - hold_start) < hold_s:
                    if viewer_ctrl is not None and viewer_ctrl.restart_requested:
                        restart_after_hold = True
                        break
                    viewer.sync()
                    time.sleep(0.03)

        outcome = EpisodeOutcome(
            record=record,
            final_state=fsm.state,
            offline_checks=offline_checks,
            perception_errors_m=perception_errors_m,
            events_path=events_path,
            video_path=video_path,
        )
        return outcome, restart_after_hold

    try:
        if episode_cfg.live_viewer:
            import mujoco.viewer

            viewer_ctrl = _ViewerControl()
            viewer = mujoco.viewer.launch_passive(
                env.model,
                env.data,
                key_callback=viewer_ctrl.on_key,
            )
            with viewer.lock():
                viewer.cam.lookat[:] = [-0.25, -1.75, 0.85]
                viewer.cam.distance = 5.7
                viewer.cam.azimuth = -36.0
                viewer.cam.elevation = -23.0
            viewer.sync()
            print(
                "[live_viewer] 已启动 MuJoCo 3D 交互窗口（鼠标左键旋转、右键平移、滚轮缩放；"
                "快捷键：R / Backspace 重新开始运动，Space / P 暂停/继续，Esc 或关窗退出；左侧 Camera 可切换 head_cam）\n"
                "[path_vis] 地面 3D 路径颜色：青蓝=全局参考路径 | 亮绿/琥珀黄/亮红=局部预测路径(正常/让行/急停) | "
                "品红=局部绕行切点引导 | 淡银白=历史实际轨迹",
                flush=True,
            )

        last_outcome: Optional[EpisodeOutcome] = None
        while True:
            outcome, should_restart = _execute_episode_once()
            if outcome is not None:
                last_outcome = outcome
            if should_restart and viewer is not None and viewer.is_running():
                print("[live_viewer] 正在重置场景与全链路控制器，重新开始运动...", flush=True)
                continue
            break

        assert last_outcome is not None
        return last_outcome
    finally:
        if viewer is not None:
            try:
                viewer.close()
            except Exception:
                pass
        _release_video_writer()
        env.close()
