"""M5：A1 组 Kuavo 搬运周转箱全链路闭环仿真执行器（严格视觉与真值隔离）。"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from control.base_controller import BaseController
from control.dual_arm_ik import DualArmIK
from control import robot_outline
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
from control.pregrasp_check import PreGraspChecker, PreGraspCheckResult
from control.trajectory import DualArmTrajectory, interpolate_pose, quintic_interp
from interfaces import BoxDetection, DualArmTargets, GraspFeedback, StandPose, TrialRecord
from perception.box_detector import (
    BoxDetector,
    MultiFrameBoxFilter,
    compute_head_gaze_for_world_point,
)
from perception.camera_utils import compute_intrinsics_from_fovy, project_world_to_pixel
from perception.lidar_obstacle_tracker import LidarObstacleTracker
from perception.multi_tier_search import (
    InferredBoxLocation,
    MultiTierRackSearcher,
    get_recheck_dist_for_level,
    infer_rack_and_tier_from_detection,
)
from perception.place_checker import PlaceChecker
from planning.global_planner import GlobalGridPlanner
from planning.route_keeper import RouteKeeper
from planning.grasp_points import make_transform, rot_y, rot_z
from planning.stand_planner import check_box_in_target_zone, wrap_angle_rad
from planning.state_machine import PlaceCheckInput, TaskState, TaskStateMachine
from scene.dynamic_pedestrian import DynamicPedestrianController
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
    max_sim_time_s: float = 240.0
    avoidance_mode: str = "none"
    rack_id: Optional[str] = None
    shelf_level: Optional[str] = None
    box_color: Optional[str] = None
    start_id: Optional[str] = None
    goal_id: Optional[str] = None
    randomize_rack: Optional[bool] = None
    randomize_level: Optional[bool] = None
    randomize_color: Optional[bool] = None
    randomize_start: bool = False
    randomize_goal: bool = False
    num_obstacles: Optional[int] = None
    dynamic_pedestrian: bool = False
    dynamic_pedestrian_speed_mps: float = 0.35
    mission: Optional[Any] = None
    decision_board: Optional[Any] = None
    adaptive_grasp: bool = False
    force_check: bool = False
    bins: tuple = ()
    box_size: Optional[Tuple[float, float, float]] = None


_FREEBASE_Q_READY_14 = np.array(
    [
        0.45, 0.16, -0.10, -2.05, 0.0, 0.0, 0.0,
        0.45, -0.16, 0.10, -2.05, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)
_FREEBASE_Q_READY_LOW_14 = np.array(
    [
        0.25, 0.28, 0.0, -0.35, 0.0, 0.0, 0.0,
        0.25, -0.28, 0.0, -0.35, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)
_FREEBASE_Q_READY_HIGH_14 = np.array(
    [
        -0.65, 0.20, 0.0, -2.35, 0.0, 0.0, 0.0,
        -0.65, -0.20, 0.0, -2.35, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)


def _stance_com_bias(detection: BoxDetection, base: StandPose, tier_profile: Dict[str, Any]) -> float:
    """按视觉箱位与机身的实际前向距离计算伸臂时的重心前移量（米，负值为后移），用于补偿步行到位误差。"""
    box_fwd_m = (float(detection.center_world[0]) - base.x) * math.cos(base.yaw) + (
        float(detection.center_world[1]) - base.y
    ) * math.sin(base.yaw)
    lo, hi = tier_profile.get("stance_com_bias_range_m", [0.0, 0.0])
    return float(np.clip(box_fwd_m - float(tier_profile.get("stance_box_dist_ref_m", box_fwd_m)), lo, hi))


def _freebase_ready_q_for_tier(tier: str, tier_profiles: Optional[Dict[str, Dict[str, Any]]] = None) -> np.ndarray:
    """返回指定层高的预备臂姿；若该层配置了 ready_arm_q_left（左臂 7 关节），右臂按左右镜像生成。"""
    lv = str(tier).lower()
    q_cfg = (tier_profiles or {}).get(lv, {}).get("ready_arm_q_left")
    if q_cfg is not None:
        q_l = np.asarray(q_cfg, dtype=np.float64).reshape(7)
        return np.concatenate([q_l, q_l * np.array([1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0])])
    if lv == "low":
        return _FREEBASE_Q_READY_LOW_14
    if lv == "high":
        return _FREEBASE_Q_READY_HIGH_14
    return _FREEBASE_Q_READY_14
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

    # 左上角 RoboCup 配色 3D 路径图例
    leg_overlay = canvas.copy()
    cv2.rectangle(leg_overlay, (10, 10), (242, 78), (18, 24, 32), -1)
    cv2.addWeighted(leg_overlay, 0.74, canvas, 0.26, 0.0, canvas)
    cv2.rectangle(canvas, (10, 10), (242, 78), (72, 88, 108), 1, cv2.LINE_AA)
    # 1. Global Path (RoboCup Royal Blue)
    cv2.line(canvas, (20, 26), (42, 26), (255, 122, 43), 3, cv2.LINE_AA)
    cv2.putText(canvas, "Global Path (Blue)", (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 248), 1, cv2.LINE_AA)
    # 2. Local Optimal Path (RoboCup Gold / Orange / Red)
    cv2.line(canvas, (20, 46), (42, 46), (10, 209, 255), 3, cv2.LINE_AA)
    cv2.putText(canvas, "Local Optimal (Gold/Red)", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 248), 1, cv2.LINE_AA)
    # 3. Ordered Trajectory Fan (Cyan->Mint Safe / Red Blocked)
    cv2.line(canvas, (20, 66), (31, 66), (235, 178, 20), 2, cv2.LINE_AA)
    cv2.line(canvas, (31, 66), (42, 66), (145, 230, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Local Fan (Cyan / Red)", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 248), 1, cv2.LINE_AA)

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
    mission = episode_cfg.mission
    adaptive = episode_cfg.adaptive_grasp
    if (episode_cfg.bins or episode_cfg.box_size is not None) and not adaptive:
        raise ValueError("多箱或变尺寸必须启用实测箱沿")
    if adaptive or episode_cfg.force_check or mission is not None or episode_cfg.decision_board:
        from brain.mission import Mission
        from brain.supervisor import Supervisor, Notifications
        from brain.routing import Routing
        from brain.trace import DecisionTrace
        if episode_cfg.debug_gt or assistance_mode != "none":
            raise ValueError("决策与抓取增强仅支持真实相机和无辅助抓取")
        if episode_cfg.physics_mode != "freebase" and (adaptive or episode_cfg.force_check):
            raise ValueError("指垫测力与自适应抓取须使用 freebase")
        mission = mission or Mission.parse()
        if episode_cfg.goal_id:
            mission = mission.require_station(episode_cfg.goal_id)
        mission.validate({r["id"] for r in scene_cfg["pick_racks"]}, {v["id"] for v in scene_cfg["goal_stations"]})
        ctrl_cfg["planning"]["adaptive_grasp"] = adaptive
        ctrl_cfg["control"]["force_check"] = episode_cfg.force_check
    env = FactoryEnv(xml_path=xml_path, scene_config=scene_cfg, control_config=ctrl_cfg,
                     bins=episode_cfg.bins, force_pads=episode_cfg.force_check, box_size=episode_cfg.box_size)

    evidence_dir = episode_cfg.evidence_dir
    frames_dir = (evidence_dir / "frames") if evidence_dir is not None else None
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        assert frames_dir is not None
        frames_dir.mkdir(parents=True, exist_ok=True)

    git_commit = get_git_commit_short(root)
    version_str = f"{git_commit}|{scene_cfg.get('version_tag', 'v0')}|{ctrl_cfg.get('version_tag', 'v0')}"

    if mission:
        version_str += "|decision"
        original_workbench = dict(scene_cfg["workbench"])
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
            shelf_level=episode_cfg.shelf_level,
            box_color=episode_cfg.box_color,
            start_id=episode_cfg.start_id,
            goal_id=episode_cfg.goal_id,
            randomize_rack=episode_cfg.randomize_rack,
            randomize_level=episode_cfg.randomize_level,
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

        # 严格视觉与真值隔离：正式模式下绝不将 active_rack_pos / active_shelf_level 泄漏给规划器或巡检器
        if episode_cfg.debug_gt:
            active_rack_pos = reset_info.get("active_rack_pos")
            if active_rack_pos is not None:
                scene_cfg.setdefault("rack", {})["position_world"] = list(active_rack_pos)
                scene_cfg["rack"]["facing_yaw_rad"] = (
                    math.pi if reset_info.get("active_approach_side") == "east" else 0.0
                )
        active_goal = reset_info.get("active_goal_station") if mission is None else None
        if active_goal is not None:
            scene_cfg.setdefault("workbench", {})["position_world"] = list(active_goal["position_world"])
            scene_cfg["workbench"]["facing_yaw_rad"] = float(active_goal["facing_yaw_rad"])
            scene_cfg["workbench"]["surface_height_m"] = float(active_goal["surface_height_m"])
            scene_cfg["workbench"]["target_zone_size_m"] = list(active_goal["target_zone_size_m"])
        if mission:
            scene_cfg["blue_box"]["active_color"] = mission.color or "auto"
        elif reset_info.get("active_box_color"):
            scene_cfg.setdefault("blue_box", {})["active_color"] = str(reset_info["active_box_color"])

        init_box_pose = list(reset_info["init_box_pose"])
        home_pose: StandPose = reset_info["home_pose"]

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
        global_planner = GlobalGridPlanner.from_scene_config(scene_cfg)
        route = RouteKeeper(global_planner)
        manual_updates = 0
        rejected_rims = set()
        last_candidate = None
        brain = None
        if mission:
            brain = Supervisor(mission, Routing(scene_cfg, global_planner, home_pose))
            notifications = Notifications(mission)
            trace = DecisionTrace(brain, episode_cfg.decision_board, episode_cfg.force_check)
            detector.target_color = mission.color or "auto"

        def detect_box(**frame):
            if adaptive:
                from perception.rim_detector import detect_rim
                result = detect_rim(detector, scene_cfg, target_color=brain.color or mission.color,
                                    rack_id=brain.rack or mission.rack, shelf_level=brain.tier, **frame)
                if not result.valid:
                    for obj in detector.last_debug_info["candidates"]:
                        key = obj["rack"], obj["tier"], obj["color"]
                        if key not in rejected_rims:
                            rejected_rims.add(key)
                            dims = [round(1000 * x, 1) for x in obj["size_m"]]
                            brain.emit(now_s, "REJECT_SIZE", "箱型超出适配范围",
                                       f"{key[0]} / {key[1]} / {key[2]}  实测 {dims} mm", size_mm=dims)
            else:
                result = detector.detect(**frame)
            if brain and result.valid:
                loc = infer_rack_and_tier_from_detection(result, cur_base, scene_cfg)
                required = brain.rack or mission.rack
                if required and loc.rack_id != required:
                    return replace(result, valid=False)
            return result

        def dispatch(cause):
            # 初检/复核在退架预计位比较，持箱后直接从实时里程计重算。
            nonlocal checker
            start = cur_base
            if fsm.state in (TaskState.PLAN_STAND, TaskState.RECHECK, TaskState.APPROACH_RACK,
                              TaskState.PRE_GRASP, TaskState.GRASP_CLOSE, TaskState.LIFT_BOX):
                stand = fsm.active_rack_stand
                if stand:
                    start = fsm.stand_planner.plan_clear_rack_pose(stand)
            if not brain.allocate(now_s, start, active_corridor_obstacles, cause):
                fsm.trigger_fail_safe(brain.failure, now_s)
                return False
            station = brain.routing.stations[brain.station]
            wb = scene_cfg["workbench"]
            wb.clear()
            wb.update(original_workbench, **station)
            planner = fsm.stand_planner
            planner.wb_pos = list(wb["position_world"])
            planner.wb_stand_dist_m = float(wb.get("stand_dist_m", .48))
            planner.wb_retreat_dist_m = float(wb.get("retreat_dist_m", .25))
            planner.wb_facing_yaw = float(wb["facing_yaw_rad"])
            planner.wb_surface_height_m = float(wb["surface_height_m"])
            planner.wb_target_size_xy = list(wb["target_zone_size_m"])
            fsm.active_wb_stand = planner.plan_workbench_stand()
            env.active_goal_id = brain.station
            measured = dict(scene_cfg["blue_box"], active_color=brain.color)
            if brain.size_mm:
                measured["size_m"] = [mm / 1000. for mm in brain.size_mm]
            checker = PlaceChecker(scene_config=dict(scene_cfg, blue_box=measured), control_config=ctrl_cfg)
            return True

        avoidance_mode = str(episode_cfg.avoidance_mode or "none").lower()
        placed_obstacles: List[Dict[str, Any]] = list(reset_info.get("active_obstacles", []))
        pedestrian_enabled = bool(episode_cfg.dynamic_pedestrian)
        ped_ctrl: Optional[DynamicPedestrianController] = None
        lidar_avoidance_enabled = (
            brain is not None
            or (avoidance_mode in ("static", "dynamic"))
            or (len(placed_obstacles) > 0)
            or pedestrian_enabled
        )
        avoid_cfg = LocalMPPIConfig.from_control_config(ctrl_cfg)
        avoid_static_rects: List[StaticRectObstacle] = []
        clear_rack_goal: Optional[StandPose] = None
        clear_rack_shift: Optional[StandPose] = None
        arm_sweep_checker: Optional[ArmSweepChecker] = None
        local_avoid: Optional[LocalMPPIAvoidance] = None
        lidar_tracker: Optional[LidarObstacleTracker] = None
        lidar_scan_period_s = 1.0 / max(float(scene_cfg.get("head_lidar", {}).get("scan_rate_hz", 10.0)), 1.0)
        last_lidar_scan_s = -1.0
        lidar_scans_count = 0
        lidar_pos_errors_m: List[float] = []
        lidar_detected_dynamic_ticks = 0
        last_lidar_obs_pts_xyz: List[Tuple[float, float, float]] = []
        corridor_obs_x, corridor_obs_y = 10.0, 10.0
        corridor_obs_vx, corridor_obs_vy = 0.0, 0.0
        dyn_transport_started = False
        dyn_return_started = False
        obs_collision_count = 0
        min_obs_clearance_m = float("inf")
        min_safety_clearance_m = float("inf")
        min_arm_fade_clearance_m = float("inf")
        mppi_failsafe_since_s: Optional[float] = None
        contact_stop_ticks = 0
        avoidance_active_ticks = 0
        last_avoid_mode = "PASSTHROUGH"
        stage_global_path_xy: List[Tuple[float, float]] = []
        stage_global_goal_xy: Optional[Tuple[float, float]] = None
        vis_state_key: Optional[TaskState] = None
        last_mppi_decision: Optional[AvoidanceDecision] = None

        # 未知货架 × 上中下三层全自主巡检与头部主动搜索（零真值泄漏）：
        # formal 模式下由 MultiTierRackSearcher 按起点最近优先巡检 4 联货架并扫描三层，发现箱体后再纯视觉推断货架与层高
        rack_searcher = MultiTierRackSearcher(
            scene_config=scene_cfg,
            home_pose=home_pose,
            obs_dist_m=1.18,
            base_z_nom=0.87 if env.is_freebase else 0.85,
        )
        inferred_loc: Optional[InferredBoxLocation] = None
        active_pick_tier: str = "mid"
        perceive_filter = MultiFrameBoxFilter(max_frames=2)
        recheck_filter = MultiFrameBoxFilter(max_frames=2)
        pre_dock_recheck_det: Optional[BoxDetection] = None
        pre_dock_recheck_done: bool = False
        pre_dock_recheck_last_cap_s: float = -1.0

        if episode_cfg.debug_gt:
            _rack_xy_init = list(scene_cfg.get("rack", {}).get("position_world", [1.20, 0.0, 0.0]))
            _rack_yaw_init = float(scene_cfg.get("rack", {}).get("facing_yaw_rad", 0.0))
            rack_obs_pose = StandPose(
                x=float(_rack_xy_init[0]) - 1.18 * math.cos(_rack_yaw_init),
                y=float(_rack_xy_init[1]) - 1.18 * math.sin(_rack_yaw_init),
                yaw=_rack_yaw_init,
            )
        else:
            vp0 = rack_searcher.current_viewpoint()
            assert vp0 is not None
            _rack_xy_init = list(vp0.rack_pos)
            _rack_yaw_init = float(vp0.rack_facing_yaw)
            rack_obs_pose = vp0.stand_pose
            scene_cfg.setdefault("rack", {})["position_world"] = list(_rack_xy_init)
            scene_cfg["rack"]["facing_yaw_rad"] = _rack_yaw_init
            fsm.stand_planner.update_active_rack(_rack_xy_init, _rack_yaw_init)

        _dist_home_to_obs = math.hypot(home_pose.x - rack_obs_pose.x, home_pose.y - rack_obs_pose.y)
        _yaw_home_to_obs = abs(wrap_angle_rad(home_pose.yaw - rack_obs_pose.yaw))
        pre_perceive_active: bool = (_dist_home_to_obs > 0.48) or (_yaw_home_to_obs > math.radians(30.0))
        pre_perceive_wps: List[StandPose] = (
            route.plan(home_pose, rack_obs_pose, 0.0, carrying=False) if pre_perceive_active else []
        )
        pre_perceive_wp_idx: int = 0
        pre_perceive_start_s: float = 0.0

        stall_anchor: Tuple[StandPose, float, int] = (home_pose, 0.0, 0)
        pp_stall_count = 0
        pp_observe_here = False

        def _is_stalled(base: StandPose, t_s: float) -> bool:
            """行走阶段 5 s 内位移不足 0.20 m 视为停滞（如通道比机身窄），需要换路；停下等行人不算。每次触发后重新计时。"""
            nonlocal stall_anchor
            waited = contact_stop_ticks != stall_anchor[2]
            if waited or math.hypot(base.x - stall_anchor[0].x, base.y - stall_anchor[0].y) > 0.20:
                stall_anchor = (base, t_s, contact_stop_ticks)
            elif t_s - stall_anchor[1] >= 5.0:
                stall_anchor = (base, t_s, contact_stop_ticks)
                return True
            return False

        def _go_to_current_viewpoint(base: StandPose, t_s: float) -> None:
            """把巡检目标切换到搜索器当前观察点，并重新规划先导路径。"""
            nonlocal _rack_xy_init, _rack_yaw_init, rack_obs_pose, pre_perceive_wps, pre_perceive_wp_idx
            nonlocal pre_perceive_active, last_waypoint
            vp_next = rack_searcher.current_viewpoint()
            assert vp_next is not None
            _rack_xy_init = list(vp_next.rack_pos)
            _rack_yaw_init = float(vp_next.rack_facing_yaw)
            rack_obs_pose = vp_next.stand_pose
            pre_perceive_wps = route.plan(
                base,
                rack_obs_pose,
                t_s,
                carrying=False,
                obstacles=active_corridor_obstacles,
            )
            pre_perceive_wp_idx = 0
            pre_perceive_active = True
            last_waypoint = None

        def _can_advance_waypoint(wps: List[StandPose], idx: int, base: StandPose, carrying: bool) -> bool:
            """中间路点能否提前切向下一段：接近路点后，还要求切过去的直线不会蹭到货架端头。"""
            if idx >= len(wps) - 1:
                return False
            d = math.hypot(base.x - wps[idx].x, base.y - wps[idx].y)
            return d <= 0.18 or (
                d <= 0.36 and global_planner.is_rack_clear((base.x, base.y), (wps[idx + 1].x, wps[idx + 1].y), carrying)
            )

        def _raise_stage(stand: StandPose, rack_xy: Sequence[float], yaw: float) -> StandPose:
            """抬臂点：与抓取站位左右对齐、在货架前缘外 0.66 m 处，手臂在这里抬起碰不到货架。"""
            fx, fy = math.cos(yaw), math.sin(yaw)
            gap = (float(rack_xy[0]) - stand.x) * fx + (float(rack_xy[1]) - stand.y) * fy - 0.20
            back = max(0.0, 0.66 - gap)
            return StandPose(x=stand.x - back * fx, y=stand.y - back * fy, yaw=stand.yaw)

        def _way_to_side(found: BoxDetection, rack_xy: Sequence[float], yaw: float, base: StandPose) -> float:
            """从货架某一侧去抓要走多远；那一侧站不下、手臂抬不开或走不到时为无穷大。"""
            still = [o for o in active_corridor_obstacles if not o.is_dynamic]
            fsm.stand_planner.update_active_rack(rack_xy, yaw)
            stands = fsm.stand_planner.plan_rack_stand_candidates(replace(found, yaw_world=yaw))
            fsm.stand_planner.update_active_rack(_rack_xy_init, _rack_yaw_init)
            spot = _front_spot(rack_xy, yaw, still)
            if not stands or spot is None:
                return math.inf
            stage = _raise_stage(stands[0], rack_xy, yaw)
            if robot_outline.nearest_gap(stage, still, robot_outline.RAISED) < robot_outline.HARD_CLEARANCE_M:
                return math.inf
            legs = route.find(base, stage, carrying=False, obstacles=still)
            pts = [base, *(legs or [])]
            return math.inf if legs is None else sum(math.hypot(q.x - p.x, q.y - p.y) for p, q in zip(pts[:-1], pts[1:]))

        def _leave_rack_target(tgt: StandPose) -> StandPose:
            """抱箱离架的落点：先只直着后退，原定终点被占就退到来时抬臂的地方（来时已确认站得下）。

            箱体收到胸前以后才允许横移：端着箱体在货架边横移又慢又容易蹭立柱。
            """
            nonlocal clear_rack_goal
            if clear_rack_shift is not None:
                return clear_rack_shift
            if clear_rack_goal is None:
                clear_rack_goal = tgt
            if clear_rack_goal == tgt and fsm.active_rack_stand is not None:
                still = [o for o in active_corridor_obstacles if not o.is_dynamic]
                if robot_outline.nearest_gap(tgt, still, robot_outline.CARRYING) < robot_outline.HARD_CLEARANCE_M:
                    clear_rack_goal = _raise_stage(fsm.active_rack_stand, _rack_xy_init, _rack_yaw_init)
            return clear_rack_goal

        def _front_spot(rack_xy: Sequence[float], yaw: float, still: Sequence[CircleObstacle]) -> Optional[StandPose]:
            """货架某一侧正前方能站得下的观察位：优先 1.18 m，被障碍占了就站近一点或偏一点；都不行返回 None。"""
            fx, fy = math.cos(yaw), math.sin(yaw)
            best: Optional[StandPose] = None
            best_gap = robot_outline.HARD_CLEARANCE_M
            for back, left in ((1.18, 0.0), (0.92, 0.0), (0.86, 0.0), (0.88, 0.28), (0.88, -0.28), (0.86, 0.36), (0.86, -0.36)):
                x = float(rack_xy[0]) - back * fx - left * fy
                y = float(rack_xy[1]) - back * fy + left * fx
                spot = StandPose(x=x, y=y, yaw=math.atan2(float(rack_xy[1]) - y, float(rack_xy[0]) - x))
                gap = robot_outline.nearest_gap(spot, still, robot_outline.EMPTY)
                if gap >= 0.10:
                    return spot
                if gap >= best_gap:
                    best, best_gap = spot, gap
            return best

        if lidar_avoidance_enabled:
            wb_pos_cfg = scene_cfg.get("workbench", {}).get("position_world", [-1.60, -3.80, 0.0])
            avoid_static_rects = [*global_planner.rack_rects, *global_planner.workbench_rects]
            local_avoid = LocalMPPIAvoidance(config=avoid_cfg, static_rects=avoid_static_rects)
            local_avoid.reset()
            if env.is_freebase:
                arm_sweep_checker = ArmSweepChecker(
                    model=env.model,
                    left_arm_joints=left_joints,
                    right_arm_joints=right_joints,
                    arm_geom_names=tuple(left_palm_geoms) + tuple(right_palm_geoms),
                    base_freejoint_name=str(rm_cfg.get("base_freejoint", "base_freejoint")),
                )
            lidar_tracker = LidarObstacleTracker.from_scene_config(scene_cfg)
            lidar_tracker.reset()
            if avoidance_mode in ("static", "dynamic"):
                # 沿实际退架点 (0.37, 0) 到工作台前走廊中段自动定位演示障碍柱，兼容长短场景布局
                wb_x, wb_y = float(wb_pos_cfg[0]), float(wb_pos_cfg[1])
                mid_x = 0.55 * 0.37 + 0.45 * wb_x
                mid_y = 0.45 * (wb_y + 0.52)
                if avoidance_mode == "static":
                    corridor_obs_x, corridor_obs_y = mid_x, mid_y
                    env.set_corridor_obstacle_pose(corridor_obs_x, corridor_obs_y, 0.0)
                else:
                    corridor_obs_x, corridor_obs_y = mid_x - 1.15, mid_y
                    env.set_corridor_obstacle_pose(corridor_obs_x, corridor_obs_y, 0.0)
            else:
                env.hide_corridor_obstacle()
            if pedestrian_enabled:
                ped_ctrl = DynamicPedestrianController(
                    scene_config=scene_cfg,
                    static_obstacles=placed_obstacles,
                    robot_home_pose=home_pose,
                    seed=int(episode_cfg.seed),
                    speed_mps=float(episode_cfg.dynamic_pedestrian_speed_mps),
                )
                ped_st0 = ped_ctrl.get_state()
                env.set_pedestrian_pose(ped_st0.x, ped_st0.y, ped_st0.yaw, 0.0)
            else:
                env.hide_pedestrian()
        else:
            env.hide_corridor_obstacle()
            env.hide_pedestrian()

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
        transport_speeds_100hz: List[float] = []
        transport_yaws_rad: List[float] = []
        return_yaws_rad: List[float] = []
        foot_force_samples: List[float] = []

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

        pre_grasp_checks: List[Dict[str, Any]] = []
        lift_end_ik_error_m: Optional[float] = None
        arm_rack_contact_max_n: Dict[str, float] = {}
        body_contact_max_n: Dict[str, Dict[str, float]] = {}
        last_ik_q_left: Optional[np.ndarray] = None
        last_ik_q_right: Optional[np.ndarray] = None
        fb_approach_phase: str = "idle"
        fb_raise_start_s: float = 0.0
        fb_raise_q_start: Optional[np.ndarray] = None
        fb_retreat_raise_active: bool = False
        fb_retreat_raise_start_s: float = 0.0
        fb_retreat_overlap_ticks: int = 0
        fb_retreat_q_start: Optional[np.ndarray] = None
        fb_release_clear_since_s: Optional[float] = None
        fb_release_lifted: bool = False
        fb_arm_fade_active: bool = False
        fb_arm_fade_start_s: float = 0.0
        fb_arm_fade_q_start: Optional[np.ndarray] = None
        fb_arm_fade_reposition_pose: Optional[StandPose] = None
        fb_arm_fade_reposition_wait_only: bool = False

        # 三层自适应抓取与下层 500 Hz 真物理下蹲状态变量
        fb_squat_depth_cmd: Optional[float] = None
        fb_squat_extra_load_kg: float = 0.0
        fb_squat_com_bias_m: float = 0.0
        fb_reach_bias_m: float = 0.0
        fb_used_squat: bool = False
        fb_max_squat_depth_m: float = 0.0
        # 抓取：settle（站稳）-> squat_down（该层要蹲才有）-> reach（先在箱前张开，再伸到箱体两侧）
        fb_grasp_phase: str = "idle"
        fb_grasp_start_s: float = 0.0
        fb_waypoint_active: bool = False
        # 离架：pull_in（收到身前）-> stand_up（蹲着才有）-> walk_back（后退）-> tuck（放到搬运位）-> done
        fb_clear_phase: str = "idle"
        fb_clear_start_s: float = 0.0
        fb_clear_dur_s: float = 1.0
        fb_clear_l0: Optional[np.ndarray] = None
        fb_clear_r0: Optional[np.ndarray] = None
        fb_clear_l1: Optional[np.ndarray] = None
        fb_clear_r1: Optional[np.ndarray] = None

        max_ticks = int(episode_cfg.max_sim_time_s / dt_s)
        assert env.model is not None and env.data is not None

        step_wall_dt = dt_s / max(0.1, float(episode_cfg.realtime_scale))
        next_wall_s = time.perf_counter()

        if env.is_freebase:
            pre_grasp_check_cfg = control_config["planning"]["pre_grasp_check"]
            leg_qpos_adrs = env._left_leg_qpos_adrs + env._right_leg_qpos_adrs
            rack_checker = PreGraspChecker(env.model, ik, env._base_free_qpos_adr, leg_qpos_adrs, **pre_grasp_check_cfg)

            def _check_pre_grasp(targets: List[DualArmTargets]) -> PreGraspCheckResult:
                """伸手前预演整个抓取过程，检查全身与货架的间隙。"""
                assert fsm.latest_detection is not None
                prof = fsm.grasp_generator.tier_profiles[active_pick_tier]
                res = rack_checker.evaluate(
                    env.data,
                    targets,
                    last_ik_q_left,
                    last_ik_q_right,
                    com_shift_fwd_m=_stance_com_bias(fsm.latest_detection, cur_base, prof),
                    squat_depth_m=float(prof["squat_depth_m"]),
                )
                pre_grasp_checks.append(
                    {
                        "ok": res.ok,
                        "clearance_mm": round(1000.0 * res.clearance_m, 1),
                        "ik_error_mm": round(1000.0 * res.ik_error_m, 1),
                        "reason": res.reason,
                    }
                )
                return res

            fsm.pre_grasp_check = _check_pre_grasp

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

            # 1. 头部主动注视偏航与俯仰角设置（多货架三层主动巡检 + 基于目标3D位置的精准注视）
            target_yaw = 0.0
            target_pitch = perceive_pitch
            if fsm.state == TaskState.PERCEIVE_BOX and not pre_perceive_active and not episode_cfg.debug_gt:
                target_yaw, target_pitch = rack_searcher.current_gaze()
            elif fsm.state in (TaskState.APPROACH_RACK, TaskState.RECHECK) and fsm.latest_detection is not None and not episode_cfg.debug_gt:
                target_yaw, target_pitch = compute_head_gaze_for_world_point(
                    base_x=cur_base.x,
                    base_y=cur_base.y,
                    base_yaw=cur_base.yaw,
                    base_z=base_h_m,
                    target_world=fsm.latest_detection.center_world,
                )
            elif fsm.state == TaskState.APPROACH_RACK and cmd.base_target is not None:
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
                env.set_head_ctrl(yaw=target_yaw, pitch=target_pitch)

            # 1b. 仿真世界物理障碍运动更新 + 实机 Kuavo 4 Pro 头部 Livox Mid-360 10 Hz 激光雷达纯感知避障
            active_corridor_obstacles: List[CircleObstacle] = []
            force_lidar_refresh = False
            if avoidance_mode == "static":
                corridor_obs_vx, corridor_obs_vy = 0.0, 0.0
                env.set_corridor_obstacle_pose(corridor_obs_x, corridor_obs_y, 0.0)
            elif avoidance_mode == "dynamic":
                wb_pos_dyn = scene_cfg.get("workbench", {}).get("position_world", [-1.60, -3.80, 0.0])
                # 在转运初段通道 (y≈-0.65) 与返程中段横穿，保证与机器人实际通过时序交汇并触发 1.2s CONTACT_STOP
                dyn_cross_y = max(-0.68, 0.25 * (float(wb_pos_dyn[1]) + 0.52))
                dyn_cross_x = 0.72 * 0.37 + 0.28 * float(wb_pos_dyn[0])
                if fsm.state == TaskState.TRANSPORT and not dyn_transport_started:
                    dyn_transport_started = True
                    corridor_obs_x, corridor_obs_y = dyn_cross_x - 1.25, dyn_cross_y
                    if lidar_tracker is not None:
                        lidar_tracker.reset()
                    force_lidar_refresh = True
                if fsm.state == TaskState.RETURN_HOME and not dyn_return_started:
                    dyn_return_started = True
                    corridor_obs_x, corridor_obs_y = dyn_cross_x + 0.85, dyn_cross_y - 0.80
                    if lidar_tracker is not None:
                        lidar_tracker.reset()
                    force_lidar_refresh = True

                if dyn_return_started:
                    if corridor_obs_x > dyn_cross_x - 1.35:
                        corridor_obs_vx = -0.28
                        corridor_obs_x = max(dyn_cross_x - 1.35, corridor_obs_x + corridor_obs_vx * dt_s)
                    else:
                        corridor_obs_vx = 0.0
                elif dyn_transport_started:
                    if corridor_obs_x < dyn_cross_x + 0.95:
                        corridor_obs_vx = 0.28
                        corridor_obs_x = min(dyn_cross_x + 0.95, corridor_obs_x + corridor_obs_vx * dt_s)
                    else:
                        corridor_obs_vx = 0.0
                else:
                    corridor_obs_vx = 0.0
                corridor_obs_vy = 0.0
                env.set_corridor_obstacle_pose(corridor_obs_x, corridor_obs_y, 0.0)

            if ped_ctrl is not None:
                robot_stationary_work = fsm.state in (
                    TaskState.PRE_GRASP,
                    TaskState.GRASP_CLOSE,
                    TaskState.LIFT_BOX,
                    TaskState.RECHECK,
                    TaskState.ALIGN_PLACE,
                    TaskState.LOWER_BOX,
                    TaskState.VERIFY_RESULT,
                ) or (fsm.state == TaskState.PERCEIVE_BOX and not pre_perceive_active)
                ped_st = ped_ctrl.step(
                    dt_s=dt_s,
                    sim_time_s=now_s,
                    robot_pose=cur_base,
                    robot_is_stationary_work=robot_stationary_work,
                )
                env.set_pedestrian_pose(ped_st.x, ped_st.y, ped_st.yaw, 0.0)

            if lidar_avoidance_enabled and lidar_tracker is not None:
                carrying_for_lidar = bool(fsm.carrying_box)
                if force_lidar_refresh or last_lidar_scan_s < 0.0 or (now_s - last_lidar_scan_s) >= (lidar_scan_period_s - 1e-6):
                    lidar_scan = env.get_head_lidar_scan(add_noise=True)
                    lidar_res = lidar_tracker.update(
                        points_world=lidar_scan["points_world"],
                        lidar_origin_world=lidar_scan["origin_world"],
                        robot_pose=cur_base,
                        sim_time_s=now_s,
                        carrying=carrying_for_lidar,
                    )
                    last_lidar_scan_s = now_s
                    lidar_scans_count += 1
                    obs_pts_arr = lidar_res.obstacle_points_world
                    last_lidar_obs_pts_xyz = (
                        [(float(p[0]), float(p[1]), float(p[2])) for p in obs_pts_arr] if len(obs_pts_arr) > 0 else []
                    )
                # 仅将激光雷达聚类与多帧跟踪感知出的障碍列表送入局部避障（绝不回传仿真障碍真值）
                active_corridor_obstacles = lidar_tracker.predict_obstacles(now_s)
                if active_corridor_obstacles and (
                    fsm.state in (TaskState.TRANSPORT, TaskState.RETURN_HOME, TaskState.APPROACH_RACK)
                    or (fsm.state == TaskState.PERCEIVE_BOX and pre_perceive_active)
                ):
                    if any(o.is_dynamic for o in active_corridor_obstacles):
                        lidar_detected_dynamic_ticks += 1
                    # 离线统计雷达障碍定位误差（仅用于评测报表）
                    if avoidance_mode in ("static", "dynamic"):
                        nearest_err = min(
                            math.hypot(o.x - corridor_obs_x, o.y - corridor_obs_y) for o in active_corridor_obstacles
                        )
                        lidar_pos_errors_m.append(float(nearest_err))
                    elif placed_obstacles:
                        for det_o in active_corridor_obstacles:
                            nearest_err = min(
                                math.hypot(det_o.x - float(p["pos"][0]), det_o.y - float(p["pos"][1]))
                                for p in placed_obstacles
                            )
                            if nearest_err < 0.8:
                                lidar_pos_errors_m.append(float(nearest_err))

            if lidar_avoidance_enabled and env.has_any_obstacle_collision(latched=True):
                obs_collision_count += 1

            if brain is not None and fsm.state != TaskState.FAIL_SAFE:
                if fsm.state == TaskState.TRANSPORT:
                    brain.progress.update(cur_base)
                changes = list(notifications.poll(now_s, brain.station, brain.progress.value))
                if episode_cfg.decision_board:
                    changes.extend((sid, free, "现场工位通知")
                                   for sid, free in episode_cfg.decision_board.take_updates())
                changed = False
                for sid, free, source in changes:
                    accepted = brain.receive(now_s, sid, free, source)
                    if accepted and source == "现场工位通知":
                        manual_updates += 1
                    changed |= accepted
                if changed and brain.station:
                    previous = brain.station
                    if dispatch("工位状态更新") and fsm.state == TaskState.TRANSPORT and brain.station != previous:
                        # 不能只更新看板。替换执行中的路点和最终靠台目标，保持双臂持箱状态。
                        fsm.waypoints = route.plan(cur_base, fsm.active_wb_stand, now_s, carrying=True,
                                                   obstacles=active_corridor_obstacles, pre_dock_dist_m=0.65)
                        fsm.waypoint_idx = 0
                        if not route.blocked:
                            brain.progress.rebase(cur_base, fsm.waypoints)
                        last_waypoint = vis_state_key = None
                        stall_anchor = (cur_base, now_s, contact_stop_ticks)
                        stage_global_path_xy = [(cur_base.x, cur_base.y)] + [(p.x, p.y) for p in fsm.waypoints]
                        stage_global_goal_xy = stage_global_path_xy[-1]
                        brain.emit(now_s, "REPLAN", "重新规划持箱路径", f"从当前位置前往 {brain.station}",
                                   path=stage_global_path_xy, station=brain.station, previous=previous,
                                   progress=round(brain.progress.value, 4), loaded=bool(fsm.carrying_box))
                    cmd = fsm.get_command()

            # 2. 底座非阻塞控制与状态反馈
            fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
            fb_approach_arm_cmd: Optional[np.ndarray] = None
            last_mppi_decision = None
            planar_vx_body, planar_vy_body, planar_wz = 0.0, 0.0, 0.0

            # 2a. 随机起点先导接近/多货架巡检（PRE-PERCEIVE）及 TRANSPORT/RETURN_HOME 中间路点顺滑切换与激光雷达全局 A* 重规划
            if fsm.state == TaskState.PERCEIVE_BOX and pre_perceive_active:
                if (now_s - pre_perceive_start_s) <= 130.0:
                    fsm.state_enter_time_s = now_s
                if bool(rstate["collision_detected"]):
                    fsm.trigger_fail_safe("随机起点先导接近料架途中发生碰撞", now_s)
                elif pre_perceive_wps:
                    # 若当前观察点被激光雷达新发现的随机障碍物占据，自动改选架前更近且无碰撞的观察点并重规划
                    if (
                        lidar_avoidance_enabled
                        and active_corridor_obstacles
                        and not rack_searcher.is_scanning()
                        and robot_outline.nearest_gap(
                            rack_obs_pose, [o for o in active_corridor_obstacles if not o.is_dynamic], robot_outline.EMPTY
                        )
                        < robot_outline.HARD_CLEARANCE_M
                    ):
                        new_obs_pose = _front_spot(
                            _rack_xy_init, _rack_yaw_init, [o for o in active_corridor_obstacles if not o.is_dynamic]
                        )
                        vp_now = rack_searcher.current_viewpoint()
                        if new_obs_pose is None:
                            # 这一侧没有站得下的观察位：换到货架另一侧，另一侧也看过了就先去别的货架
                            if vp_now is not None and (
                                rack_searcher.view_from_other_side(vp_now.rack_id, _rack_yaw_init)
                                or rack_searcher.give_way(_rack_yaw_init)
                            ):
                                pp_stall_count = 0
                                _go_to_current_viewpoint(cur_base, now_s)
                        elif math.hypot(new_obs_pose.x - rack_obs_pose.x, new_obs_pose.y - rack_obs_pose.y) > 0.08:
                            rack_obs_pose = new_obs_pose
                            if not episode_cfg.debug_gt:
                                rack_searcher.update_current_stand_pose(new_obs_pose)
                            pre_perceive_wps = route.plan(
                                cur_base,
                                rack_obs_pose,
                                now_s,
                                carrying=False,
                                obstacles=active_corridor_obstacles,
                            )
                            pre_perceive_wp_idx = 0
                            last_waypoint = None
                    pp_far = math.hypot(cur_base.x - rack_obs_pose.x, cur_base.y - rack_obs_pose.y) > 0.65
                    pp_stalled = lidar_avoidance_enabled and _is_stalled(cur_base, now_s)
                    if pp_stalled and not pp_far and env.is_freebase and not episode_cfg.debug_gt:
                        # 离观察点只差半米却被障碍卡住：只要转头能看到货架，就在原地观察，不再硬挤过去
                        bearing = math.atan2(_rack_xy_init[1] - cur_base.y, _rack_xy_init[0] - cur_base.x)
                        if abs(wrap_angle_rad(bearing - cur_base.yaw)) < 0.9:
                            rack_searcher.update_current_stand_pose(cur_base)
                            pp_observe_here = True
                    if pp_stalled and pp_far and not route.blocked:
                        pp_stall_count += 1
                    # 没有路、或有路却连续两次走不动：先去看其他货架，稍后再回来
                    if (pp_stall_count >= 2 and pp_far) or route.should_give_up(now_s):
                        if (not episode_cfg.debug_gt) and rack_searcher.give_way(_rack_yaw_init):
                            pp_stall_count = 0
                            _go_to_current_viewpoint(cur_base, now_s)
                        elif route.should_give_up(now_s):
                            fsm.trigger_fail_safe("没有可通行的路线到达观察点", now_s)
                    cur_pp_wp = pre_perceive_wps[pre_perceive_wp_idx]
                    if route.retry_due(now_s) or (
                        lidar_avoidance_enabled
                        and avoidance_mode != "dynamic"
                        and active_corridor_obstacles
                        and (now_s - route.last_plan_s) >= 2.20
                        and pp_far
                        and (
                            pp_stalled
                            or global_planner.is_segment_blocked(
                                (cur_base.x, cur_base.y),
                                (cur_pp_wp.x, cur_pp_wp.y),
                                carrying=False,
                                lidar_obstacles=active_corridor_obstacles,
                            )
                        )
                    ):
                        pre_perceive_wps = route.plan(
                            cur_base,
                            rack_obs_pose,
                            now_s,
                            carrying=False,
                            obstacles=active_corridor_obstacles,
                        )
                        pre_perceive_wp_idx = 0
                        last_waypoint = None
                    while _can_advance_waypoint(pre_perceive_wps, pre_perceive_wp_idx, cur_base, carrying=False):
                        pre_perceive_wp_idx += 1
                        last_waypoint = None
                    stage_global_path_xy = [(float(cur_base.x), float(cur_base.y))] + [
                        (float(wp.x), float(wp.y)) for wp in pre_perceive_wps[pre_perceive_wp_idx:]
                    ]
                    stage_global_goal_xy = (float(rack_obs_pose.x), float(rack_obs_pose.y))
                    vis_state_key = fsm.state
            elif fsm.state in (TaskState.TRANSPORT, TaskState.RETURN_HOME) and fsm.waypoints and not (
                env.is_freebase
                and fsm.state == TaskState.RETURN_HOME
                and (fb_arm_fade_active or fb_arm_fade_reposition_pose is not None)
            ):
                advanced_wp = False
                while _can_advance_waypoint(
                    fsm.waypoints, fsm.waypoint_idx, cur_base, carrying=fsm.state == TaskState.TRANSPORT
                ):
                    fsm.waypoint_idx += 1
                    last_waypoint = None
                    advanced_wp = True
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
                                pre_gap = local_avoid.current_safety_clearance(
                                    wp_pre, static_tr_obs, carrying=True, arm_raised=True
                                )
                                if pre_gap < 0.08:
                                    pre_blocked = True
                        wb_cfg_now = scene_cfg.get("workbench", {})
                        wb_pos_now = wb_cfg_now.get("position_world", [-1.60, -3.80, 0.0])
                        wb_yaw_now = float(wb_cfg_now.get("facing_yaw_rad", -0.5 * math.pi))
                        d_cur_fin = math.hypot(cur_base.x - wp_fin.x, cur_base.y - wp_fin.y)
                        d_cur_pre = math.hypot(cur_base.x - wp_pre.x, cur_base.y - wp_pre.y)
                        d_pre_fin = math.hypot(wp_pre.x - wp_fin.x, wp_pre.y - wp_fin.y)
                        wb_front_proj = (
                            (float(wb_pos_now[0]) - cur_base.x) * math.cos(wb_yaw_now)
                            + (float(wb_pos_now[1]) - cur_base.y) * math.sin(wb_yaw_now)
                        )
                        already_past_pre = (
                            (d_cur_fin < max(d_pre_fin + 0.20, 1.15))
                            and (wb_front_proj > 0.35)
                            and (d_cur_fin < d_cur_pre + 0.15)
                        )
                        if pre_blocked or already_past_pre:
                            fsm.waypoint_idx += 1
                            last_waypoint = None
                            advanced_wp = True
                if advanced_wp:
                    cmd = fsm.get_command()
                    rem_wps = list(fsm.waypoints[fsm.waypoint_idx :])
                    stage_global_path_xy = [(float(cur_base.x), float(cur_base.y))] + [
                        (float(wp.x), float(wp.y)) for wp in rem_wps
                    ]
                    stage_global_goal_xy = (float(rem_wps[-1].x), float(rem_wps[-1].y))

                # 全局 A* 与局部 MPPI 防乒乓：当 MPPI 正在顺畅绕行时放宽重规划间隔（7.0 s），避免每 2.2 s 反复重置 MPPI 已锁定的绕行侧
                replan_cooldown_s = 7.0 if last_avoid_mode in ("MPPI_DETOUR", "MPPI_CLEAR") else 2.20
                if route.should_give_up(now_s):
                    fsm.trigger_fail_safe(f"没有可通行的路线完成 {fsm.state.value}", now_s)
                elif route.retry_due(now_s) or (
                    lidar_avoidance_enabled
                    and avoidance_mode != "dynamic"
                    and active_corridor_obstacles
                    and cmd.base_target is not None
                    and (now_s - route.last_plan_s) >= replan_cooldown_s
                    and math.hypot(cur_base.x - fsm.waypoints[-1].x, cur_base.y - fsm.waypoints[-1].y) > 0.70
                ):
                    carry_replan = fsm.state == TaskState.TRANSPORT
                    if route.blocked or _is_stalled(cur_base, now_s) or global_planner.is_segment_blocked(
                        (cur_base.x, cur_base.y),
                        (cmd.base_target.x, cmd.base_target.y),
                        carrying=carry_replan,
                        lidar_obstacles=active_corridor_obstacles,
                    ):
                        fsm.waypoints = route.plan(
                            cur_base,
                            fsm.waypoints[-1],
                            now_s,
                            carrying=carry_replan,
                            obstacles=active_corridor_obstacles,
                            pre_dock_dist_m=(0.65 if carry_replan else 0.0),
                        )
                        if brain and carry_replan and not route.blocked:
                            brain.progress.rebase(cur_base, fsm.waypoints)
                        fsm.waypoint_idx = 0
                        last_waypoint = None
                        cmd = fsm.get_command()
                        stage_global_path_xy = [(float(cur_base.x), float(cur_base.y))] + [
                            (float(wp.x), float(wp.y)) for wp in fsm.waypoints
                        ]
                        stage_global_goal_xy = (float(fsm.waypoints[-1].x), float(fsm.waypoints[-1].y))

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
            wait_in_retreat = False
            hold_for_route = route.blocked and (
                fsm.state in (TaskState.TRANSPORT, TaskState.RETURN_HOME)
                or (fsm.state == TaskState.PERCEIVE_BOX and pre_perceive_active)
            )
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
                if fsm.state == TaskState.PERCEIVE_BOX and pre_perceive_active and pre_perceive_wps:
                    pp_tgt = pre_perceive_wps[pre_perceive_wp_idx]
                    pp_is_mid = pre_perceive_wp_idx < len(pre_perceive_wps) - 1
                    pp_pos_tol = route.corner_tolerance_m(pre_perceive_wps[pre_perceive_wp_idx], pre_perceive_wps[pre_perceive_wp_idx + 1], cur_base, False) if pp_is_mid else 0.14
                    pp_yaw_tol = 1.50 if pp_is_mid else 0.15
                    pp_settle = 0.05 if pp_is_mid else 0.35
                    if last_waypoint is None or (
                        math.hypot(last_waypoint.x - pp_tgt.x, last_waypoint.y - pp_tgt.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - pp_tgt.yaw)) > 1e-4
                    ):
                        freebase_nav.set_target(
                            pp_tgt,
                            carrying=False,
                            arm_raised=False,
                            pos_tol_m=pp_pos_tol,
                            yaw_tol_rad=pp_yaw_tol,
                            back_only=False,
                            settle_hold_s=pp_settle,
                            smart_return=False,
                        )
                        last_waypoint = pp_tgt
                    used_mppi_pp = False
                    if local_avoid is not None and active_corridor_obstacles:
                        dec_pp = local_avoid.compute_avoidance_cmd(
                            pose=cur_base,
                            target=pp_tgt,
                            obstacles=active_corridor_obstacles,
                            sim_time_s=now_s,
                            carrying=False,
                            tick_index=tick,
                            body_vx=body_vx_now,
                            body_vy=body_vy_now,
                            body_wz=freebase_nav._wz_lp,
                            arm_raised=False,
                            is_final_waypoint=(not pp_is_mid),
                        )
                        min_obs_clearance_m = min(min_obs_clearance_m, float(dec_pp.min_clearance_m))
                        min_safety_clearance_m = min(min_safety_clearance_m, float(dec_pp.safety_clearance_m))
                        last_mppi_decision = dec_pp
                        if dec_pp.active:
                            used_mppi_pp = True
                            avoidance_active_ticks += 1
                            if dec_pp.mode == "CONTACT_STOP":
                                contact_stop_ticks += 1
                            if dec_pp.mode == "FAIL_SAFE":
                                if mppi_failsafe_since_s is None:
                                    mppi_failsafe_since_s = now_s
                                elif (
                                    avoidance_mode != "dynamic"
                                    and (now_s - mppi_failsafe_since_s) >= 0.50
                                    and (now_s - route.last_plan_s) >= 0.80
                                ):
                                    pre_perceive_wps = route.plan(
                                        cur_base,
                                        rack_obs_pose,
                                        now_s,
                                        carrying=False,
                                        obstacles=active_corridor_obstacles,
                                    )
                                    pre_perceive_wp_idx = 0
                                    last_waypoint = None
                                elif (now_s - mppi_failsafe_since_s) >= 1.5:
                                    fsm.trigger_fail_safe("局部避障持续无安全可行解（MPPI FAIL_SAFE）", now_s)
                            else:
                                mppi_failsafe_since_s = None
                            if dec_pp.mode != last_avoid_mode:
                                print(
                                    f"[local_avoidance t={now_s:5.2f}s PRE_PERCEIVE] mode={dec_pp.mode} "
                                    f"gap={dec_pp.min_clearance_m:.2f}m safe={dec_pp.safety_clearance_m:.2f}m "
                                    f"feas={dec_pp.feasible_count} prim={dec_pp.used_primitive}",
                                    flush=True,
                                )
                                last_avoid_mode = dec_pp.mode
                            fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.filter_external_velocity_cmd(
                                v_des=dec_pp.v_des,
                                vy_des=dec_pp.vy_des,
                                wz_raw=dec_pp.wz_des,
                                current_pose=cur_base,
                                sim_time_s=now_s,
                                body_vx_mps=body_vx_now,
                                body_vy_mps=body_vy_now,
                                force_stop=dec_pp.force_stop,
                                base_tilt_deg=base_tilt_deg,
                            )
                        else:
                            mppi_failsafe_since_s = None
                            last_avoid_mode = "PASSTHROUGH"
                    if not used_mppi_pp:
                        fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                            cur_base,
                            now_s,
                            body_vx_mps=body_vx_now,
                            body_vy_mps=body_vy_now,
                            base_tilt_deg=base_tilt_deg,
                        )
                    pp_st = freebase_nav.get_status(cur_base, now_s - pre_perceive_start_s)
                    if pp_observe_here or ((not pp_is_mid) and pp_st.reached):
                        pp_observe_here = False
                        pre_perceive_active = False
                        perceive_settled_since = None
                        fsm.state_enter_time_s = now_s
                        last_waypoint = None
                        freebase_nav.stop(current_pose=cur_base)
                        fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                        stage_global_path_xy = []
                        stage_global_goal_xy = None
                elif cmd.stop_base or cmd.base_target is None:
                    freebase_nav.stop(current_pose=cur_base)
                    last_waypoint = None
                elif fsm.state == TaskState.APPROACH_RACK:
                    # 三层共用：走到架前抬臂点对正 -> 站住抬臂并精确测一次箱位 -> 直着走进抓取站位
                    app_stage = _raise_stage(cmd.base_target, _rack_xy_init, _rack_yaw_init)
                    rfwd_x, rfwd_y = math.cos(_rack_yaw_init), math.sin(_rack_yaw_init)
                    rack_gap_app = (_rack_xy_init[0] - cur_base.x) * rfwd_x + (_rack_xy_init[1] - cur_base.y) * rfwd_y - 0.20
                    side_off = abs((cur_base.y - app_stage.y) * rfwd_x - (cur_base.x - app_stage.x) * rfwd_y)
                    q_ready_cur = _freebase_ready_q_for_tier(active_pick_tier, fsm.grasp_generator.tier_profiles)
                    q_arm_now = np.concatenate([rstate["q_left_arm"], rstate["q_right_arm"]]).astype(np.float64)
                    if fb_approach_phase == "idle":
                        # 重新靠架时手臂已经抬好：退回抬臂点再直着走一次，不放下重抬，也不在架前小步挪
                        arms_up = float(np.max(np.abs(q_arm_now - q_ready_cur))) < 0.30
                        fb_approach_phase = "realign" if arms_up else "walk"
                        last_waypoint = None
                    at_stage = (
                        0.58 <= rack_gap_app <= 0.80
                        and side_off <= 0.10
                        and abs(wrap_angle_rad(cur_base.yaw - app_stage.yaw)) <= 0.16
                        and math.hypot(body_vx_now, body_vy_now) <= 0.14
                    )
                    if fb_approach_phase == "walk" and at_stage:
                        fb_approach_phase = "raising"
                        fb_raise_start_s = now_s
                        fb_raise_q_start = q_arm_now
                        pre_dock_recheck_done = bool(episode_cfg.debug_gt)
                        pre_dock_recheck_last_cap_s = -1.0
                        recheck_filter.reset()
                        perceive_settled_since = None

                    if fb_approach_phase == "raising":
                        assert fb_raise_q_start is not None
                        freebase_nav.stop(current_pose=cur_base)
                        fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                        # 先屈肘把双臂收紧，再抬肩，防止直臂前摆
                        s_el = quintic_interp(now_s - fb_raise_start_s, 0.44)
                        s_sh = quintic_interp(max(0.0, (now_s - fb_raise_start_s) - 0.24), 0.56)
                        fb_approach_arm_cmd = fb_raise_q_start + s_el * (q_ready_cur - fb_raise_q_start)
                        for j_sh in (0, 7):
                            fb_approach_arm_cmd[j_sh] = fb_raise_q_start[j_sh] + s_sh * (q_ready_cur[j_sh] - fb_raise_q_start[j_sh])
                        if not pre_dock_recheck_done:
                            # 这里看箱子没有遮挡：中/下层走近以后会被上面的层板挡住
                            hqd_pr = rstate.get("head_qd")
                            _, perceive_settled_since, pr_settled = update_head_settle_timer(
                                head_pitch=float(rstate["head_q"][1]),
                                head_pitch_vel=float(hqd_pr[1]) if hqd_pr is not None and len(hqd_pr) >= 2 else 0.0,
                                target_pitch=target_pitch,
                                now_s=now_s,
                                settled_since_s=perceive_settled_since,
                                pos_tol_rad=head_pos_tol_rad + 0.015,
                                vel_tol_rps=head_vel_tol_rps + 0.05,
                                hold_s=0.06,
                            )
                            if (
                                pr_settled
                                and abs(float(rstate["head_q"][0]) - target_yaw) <= (head_pos_tol_rad + 0.03)
                                and (now_s - pre_dock_recheck_last_cap_s) >= 0.14
                            ):
                                pre_dock_recheck_last_cap_s = now_s
                                rgb_pr, depth_pr, ext_pr = env.get_camera("head_cam")
                                last_head_rgb = rgb_pr
                                det_pr = detect_box(
                                    rgb=rgb_pr,
                                    depth_m=depth_pr,
                                    intrinsics=compute_intrinsics_from_fovy(ext_pr["width"], ext_pr["height"], ext_pr["fovy_deg"]),
                                    R_world_cam=ext_pr["R_world_cam"],
                                    t_world_cam=ext_pr["t_world_cam"],
                                    frame_time_s=now_s,
                                    camera_id="head_cam",
                                    rack_forward_world=rack_fwd,
                                )
                                fused_pr = recheck_filter.add(det_pr) if det_pr.valid else None
                                if fused_pr is not None and len(recheck_filter) >= 2:
                                    pre_dock_recheck_done = True
                                    pre_dock_recheck_det = fused_pr
                                    active_pick_tier = infer_rack_and_tier_from_detection(fused_pr, cur_base, scene_cfg).shelf_level
                                    ref_cands = fsm.stand_planner.plan_rack_stand_candidates(fused_pr)
                                    if ref_cands:
                                        fsm.active_rack_stand = ref_cands[0]
                                        fsm.waypoints = [ref_cands[0]]
                                        fsm.waypoint_idx = 0
                        raise_s = now_s - fb_raise_start_s
                        if raise_s >= 0.80 and (pre_dock_recheck_done or raise_s >= 1.80):
                            fb_approach_phase = "final"
                            last_waypoint = None
                    else:
                        app_leg, app_leg_is_final = app_stage, True
                        if fb_approach_phase == "walk":
                            app_leg, app_leg_is_final = route.follow(
                                cur_base, app_stage, now_s, carrying=False,
                                obstacles=[o for o in active_corridor_obstacles if not o.is_dynamic],
                                stalled=_is_stalled(cur_base, now_s),
                            )
                            if route.should_give_up(now_s):
                                fsm.trigger_fail_safe("没有可通行的路线到达货架站位", now_s)
                        else:
                            # 偏得太多才退回抬臂点重新对正：每次起步身体都会左右甩 11~17 cm，这属于正常
                            fb_approach_arm_cmd = q_ready_cur.copy()
                            if fb_approach_phase == "final" and side_off > 0.20:
                                fb_approach_phase = "realign"
                            elif fb_approach_phase == "realign" and at_stage:
                                fb_approach_phase = "final"
                            if fb_approach_phase == "final":
                                app_leg = cmd.base_target
                        if last_waypoint is None or (
                            math.hypot(last_waypoint.x - app_leg.x, last_waypoint.y - app_leg.y) > 1e-4
                            or abs(wrap_angle_rad(last_waypoint.yaw - app_leg.yaw)) > 1e-4
                        ):
                            freebase_nav.set_target(
                                app_leg,
                                carrying=False,
                                arm_raised=(fb_approach_phase != "walk"),
                                pos_tol_m=(0.050 if app_leg_is_final else 0.16),
                                yaw_tol_rad=(0.075 if app_leg_is_final else 1.50),
                                settle_hold_s=0.18,
                                dynamic_settle=True,
                                max_settle_speed_mps=0.14,
                                max_settle_wz_rps=0.20,
                                straight_dir=(1 if fb_approach_phase == "final" else 0),
                            )
                            last_waypoint = app_leg
                        freebase_nav.set_speed_caps(max_lin_vel_mps=(0.13 if fb_approach_phase == "final" else None), max_wz_rps=None)

                        used_mppi_app = False
                        if fb_approach_phase == "walk" and route.blocked:
                            freebase_nav.stop(current_pose=cur_base)
                            last_waypoint = None
                        elif (
                            fb_approach_phase == "walk"
                            and local_avoid is not None
                            and active_corridor_obstacles
                            and (not app_leg_is_final or math.hypot(app_stage.x - cur_base.x, app_stage.y - cur_base.y) > 0.30)
                        ):
                            dec_app = local_avoid.compute_avoidance_cmd(
                                pose=cur_base,
                                target=app_leg,
                                obstacles=active_corridor_obstacles,
                                sim_time_s=now_s,
                                carrying=False,
                                tick_index=tick,
                                body_vx=body_vx_now,
                                body_vy=body_vy_now,
                                body_wz=freebase_nav._wz_lp,
                                arm_raised=False,
                                is_final_waypoint=app_leg_is_final,
                            )
                            min_obs_clearance_m = min(min_obs_clearance_m, float(dec_app.min_clearance_m))
                            min_safety_clearance_m = min(min_safety_clearance_m, float(dec_app.safety_clearance_m))
                            last_mppi_decision = dec_app
                            if dec_app.active:
                                used_mppi_app = True
                                avoidance_active_ticks += 1
                                if dec_app.mode == "CONTACT_STOP":
                                    contact_stop_ticks += 1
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
                        if not used_mppi_app:
                            fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.compute_velocity_cmd(
                                cur_base,
                                now_s,
                                body_vx_mps=body_vx_now,
                                body_vy_mps=body_vy_now,
                                base_tilt_deg=base_tilt_deg,
                            )
                elif fsm.state == TaskState.CLEAR_RACK and fb_clear_phase in ("pull_in", "stand_up", "tuck"):
                    freebase_nav.stop(current_pose=cur_base)
                    fb_vx, fb_vy, fb_wz, fb_stance = 0.0, 0.0, 0.0, 1.0
                elif fsm.state == TaskState.RELEASE_RETREAT and fb_retreat_raise_active:
                    s_ret_now = quintic_interp(now_s - fb_retreat_raise_start_s, 0.60)
                    ret_tgt = cmd.base_target
                    if s_ret_now >= 0.70:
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
                                straight_dir=-1,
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
                                straight_dir=-1,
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
                                cur_base,
                                now_s,
                                body_vx_mps=body_vx_now,
                                body_vy_mps=body_vy_now,
                                base_tilt_deg=base_tilt_deg,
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
                        is_ret_mid = fsm.waypoint_idx < len(fsm.waypoints) - 1
                        freebase_nav.set_target(
                            cmd.base_target,
                            carrying=False,
                            arm_raised=False,
                            pos_tol_m=(0.34 if is_ret_mid else 0.036),
                            yaw_tol_rad=(1.50 if is_ret_mid else 0.044),
                            back_only=False,
                            settle_hold_s=(0.05 if is_ret_mid else 0.22),
                            smart_return=(not is_ret_mid),
                            dynamic_settle=(not is_ret_mid),
                            max_settle_speed_mps=0.125,
                            max_settle_wz_rps=0.17,
                        )
                        last_waypoint = cmd.base_target
                else:
                    lat_tol_opt: Optional[float] = None
                    dyn_settle_flag = False
                    settle_v_lim = 0.14
                    settle_wz_lim = 0.20
                    if fsm.state == TaskState.CLEAR_RACK:
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = True, True, 0.095, 0.14, True, None, False
                        if active_corridor_obstacles:
                            lat_tol_opt = 0.12
                    elif fsm.state == TaskState.TRANSPORT and fsm.waypoint_idx < len(fsm.waypoints) - 1:
                        mid_tol = route.corner_tolerance_m(
                            fsm.waypoints[fsm.waypoint_idx], fsm.waypoints[fsm.waypoint_idx + 1], cur_base, True
                        )
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = True, True, mid_tol, 1.50, False, 0.05, False
                    elif fsm.state in (TaskState.TRANSPORT, TaskState.ALIGN_PLACE):
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = True, True, 0.055, 0.095, False, 0.30, False
                        dyn_settle_flag = True
                    elif fsm.state == TaskState.RELEASE_RETREAT:
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = False, True, 0.105, 0.14, False, 0.20, False
                        dyn_settle_flag = True
                    elif fsm.state == TaskState.RETURN_HOME and fsm.waypoint_idx < len(fsm.waypoints) - 1:
                        mid_tol = route.corner_tolerance_m(
                            fsm.waypoints[fsm.waypoint_idx], fsm.waypoints[fsm.waypoint_idx + 1], cur_base, False
                        )
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = False, False, mid_tol, 1.50, False, 0.05, False
                    elif fsm.state == TaskState.RETURN_HOME:
                        c_flag, r_flag, p_tol, y_tol, b_only, s_hold, sm_ret = False, False, 0.036, 0.044, False, 0.22, True
                        dyn_settle_flag = True
                        settle_v_lim = 0.125
                        settle_wz_lim = 0.17
                    else:
                        c_flag, r_flag, b_only, s_hold, sm_ret = False, False, False, None, False
                        p_tol = min(0.050, float(fsm.return_pos_tol_m) * 0.65)
                        y_tol = min(0.08, float(fsm.return_yaw_tol_rad) * 0.80)

                    if fsm.state == TaskState.CLEAR_RACK:
                        nav_tgt = _leave_rack_target(cmd.base_target)
                        if clear_rack_shift is not None:
                            b_only = False
                            dyn_settle_flag = True
                            s_hold = 0.35
                    elif fsm.state == TaskState.TRANSPORT and fsm.waypoint_idx == len(fsm.waypoints) - 1:
                        # 仅对最终工作台落位点前向微偏 2.0 cm（匹配 5.5 cm 停靠容差），避免过深或近端早停
                        nav_tgt = StandPose(
                            x=cmd.base_target.x + 0.020 * math.cos(cmd.base_target.yaw),
                            y=cmd.base_target.y + 0.020 * math.sin(cmd.base_target.yaw),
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
                            force_near=(
                                fsm.state == TaskState.RELEASE_RETREAT
                                or (fsm.state == TaskState.CLEAR_RACK and not b_only)
                            ),
                            straight_dir=(-1 if fsm.state == TaskState.RELEASE_RETREAT else 0),
                            dynamic_settle=dyn_settle_flag,
                            max_settle_speed_mps=settle_v_lim,
                            max_settle_wz_rps=settle_wz_lim,
                        )
                        last_waypoint = nav_tgt
                    used_mppi = False
                    # 最终台前精准靠台阶段（已到预对准点且距最终放箱位 < 0.72 m、真实包络净空安全）交由 FreebaseNavigator 直线精准落位，避免侧推擦台
                    in_final_wb_dock = (
                        fsm.state == TaskState.TRANSPORT
                        and fsm.waypoint_idx == len(fsm.waypoints) - 1
                        and math.hypot(cur_base.x - cmd.base_target.x, cur_base.y - cmd.base_target.y) < 0.72
                        and (
                            local_avoid is None
                            or local_avoid.current_safety_clearance(
                                cur_base, active_corridor_obstacles, carrying=True, arm_raised=True
                            )
                            > 0.20
                        )
                    )
                    use_mppi_state = (
                        fsm.state in (TaskState.TRANSPORT, TaskState.RETURN_HOME) and not in_final_wb_dock
                    )
                    # 离台只直退，不绕行（转身后头部相机看不到箱子，无法核验放置）；有人走近就停下等
                    moving_near = [o for o in active_corridor_obstacles if o.is_dynamic]
                    wait_in_retreat = (
                        fsm.state == TaskState.RELEASE_RETREAT
                        and local_avoid is not None
                        and bool(moving_near)
                        and local_avoid.current_safety_clearance(cur_base, moving_near, carrying=False, arm_raised=True) < 0.10
                    )
                    if local_avoid is not None and active_corridor_obstacles and use_mppi_state:
                        is_final_wp_mppi = (not fsm.waypoints) or (fsm.waypoint_idx >= len(fsm.waypoints) - 1)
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
                            is_final_waypoint=is_final_wp_mppi,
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
                                elif (
                                    fsm.state in (TaskState.TRANSPORT, TaskState.RETURN_HOME)
                                    and avoidance_mode != "dynamic"
                                    and (now_s - mppi_failsafe_since_s) >= 0.50
                                    and (now_s - route.last_plan_s) >= 0.80
                                    and fsm.waypoints
                                ):
                                    carry_fs = fsm.state == TaskState.TRANSPORT
                                    fsm.waypoints = route.plan(
                                        cur_base,
                                        fsm.waypoints[-1],
                                        now_s,
                                        carrying=carry_fs,
                                        obstacles=active_corridor_obstacles,
                                        pre_dock_dist_m=(0.65 if carry_fs else 0.0),
                                    )
                                    if brain and carry_fs and not route.blocked:
                                        brain.progress.rebase(cur_base, fsm.waypoints)
                                    fsm.waypoint_idx = 0
                                    last_waypoint = None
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
                            cur_base,
                            now_s,
                            body_vx_mps=body_vx_now,
                            body_vy_mps=body_vy_now,
                            base_tilt_deg=base_tilt_deg,
                        )
                if hold_for_route or wait_in_retreat:
                    # 没有路、或离台时有人走近：原地站住等待，不朝目标直走
                    fb_vx, fb_vy, fb_wz, fb_stance = freebase_nav.filter_external_velocity_cmd(
                        v_des=0.0,
                        vy_des=0.0,
                        wz_raw=0.0,
                        current_pose=cur_base,
                        sim_time_s=now_s,
                        body_vx_mps=body_vx_now,
                        body_vy_mps=body_vy_now,
                        force_stop=True,
                        base_tilt_deg=base_tilt_deg,
                    )
            else:
                assert base_ctrl is not None and gait_ctrl is not None
                if fsm.state == TaskState.PERCEIVE_BOX and pre_perceive_active and pre_perceive_wps:
                    pp_tgt = pre_perceive_wps[pre_perceive_wp_idx]
                    pp_is_mid = pre_perceive_wp_idx < len(pre_perceive_wps) - 1
                    if last_waypoint is None or (
                        math.hypot(last_waypoint.x - pp_tgt.x, last_waypoint.y - pp_tgt.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - pp_tgt.yaw)) > 1e-4
                    ):
                        base_ctrl.set_target(pp_tgt, carrying=False)
                        last_waypoint = pp_tgt
                    step_base = base_ctrl.compute_step_ctrl(cur_base, dt_s)
                    if local_avoid is not None and active_corridor_obstacles:
                        dec_pp = local_avoid.compute_avoidance_cmd(
                            pose=cur_base,
                            target=pp_tgt,
                            obstacles=active_corridor_obstacles,
                            sim_time_s=now_s,
                            carrying=False,
                        )
                        min_obs_clearance_m = min(min_obs_clearance_m, float(dec_pp.min_clearance_m))
                        last_mppi_decision = dec_pp
                        if dec_pp.active:
                            avoidance_active_ticks += 1
                            if dec_pp.mode == "CONTACT_STOP":
                                contact_stop_ticks += 1
                            last_avoid_mode = dec_pp.mode
                            if dec_pp.force_stop:
                                step_base = np.array([cur_base.x, cur_base.y, cur_base.yaw], dtype=np.float64)
                            else:
                                c_p, s_p = math.cos(cur_base.yaw), math.sin(cur_base.yaw)
                                nx = cur_base.x + (dec_pp.v_des * c_p - dec_pp.vy_des * s_p) * dt_s
                                ny = cur_base.y + (dec_pp.v_des * s_p + dec_pp.vy_des * c_p) * dt_s
                                nyaw = wrap_angle_rad(cur_base.yaw + dec_pp.wz_des * dt_s)
                                step_base = np.array([nx, ny, nyaw], dtype=np.float64)
                    if hold_for_route:
                        step_base = np.array([cur_base.x, cur_base.y, cur_base.yaw], dtype=np.float64)
                    env.set_base_ctrl(step_base[0], step_base[1], step_base[2])
                    pp_st = base_ctrl.get_status(cur_base, now_s - pre_perceive_start_s)
                    if (not pp_is_mid) and pp_st.reached:
                        pre_perceive_active = False
                        perceive_settled_since = None
                        fsm.state_enter_time_s = now_s
                        last_waypoint = None
                        base_ctrl.stop(current_pose=cur_base)
                        stage_global_path_xy = []
                        stage_global_goal_xy = None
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
                    if (
                        local_avoid is not None
                        and active_corridor_obstacles
                        and fsm.state in (TaskState.APPROACH_RACK, TaskState.TRANSPORT, TaskState.RETURN_HOME)
                    ):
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
                    if hold_for_route:
                        step_base = np.array([cur_base.x, cur_base.y, cur_base.yaw], dtype=np.float64)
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
                    if env.is_freebase and fsm.state == TaskState.CLEAR_RACK:
                        expected_wp = _leave_rack_target(cmd.base_target)
                    elif (
                        env.is_freebase
                        and fsm.state == TaskState.TRANSPORT
                        and fsm.waypoint_idx == len(fsm.waypoints) - 1
                    ):
                        expected_wp = StandPose(
                            x=cmd.base_target.x + 0.020 * math.cos(cmd.base_target.yaw),
                            y=cmd.base_target.y + 0.020 * math.sin(cmd.base_target.yaw),
                            yaw=cmd.base_target.yaw,
                        )
                    else:
                        expected_wp = cmd.base_target
                    if (
                        math.hypot(last_waypoint.x - expected_wp.x, last_waypoint.y - expected_wp.y) > 1e-4
                        or abs(wrap_angle_rad(last_waypoint.yaw - expected_wp.yaw)) > 1e-4
                    ):
                        base_status.reached = False
                if env.is_freebase and fsm.state == TaskState.APPROACH_RACK and fb_approach_phase != "final":
                    base_status.reached = False
                if env.is_freebase and fsm.state == TaskState.CLEAR_RACK:
                    box_clear_of_rack = (
                        float(np.dot(np.array([_rack_xy_init[0] - cur_base.x, _rack_xy_init[1] - cur_base.y]), rack_fwd[:2])) >= 0.76
                    )
                    if fb_clear_phase == "walk_back" and (
                        base_status.reached
                        # 后退受阻时，箱体已完全离开层板就先放到搬运位
                        or (now_s - fb_clear_start_s >= 6.0 and box_clear_of_rack)
                    ):
                        # 退离货架后再原地放到胸前搬运位，避免箱体在层板间上下移动
                        fb_clear_phase = "tuck"
                        fb_clear_start_s = now_s
                        assert gc.T_base_left_hold is not None and gc.T_base_right_hold is not None
                        fb_clear_l0 = gc.T_base_left_hold.copy()
                        fb_clear_r0 = gc.T_base_right_hold.copy()
                    base_status.reached = fb_clear_phase == "done" and (clear_rack_shift is None or base_status.reached)
                if env.is_freebase and fsm.state == TaskState.RELEASE_RETREAT and fb_retreat_raise_active:
                    base_status.reached = False
                if env.is_freebase and fsm.state == TaskState.RETURN_HOME and (
                    fb_arm_fade_active or fb_arm_fade_reposition_pose is not None
                ):
                    base_status.reached = False

            # 3. 视觉感知 / 放置核验（仅在头部角度与角速度连续稳态后于正式 FSM 状态采集新鲜帧，严禁向在线通道泄漏真值）
            det: Optional[BoxDetection] = None
            place_input: Optional[PlaceCheckInput] = None
            head_yaw_now = float(rstate["head_q"][0])
            head_pitch_now = float(rstate["head_q"][1])
            head_qd_arr = rstate.get("head_qd")
            head_pitch_vel_now = float(head_qd_arr[1]) if head_qd_arr is not None and len(head_qd_arr) >= 2 else 0.0

            # 对 planar 模式在 APPROACH_RACK 接近至无遮挡复测距离时顺带抓拍一帧高清复测帧，防止靠架太近时被上层层板挡住
            if (
                (not env.is_freebase)
                and (not episode_cfg.debug_gt)
                and fsm.state == TaskState.APPROACH_RACK
                and (not pre_dock_recheck_done)
                and active_pick_tier in ("low", "mid")
            ):
                d_pl_rack = (
                    (float(_rack_xy_init[0]) - cur_base.x) * math.cos(_rack_yaw_init)
                    + (float(_rack_xy_init[1]) - cur_base.y) * math.sin(_rack_yaw_init)
                )
                if d_pl_rack <= get_recheck_dist_for_level(active_pick_tier) + 0.08:
                    rgb_pl, depth_pl, ext_pl = env.get_camera("head_cam")
                    intr_pl = compute_intrinsics_from_fovy(ext_pl["width"], ext_pl["height"], ext_pl["fovy_deg"])
                    det_pl = detect_box(
                        rgb=rgb_pl,
                        depth_m=depth_pl,
                        intrinsics=intr_pl,
                        R_world_cam=ext_pl["R_world_cam"],
                        t_world_cam=ext_pl["t_world_cam"],
                        frame_time_s=now_s,
                        camera_id="head_cam",
                        rack_forward_world=rack_fwd,
                    )
                    if det_pl.valid:
                        pre_dock_recheck_det = det_pl
                        pre_dock_recheck_done = True

            if cmd.request_perception and not (fsm.state == TaskState.PERCEIVE_BOX and pre_perceive_active):
                # RECHECK 阶段：对下层/中层箱体，靠架 0.41 m 处上层层板会物理遮挡 head_cam 视线，
                # 优先使用进架途经 0.72~0.86 m 无遮挡观察位刚采到的纯相机多帧融合观测（source == "camera_vision"）
                if (
                    fsm.state == TaskState.RECHECK
                    and (not episode_cfg.debug_gt)
                    and active_pick_tier in ("low", "mid")
                    and (
                        (pre_dock_recheck_det is not None and pre_dock_recheck_det.valid)
                        or (fsm.latest_detection is not None and fsm.latest_detection.valid and fsm.latest_detection.source == "camera_vision")
                    )
                ):
                    det = (
                        pre_dock_recheck_det
                        if (pre_dock_recheck_det is not None and pre_dock_recheck_det.valid)
                        else fsm.latest_detection
                    )
                    assert det is not None
                    gt_eval = env.get_ground_truth_for_eval()
                    box_lwh_pd = env.box_size_m if adaptive else scene_cfg["blue_box"]["size_m"]
                    half_span_pd = 0.5 * float(box_lwh_pd[0])
                    gt_center_pd = gt_eval["center_world"]
                    gt_R_pd = rot_z(float(gt_eval["yaw_world"]))
                    gt_left_pd = gt_center_pd + gt_R_pd @ np.array([0.0, half_span_pd, 0.0], dtype=np.float64)
                    gt_right_pd = gt_center_pd + gt_R_pd @ np.array([0.0, -half_span_pd, 0.0], dtype=np.float64)
                    pred_R_pd = rot_z(float(det.yaw_world))
                    pred_span_pd = 0.5 * float(det.box_size[0]) if adaptive else half_span_pd
                    pred_left_pd = det.center_world + pred_R_pd @ np.array([0.0, pred_span_pd, 0.0], dtype=np.float64)
                    pred_right_pd = det.center_world + pred_R_pd @ np.array([0.0, -pred_span_pd, 0.0], dtype=np.float64)
                    left_err_pd = float(np.linalg.norm(pred_left_pd - gt_left_pd))
                    right_err_pd = float(np.linalg.norm(pred_right_pd - gt_right_pd))
                    err_m = float(np.linalg.norm(det.center_world - gt_center_pd))
                    perception_errors_m.append(err_m)
                    yaw_err_deg = round(abs(math.degrees(wrap_angle_rad(det.yaw_world - gt_eval["yaw_world"]))), 3)
                    perception_records.append(
                        {
                            "state": fsm.state.value,
                            "time_s": round(now_s, 3),
                            "camera_id": det.camera_id,
                            "valid": True,
                            "confidence": round(float(det.confidence), 4),
                            "center_err_m": round(err_m, 5),
                            "yaw_err_deg": yaw_err_deg,
                            "left_grasp_err_m": round(left_err_pd, 5),
                            "right_grasp_err_m": round(right_err_pd, 5),
                            "note": ("initial_head_cam_reused" if brain and det is fsm.latest_detection
                                     else "unoccluded_pre_dock_head_cam_fused"),
                        }
                    )
                    perceive_settled_since = None
                else:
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
                    head_yaw_settled = abs(head_yaw_now - target_yaw) <= (head_pos_tol_rad + 0.03)
                    if perceive_settled and head_yaw_settled:
                        if (now_s - last_perceive_attempt_time) >= 0.16:
                            last_perceive_attempt_time = now_s
                            if episode_cfg.debug_gt:
                                gt_now = env.get_ground_truth_for_eval()
                                gt_yaw = float(gt_now["yaw_world"])
                                if math.cos(gt_yaw - float(scene_cfg["rack"]["facing_yaw_rad"])) < 0.0:
                                    gt_yaw = wrap_angle_rad(gt_yaw + math.pi)
                                det = BoxDetection(
                                    valid=True,
                                    center_world=gt_now["center_world"].copy(),
                                    yaw_world=gt_yaw,
                                    box_size=np.array(scene_cfg["blue_box"]["size_m"], dtype=np.float64),
                                    confidence=1.0,
                                    source="debug_gt",
                                    frame_time_s=now_s,
                                    camera_id="debug_gt",
                                )
                                inferred_loc = infer_rack_and_tier_from_detection(det, cur_base, scene_cfg)
                                active_pick_tier = inferred_loc.shelf_level
                            else:
                                cam_id = "aux_rack_cam" if (not brain and fsm.state == TaskState.PERCEIVE_BOX and fsm.perceive_retry_count >= 1) else "head_cam"
                                rgb, depth_m, ext = env.get_camera(cam_id)
                                last_head_rgb = rgb if cam_id == "head_cam" else last_head_rgb
                                intr = compute_intrinsics_from_fovy(ext["width"], ext["height"], ext["fovy_deg"])
                                vp_now = rack_searcher.current_viewpoint() if fsm.state == TaskState.PERCEIVE_BOX else None
                                fwd_for_det = (
                                    np.array(
                                        [math.cos(vp_now.rack_facing_yaw), math.sin(vp_now.rack_facing_yaw), 0.0],
                                        dtype=np.float64,
                                    )
                                    if vp_now is not None
                                    else rack_fwd
                                )
                                det_raw = detect_box(
                                    rgb=rgb,
                                    depth_m=depth_m,
                                    intrinsics=intr,
                                    R_world_cam=ext["R_world_cam"],
                                    t_world_cam=ext["t_world_cam"],
                                    frame_time_s=now_s,
                                    camera_id=cam_id,
                                    rack_forward_world=fwd_for_det,
                                )

                                # PERCEIVE_BOX 阶段：多帧融合滤波 + 未见目标时自主切换下一层/下一货架巡检（零真值泄漏）
                                if fsm.state == TaskState.PERCEIVE_BOX:
                                    if det_raw.valid:
                                        if adaptive:
                                            info = detector.last_debug_info
                                            key = info["rack"], info["tier"], info["detected_color"]
                                            if key != last_candidate:
                                                # 相邻帧中最清晰的箱子可能不同，禁止跨箱融合。
                                                perceive_filter.reset()
                                                last_candidate = key
                                        fused_p = perceive_filter.add(det_raw)
                                        if len(perceive_filter) >= 2 and fused_p is not None:
                                            inferred_loc = infer_rack_and_tier_from_detection(fused_p, cur_base, scene_cfg)
                                            front_yaw = float(inferred_loc.rack_facing_yaw)
                                            if rack_searcher.is_scanning():
                                                # 箱子两侧都能抓：去更快走到的那一侧
                                                far_yaw = wrap_angle_rad(front_yaw + math.pi)
                                                way = [
                                                    _way_to_side(fused_p, inferred_loc.rack_pos, a, cur_base)
                                                    for a in (front_yaw, far_yaw)
                                                ]
                                                front_yaw = far_yaw if way[1] < way[0] else front_yaw
                                                front = rack_searcher.front_view(inferred_loc.rack_id, front_yaw).stand_pose
                                                at_front = (
                                                    math.hypot(front.x - cur_base.x, front.y - cur_base.y) <= 0.48
                                                    and abs(wrap_angle_rad(front.yaw - cur_base.yaw)) <= math.radians(30.0)
                                                )
                                            if rack_searcher.is_scanning() and not at_front:
                                                # 远处看只用来认货架和层数；走到正前方再精确测位置
                                                if brain:
                                                    brain.emit(now_s, "SURVEY", "全景选箱", f"前往 {inferred_loc.rack_id} 复测")
                                                rack_searcher.go_to_rack(
                                                    inferred_loc.rack_id, front_yaw, float(fused_p.center_world[2])
                                                )
                                                perceive_filter.reset()
                                                perceive_settled_since = None
                                                fsm.state_enter_time_s = now_s
                                                _go_to_current_viewpoint(cur_base, now_s)
                                                det = None
                                            elif (
                                                fused_p.confidence < 0.88
                                                and vp_now is not None
                                                and inferred_loc.rack_id != vp_now.rack_id
                                                and rack_searcher.jump_to_rack(inferred_loc.rack_id)
                                            ):
                                                # 斜着看到隔壁货架上的箱子且被立柱部分遮挡：定位不可靠，先走到该货架正前方再看
                                                perceive_filter.reset()
                                                perceive_settled_since = None
                                                if (now_s - pre_perceive_start_s) <= 130.0:
                                                    fsm.state_enter_time_s = now_s
                                                _go_to_current_viewpoint(cur_base, now_s)
                                                det = None
                                            else:
                                                det = fused_p
                                                active_pick_tier = inferred_loc.shelf_level
                                                _rack_xy_init = list(inferred_loc.rack_pos)
                                                _rack_yaw_init = float(inferred_loc.rack_facing_yaw)
                                                scene_cfg.setdefault("rack", {})["position_world"] = list(_rack_xy_init)
                                                scene_cfg["rack"]["facing_yaw_rad"] = _rack_yaw_init
                                                rack_fwd = np.array(
                                                    [math.cos(_rack_yaw_init), math.sin(_rack_yaw_init), 0.0],
                                                    dtype=np.float64,
                                                )
                                                fsm.stand_planner.update_active_rack(_rack_xy_init, _rack_yaw_init)
                                                if (
                                                    vp_now is not None
                                                    and math.isinf(_way_to_side(fused_p, _rack_xy_init, _rack_yaw_init, cur_base))
                                                    and rack_searcher.view_from_other_side(inferred_loc.rack_id, _rack_yaw_init, box_seen=True)
                                                ):
                                                    perceive_filter.reset()
                                                    perceive_settled_since = None
                                                    if (now_s - pre_perceive_start_s) <= 130.0:
                                                        fsm.state_enter_time_s = now_s
                                                    _go_to_current_viewpoint(cur_base, now_s)
                                                    det = None
                                        else:
                                            # 采第 2 帧做多帧融合去噪，暂不推进 FSM
                                            det = None
                                    else:
                                        perceive_filter.reset()
                                        moved_vp, exhausted = rack_searcher.advance_gaze_or_viewpoint()
                                        if brain and moved_vp and not exhausted:
                                            brain.schedule_search(now_s, rack_searcher, cur_base, active_corridor_obstacles)
                                        if brain and exhausted:
                                            brain.stop(now_s, "已查完货架，未找到符合工单且可抓取的目标")
                                            fsm.trigger_fail_safe(brain.failure, now_s)
                                        if not exhausted:
                                            if (now_s - pre_perceive_start_s) <= 130.0:
                                                fsm.state_enter_time_s = now_s
                                            perceive_settled_since = None
                                            if moved_vp:
                                                _go_to_current_viewpoint(cur_base, now_s)
                                            det = None
                                        else:
                                            det = det_raw
                                else:
                                    # RECHECK（高架或无 pre_dock 缓存时）双帧融合
                                    if det_raw.valid:
                                        fused_r = recheck_filter.add(det_raw)
                                        if len(recheck_filter) >= 2 and fused_r is not None:
                                            det = fused_r
                                        else:
                                            det = None
                                    else:
                                        det = det_raw

                                if det is not None and det.valid and episode_cfg.bins and fsm.state == TaskState.PERCEIVE_BOX:
                                    # 视觉已确定目标，至此才绑定物理接触对和离线评测对象。
                                    env.select_bin(inferred_loc.rack_id)
                                    box_geoms = tuple(env.box_geoms)
                                    init_box_pose = list(env.initial_box_pose)
                                    reset_info.update(active_rack_id=env.active_rack_id, active_box_color=env.active_box_color,
                                                      active_shelf_level=env.active_shelf_level,
                                                      active_shelf_height_m=env.active_shelf_height_m)
                                # 离线独立记录视觉偏差并保存原始帧、掩膜、外参与叠图（绝不回传给在线识别）
                                det_log = det if det is not None else det_raw
                                if det_log is not None and (det is not None or det_raw.valid):
                                    gt_eval = env.get_ground_truth_for_eval()
                                    box_lwh = env.box_size_m if adaptive else scene_cfg["blue_box"]["size_m"]
                                    half_span = 0.5 * float(box_lwh[0])
                                    gt_center = gt_eval["center_world"]
                                    gt_R = rot_z(float(gt_eval["yaw_world"]))
                                    gt_left = gt_center + gt_R @ np.array([0.0, half_span, 0.0], dtype=np.float64)
                                    gt_right = gt_center + gt_R @ np.array([0.0, -half_span, 0.0], dtype=np.float64)

                                    err_m = float(np.linalg.norm(det_log.center_world - gt_center)) if det_log.valid else float("nan")
                                    if det_log.valid and det is not None:
                                        perception_errors_m.append(err_m)
                                    if det_log.valid:
                                        pred_R = rot_z(float(det_log.yaw_world))
                                        pred_span = 0.5 * float(det_log.box_size[0]) if adaptive else half_span
                                        pred_left = det_log.center_world + pred_R @ np.array([0.0, pred_span, 0.0], dtype=np.float64)
                                        pred_right = det_log.center_world + pred_R @ np.array([0.0, -pred_span, 0.0], dtype=np.float64)
                                        left_err_m = float(np.linalg.norm(pred_left - gt_left))
                                        right_err_m = float(np.linalg.norm(pred_right - gt_right))
                                    else:
                                        pred_left = None
                                        pred_right = None
                                        left_err_m = float("nan")
                                        right_err_m = float("nan")

                                    yaw_err_deg = (
                                        None
                                        if not det_log.valid
                                        else round(abs(math.degrees(wrap_angle_rad(det_log.yaw_world - gt_eval["yaw_world"]))), 3)
                                    )
                                    if det is not None:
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
                                    if frames_dir is not None and det is not None:
                                        tag = f"{fsm.state.value.lower()}_r{fsm.perceive_retry_count}"
                                        cv2.imwrite(str(frames_dir / f"{tag}_raw.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                                        if brain:
                                            # 保存检测时的掩膜，二次分割会改变自动选色结果。
                                            mask = detector.last_debug_info.get("mask")
                                            if mask is None:
                                                mask = np.zeros(rgb.shape[:2], np.uint8)
                                        else:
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
                                        if adaptive:
                                            meta_payload["candidates"] = detector.last_debug_info["candidates"]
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
                if fb_approach_phase != "raising":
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

            # 4. 双臂参考轨迹与持箱随动控制（严禁在底座移动中丢失双臂随动更新；支持下层 500 Hz 下蹲与上层高位平滑下收）
            fb_squat_depth_cmd = None
            fb_squat_extra_load_kg = 0.0
            fb_squat_com_bias_m = 0.0
            tier_prof = fsm.grasp_generator.tier_profiles[active_pick_tier]
            squat_target_m = float(tier_prof.get("squat_depth_m", 0.0))
            grasping = env.is_freebase and fsm.state in (TaskState.PRE_GRASP, TaskState.GRASP_CLOSE, TaskState.LIFT_BOX)

            # 退离货架后把箱体平滑放到胸前搬运位：腕角与手-箱相对位置保持抓取时的样子，箱体水平，三层箱体位置一致
            if env.is_freebase and fsm.state == TaskState.CLEAR_RACK and fb_clear_phase == "tuck":
                assert fb_clear_l0 is not None and fb_clear_r0 is not None
                s_tk = quintic_interp(now_s - fb_clear_start_s, 1.25)
                y_tk = min(max(0.5 * float(fb_clear_l0[1, 3] - fb_clear_r0[1, 3]), 0.126), 0.132)
                x_tk = 0.278 + float(tier_prof["grasp_x_offset_m"])
                z_tk = 0.103 + float(tier_prof["grasp_z_offset_m"])
                if adaptive:
                    # 以现有标称 340 mm 持箱姿态为基准，维持两侧实际夹距和相对箱沿高度。
                    size = fsm.latest_detection.box_size
                    y_tk += .5 * (float(size[0]) - .34)
                    prof = fsm.grasp_generator._pick_profile(fsm.latest_detection)
                    z_tk = .103 + float(prof["grasp_z_offset_m"])
                R_tk_l, R_tk_r = fsm.grasp_generator.ee_rot_offsets_for_pitch(
                    float(tier_prof["grasp_pitch_deg"]), tier_prof.get("grasp_toe_in_deg")
                )
                # 从当前实际握持位姿连续过渡（直接重置腕部朝向会造成阶跃并甩脱箱体）
                gc.T_base_left_hold = interpolate_pose(fb_clear_l0, make_transform(R_tk_l, [x_tk, y_tk, z_tk]), s_tk)
                gc.T_base_right_hold = interpolate_pose(fb_clear_r0, make_transform(R_tk_r, [x_tk, -y_tk, z_tk]), s_tk)
                if s_tk >= 1.0 - 1e-6:
                    fb_clear_phase = "done"
                    still_near = [o for o in active_corridor_obstacles if not o.is_dynamic]
                    if robot_outline.nearest_gap(cur_base, still_near, robot_outline.CARRYING) < robot_outline.HARD_CLEARANCE_M:
                        # 这里离静止障碍太近，转不了身：沿货架方向挪到有空隙处
                        clear_rack_shift = robot_outline.slide_until_clear(
                            StandPose(cur_base.x, cur_base.y, _rack_yaw_init),
                            still_near,
                            robot_outline.CARRYING,
                            (-math.sin(_rack_yaw_init), math.cos(_rack_yaw_init)),
                            robot_outline.PLAN_CLEARANCE_M,
                        )
                        last_waypoint = None

            traj_finished = False
            ik_converged = True
            l_err = 0.0
            r_err = 0.0

            if env.is_freebase and fsm.state in (TaskState.RETURN_HOME, TaskState.SAFE_POSTURE):
                Tl_ref, Tr_ref = None, None
                traj_finished = True
            elif env.is_freebase and fsm.state == TaskState.CLEAR_RACK and fb_clear_phase in ("pull_in", "stand_up"):
                # 离架前双脚不动，先把箱体收到身前（箱体离机身过远时步行策略会为平衡而向前漂移，无法后退）；
                # 蹲着的层再边起身边抬高一点，高度始终低于上方层板
                assert fb_clear_l0 is not None and fb_clear_r0 is not None and fb_clear_l1 is not None and fb_clear_r1 is not None
                s_cl = quintic_interp(now_s - fb_clear_start_s, fb_clear_dur_s)
                fb_squat_extra_load_kg = 1.0
                fb_squat_depth_cmd = squat_target_m * ((1.0 - s_cl) if fb_clear_phase == "stand_up" else 1.0)
                fb_squat_com_bias_m = fb_reach_bias_m * (1.0 - s_cl) if fb_clear_phase == "pull_in" else 0.0
                # 终点跟着机身走：重心调整和起身时骨盆会前后移动几厘米，手钉在原地会把手臂拉直
                T_ground_base = make_transform(rot_z(cur_base.yaw), [cur_base.x, cur_base.y, 0.0])
                Tl_ref = interpolate_pose(fb_clear_l0, T_ground_base @ fb_clear_l1, s_cl)
                Tr_ref = interpolate_pose(fb_clear_r0, T_ground_base @ fb_clear_r1, s_cl)
                if s_cl >= 1.0 - 1e-6:
                    if fb_clear_phase == "pull_in" and squat_target_m > 0.0:
                        fb_clear_phase, fb_clear_dur_s = "stand_up", 1.40
                        fb_clear_l0, fb_clear_r0 = Tl_ref.copy(), Tr_ref.copy()
                        fb_clear_l1[2, 3] += float(tier_prof["stand_up_rise_m"])
                        fb_clear_r1[2, 3] += float(tier_prof["stand_up_rise_m"])
                    else:
                        gc.latch_hold_poses(rstate["T_world_base"], Tl_ref, Tr_ref)
                        fb_clear_phase = "walk_back"
                        fb_squat_depth_cmd = None
                        last_waypoint = None
                    fb_clear_start_s = now_s
            elif env.is_freebase and fsm.state == TaskState.PRE_GRASP and fb_grasp_phase == "settle":
                # 双脚未落稳或仍有残余速度时短暂原地驻稳，静止后再蹲
                Tl_ref, Tr_ref = None, None
                feet_flat = (
                    float(rstate["l_foot_sole_pos"][2]) < 0.012
                    and float(rstate["r_foot_sole_pos"][2]) < 0.012
                    and base_tilt_deg < 4.5
                    and math.hypot(body_vx_now, body_vy_now) < 0.08
                )
                if feet_flat or now_s - fb_grasp_start_s >= 1.05:
                    fb_grasp_phase = "squat_down" if squat_target_m > 0.0 else "reach"
                    fb_grasp_start_s = now_s
            elif env.is_freebase and fsm.state == TaskState.PRE_GRASP and fb_grasp_phase == "squat_down":
                Tl_ref, Tr_ref = None, None
                fb_squat_depth_cmd = squat_target_m * quintic_interp(now_s - fb_grasp_start_s, 1.20)
                if now_s - fb_grasp_start_s >= 1.40:
                    fb_grasp_phase = "reach"
                    fb_grasp_start_s = now_s
            elif cmd.hold_mode and gc.T_base_left_hold is not None and gc.T_base_right_hold is not None:
                Tl_ref, Tr_ref = gc.compute_hold_targets(rstate["T_world_base"])
                traj_finished = True
            elif env.is_freebase and fsm.state == TaskState.VERIFY_RESULT and gc.T_base_left_hold is not None and gc.T_base_right_hold is not None:
                Tl_ref, Tr_ref = gc.compute_hold_targets(rstate["T_world_base"])
                traj_finished = True
            elif cmd.arm_targets is not None:
                if grasping:
                    fb_squat_depth_cmd = squat_target_m
                    if fsm.state == TaskState.PRE_GRASP:
                        if active_traj is None:
                            # 双脚停下后不再挪步：按视觉箱位与机身的实际前向距离小幅前移/后移重心，补偿步行到位误差
                            assert fsm.latest_detection is not None
                            fb_reach_bias_m = _stance_com_bias(fsm.latest_detection, cur_base, tier_prof)
                        fb_squat_com_bias_m = fb_reach_bias_m * quintic_interp(now_s - fb_grasp_start_s, 0.8)
                    else:
                        fb_squat_com_bias_m = fb_reach_bias_m
                    if fsm.state == TaskState.LIFT_BOX:
                        fb_squat_extra_load_kg = 1.0 * quintic_interp(now_s - fsm.state_enter_time_s, max(cmd.arm_targets.duration_s, 0.5))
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
                    traj_dur = cmd.arm_targets.duration_s
                    first_targets = cmd.arm_targets
                    fb_waypoint_active = (
                        env.is_freebase and fsm.state == TaskState.PRE_GRASP and fsm.pre_grasp_waypoint is not None
                    )
                    if fb_waypoint_active:
                        first_targets = fsm.pre_grasp_waypoint
                        traj_dur = first_targets.duration_s
                    active_traj = DualArmTrajectory(
                        T_left_start=Tl_start,
                        T_right_start=Tr_start,
                        T_left_end=first_targets.T_frame_left,
                        T_right_end=first_targets.T_frame_right,
                        start_time_s=now_s,
                        duration_s=traj_dur,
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
                    if fb_waypoint_active and traj_finished:
                        # 已在箱体近侧张开到位，继续沿箱体前向伸入预抱位
                        fb_waypoint_active = False
                        traj_finished = False
                        active_traj = DualArmTrajectory(
                            T_left_start=Tl_ref,
                            T_right_start=Tr_ref,
                            T_left_end=cmd.arm_targets.T_frame_left,
                            T_right_end=cmd.arm_targets.T_frame_right,
                            start_time_s=now_s,
                            duration_s=0.7,
                            profile="quintic",
                        )
            else:
                Tl_ref, Tr_ref = None, None

            if fb_squat_depth_cmd is not None and float(fb_squat_depth_cmd) > 0.01:
                fb_used_squat = True
                fb_max_squat_depth_m = max(fb_max_squat_depth_m, float(fb_squat_depth_cmd))

            ext_arm_q_14: Optional[np.ndarray] = None
            if env.is_freebase and fsm.state == TaskState.APPROACH_RACK and fb_approach_arm_cmd is not None:
                ext_arm_q_14 = fb_approach_arm_cmd.astype(np.float64)
                last_ik_q_left = ext_arm_q_14[:7].copy()
                last_ik_q_right = ext_arm_q_14[7:].copy()
            elif env.is_freebase and fsm.state == TaskState.RECHECK:
                ext_arm_q_14 = _freebase_ready_q_for_tier(active_pick_tier, fsm.grasp_generator.tier_profiles).copy()
                last_ik_q_left = ext_arm_q_14[:7].copy()
                last_ik_q_right = ext_arm_q_14[7:].copy()
            elif env.is_freebase and fsm.state == TaskState.PRE_GRASP and Tl_ref is None:
                ext_arm_q_14 = _freebase_ready_q_for_tier(active_pick_tier, fsm.grasp_generator.tier_profiles).copy()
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
                ik_converged = ik_res.converged or (
                    env.is_freebase
                    and fsm.state == TaskState.PRE_GRASP
                    and max(ik_res.left_pos_err_m, ik_res.right_pos_err_m) <= rack_checker.max_ik_error_m
                )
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
                box_body_name=env.box_body_name if episode_cfg.bins else str(rm_cfg.get("box_body", "blue_box")),
                rack_box_init_z_m=None,
            )

            # 持箱途中在线异常监测：若左右掌间距意外闭合至 <= 0.18 m，或间距 < 0.20 m 且单侧接触力不足 8 N，记为滑脱
            if fsm.carrying_box and not grasp_fb.assistance_active:
                hand_gap = float(np.linalg.norm(rstate["T_world_ee_left"][:3, 3] - rstate["T_world_ee_right"][:3, 3]))
                lf_slip = float(grasp_fb.extra.get("left_force_n", 0.0))
                rf_slip = float(grasp_fb.extra.get("right_force_n", 0.0))
                if fsm.state in (TaskState.CLEAR_RACK, TaskState.TRANSPORT):
                    if hand_gap < 0.18 or (hand_gap < 0.20 and (lf_slip < 8.0 or rf_slip < 8.0)):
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
                    if fb_release_clear_since_s is None and not fb_release_lifted and active_traj is not None:
                        # 手已张开却还碰着箱子（如拇指压在箱沿上）：再往上、往外脱开，不能一直等
                        up_and_out = fsm.grasp_generator.make_release_targets(
                            DualArmTargets("RELEASE_RETREAT", "world", Tl_ref, Tr_ref, 0.6), retreat_offset_m=0.02
                        )
                        up_and_out.T_frame_left[2, 3] += 0.06
                        up_and_out.T_frame_right[2, 3] += 0.06
                        active_traj = DualArmTrajectory(
                            T_left_start=Tl_ref,
                            T_right_start=Tr_ref,
                            T_left_end=up_and_out.T_frame_left,
                            T_right_end=up_and_out.T_frame_right,
                            start_time_s=now_s,
                            duration_s=up_and_out.duration_s,
                            profile="quintic",
                        )
                        fb_release_lifted = True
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

            if brain and det is not None and det.valid and fsm.state in (TaskState.PERCEIVE_BOX, TaskState.RECHECK):
                loc = infer_rack_and_tier_from_detection(det, cur_base, scene_cfg)
                recheck = fsm.state == TaskState.RECHECK
                if brain.observe(now_s, det, loc, detector.last_detected_color, adaptive, recheck):
                    detector.target_color = brain.color
                    if recheck:
                        dispatch("伸手前复核")
                else:
                    fsm.trigger_fail_safe(brain.failure, now_s)

            # 7. 推进状态机
            if fsm.state == TaskState.LIFT_BOX and grasp_fb.targets_reached:
                lift_end_ik_error_m = max(float(l_err), float(r_err))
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
                    if freebase_nav is not None:
                        freebase_nav.set_speed_caps(None, None)
                if prev_state == TaskState.CLEAR_RACK:
                    fb_clear_phase = "idle"
                    clear_rack_goal = clear_rack_shift = None
                    if freebase_nav is not None:
                        freebase_nav.set_speed_caps(None, None)
                if prev_state == TaskState.PRE_GRASP:
                    fb_grasp_phase = "idle"
                if prev_state == TaskState.RELEASE_RETREAT:
                    fb_retreat_raise_active = False
                    fb_release_clear_since_s = None
                    fb_release_lifted = False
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
                if fsm.state == TaskState.PERCEIVE_BOX:
                    pre_perceive_start_s = now_s
                if fsm.state == TaskState.APPROACH_RACK:
                    if brain:
                        dispatch("已确认目标和抓取站位")
                    pre_dock_recheck_done = False
                if fsm.state == TaskState.RECHECK:
                    recheck_filter.reset()
                if env.is_freebase and fsm.state == TaskState.PRE_GRASP:
                    last_ik_q_left = rstate["q_left_arm"].copy()
                    last_ik_q_right = rstate["q_right_arm"].copy()
                    fb_grasp_phase = "settle"
                    fb_grasp_start_s = now_s
                if fsm.state == TaskState.CLEAR_RACK and last_traj_arm_ref is not None:
                    gc.latch_hold_poses(rstate["T_world_base"], last_traj_arm_ref[0], last_traj_arm_ref[1])
                    if env.is_freebase:
                        # 收到身前：手在机身前 0.25 m、左右对称（机身地面投影系，高度为离地高度）
                        fb_clear_phase = "pull_in"
                        fb_clear_start_s = now_s
                        fb_clear_l0, fb_clear_r0 = last_traj_arm_ref[0].copy(), last_traj_arm_ref[1].copy()
                        clear_prof = fsm.grasp_generator.tier_profiles[active_pick_tier]
                        pull_z_m = 0.5 * float(fb_clear_l0[2, 3] + fb_clear_r0[2, 3]) - float(clear_prof.get("pull_in_drop_m", 0.020))
                        pull_half_y_m = 0.5 * float(np.linalg.norm(fb_clear_l0[:3, 3] - fb_clear_r0[:3, 3]))
                        R_pull_l, R_pull_r = fsm.grasp_generator.ee_rot_offsets_for_pitch(
                            float(clear_prof.get("pull_in_pitch_deg", clear_prof["grasp_pitch_deg"])),
                            clear_prof.get("grasp_toe_in_deg"),
                        )
                        fb_clear_l1 = make_transform(R_pull_l, [0.25, pull_half_y_m, pull_z_m])
                        fb_clear_r1 = make_transform(R_pull_r, [0.25, -pull_half_y_m, pull_z_m])
                        # 手移动越远用时越长（平均 0.18 m/s）
                        hands_fwd_m = float(
                            (0.5 * (fb_clear_l0[:2, 3] + fb_clear_r0[:2, 3]) - np.array([cur_base.x, cur_base.y]))
                            @ np.array([math.cos(cur_base.yaw), math.sin(cur_base.yaw)])
                        )
                        fb_clear_dur_s = max(1.0, (hands_fwd_m - 0.25) / 0.18)
                        last_waypoint = None
                elif fsm.state == TaskState.CLEAR_RACK and env.is_freebase and fsm.active_rack_stand is not None:
                    # 身后没有障碍时多退一段再转身，给持箱转身的侧漂留出空间
                    behind_obs = [o for o in active_corridor_obstacles if not o.is_dynamic]
                    for roomy in fsm.stand_planner.roomy_clear_rack_poses(fsm.active_rack_stand):
                        if (
                            not behind_obs
                            or local_avoid is None
                            or local_avoid.current_safety_clearance(roomy, behind_obs, carrying=True, arm_raised=True) >= 0.30
                        ):
                            fsm.waypoints = [roomy]
                            break
                elif fsm.state == TaskState.TRANSPORT:
                    if brain:
                        if not dispatch("离架复算"):
                            break
                        final_wb = fsm.active_wb_stand
                    else:
                        final_wb = fsm.waypoints[-1] if fsm.waypoints else fsm.stand_planner.plan_workbench_stand()
                    lidar_for_global = active_corridor_obstacles if avoidance_mode != "dynamic" else []
                    fsm.waypoints = route.plan(
                        cur_base,
                        final_wb,
                        now_s,
                        carrying=True,
                        obstacles=lidar_for_global,
                        pre_dock_dist_m=0.65,
                    )
                    fsm.waypoint_idx = 0
                    stage_global_path_xy = [(float(cur_base.x), float(cur_base.y))] + [
                        (float(wp.x), float(wp.y)) for wp in fsm.waypoints
                    ]
                    stage_global_goal_xy = (float(fsm.waypoints[-1].x), float(fsm.waypoints[-1].y))
                    vis_state_key = fsm.state
                    last_waypoint = None
                    if brain:
                        brain.progress.begin(cur_base, fsm.waypoints)
                        brain.emit(now_s, "DEPART", "开始持箱运输", f"前往 {brain.station}",
                                   station=brain.station, path=stage_global_path_xy)
                elif fsm.state == TaskState.RETURN_HOME:
                    lidar_for_global = active_corridor_obstacles if avoidance_mode != "dynamic" else []
                    fsm.waypoints = route.plan(
                        cur_base,
                        home_pose,
                        now_s,
                        carrying=False,
                        obstacles=lidar_for_global,
                        pre_dock_dist_m=0.0,
                    )
                    fsm.waypoint_idx = 0
                    stage_global_path_xy = [(float(cur_base.x), float(cur_base.y))] + [
                        (float(wp.x), float(wp.y)) for wp in fsm.waypoints
                    ]
                    stage_global_goal_xy = (float(fsm.waypoints[-1].x), float(fsm.waypoints[-1].y))
                    vis_state_key = fsm.state
                    if env.is_freebase:
                        q_fade_init = np.concatenate(
                            [rstate["q_left_arm"], rstate["q_right_arm"]]
                        ).astype(np.float64)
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
                    last_waypoint = None
                    last_release_hold_latched = True
                elif last_traj_arm_ref is not None:
                    gc.latch_hold_poses(rstate["T_world_base"], last_traj_arm_ref[0], last_traj_arm_ref[1])
                    last_release_hold_latched = True

            # 8. 离线评测轨迹与视频帧采集
            if brain:
                if fsm.state != prev_state:
                    if fsm.state == TaskState.ALIGN_PLACE:
                        brain.progress.finish()
                        brain.reserved = True
                        brain.emit(now_s, "ARRIVE", "到站对正", f"{brain.station} 已进入放置流程")
                    elif fsm.state == TaskState.PRE_GRASP:
                        pair = fsm.current_arm_targets
                        opening = math.dist(pair.T_frame_left[:3,3], pair.T_frame_right[:3,3]) * 1000.
                        brain.emit(now_s, "GRIP_PLAN", "预抱开度", f"双腕间距 {opening:.1f} mm",
                                   opening_mm=round(opening, 1))
                    elif fsm.state == TaskState.LIFT_BOX:
                        key = "pad_force_n" if episode_cfg.force_check else "force_n"
                        forces = [round(float(grasp_fb.extra[f"{side}_{key}"]), 3) for side in ("left","right")]
                        brain.emit(now_s, "CONTACT", "双侧受力稳定", f"左 {forces[0]} N，右 {forces[1]} N",
                                   force=forces, pad_only=episode_cfg.force_check,
                                   pad_hold_s=round(float(grasp_fb.extra.get("pad_hold_s", 0.)), 3))
                trace.sample(now_s, fsm, cur_base, active_corridor_obstacles, grasp_fb)
            gt_step = env.get_ground_truth_for_eval()
            if prev_state == TaskState.LIFT_BOX or (
                prev_state == TaskState.CLEAR_RACK and fb_clear_phase in ("pull_in", "stand_up")
            ):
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
                local_cands_col: List[bool] = []
                local_cands_scores: List[float] = []
                detour_wps_xy: List[Tuple[float, float]] = []
                detour_path_xy: List[Tuple[float, float]] = []
                vis_avoid_mode = "PASSTHROUGH"
                if last_mppi_decision is not None and last_mppi_decision.active:
                    vis_avoid_mode = last_mppi_decision.mode
                    local_best_xy = list(last_mppi_decision.best_traj_xy)
                    local_cands_xy = [list(c) for c in last_mppi_decision.candidate_trajs_xy]
                    local_cands_col = list(last_mppi_decision.candidate_colliding)
                    local_cands_scores = list(last_mppi_decision.candidate_scores)
                    detour_wps_xy = list(last_mppi_decision.detour_waypoints_xy)
                elif (cmd.base_target is not None and not cmd.stop_base) or (
                    fsm.state == TaskState.PERCEIVE_BOX and pre_perceive_active
                ):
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
                    local_candidates_colliding=local_cands_col,
                    local_candidates_scores=local_cands_scores,
                    lidar_points_xyz=list(last_lidar_obs_pts_xyz),
                    lidar_tracked_obstacles=[
                        (o.x, o.y, o.radius, o.vx, o.vy, o.is_dynamic) for o in active_corridor_obstacles
                    ],
                    avoid_mode=vis_avoid_mode,
                    robot_xy=(float(cur_base.x), float(cur_base.y)),
                )

            if need_video_frame:
                assert video_writer is not None
                third_rgb = env.render_free_view(path_vis=cur_path_vis)
                if last_head_rgb is None or tick % 8 == 0:
                    last_head_rgb, _, _ = env.get_camera("head_cam")
                extra_overlay = fsm.fail_reason if fsm.state == TaskState.FAIL_SAFE else ""
                if (not extra_overlay) and lidar_avoidance_enabled:
                    av_tag = avoidance_mode if avoidance_mode != "none" else f"lidar_obs({len(placed_obstacles)})"
                    extra_overlay = (
                        f"avoid={av_tag} | mode={last_avoid_mode} | "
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
                    head_target=(target_yaw, target_pitch),
                    external_arm_q_14=ext_arm_q_14,
                    squat_depth_m=fb_squat_depth_cmd,
                    extra_load_mass_kg=fb_squat_extra_load_kg,
                    com_fwd_bias_m=fb_squat_com_bias_m,
                )
                arm_rack_n = env.pop_arm_rack_contact_max_n()
                if arm_rack_n > 0.0:
                    arm_rack_contact_max_n[fsm.state.value] = max(arm_rack_contact_max_n.get(fsm.state.value, 0.0), arm_rack_n)
                for kind, force_n in env.pop_body_contact_max_n().items():
                    if force_n > 0.0:
                        per_state = body_contact_max_n.setdefault(kind, {})
                        per_state[fsm.state.value] = max(per_state.get(fsm.state.value, 0.0), force_n)
            else:
                env.step()
            if viewer is not None or episode_cfg.decision_board is not None:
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
        b_lwh = list(env.box_size_m) if adaptive else [float(v) for v in scene_cfg["blue_box"]["size_m"]]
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
            human_intervention=manual_updates,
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
                "active_rack_id": reset_info.get("active_rack_id", "R-01"),
                "active_shelf_level": reset_info.get("active_shelf_level", "mid"),
                "active_shelf_height_m": reset_info.get("active_shelf_height_m", 0.82),
                "active_box_color": reset_info.get("active_box_color", "blue"),
                "active_start_id": reset_info.get("active_start_id", "S-01"),
                "active_goal_id": brain.station if brain else reset_info.get("active_goal_id", "ST-01"),
                "active_approach_side": reset_info.get("active_approach_side", "west"),
                "active_obstacles_count": len(placed_obstacles),
            },
            "inferred_rack_id": inferred_loc.rack_id if inferred_loc is not None else None,
            "inferred_shelf_level": inferred_loc.shelf_level if inferred_loc is not None else None,
            "used_squat": bool(fb_used_squat),
            "max_squat_depth_m": round(float(fb_max_squat_depth_m), 4),
            "max_lift_height_m": round(max_lift_m, 4),
            "pre_grasp_checks": pre_grasp_checks,
            "lift_end_ik_error_mm": None if lift_end_ik_error_m is None else round(1000.0 * lift_end_ik_error_m, 1),
            "arm_rack_contact_max_n": {k: round(v, 1) for k, v in arm_rack_contact_max_n.items()},
            "route_no_route_count": int(route.no_route_count),
            "route_blocked_s": round(route.blocked_total_s, 1),
            "body_contact_max_n": {
                kind: {k: round(v, 1) for k, v in per_state.items()} for kind, per_state in body_contact_max_n.items()
            },
            "transport_min_box_z_m": None if offline_transport_min_z is None else round(offline_transport_min_z, 4),
            "transport_max_tilt_deg": round(offline_transport_max_tilt_deg, 2),
            "transport_max_speed_100hz_mps": round(transport_max_speed_100hz, 4),
            "transport_max_speed_200ms_mps": round(transport_max_speed_200ms, 4),
            "transport_net_yaw_deg": tr_net_yaw_deg,
            "transport_cum_abs_yaw_deg": tr_cum_yaw_deg,
            "return_net_yaw_deg": ret_net_yaw_deg,
            "return_cum_abs_yaw_deg": ret_cum_yaw_deg,
            "brake_trigger_count": int(freebase_nav.brake_trigger_count) if freebase_nav is not None else 0,
            "retreat_overlap_ticks": int(fb_retreat_overlap_ticks),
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
        if lidar_avoidance_enabled:
            col_stats = env.get_corridor_collision_stats()
            ws_stats = env.get_workshop_collision_stats()
            total_substeps = int(col_stats["collision_substeps"]) + int(ws_stats["workshop_collision_substeps"])
            total_events = int(col_stats["collision_events"]) + int(ws_stats["workshop_collision_events"])
            offline_checks.update(
                {
                    "avoidance_mode": avoidance_mode if avoidance_mode != "none" else (
                        "lidar_workshop_with_pedestrian" if pedestrian_enabled else "lidar_random_obstacles"
                    ),
                    "avoidance_sensor": "head_lidar_livox_mid360",
                    "active_obstacles_count": len(placed_obstacles),
                    "dynamic_pedestrian_enabled": bool(pedestrian_enabled),
                    "dynamic_pedestrian_speed_mps": round(float(ped_ctrl.speed_mps), 3) if ped_ctrl is not None else 0.0,
                    "lidar_scans_count": int(lidar_scans_count),
                    "lidar_pos_err_mean_m": (
                        round(float(np.mean(lidar_pos_errors_m)), 4) if lidar_pos_errors_m else None
                    ),
                    "lidar_detected_dynamic_ticks": int(lidar_detected_dynamic_ticks),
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

        if brain:
            success = fsm.state == TaskState.DONE and all(s == "SUCCESS" for s in stages.values())
            brain.emit(now_s, "FINISH", "任务完成" if success else "任务未完成", record.note)
            offline_checks["decision"] = dict(station=brain.station, rack=brain.rack, color=brain.color,
                                              success=success, size_mm=brain.size_mm, adaptive=adaptive,
                                              force_check=episode_cfg.force_check)
            if episode_cfg.bins:
                offline_checks["inventory"] = env.stock_for_eval()
            trace.finish(evidence_dir, success)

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
            if brain:
                payload["brain_events"] = brain.events
            events_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        _release_video_writer()

        restart_after_hold = False
        if viewer is not None and viewer.is_running():
            viewer.sync()
            hold_s = float(episode_cfg.hold_at_end_s)
            if hold_s < 0.0:
                if fsm.state == TaskState.FAIL_SAFE:
                    print(
                        f"[live_viewer] 任务已触发安全停机（FAIL_SAFE | 阶段={record.fail_stage} | 原因={record.note}）；"
                        "当前处于终帧定格（并非程序卡死），按 R / Backspace 重新开始，或关闭窗口退出...",
                        flush=True,
                    )
                else:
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
                "[path_vis] RoboCup 配色 3D 路径：皇家亮蓝=全局路径 | 紫红靶盘=全局终点 | "
                "金黄/亮橙/警示红箭头带=局部最优路径 | 蓝→青→绿渐变(碰障红)=MPPI 候选扇面 | 天青虚线=绕行切点引导",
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
