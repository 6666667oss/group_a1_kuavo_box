"""M3：完整搬运任务有限状态机（FSM）。

核心约束（任务书 §2.1 & §3.3）：
1. 正式模式下（formal_mode=True），状态机在 PERCEIVE_BOX 与 RECHECK 阶段强制拒收任何
   source != "camera_vision" 的箱体观测，从结构上杜绝仿真真值回填给规划器。
2. 非阻塞步进设计：每个控制周期调用 step() / step_with_command() 更新状态转移，绝不阻塞主循环。
3. 所有非终止状态配置超时上限；超时、越限、滑脱、掉箱或不可达统一进入 FAIL_SAFE。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from interfaces import (
    BaseStatus,
    BoxDetection,
    DualArmTargets,
    GraspFeedback,
    Result,
    StandPose,
)
from planning.grasp_points import GraspPointGenerator, pose_to_transform
from planning.stand_planner import StandPlanner, wrap_angle_rad


class TaskState(str, Enum):
    """任务书 §3.3 规定的完整 18 个任务状态。"""

    INIT = "INIT"
    PERCEIVE_BOX = "PERCEIVE_BOX"
    PLAN_STAND = "PLAN_STAND"
    APPROACH_RACK = "APPROACH_RACK"
    RECHECK = "RECHECK"
    PRE_GRASP = "PRE_GRASP"
    GRASP_CLOSE = "GRASP_CLOSE"
    LIFT_BOX = "LIFT_BOX"
    CLEAR_RACK = "CLEAR_RACK"
    TRANSPORT = "TRANSPORT"
    ALIGN_PLACE = "ALIGN_PLACE"
    LOWER_BOX = "LOWER_BOX"
    RELEASE_RETREAT = "RELEASE_RETREAT"
    VERIFY_RESULT = "VERIFY_RESULT"
    RETURN_HOME = "RETURN_HOME"
    SAFE_POSTURE = "SAFE_POSTURE"
    DONE = "DONE"
    FAIL_SAFE = "FAIL_SAFE"


@dataclass
class PlaceCheckInput:
    """模块二（PlaceChecker）传给状态机 VERIFY_RESULT 阶段的核验输入。"""

    passed: bool
    tilt_deg: float
    out_of_bounds_m: float
    reason: str = ""


@dataclass
class FSMCommand:
    """每个控制周期状态机向运动/感知/评测层发出的非阻塞控制指令。"""

    state: TaskState
    base_target: Optional[StandPose] = None
    arm_targets: Optional[DualArmTargets] = None
    hold_mode: bool = False
    stop_base: bool = False
    request_perception: bool = False
    request_place_verify: bool = False
    request_assist_enable: bool = False
    request_assist_release: bool = False
    note: str = ""


_CARRYING_STATES = frozenset(
    {
        TaskState.LIFT_BOX,
        TaskState.CLEAR_RACK,
        TaskState.TRANSPORT,
        TaskState.ALIGN_PLACE,
        TaskState.LOWER_BOX,
    }
)


class TaskStateMachine:
    """非阻塞 18 状态任务有限状态机。"""

    def __init__(
        self,
        control_config: Optional[Dict[str, Any]] = None,
        formal_mode: bool = True,
        scene_config: Optional[Dict[str, Any]] = None,
        stand_planner: Optional[StandPlanner] = None,
        grasp_generator: Optional[GraspPointGenerator] = None,
    ) -> None:
        self.config = control_config or {}
        self.scene_config = scene_config or {}
        self.formal_mode = formal_mode
        self.stand_planner = stand_planner or StandPlanner(scene_config=self.scene_config, control_config=self.config)
        self.grasp_generator = grasp_generator or GraspPointGenerator(
            scene_config=self.scene_config,
            control_config=self.config,
        )

        retries = self.config.get("retries", {})
        self.max_perceive_retries: int = int(retries.get("max_perceive_retries", 2))
        self.max_replan_stand_retries: int = int(retries.get("max_replan_stand_retries", 1))
        self.max_pre_grasp_retries: int = int(retries.get("max_pre_grasp_retries", 2))

        plan_cfg = self.config.get("planning", {})
        self.lift_min_height_m: float = float(plan_cfg.get("lift_verify_range_m", [0.10, 0.15])[0])
        self.place_settle_wait_s: float = float(plan_cfg.get("place_settle_wait_s", 1.0))
        self.return_pos_tol_m: float = float(plan_cfg.get("return_pos_tol_m", 0.05))
        self.return_yaw_tol_rad: float = math.radians(float(plan_cfg.get("return_yaw_tol_deg", 5.0)))
        self.return_settle_wait_s: float = float(plan_cfg.get("return_settle_wait_s", 1.0))
        self.recheck_replan_pos_thresh_m: float = float(plan_cfg.get("recheck_replan_pos_thresh_m", 0.06))
        self.recheck_replan_yaw_thresh_rad: float = math.radians(float(plan_cfg.get("recheck_replan_yaw_thresh_deg", 12.0)))
        self.contact_loss_grace_s: float = float(plan_cfg.get("contact_loss_grace_s", 0.5))
        # 抬箱结束时双臂 IK 误差超过该值即不放行离架（误差过大说明手臂已接近极限位形，离架时会继续发散并掉箱）
        self.lift_max_ik_error_m: float = float(plan_cfg.get("lift_max_ik_error_m", 0.030))
        # 可选的抓取前运动学预演：由执行层注入，返回 ok / reason / stand_dist_correction_m
        self.pre_grasp_check: Optional[Callable[[List[DualArmTargets]], Any]] = None

        ctrl_cfg = self.config.get("control", {})
        self.base_mode: str = str(ctrl_cfg.get("base_mode", "planar_3dof"))
        self.assistance_mode: str = str(ctrl_cfg.get("assistance_mode", "none"))

        self.state: TaskState = TaskState.INIT
        self.state_enter_time_s: float = 0.0
        self.fail_stage: str = "NONE"
        self.fail_reason: str = ""
        self.perceive_retry_count: int = 0
        self.replan_stand_count: int = 0
        self.pre_grasp_retry_count: int = 0
        self.pre_grasp_waypoint: Optional[DualArmTargets] = None

        self.latest_detection: Optional[BoxDetection] = None
        self.initial_detection: Optional[BoxDetection] = None
        self.home_pose: StandPose = self.stand_planner.home_pose
        self.stand_candidates: List[StandPose] = []
        self.active_rack_stand: Optional[StandPose] = None
        self.active_wb_stand: Optional[StandPose] = None
        self.waypoints: List[StandPose] = []
        self.waypoint_idx: int = 0

        self.current_arm_targets: Optional[DualArmTargets] = None
        self.close_targets: Optional[DualArmTargets] = None
        self.lower_targets: Optional[DualArmTargets] = None
        self.carrying_box: bool = False
        self.contact_lost_since_s: Optional[float] = None
        self.retreat_done_time_s: Optional[float] = None
        self._release_arms_done: bool = False
        self.safe_posture_reached_time_s: Optional[float] = None
        self.assist_enable_requested: bool = False
        self.assist_release_requested: bool = False
        self.current_base_pose: StandPose = self.home_pose

        self.visited_states: List[TaskState] = [TaskState.INIT]
        self.transition_log: List[Dict[str, Any]] = []

    def reset(self, now_s: float = 0.0, home_pose: Optional[StandPose] = None) -> None:
        """复位状态机内部状态、路点队列与重试计数。"""
        self.state = TaskState.INIT
        self.state_enter_time_s = now_s
        self.fail_stage = "NONE"
        self.fail_reason = ""
        self.perceive_retry_count = 0
        self.replan_stand_count = 0
        self.pre_grasp_retry_count = 0
        self.pre_grasp_waypoint = None
        self.stand_planner.stand_dist_correction_m = 0.0

        self.latest_detection = None
        self.initial_detection = None
        self.home_pose = home_pose or self.stand_planner.home_pose
        self.current_base_pose = self.home_pose
        self.stand_candidates = []
        self.active_rack_stand = None
        self.active_wb_stand = None
        self.waypoints = []
        self.waypoint_idx = 0

        self.current_arm_targets = None
        self.close_targets = None
        self.lower_targets = None
        self.carrying_box = False
        self.contact_lost_since_s = None
        self.retreat_done_time_s = None
        self._release_arms_done = False
        self.safe_posture_reached_time_s = None
        self.assist_enable_requested = False
        self.assist_release_requested = False

        self.visited_states = [TaskState.INIT]
        self.transition_log = []

    def accept_detection(self, detection: BoxDetection, now_s: float) -> bool:
        """校验并接收箱体观测；正式模式下严格拒绝 debug_gt 或非相机来源。"""
        if self.formal_mode and detection.source != "camera_vision":
            self.trigger_fail_safe(
                reason=f"正式模式拒绝非相机观测来源: {detection.source}",
                now_s=now_s,
            )
            return False

        if not detection.valid:
            return False

        self.latest_detection = detection
        if self.initial_detection is None:
            self.initial_detection = detection
        return True

    def is_timed_out(self, now_s: float) -> bool:
        """检查当前非终止状态是否超过配置时限。"""
        if self.state in (TaskState.INIT, TaskState.DONE, TaskState.FAIL_SAFE):
            return False
        timeouts = self.config.get("timeouts_s", {})
        limit = float(timeouts.get(self.state.value, 30.0))
        return (now_s - self.state_enter_time_s) > limit

    def trigger_fail_safe(self, reason: str, now_s: float) -> None:
        """记录首个终止失败阶段并切入 FAIL_SAFE（若仍持箱保留持箱支撑标志）。"""
        if self.state != TaskState.FAIL_SAFE:
            prev = self.state
            self.fail_stage = prev.value
            self.fail_reason = reason
            self.state = TaskState.FAIL_SAFE
            self.state_enter_time_s = now_s
            self.visited_states.append(TaskState.FAIL_SAFE)
            self.transition_log.append(
                {
                    "time_s": now_s,
                    "from": prev.value,
                    "to": TaskState.FAIL_SAFE.value,
                    "reason": reason,
                }
            )

    def transition(self, next_state: TaskState, now_s: float, reason: str = "") -> None:
        """切换到下一状态并记录状态转移日志。"""
        prev = self.state
        self.state = next_state
        self.state_enter_time_s = now_s
        self.contact_lost_since_s = None
        if next_state != TaskState.RELEASE_RETREAT:
            self._release_arms_done = False
        self.visited_states.append(next_state)
        self.transition_log.append(
            {
                "time_s": now_s,
                "from": prev.value,
                "to": next_state.value,
                "reason": reason,
            }
        )

    def _active_waypoint(self) -> Optional[StandPose]:
        if 0 <= self.waypoint_idx < len(self.waypoints):
            return self.waypoints[self.waypoint_idx]
        return None

    def _advance_waypoints(self, base_status: Optional[BaseStatus]) -> bool:
        """推进多段移动路点；全部到达返回 True。"""
        if base_status is None:
            return False
        if base_status.collision_detected:
            return False
        if base_status.timed_out:
            return False
        if base_status.reached:
            self.waypoint_idx += 1
        return self.waypoint_idx >= len(self.waypoints)

    def _check_carrying_health(self, grasp_feedback: Optional[GraspFeedback], now_s: float) -> Tuple[bool, bool]:
        """搬运过程监控：返回 (healthy, pause_base_to_recheck)。"""
        if grasp_feedback is None:
            return True, False
        if grasp_feedback.box_slip_detected:
            self.trigger_fail_safe("搬运途中检测到箱体明显滑脱", now_s)
            return False, True

        # 启用门控辅助期间只要辅助约束激活且未滑脱即认为受控
        if grasp_feedback.assistance_active:
            self.contact_lost_since_s = None
            return True, False

        if grasp_feedback.both_contact_stable or (grasp_feedback.left_contact and grasp_feedback.right_contact):
            self.contact_lost_since_s = None
            return True, False

        if self.contact_lost_since_s is None:
            self.contact_lost_since_s = now_s
            return True, True  # 先减速停车复查

        if (now_s - self.contact_lost_since_s) > self.contact_loss_grace_s:
            self.trigger_fail_safe("持箱状态无法确认（双侧接触持续失联）", now_s)
            return False, True
        return True, True

    def step(
        self,
        now_s: float,
        detection: Optional[BoxDetection] = None,
        base_status: Optional[BaseStatus] = None,
        grasp_feedback: Optional[GraspFeedback] = None,
        place_check: Optional[PlaceCheckInput] = None,
    ) -> TaskState:
        """单步推进 18 状态机（非阻塞）。"""
        if base_status is not None:
            self.current_base_pose = base_status.current_pose

        if self.state in (TaskState.DONE, TaskState.FAIL_SAFE):
            return self.state

        if self.is_timed_out(now_s):
            self.trigger_fail_safe(f"状态 {self.state.value} 超时", now_s)
            return self.state

        if base_status is not None and base_status.collision_detected:
            self.trigger_fail_safe(f"状态 {self.state.value} 发生碰撞", now_s)
            return self.state

        if base_status is not None and base_status.timed_out:
            self.trigger_fail_safe(f"状态 {self.state.value} 底盘移动超时", now_s)
            return self.state

        if self.state == TaskState.INIT:
            self.transition(TaskState.PERCEIVE_BOX, now_s, "记录起点并开始视觉识别")
            return self.state

        if self.state == TaskState.PERCEIVE_BOX:
            if detection is not None:
                if self.accept_detection(detection, now_s):
                    self.transition(TaskState.PLAN_STAND, now_s, "获得有效箱体观测")
                elif self.state != TaskState.FAIL_SAFE:
                    if self.perceive_retry_count < self.max_perceive_retries:
                        self.perceive_retry_count += 1
                    else:
                        self.trigger_fail_safe("视觉识别重试次数耗尽", now_s)
            return self.state

        if self.state == TaskState.PLAN_STAND:
            assert self.latest_detection is not None
            self.stand_candidates = self.stand_planner.plan_rack_stand_candidates(self.latest_detection)
            if not self.stand_candidates:
                self.trigger_fail_safe("料架前无可达且无碰撞的站位候选", now_s)
                return self.state
            self.active_rack_stand = self.stand_candidates[0]
            self.waypoints = [self.active_rack_stand]
            self.waypoint_idx = 0
            self.transition(TaskState.APPROACH_RACK, now_s, "站位规划完成")
            return self.state

        if self.state == TaskState.APPROACH_RACK:
            if self._advance_waypoints(base_status):
                self.transition(TaskState.RECHECK, now_s, "到达料架前站位，请求二次复测")
            return self.state

        if self.state == TaskState.RECHECK:
            if detection is None:
                return self.state
            if not self.accept_detection(detection, now_s):
                if self.state != TaskState.FAIL_SAFE:
                    self.trigger_fail_safe("到架复测箱体失效", now_s)
                return self.state

            # 判断复测箱位相对初次预测偏移是否过大，决定调整站位还是直接生成预抱点
            need_replan = False
            if self.initial_detection is not None:
                pos_diff = math.hypot(
                    float(detection.center_world[0] - self.initial_detection.center_world[0]),
                    float(detection.center_world[1] - self.initial_detection.center_world[1]),
                )
                yaw_diff = abs(wrap_angle_rad(detection.yaw_world - self.initial_detection.yaw_world))
                if pos_diff > self.recheck_replan_pos_thresh_m or yaw_diff > self.recheck_replan_yaw_thresh_rad:
                    need_replan = True

            if need_replan and self.replan_stand_count < self.max_replan_stand_retries:
                self.replan_stand_count += 1
                self.initial_detection = detection
                self.transition(TaskState.PLAN_STAND, now_s, "复测偏差超限，重新规划站位")
                return self.state

            pre_targets = self.grasp_generator.make_pre_grasp_targets(detection)
            self.pre_grasp_waypoint = self.grasp_generator.make_pre_grasp_waypoint(detection, pre_targets)
            if self.pre_grasp_check is not None:
                close_targets = self.grasp_generator.make_close_targets(detection)
                lift_targets = self.grasp_generator.make_lift_targets(close_targets, base_pose=self.current_base_pose)
                chain = [t for t in (self.pre_grasp_waypoint, pre_targets, close_targets, lift_targets) if t is not None]
                check = self.pre_grasp_check(chain)
                if (not check.ok) and self.pre_grasp_retry_count >= self.max_pre_grasp_retries:
                    if check.blocking:
                        self.trigger_fail_safe(f"多次靠架后仍无法安全抓取：{check.reason}", now_s)
                        return self.state
                    # 预演仍无穿透、仅余量偏小：继续抓取，不再反复挪站位
                elif not check.ok:
                    self.pre_grasp_retry_count += 1
                    self.initial_detection = detection
                    self.stand_planner.stand_dist_correction_m += float(check.stand_dist_correction_m)
                    self.transition(TaskState.PLAN_STAND, now_s, f"{check.reason}，调整站距重新靠架")
                    return self.state

            self.current_arm_targets = pre_targets
            self.transition(TaskState.PRE_GRASP, now_s, "更新双侧预抱目标")
            return self.state

        if self.state == TaskState.PRE_GRASP:
            if grasp_feedback is not None and grasp_feedback.targets_reached:
                if not grasp_feedback.ik_converged:
                    self.trigger_fail_safe("预抱姿态 IK 未收敛", now_s)
                    return self.state
                assert self.latest_detection is not None
                self.close_targets = self.grasp_generator.make_close_targets(self.latest_detection)
                self.current_arm_targets = self.close_targets
                self.transition(TaskState.GRASP_CLOSE, now_s, "双手到达预抱点，开始平滑闭合")
            return self.state

        if self.state == TaskState.GRASP_CLOSE:
            if grasp_feedback is not None and grasp_feedback.targets_reached:
                if grasp_feedback.both_contact_stable:
                    if self.assistance_mode == "gated_weld" and not grasp_feedback.assistance_active:
                        self.assist_enable_requested = True
                        return self.state
                    self.assist_enable_requested = False
                    assert self.close_targets is not None
                    self.current_arm_targets = self.grasp_generator.make_lift_targets(
                        self.close_targets, base_pose=self.current_base_pose
                    )
                    self.carrying_box = True
                    self.transition(TaskState.LIFT_BOX, now_s, "双侧接触稳定，开始竖直抬箱")
                else:
                    self.trigger_fail_safe("闭合完成但双侧手-箱接触未建立", now_s)
            return self.state

        if self.state == TaskState.LIFT_BOX:
            healthy, _ = self._check_carrying_health(grasp_feedback, now_s)
            if not healthy:
                return self.state
            if grasp_feedback is not None and grasp_feedback.targets_reached:
                box_lift = grasp_feedback.extra.get("box_lift_height_m") if grasp_feedback.extra else None
                if box_lift is not None and float(box_lift) < self.lift_min_height_m:
                    self.trigger_fail_safe(
                        f"只抬手未抬箱或离架高度不足 ({float(box_lift):.3f} m < {self.lift_min_height_m:.3f} m)",
                        now_s,
                    )
                    return self.state
                ik_error_m = max(float(grasp_feedback.left_tracking_error_m), float(grasp_feedback.right_tracking_error_m))
                if ik_error_m > self.lift_max_ik_error_m:
                    self.trigger_fail_safe(
                        f"抬箱后手臂 IK 误差过大 ({1000 * ik_error_m:.0f} mm > {1000 * self.lift_max_ik_error_m:.0f} mm)，不放行离架",
                        now_s,
                    )
                    return self.state
                assert self.active_rack_stand is not None
                clear_pose = self.stand_planner.plan_clear_rack_pose(self.active_rack_stand)
                self.waypoints = [clear_pose]
                self.waypoint_idx = 0
                self.transition(TaskState.CLEAR_RACK, now_s, "箱体抬离料架，开始直退离架")
            return self.state

        if self.state == TaskState.CLEAR_RACK:
            healthy, pause_base = self._check_carrying_health(grasp_feedback, now_s)
            if not healthy or pause_base:
                return self.state
            if self._advance_waypoints(base_status):
                wb_stand = self.stand_planner.plan_workbench_stand()
                self.active_wb_stand = wb_stand
                clear_pose = self.waypoints[-1]
                self.waypoints = self.stand_planner.plan_transport_waypoints(clear_pose, wb_stand)
                self.waypoint_idx = 0
                self.transition(TaskState.TRANSPORT, now_s, "已退出料架，开始持箱转运")
            return self.state

        if self.state == TaskState.TRANSPORT:
            healthy, pause_base = self._check_carrying_health(grasp_feedback, now_s)
            if not healthy or pause_base:
                return self.state
            if self._advance_waypoints(base_status):
                assert self.latest_detection is not None
                wb_target_center = [
                    self.stand_planner.wb_pos[0],
                    self.stand_planner.wb_pos[1],
                    self.stand_planner.wb_surface_height_m,
                ]
                self.current_arm_targets = self.grasp_generator.make_align_place_targets(
                    target_center_world=wb_target_center,
                    target_yaw_world=self.stand_planner.wb_facing_yaw,
                    box_size=self.latest_detection.box_size,
                )
                self.transition(TaskState.ALIGN_PLACE, now_s, "到达工作台前，对齐目标区长边")
            return self.state

        if self.state == TaskState.ALIGN_PLACE:
            healthy, _ = self._check_carrying_health(grasp_feedback, now_s)
            if not healthy:
                return self.state
            if grasp_feedback is not None and grasp_feedback.targets_reached:
                assert self.latest_detection is not None
                self.lower_targets = self.grasp_generator.make_lower_targets(
                    target_center_world=self.stand_planner.wb_pos,
                    target_yaw_world=self.stand_planner.wb_facing_yaw,
                    box_size=self.latest_detection.box_size,
                    surface_z_m=self.stand_planner.wb_surface_height_m,
                )
                self.current_arm_targets = self.lower_targets
                self.transition(TaskState.LOWER_BOX, now_s, "对正完成，下降落台")
            return self.state

        if self.state == TaskState.LOWER_BOX:
            if grasp_feedback is not None:
                raw_support = bool(grasp_feedback.extra.get("table_support_confirmed", False)) if grasp_feedback.extra else False
                support_ok = raw_support and ((now_s - self.state_enter_time_s) >= 0.4)
                allow_traj_only = self.base_mode != "freebase_amp_rl"
                if support_ok or (allow_traj_only and grasp_feedback.targets_reached):
                    if grasp_feedback.assistance_active:
                        self.assist_release_requested = True
                        return self.state
                    self.assist_release_requested = False
                    self.carrying_box = False
                    assert self.lower_targets is not None
                    self.current_arm_targets = self.grasp_generator.make_release_targets(self.lower_targets)
                    assert self.active_wb_stand is not None
                    retreat_pose = self.stand_planner.plan_workbench_retreat_pose(self.active_wb_stand)
                    self.waypoints = [retreat_pose]
                    self.waypoint_idx = 0
                    self.retreat_done_time_s = None
                    self.transition(TaskState.RELEASE_RETREAT, now_s, "台面已承重，松手撤臂并后退")
            return self.state

        if self.state == TaskState.RELEASE_RETREAT:
            if grasp_feedback is not None and grasp_feedback.assistance_active:
                self.assist_release_requested = True
                return self.state
            self.assist_release_requested = False
            arms_done = self._release_arms_done or (grasp_feedback is not None and grasp_feedback.targets_reached)
            if arms_done and not self._release_arms_done:
                self._release_arms_done = True
            base_done = (
                self._advance_waypoints(base_status) or (self.waypoint_idx >= len(self.waypoints))
                if self._release_arms_done
                else False
            )
            if arms_done and base_done:
                if self.retreat_done_time_s is None:
                    self.retreat_done_time_s = now_s
                if (now_s - self.retreat_done_time_s) >= self.place_settle_wait_s:
                    self.transition(TaskState.VERIFY_RESULT, now_s, "静置 1 s 完成，开始放置核验")
            return self.state

        if self.state == TaskState.VERIFY_RESULT:
            if place_check is not None:
                if place_check.passed:
                    self.waypoints = self.stand_planner.plan_return_waypoints(self.current_base_pose, self.home_pose)
                    self.waypoint_idx = 0
                    T_wb = pose_to_transform(self.current_base_pose.x, self.current_base_pose.y, 0.0, self.current_base_pose.yaw)
                    self.current_arm_targets = self.grasp_generator.make_safe_posture_targets(T_wb)
                    self.transition(TaskState.RETURN_HOME, now_s, "放置核验通过，空手返程")
                else:
                    self.trigger_fail_safe(f"放置核验未通过: {place_check.reason}", now_s)
            return self.state

        if self.state == TaskState.RETURN_HOME:
            if self._advance_waypoints(base_status):
                assert base_status is not None
                if (
                    base_status.position_error_m <= self.return_pos_tol_m
                    and base_status.yaw_error_rad <= self.return_yaw_tol_rad
                ):
                    T_wb = pose_to_transform(
                        base_status.current_pose.x,
                        base_status.current_pose.y,
                        0.0,
                        base_status.current_pose.yaw,
                    )
                    self.current_arm_targets = self.grasp_generator.make_safe_posture_targets(T_wb)
                    self.safe_posture_reached_time_s = None
                    self.transition(TaskState.SAFE_POSTURE, now_s, "返回起点，恢复安全姿态")
                else:
                    self.trigger_fail_safe(
                        f"返程终点偏差超限 (pos={base_status.position_error_m:.3f} m, yaw={math.degrees(base_status.yaw_error_rad):.1f} deg)",
                        now_s,
                    )
            return self.state

        if self.state == TaskState.SAFE_POSTURE:
            if grasp_feedback is not None and grasp_feedback.targets_reached:
                if self.safe_posture_reached_time_s is None:
                    self.safe_posture_reached_time_s = now_s
                if (now_s - self.safe_posture_reached_time_s) >= self.return_settle_wait_s:
                    self.transition(TaskState.DONE, now_s, "安全姿态稳定 1 s，任务完成")
            return self.state

        return self.state

    def get_command(self) -> FSMCommand:
        """返回当前状态下向控制与感知模块发出的非阻塞动作指令。"""
        if self.state == TaskState.FAIL_SAFE:
            return FSMCommand(
                state=self.state,
                hold_mode=self.carrying_box,
                stop_base=True,
                note=self.fail_reason,
            )

        if self.state == TaskState.DONE:
            return FSMCommand(state=self.state, stop_base=True, note="任务完成")

        base_target = None
        if self.state in (TaskState.APPROACH_RACK, TaskState.CLEAR_RACK, TaskState.TRANSPORT, TaskState.RELEASE_RETREAT, TaskState.RETURN_HOME):
            base_target = self._active_waypoint()

        stop_base = self.contact_lost_since_s is not None or base_target is None
        if self.state == TaskState.RELEASE_RETREAT and not self._release_arms_done:
            stop_base = True
        hold_mode = self.state in (TaskState.CLEAR_RACK, TaskState.TRANSPORT, TaskState.RETURN_HOME) or (
            self.state == TaskState.RELEASE_RETREAT and self._release_arms_done
        )

        return FSMCommand(
            state=self.state,
            base_target=base_target,
            arm_targets=self.current_arm_targets,
            hold_mode=hold_mode,
            stop_base=stop_base,
            request_perception=(self.state in (TaskState.PERCEIVE_BOX, TaskState.RECHECK)),
            request_place_verify=(self.state == TaskState.VERIFY_RESULT),
            request_assist_enable=self.assist_enable_requested,
            request_assist_release=self.assist_release_requested,
        )

    def step_with_command(
        self,
        now_s: float,
        detection: Optional[BoxDetection] = None,
        base_status: Optional[BaseStatus] = None,
        grasp_feedback: Optional[GraspFeedback] = None,
        place_check: Optional[PlaceCheckInput] = None,
    ) -> FSMCommand:
        """推进一个周期并返回控制指令。"""
        self.step(
            now_s=now_s,
            detection=detection,
            base_status=base_status,
            grasp_feedback=grasp_feedback,
            place_check=place_check,
        )
        return self.get_command()

    def to_stage_results(self) -> Dict[str, Result]:
        """将精细 18 状态运行轨迹映射为任务书表 B.1 的五大统计阶段结果。"""
        visited = set(self.visited_states)
        results: Dict[str, Result] = {
            "perception": "NOT_EXECUTED",
            "grasp": "NOT_EXECUTED",
            "transport": "NOT_EXECUTED",
            "place": "NOT_EXECUTED",
            "return_home": "NOT_EXECUTED",
        }

        fail = self.fail_stage
        # 1. 识别：首次进入 PERCEIVE_BOX
        if TaskState.PERCEIVE_BOX in visited:
            if fail == TaskState.PERCEIVE_BOX.value:
                results["perception"] = "FAILED"
                return results
            if TaskState.PLAN_STAND in visited:
                results["perception"] = "SUCCESS"

        # 2. 抓取：进入 PLAN_STAND 至 LIFT_BOX 结束
        grasp_states = {
            TaskState.PLAN_STAND.value,
            TaskState.APPROACH_RACK.value,
            TaskState.RECHECK.value,
            TaskState.PRE_GRASP.value,
            TaskState.GRASP_CLOSE.value,
            TaskState.LIFT_BOX.value,
        }
        if TaskState.PLAN_STAND in visited:
            if fail in grasp_states:
                results["grasp"] = "FAILED"
                return results
            if TaskState.CLEAR_RACK in visited:
                results["grasp"] = "SUCCESS"

        # 3. 搬运：CLEAR_RACK 至 TRANSPORT 结束
        if TaskState.CLEAR_RACK in visited:
            if fail in (TaskState.CLEAR_RACK.value, TaskState.TRANSPORT.value):
                results["transport"] = "FAILED"
                return results
            if TaskState.ALIGN_PLACE in visited:
                results["transport"] = "SUCCESS"

        # 4. 放置：ALIGN_PLACE 至 VERIFY_RESULT 通过
        place_states = {
            TaskState.ALIGN_PLACE.value,
            TaskState.LOWER_BOX.value,
            TaskState.RELEASE_RETREAT.value,
            TaskState.VERIFY_RESULT.value,
        }
        if TaskState.ALIGN_PLACE in visited:
            if fail in place_states:
                results["place"] = "FAILED"
                return results
            if TaskState.RETURN_HOME in visited:
                results["place"] = "SUCCESS"

        # 5. 返程：RETURN_HOME 至 DONE
        if TaskState.RETURN_HOME in visited:
            if fail in (TaskState.RETURN_HOME.value, TaskState.SAFE_POSTURE.value):
                results["return_home"] = "FAILED"
                return results
            if TaskState.DONE in visited:
                results["return_home"] = "SUCCESS"

        return results
