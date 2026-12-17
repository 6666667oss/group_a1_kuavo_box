"""M3：完整搬运任务有限状态机（FSM）。

核心约束（任务书 §2.1 & §3.3）：
1. 正式模式下（formal_mode=True），状态机强制拒收任何 source != "camera_vision" 的箱体观测，
   从结构上杜绝仿真真值回填给规划器。
2. 非阻塞步进设计：每个控制周期调用 step() 更新状态转移，绝不阻塞主循环。
3. 所有非终止状态配置超时上限；超时、越限或异常碰撞统一进入 FAIL_SAFE。
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional

from interfaces import BaseStatus, BoxDetection, GraspFeedback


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


class TaskStateMachine:
    """非阻塞有限状态机骨架。"""

    def __init__(self, control_config: Optional[Dict[str, Any]] = None, formal_mode: bool = True) -> None:
        self.config = control_config or {}
        self.formal_mode = formal_mode
        self.state: TaskState = TaskState.INIT
        self.state_enter_time_s: float = 0.0
        self.fail_stage: str = "NONE"
        self.fail_reason: str = ""

        retries = self.config.get("retries", {})
        self.max_perceive_retries: int = int(retries.get("max_perceive_retries", 2))
        self.max_replan_stand_retries: int = int(retries.get("max_replan_stand_retries", 1))
        self.perceive_retry_count: int = 0
        self.replan_stand_count: int = 0
        self.latest_detection: Optional[BoxDetection] = None

    def reset(self, now_s: float = 0.0) -> None:
        """复位状态机内部状态与重试计数。"""
        self.state = TaskState.INIT
        self.state_enter_time_s = now_s
        self.fail_stage = "NONE"
        self.fail_reason = ""
        self.perceive_retry_count = 0
        self.replan_stand_count = 0
        self.latest_detection = None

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
        return True

    def is_timed_out(self, now_s: float) -> bool:
        """检查当前非终止状态是否超过配置时限。"""
        if self.state in (TaskState.INIT, TaskState.DONE, TaskState.FAIL_SAFE):
            return False
        timeouts = self.config.get("timeouts_s", {})
        limit = float(timeouts.get(self.state.value, 30.0))
        return (now_s - self.state_enter_time_s) > limit

    def trigger_fail_safe(self, reason: str, now_s: float) -> None:
        """记录首个终止失败阶段并切入 FAIL_SAFE。"""
        if self.state != TaskState.FAIL_SAFE:
            self.fail_stage = self.state.value
            self.fail_reason = reason
            self.state = TaskState.FAIL_SAFE
            self.state_enter_time_s = now_s

    def transition(self, next_state: TaskState, now_s: float) -> None:
        """切换到下一状态并刷新入态时间戳。"""
        self.state = next_state
        self.state_enter_time_s = now_s

    def step(
        self,
        now_s: float,
        detection: Optional[BoxDetection] = None,
        base_status: Optional[BaseStatus] = None,
        grasp_feedback: Optional[GraspFeedback] = None,
    ) -> TaskState:
        """单步推进状态机（由主控制循环每周期调用，M3 在 feat/m3-planning-fsm 补全完整转移）。"""
        if self.state in (TaskState.DONE, TaskState.FAIL_SAFE):
            return self.state

        if self.is_timed_out(now_s):
            self.trigger_fail_safe(f"状态 {self.state.value} 超时", now_s)
            return self.state

        if self.state == TaskState.INIT:
            self.transition(TaskState.PERCEIVE_BOX, now_s)
            return self.state

        if self.state == TaskState.PERCEIVE_BOX and detection is not None:
            if self.accept_detection(detection, now_s):
                self.transition(TaskState.PLAN_STAND, now_s)
            elif self.state != TaskState.FAIL_SAFE:
                if self.perceive_retry_count < self.max_perceive_retries:
                    self.perceive_retry_count += 1
                else:
                    self.trigger_fail_safe("视觉识别重试次数耗尽", now_s)
            return self.state

        # 其余状态转移逻辑（PLAN_STAND -> ... -> DONE）由 M3 在模块分支中完善
        _ = (base_status, grasp_feedback)
        return self.state
