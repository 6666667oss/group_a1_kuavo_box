"""M3（任务规划、抓点生成与 18 状态机）完整单元测试。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from interfaces import BaseStatus, BoxDetection, GraspFeedback, StandPose
from planning.grasp_points import GraspPointGenerator
from planning.stand_planner import StandPlanner, check_box_in_target_zone
from planning.state_machine import PlaceCheckInput, TaskState, TaskStateMachine

ROOT = Path(__file__).resolve().parent.parent


def _load_configs():
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))
    return scene_cfg, ctrl_cfg


def _make_detection(
    x: float = 1.20,
    y: float = 0.0,
    z: float = 0.89,
    yaw: float = 0.0,
    source: str = "camera_vision",
    valid: bool = True,
) -> BoxDetection:
    return BoxDetection(
        valid=valid,
        center_world=np.array([x, y, z], dtype=np.float64),
        yaw_world=yaw,
        box_size=np.array([0.34, 0.24, 0.18], dtype=np.float64),
        confidence=0.95 if valid else 0.0,
        source=source,
        frame_time_s=0.1,
        camera_id="head_cam",
    )


def test_box_in_target_zone_margin() -> None:
    """验证任务书 §3.3 放置余量：34x24 cm 箱体相对 46x36 cm 目标框偏转 20° 入框，35° 越界。"""
    # 沿局部 X 短边 0.24, 局部 Y 长边 0.34；目标框 X=0.36, Y=0.46
    inside_0, over_0 = check_box_in_target_zone([0.0, -1.5], 0.0, [0.24, 0.34], [0.0, -1.5], 0.0, [0.36, 0.46])
    assert inside_0 and over_0 == 0.0

    # 偏转 20 度时短边方向投影 0.34*sin(20°) + 0.24*cos(20°) ≈ 0.3418 m < 0.36 m
    inside_20, over_20 = check_box_in_target_zone(
        [0.0, -1.5],
        math.radians(20.0),
        [0.24, 0.34],
        [0.0, -1.5],
        0.0,
        [0.36, 0.46],
    )
    assert inside_20 and over_20 == 0.0

    # 偏转 35 度时投影超过 0.36 m，必须判出越界
    inside_35, over_35 = check_box_in_target_zone(
        [0.0, -1.5],
        math.radians(35.0),
        [0.24, 0.34],
        [0.0, -1.5],
        0.0,
        [0.36, 0.46],
    )
    assert not inside_35 and over_35 > 0.01


def test_stand_planner_candidates_and_filtering() -> None:
    scene_cfg, ctrl_cfg = _load_configs()
    planner = StandPlanner(scene_config=scene_cfg, control_config=ctrl_cfg)

    # 居中、偏移、±20° 偏航均应生成可达候选
    for dy in (0.0, -0.10, 0.10):
        for dyaw_deg in (-20.0, 0.0, 20.0):
            det = _make_detection(x=1.20, y=dy, z=0.89, yaw=math.radians(dyaw_deg))
            cands = planner.plan_rack_stand_candidates(det)
            assert len(cands) >= 1, f"dy={dy}, yaw={dyaw_deg} 应存在可行站位"
            # 所有候选必须满足配置的躯干离料架前缘最小净空
            front_x = float(scene_cfg["rack"]["front_edge_x_m"])
            min_clear = float(scene_cfg["robot_workspace"]["min_torso_rack_clearance_m"])
            assert all(front_x - c.x >= min_clear - 1e-6 for c in cands)

    # 极端超臂展深处箱体（x=1.80 m）时，站位会撞料架或够不到，必须全部筛掉
    unreachable_det = _make_detection(x=1.80, y=0.0, z=0.89, yaw=0.0)
    assert planner.plan_rack_stand_candidates(unreachable_det) == []
    assert len(planner.last_rejected_reasons) > 0


def test_grasp_point_generator_geometry() -> None:
    scene_cfg, ctrl_cfg = _load_configs()
    gen = GraspPointGenerator(scene_config=scene_cfg, control_config=ctrl_cfg)
    det = _make_detection(x=1.20, y=0.05, z=0.89, yaw=math.radians(15.0))

    pre = gen.make_pre_grasp_targets(det)
    close = gen.make_close_targets(det)
    lift = gen.make_lift_targets(close)

    # 预抱间距 = 0.34 + 2*0.08 = 0.50 m
    pre_gap = np.linalg.norm(pre.T_frame_left[:3, 3] - pre.T_frame_right[:3, 3])
    assert abs(pre_gap - 0.50) < 1e-6

    # 抱紧间距 = 0.34 + 2*(palm_contact_offset_m - grasp_squeeze_m)
    expected_close_gap = 0.34 + 2.0 * (
        ctrl_cfg["planning"]["palm_contact_offset_m"] - ctrl_cfg["planning"]["grasp_squeeze_m"]
    )
    close_gap = np.linalg.norm(close.T_frame_left[:3, 3] - close.T_frame_right[:3, 3])
    assert abs(close_gap - expected_close_gap) < 1e-6

    # 抬升保持间距，且 Z 抬高配置目标 lift_height_m
    expected_lift = ctrl_cfg["planning"]["lift_height_m"]
    assert abs(lift.T_frame_left[2, 3] - close.T_frame_left[2, 3] - expected_lift) < 1e-6
    assert abs(lift.T_frame_right[2, 3] - close.T_frame_right[2, 3] - expected_lift) < 1e-6

    # 撤臂张开距离应大于落台距离
    lower = gen.make_lower_targets([0.0, -1.5, 0.0], -math.pi / 2.0, det.box_size, surface_z_m=0.78)
    release = gen.make_release_targets(lower)
    release_gap = np.linalg.norm(release.T_frame_left[:3, 3] - release.T_frame_right[:3, 3])
    assert release_gap > close_gap + 0.15


def test_full_18_state_machine_happy_path() -> None:
    """用 Mock 信号从 INIT 完整跑通全部 18 状态至 DONE 并验证表 B.1 阶段口径。"""
    scene_cfg, ctrl_cfg = _load_configs()
    fsm = TaskStateMachine(control_config=ctrl_cfg, formal_mode=True, scene_config=scene_cfg)

    t = 0.0
    det = _make_detection()
    home = StandPose(0.0, 0.0, 0.0)

    def _base(reached: bool, pose: StandPose) -> BaseStatus:
        return BaseStatus(
            reached=reached,
            timed_out=False,
            current_pose=pose,
            position_error_m=0.0 if reached else 0.5,
            yaw_error_rad=0.0 if reached else 0.3,
        )

    def _arms(reached: bool, contact: bool, lift_h: float = 0.0, support: bool = False) -> GraspFeedback:
        return GraspFeedback(
            targets_reached=reached,
            left_contact=contact,
            right_contact=contact,
            both_contact_stable=contact,
            box_slip_detected=False,
            ik_converged=True,
            extra={"box_lift_height_m": lift_h, "table_support_confirmed": support},
        )

    # INIT -> PERCEIVE_BOX -> PLAN_STAND -> APPROACH_RACK
    assert fsm.step(t) == TaskState.PERCEIVE_BOX
    t += 0.1
    assert fsm.step(t, detection=det) == TaskState.PLAN_STAND
    t += 0.1
    assert fsm.step(t) == TaskState.APPROACH_RACK
    rack_stand = fsm.get_command().base_target
    assert rack_stand is not None

    # APPROACH_RACK -> RECHECK -> PRE_GRASP -> GRASP_CLOSE -> LIFT_BOX
    t += 1.0
    assert fsm.step(t, base_status=_base(True, rack_stand)) == TaskState.RECHECK
    t += 0.1
    assert fsm.step(t, detection=det) == TaskState.PRE_GRASP
    t += 0.5
    assert fsm.step(t, grasp_feedback=_arms(True, False)) == TaskState.GRASP_CLOSE
    t += 1.2
    assert fsm.step(t, grasp_feedback=_arms(True, True)) == TaskState.LIFT_BOX
    t += 1.0
    assert fsm.step(t, grasp_feedback=_arms(True, True, lift_h=0.12)) == TaskState.CLEAR_RACK

    # CLEAR_RACK -> TRANSPORT (多段路点) -> ALIGN_PLACE -> LOWER_BOX
    clear_target = fsm.get_command().base_target
    assert clear_target is not None
    t += 1.0
    assert fsm.step(t, base_status=_base(True, clear_target), grasp_feedback=_arms(True, True)) == TaskState.TRANSPORT

    while fsm.state == TaskState.TRANSPORT:
        wp = fsm.get_command().base_target
        assert wp is not None
        t += 1.0
        fsm.step(t, base_status=_base(True, wp), grasp_feedback=_arms(True, True))
    assert fsm.state == TaskState.ALIGN_PLACE
    align_cmd = fsm.get_command()
    assert align_cmd.arm_targets is not None
    expected_align_z = (
        float(scene_cfg["workbench"]["surface_height_m"])
        + 0.5 * float(scene_cfg["blue_box"]["size_m"][2])
        + float(ctrl_cfg["planning"]["place_hover_height_m"])
    )
    assert abs(float(align_cmd.arm_targets.T_frame_left[2, 3]) - expected_align_z) < 1e-4

    t += 1.0
    assert fsm.step(t, grasp_feedback=_arms(True, True)) == TaskState.LOWER_BOX
    t += 1.0
    assert fsm.step(t, grasp_feedback=_arms(True, True, support=True)) == TaskState.RELEASE_RETREAT
    # 未完成张开撤臂前应禁止底盘后退（防止拉超臂展）
    assert fsm.get_command().stop_base is True

    # RELEASE_RETREAT (撤臂后退 + 静置 1 s) -> VERIFY_RESULT -> RETURN_HOME -> SAFE_POSTURE -> DONE
    retreat_wp = fsm.get_command().base_target
    assert retreat_wp is not None
    t += 0.5
    assert fsm.step(t, base_status=_base(True, retreat_wp), grasp_feedback=_arms(True, False)) == TaskState.RELEASE_RETREAT
    t += 1.1  # 满足 place_settle_wait_s = 1.0 s
    assert fsm.step(t, base_status=_base(True, retreat_wp), grasp_feedback=_arms(True, False)) == TaskState.VERIFY_RESULT

    t += 0.2
    assert fsm.step(t, place_check=PlaceCheckInput(passed=True, tilt_deg=1.5, out_of_bounds_m=0.0)) == TaskState.RETURN_HOME

    while fsm.state == TaskState.RETURN_HOME:
        wp = fsm.get_command().base_target
        assert wp is not None
        t += 1.0
        fsm.step(t, base_status=_base(True, wp))
    assert fsm.state == TaskState.SAFE_POSTURE

    t += 0.5
    assert fsm.step(t, base_status=_base(True, home), grasp_feedback=_arms(True, False)) == TaskState.SAFE_POSTURE
    t += 1.1  # 满足 return_settle_wait_s = 1.0 s
    assert fsm.step(t, base_status=_base(True, home), grasp_feedback=_arms(True, False)) == TaskState.DONE

    stages = fsm.to_stage_results()
    assert all(v == "SUCCESS" for v in stages.values())
    assert fsm.fail_stage == "NONE"


def test_fsm_retries_replan_and_fault_handling() -> None:
    scene_cfg, ctrl_cfg = _load_configs()
    fsm = TaskStateMachine(control_config=ctrl_cfg, formal_mode=True, scene_config=scene_cfg)

    # 1. 初识别重试 2 次（第 3 次失败后转 FAIL_SAFE）
    fsm.step(0.0)
    bad_det = _make_detection(valid=False)
    assert fsm.step(0.2, detection=bad_det) == TaskState.PERCEIVE_BOX
    assert fsm.step(0.4, detection=bad_det) == TaskState.PERCEIVE_BOX
    assert fsm.step(0.6, detection=bad_det) == TaskState.FAIL_SAFE
    assert fsm.to_stage_results()["perception"] == "FAILED"
    assert fsm.to_stage_results()["grasp"] == "NOT_EXECUTED"

    # 2. RECHECK 偏差超限时触发 1 次重站位
    fsm.reset(0.0)
    fsm.step(0.0)
    fsm.step(0.1, detection=_make_detection(x=1.20, y=0.0))
    fsm.step(0.2)
    stand = fsm.get_command().base_target
    assert stand is not None
    fsm.step(1.0, base_status=BaseStatus(True, False, stand, 0.0, 0.0))
    assert fsm.state == TaskState.RECHECK

    shifted_det = _make_detection(x=1.20, y=0.09)  # 偏移 9 cm > 6 cm 阈值
    assert fsm.step(1.1, detection=shifted_det) == TaskState.PLAN_STAND
    assert fsm.replan_stand_count == 1

    # 3. 搬运途中接触中断先停车复查，超时后转 FAIL_SAFE
    fsm.carrying_box = True
    fsm.transition(TaskState.TRANSPORT, 5.0)
    lost_fb = GraspFeedback(False, False, False, False, False, True)
    assert fsm.step(5.1, grasp_feedback=lost_fb) == TaskState.TRANSPORT
    assert fsm.get_command().stop_base is True
    assert fsm.step(5.7, grasp_feedback=lost_fb) == TaskState.FAIL_SAFE
    assert "持箱状态无法确认" in fsm.fail_reason
    assert fsm.get_command().hold_mode is True  # 失败时保持持箱支撑标志


def test_release_retreat_waits_for_arm_clearance() -> None:
    """验证 RELEASE_RETREAT 在双臂张开脱离确认（_release_arms_done）前严格禁止底盘移动，且保留 1.0 s 放置静置。"""
    scene_cfg, ctrl_cfg = _load_configs()
    fsm = TaskStateMachine(control_config=ctrl_cfg, formal_mode=True, scene_config=scene_cfg)
    fsm.reset(0.0)
    fsm.active_wb_stand = StandPose(0.0, -0.98, -0.5 * math.pi)
    fsm.waypoints = [StandPose(0.0, -0.63, -0.5 * math.pi)]
    fsm.waypoint_idx = 0
    fsm.transition(TaskState.RELEASE_RETREAT, 10.0)

    retreat_wp = fsm.waypoints[0]
    bs_reached = BaseStatus(True, False, retreat_wp, 0.0, 0.0)
    arms_opening = GraspFeedback(False, False, False, False, False, True)
    arms_done = GraspFeedback(True, False, False, False, False, True)

    # 双臂张开未完成前：即使底座报告 reached 也必须 stop_base=True 且不得进入静置计时
    fsm.step(10.5, base_status=bs_reached, grasp_feedback=arms_opening)
    assert fsm.state == TaskState.RELEASE_RETREAT
    assert fsm.get_command().stop_base is True
    assert fsm.retreat_done_time_s is None

    # 双臂张开完成后解除底座锁定，但仍须在退台到位后保持满 1.0 s 放置静置
    fsm.step(10.8, base_status=BaseStatus(False, False, StandPose(0.0, -0.90, -0.5 * math.pi), 0.27, 0.0), grasp_feedback=arms_done)
    assert fsm._release_arms_done is True
    assert fsm.get_command().stop_base is False
    fsm.step(12.0, base_status=bs_reached, grasp_feedback=arms_done)
    assert fsm.state == TaskState.RELEASE_RETREAT
    assert fsm.retreat_done_time_s == 12.0
    fsm.step(12.9, base_status=bs_reached, grasp_feedback=arms_done)
    assert fsm.state == TaskState.RELEASE_RETREAT
    fsm.step(13.05, base_status=bs_reached, grasp_feedback=arms_done)
    assert fsm.state == TaskState.VERIFY_RESULT


def test_lower_requires_stable_table_support() -> None:
    """验证 freebase 模式下 LOWER_BOX 禁止单凭轨迹完成松手，须台面法向力 >= 2 N 连续防抖 0.08 s 且入态 >= 0.4 s。"""
    from unittest.mock import patch
    from control.grasp_controller import GraspController

    # 1. 验证 GraspController 连续 0.08 s 承重防抖及掉力清零
    fb_ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    gc = GraspController(control_config=fb_ctrl_cfg)
    gc.reset()

    def _eval_with_force(fn_table: float, now_s: float) -> GraspFeedback:
        mocked = {"left_force_n": 15.0, "right_force_n": 15.0, "table_support_force_n": fn_table}
        with patch.object(gc, "evaluate_mujoco_contacts", return_value=mocked):
            return gc.update_feedback(
                model=None,  # type: ignore[arg-type]
                data=None,  # type: ignore[arg-type]
                now_s=now_s,
                targets_reached=True,
                ik_converged=True,
                left_tracking_error_m=0.0,
                right_tracking_error_m=0.0,
                left_hand_geoms=(),
                right_hand_geoms=(),
                box_geoms=(),
                workbench_geoms=(),
                rack_box_init_z_m=None,
            )

    # 首帧冲击力 >= 2 N 不得立刻确认
    fb0 = _eval_with_force(6.0, 1.00)
    assert fb0.extra["table_support_raw"] is True
    assert fb0.extra["table_support_confirmed"] is False
    # 持续 0.05 s 后掉力 -> 必须重置计时
    assert _eval_with_force(6.0, 1.05).extra["table_support_confirmed"] is False
    assert _eval_with_force(0.5, 1.06).extra["table_support_confirmed"] is False
    # 重新持续 0.08 s 后才确认
    assert _eval_with_force(5.0, 1.10).extra["table_support_confirmed"] is False
    assert _eval_with_force(5.0, 1.17).extra["table_support_confirmed"] is False
    assert _eval_with_force(5.0, 1.18).extra["table_support_confirmed"] is True

    # 2. 验证 freebase_amp_rl 下 FSM 禁止仅靠 targets_reached 提前在半空松手
    fb_scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    fsm = TaskStateMachine(control_config=fb_ctrl_cfg, formal_mode=True, scene_config=fb_scene_cfg)
    fsm.reset(0.0)
    fsm.active_wb_stand = StandPose(0.0, -0.98, -0.5 * math.pi)
    fsm.lower_targets = fsm.grasp_generator.make_lower_targets(
        [0.0, -1.5, 0.0], -0.5 * math.pi, np.array([0.34, 0.24, 0.18]), surface_z_m=0.78
    )
    fsm.transition(TaskState.LOWER_BOX, 20.0)

    # 轨迹完成但无台面承重 -> 严禁松手
    fb_no_support = GraspFeedback(True, True, True, True, False, True, extra={"table_support_confirmed": False})
    assert fsm.step(20.6, grasp_feedback=fb_no_support) == TaskState.LOWER_BOX
    # 台面承重确认但入态不足 0.4 s -> 仍保持 LOWER_BOX
    fb_ok_support = GraspFeedback(True, True, True, True, False, True, extra={"table_support_confirmed": True})
    assert fsm.step(20.3, grasp_feedback=fb_ok_support) == TaskState.LOWER_BOX
    # 满足连续承重确认 + 入态 >= 0.4 s -> 转入 RELEASE_RETREAT
    assert fsm.step(20.5, grasp_feedback=fb_ok_support) == TaskState.RELEASE_RETREAT
