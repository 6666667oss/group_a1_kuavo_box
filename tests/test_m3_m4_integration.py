"""M3（规划/状态机）+ M4（双臂轨迹/DLS-IK/纯物理抓持）真实 MuJoCo 闭环集成测试。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from control.dual_arm_ik import DualArmIK
from control.grasp_controller import GraspController
from control.trajectory import DualArmTrajectory
from interfaces import BaseStatus, BoxDetection, GraspFeedback, StandPose
from planning.state_machine import TaskState, TaskStateMachine
from tests.mujoco_test_model import (
    LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS,
    build_test_model,
    get_arm_actuator_indices,
    set_base_pose,
)

ROOT = Path(__file__).resolve().parent.parent


def _read_base_pose(model: mujoco.MjModel, data: mujoco.MjData) -> StandPose:
    bx_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_x")
    by_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_y")
    byaw_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_yaw")
    return StandPose(
        x=float(data.qpos[model.jnt_qposadr[bx_id]]),
        y=float(data.qpos[model.jnt_qposadr[by_id]]),
        yaw=float(data.qpos[model.jnt_qposadr[byaw_id]]),
    )


def _site_pose(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> np.ndarray:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = data.site_xmat[sid].reshape(3, 3)
    T[:3, 3] = data.site_xpos[sid]
    return T


def test_m3_m4_pure_physics_lift_in_mujoco() -> None:
    """串联 M3 + M4 在真实 MuJoCo 中完成：识别 -> 站位 -> 接近 -> 复测 -> 预抱 -> 纯物理抱紧 -> 抬箱 >=10 cm -> 进入离架。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))

    # 验证默认纯物理模式（不开启 weld 辅助）即可靠摩擦抬起 1.0 kg 蓝箱
    assert ctrl_cfg["control"]["assistance_mode"] == "none"

    model, data = build_test_model()
    set_base_pose(model, data, 0.0, 0.0, 0.0)
    left_act_ids, right_act_ids = get_arm_actuator_indices(model)
    base_act_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in ("act_base_x", "act_base_y", "act_base_yaw")
    ]

    box_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "blue_box")
    init_box_z = float(data.xpos[box_bid][2])

    fsm = TaskStateMachine(control_config=ctrl_cfg, formal_mode=True, scene_config=scene_cfg)
    ik = DualArmIK(control_config=ctrl_cfg, left_joint_names=LEFT_ARM_JOINTS, right_joint_names=RIGHT_ARM_JOINTS)
    gc = GraspController(control_config=ctrl_cfg)

    # 先让蓝箱在料架上自由落体静置几步
    for _ in range(100):
        mujoco.mj_step(model, data)
    init_box_z = float(data.xpos[box_bid][2])

    active_traj: DualArmTrajectory | None = None
    last_state: TaskState | None = None

    # 控制周期 100 Hz (每 5 个 0.002s 物理步运行一次上层控制，共最多 12 秒仿真时间)
    grasp_fb = GraspFeedback(False, False, False, False, False, True)
    for tick in range(1200):
        now_s = float(data.time)
        cur_base = _read_base_pose(model, data)

        # 生成当前所需观测或状态反馈
        det: BoxDetection | None = None
        if fsm.state in (TaskState.PERCEIVE_BOX, TaskState.RECHECK):
            # 模拟相机感知输出的合法相机观测（位置误差控制在 ~3mm 内）
            box_pos = data.xpos[box_bid]
            det = BoxDetection(
                valid=True,
                center_world=np.array([box_pos[0], box_pos[1], box_pos[2]], dtype=np.float64),
                yaw_world=0.0,
                box_size=np.array([0.34, 0.24, 0.18], dtype=np.float64),
                confidence=0.96,
                source="camera_vision",
                frame_time_s=now_s,
                camera_id="head_cam",
            )

        cmd = fsm.get_command()
        base_status: BaseStatus | None = None
        if cmd.base_target is not None:
            pos_err = math.hypot(cmd.base_target.x - cur_base.x, cmd.base_target.y - cur_base.y)
            yaw_err = abs(cmd.base_target.yaw - cur_base.yaw)
            base_status = BaseStatus(
                reached=(pos_err < 0.015 and yaw_err < 0.03),
                timed_out=False,
                current_pose=cur_base,
                position_error_m=pos_err,
                yaw_error_rad=yaw_err,
            )

        traj_finished = False
        ik_converged = True
        l_err = 0.0
        r_err = 0.0

        # 状态切换或新建臂轨迹
        if cmd.arm_targets is not None and (last_state != fsm.state or active_traj is None):
            Tl_cur = _site_pose(model, data, "ee_left")
            Tr_cur = _site_pose(model, data, "ee_right")
            active_traj = DualArmTrajectory(
                T_left_start=Tl_cur,
                T_right_start=Tr_cur,
                T_left_end=cmd.arm_targets.T_frame_left,
                T_right_end=cmd.arm_targets.T_frame_right,
                start_time_s=now_s,
                duration_s=cmd.arm_targets.duration_s,
                profile="quintic",
            )

        if active_traj is not None:
            Tl_ref, Tr_ref, traj_finished = active_traj.sample(now_s)
            ik_res = ik.solve(model, data, Tl_ref, Tr_ref)
            ik_converged = ik_res.converged
            l_err = ik_res.left_pos_err_m
            r_err = ik_res.right_pos_err_m
            data.ctrl[left_act_ids] = ik_res.q_left
            data.ctrl[right_act_ids] = ik_res.q_right

        if cmd.base_target is not None and not cmd.stop_base:
            data.ctrl[base_act_ids] = [cmd.base_target.x, cmd.base_target.y, cmd.base_target.yaw]

        grasp_fb: GraspFeedback = gc.update_feedback(
            model=model,
            data=data,
            now_s=now_s,
            targets_reached=traj_finished,
            ik_converged=ik_converged,
            left_tracking_error_m=l_err,
            right_tracking_error_m=r_err,
            left_hand_geoms=("left_palm_geom",),
            right_hand_geoms=("right_palm_geom",),
            box_geoms=("blue_box_geom",),
            box_body_name="blue_box",
            rack_box_init_z_m=init_box_z,
        )

        # 在 GRASP_CLOSE 阶段要求保持接触至少 min_contact_hold_s（0.3 s）
        if fsm.state == TaskState.GRASP_CLOSE and traj_finished and not grasp_fb.both_contact_stable:
            grasp_fb.targets_reached = False

        last_state = fsm.state
        fsm.step(now_s=now_s, detection=det, base_status=base_status, grasp_feedback=grasp_fb)
        if fsm.state != last_state:
            active_traj = None

        if fsm.state in (TaskState.CLEAR_RACK, TaskState.FAIL_SAFE):
            break

        for _ in range(5):
            mujoco.mj_step(model, data)

    assert fsm.state == TaskState.CLEAR_RACK, (
        f"未进入 CLEAR_RACK，当前={fsm.state}, reason={fsm.fail_reason}, extra={grasp_fb.extra}"
    )
    final_lift_m = float(data.xpos[box_bid][2] - init_box_z)
    assert final_lift_m >= 0.10, f"箱底实际抬起高度不足 10 cm: {final_lift_m:.4f} m, extra={grasp_fb.extra}"
