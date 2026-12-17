"""M4（SE(3) 插值、基于 mj_jacSite 的双臂 DLS-IK 与抓持控制）真实 MuJoCo 单元测试。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from control.dual_arm_ik import DualArmIK
from control.grasp_controller import GraspController
from control.trajectory import (
    DualArmTrajectory,
    interpolate_pose,
    quat_slerp,
    quat_to_rotmat,
    rotation_error_vec,
    rotmat_to_quat,
)
from tests.mujoco_test_model import (
    LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS,
    build_test_model,
    get_arm_actuator_indices,
    set_base_pose,
)

ROOT = Path(__file__).resolve().parent.parent


def _load_ctrl_cfg():
    return yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _pose(pos, yaw: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rot_z(yaw)
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def test_se3_trajectory_and_quaternion_math() -> None:
    R = _rot_z(0.65)
    q = rotmat_to_quat(R)
    np.testing.assert_allclose(quat_to_rotmat(q), R, atol=1e-9)

    # 验证反号四元数 SLERP 仍走最短路径
    q_neg = -q
    q_mid = quat_slerp(np.array([1.0, 0.0, 0.0, 0.0]), q_neg, 0.5)
    R_mid = quat_to_rotmat(q_mid)
    np.testing.assert_allclose(R_mid, _rot_z(0.325), atol=1e-6)

    e_rot = rotation_error_vec(R, np.eye(3))
    np.testing.assert_allclose(e_rot, np.array([0.0, 0.0, 0.65]), atol=1e-9)

    T_start = _pose([0.2, 0.3, 0.8], 0.0)
    T_end = _pose([0.5, 0.2, 1.0], 0.4)
    traj = DualArmTrajectory(T_start, T_start, T_end, T_end, start_time_s=1.0, duration_s=1.2)
    Tl0, _, done0 = traj.sample(1.0)
    Tl1, _, done1 = traj.sample(2.2)
    assert not done0 and done1
    np.testing.assert_allclose(Tl0, T_start, atol=1e-9)
    np.testing.assert_allclose(Tl1, T_end, atol=1e-9)


def test_dual_arm_dls_ik_with_real_mujoco() -> None:
    ctrl_cfg = _load_ctrl_cfg()
    model, data = build_test_model()

    # 将底座放在料架前理想站位 x=0.73（按名称设置，绝不硬编码 qpos 索引）
    set_base_pose(model, data, 0.73, 0.0, 0.0)

    ik = DualArmIK(
        control_config=ctrl_cfg,
        left_joint_names=LEFT_ARM_JOINTS,
        right_joint_names=RIGHT_ARM_JOINTS,
    )

    T_left_des = _pose([1.15, 0.22, 0.89], yaw=0.1)
    T_right_des = _pose([1.15, -0.22, 0.89], yaw=0.1)

    qpos_before = data.qpos.copy()
    res = ik.solve(model, data, T_left_des, T_right_des)

    assert res.converged, res.reason
    assert res.left_pos_err_m < 0.002
    assert res.right_pos_err_m < 0.002
    assert res.left_rot_err_rad < 0.02
    assert res.right_rot_err_rad < 0.02
    assert res.hand_gap_ok
    # 确认 solve() 未污染实时仿真 data
    np.testing.assert_allclose(data.qpos, qpos_before, atol=1e-12)

    # 双手间距过近 (< 0.14 m) 必须被安全门控拦截
    T_too_close_l = _pose([1.10, 0.04, 0.89], 0.0)
    T_too_close_r = _pose([1.10, -0.04, 0.89], 0.0)
    res_close = ik.solve(model, data, T_too_close_l, T_too_close_r)
    assert not res_close.hand_gap_ok and not res_close.converged


def test_grasp_hold_transform_and_gated_weld_physics() -> None:
    ctrl_cfg = _load_ctrl_cfg()
    ctrl_cfg["control"]["assistance_mode"] = "gated_weld"
    model, data = build_test_model()

    # 1. 验证持箱基座随动更新：基座平移并旋转 90°，双手相对间距和水平度保持不变
    gc = GraspController(control_config=ctrl_cfg)
    T_base_0 = _pose([0.73, 0.0, 0.0], yaw=0.0)
    T_l_0 = _pose([1.20, 0.165, 1.01], yaw=0.0)
    T_r_0 = _pose([1.20, -0.165, 1.01], yaw=0.0)
    gc.latch_hold_poses(T_base_0, T_l_0, T_r_0)

    T_base_1 = _pose([0.30, -0.80, 0.02], yaw=-math.pi / 2.0)  # 包含轻微 z 起伏
    T_l_1, T_r_1 = gc.compute_hold_targets(T_base_1)
    assert abs(np.linalg.norm(T_l_1[:3, 3] - T_r_1[:3, 3]) - 0.33) < 1e-9
    # 基座旋转 -90° 后，双手在世界系下应旋转一致
    np.testing.assert_allclose(T_l_1[:3, :3], _rot_z(-math.pi / 2.0), atol=1e-9)

    # 2. 验证真实 MuJoCo 双臂平滑闭合夹紧蓝箱与门控 weld 生命周期
    gc.reset()
    set_base_pose(model, data, 0.73, 0.0, 0.0)
    left_act_ids, right_act_ids = get_arm_actuator_indices(model)

    ik = DualArmIK(
        control_config=ctrl_cfg,
        left_joint_names=LEFT_ARM_JOINTS,
        right_joint_names=RIGHT_ARM_JOINTS,
    )

    T_pre_l = _pose([1.20, 0.25, 0.89], 0.0)
    T_pre_r = _pose([1.20, -0.25, 0.89], 0.0)
    T_close_l = _pose([1.20, 0.162, 0.89], 0.0)
    T_close_r = _pose([1.20, -0.162, 0.89], 0.0)

    # 先快速到达预抱点
    res_pre = ik.solve(model, data, T_pre_l, T_pre_r)
    assert res_pre.converged, res_pre.reason
    data.ctrl[left_act_ids] = res_pre.q_left
    data.ctrl[right_act_ids] = res_pre.q_right
    for _ in range(400):
        mujoco.mj_step(model, data)

    # 尚未建立双侧接触前，门控必须拒绝启用 weld
    fb_before = gc.update_feedback(
        model,
        data,
        now_s=data.time,
        targets_reached=False,
        ik_converged=True,
        left_tracking_error_m=0.0,
        right_tracking_error_m=0.0,
        left_hand_geoms=("left_palm_geom",),
        right_hand_geoms=("right_palm_geom",),
        box_geoms=("blue_box_geom",),
    )
    assert not fb_before.both_contact_stable
    assert not gc.try_enable_assistance(model, data, data.time, fb_before, anchor_body_name="torso")

    # 平滑闭合 1.0 s + 保持 0.4 s
    traj = DualArmTrajectory(T_pre_l, T_pre_r, T_close_l, T_close_r, start_time_s=data.time, duration_s=1.0)
    steps_total = int(1.45 / model.opt.timestep)
    fb_after = fb_before
    finished = False
    for step_idx in range(steps_total):
        if step_idx % 5 == 0:
            Tl, Tr, finished = traj.sample(data.time)
            res = ik.solve(model, data, Tl, Tr)
            data.ctrl[left_act_ids] = res.q_left
            data.ctrl[right_act_ids] = res.q_right
        mujoco.mj_step(model, data)
        if step_idx % 5 == 0:
            fb_after = gc.update_feedback(
                model,
                data,
                now_s=data.time,
                targets_reached=finished,
                ik_converged=True,
                left_tracking_error_m=0.0,
                right_tracking_error_m=0.0,
                left_hand_geoms=("left_palm_geom",),
                right_hand_geoms=("right_palm_geom",),
                box_geoms=("blue_box_geom",),
            )

    assert fb_after.left_contact and fb_after.right_contact, fb_after.extra
    assert fb_after.both_contact_stable, fb_after.extra

    # 满足双侧稳定接触后允许开启，并校验事件记录与解除
    assert gc.try_enable_assistance(model, data, data.time, fb_after, anchor_body_name="torso")
    assert len(gc.assist_events) == 1 and gc.assist_events[0].action == "ENABLE"
    assert gc.release_assistance(model, data, data.time)
    assert len(gc.assist_events) == 2 and gc.assist_events[1].action == "RELEASE"
