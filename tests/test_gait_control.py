"""M1/M4：12-DOF 下肢解析逆运动学、交替步态控制器与权限隔离单元测试。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from control.gait_controller import BipedalGaitController, solve_leg_ik_6dof
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent


def test_leg_ik_6dof_matches_mujoco_fk_and_level_foot() -> None:
    """在真实 MuJoCo biped_s45 模型中检验 6-DOF 腿部解析 IK 正向运动学脚底精度与水平度。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(ROOT / "scene" / "factory_scene.xml", scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, fixed_baseline=True)
        assert env.model is not None and env.data is not None

        # 记录名义贴地站立时左右脚底基准位置
        q0_l = solve_leg_ik_6dof("left", 0.0, 0.0, 0.0, 0.0)
        q0_r = solve_leg_ik_6dof("right", 0.0, 0.0, 0.0, 0.0)
        for adr, val in zip(env._left_leg_qpos_adrs, q0_l):
            env.data.qpos[adr] = float(val)
        for adr, val in zip(env._right_leg_qpos_adrs, q0_r):
            env.data.qpos[adr] = float(val)
        mujoco.mj_forward(env.model, env.data)

        ref_l = env.data.site_xpos[env._left_foot_site_id].copy()
        ref_r = env.data.site_xpos[env._right_foot_site_id].copy()
        assert abs(ref_l[2]) < 0.002 and abs(ref_r[2]) < 0.002

        test_cases = [
            (0.0, 0.0, 0.0, 0.0),
            (0.12, 0.0, 0.08, 0.0),
            (-0.12, 0.0, 0.0, 0.0),
            (0.0, 0.05, 0.05, 0.0),
            (0.0, 0.0, 0.06, 0.20),
        ]
        for dx, dy, lift, yaw in test_cases:
            ql = solve_leg_ik_6dof("left", dx, dy, lift, yaw)
            qr = solve_leg_ik_6dof("right", dx, dy, lift, yaw)
            for adr, val in zip(env._left_leg_qpos_adrs, ql):
                env.data.qpos[adr] = float(val)
            for adr, val in zip(env._right_leg_qpos_adrs, qr):
                env.data.qpos[adr] = float(val)
            mujoco.mj_forward(env.model, env.data)

            pos_l = env.data.site_xpos[env._left_foot_site_id]
            pos_r = env.data.site_xpos[env._right_foot_site_id]
            err_l = float(np.linalg.norm(pos_l - (ref_l + np.array([dx, dy, lift]))))
            err_r = float(np.linalg.norm(pos_r - (ref_r + np.array([dx, dy, lift]))))
            assert err_l < 0.005, f"左脚 FK 误差超限 ({dx},{dy},{lift},{yaw}): {err_l:.4f} m"
            assert err_r < 0.005, f"右脚 FK 误差超限 ({dx},{dy},{lift},{yaw}): {err_r:.4f} m"

            R_l = env.data.site_xmat[env._left_foot_site_id].reshape(3, 3)
            R_r = env.data.site_xmat[env._right_foot_site_id].reshape(3, 3)
            tilt_l_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R_l[2, 2])))))
            tilt_r_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R_r[2, 2])))))
            assert tilt_l_deg < 1.5 and tilt_r_deg < 1.5
    finally:
        env.close()


def test_gait_controller_alternating_steps_and_stop_settle() -> None:
    """验证前进 + 原地转向 + 停稳过程中真实物理双腿交替抬脚与平稳落地归正。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(ROOT / "scene" / "factory_scene.xml", scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, fixed_baseline=True)
        gait = BipedalGaitController(control_config=ctrl_cfg)
        gait.reset()
        dt = 0.01

        l_knees: list[float] = []
        r_knees: list[float] = []
        l_foot_z: list[float] = []
        r_foot_z: list[float] = []

        # 前进 2.0 s -> 转弯 1.5 s -> 停稳 1.0 s
        for i in range(450):
            t = i * dt
            if t < 2.0:
                vx, vy, wz = 0.40, 0.0, 0.0
            elif t < 3.5:
                vx, vy, wz = 0.0, 0.0, 0.80
            else:
                vx, vy, wz = 0.0, 0.0, 0.0

            ql, qr = gait.step(vx, vy, wz, dt_s=dt, carrying=False)
            env.set_leg_ctrl(ql, qr)
            env.step()
            rs = env.get_robot_state()
            l_knees.append(float(rs["q_left_leg"][3]))
            r_knees.append(float(rs["q_right_leg"][3]))
            l_foot_z.append(float(rs["l_foot_sole_pos"][2]))
            r_foot_z.append(float(rs["r_foot_sole_pos"][2]))

        # 验证行走与转向期间双膝产生明显交替屈伸，摆动脚真实离地 >= 4.5 cm，支撑脚贴地
        assert (max(l_knees) - min(l_knees)) > 0.25
        assert (max(r_knees) - min(r_knees)) > 0.25
        assert max(l_foot_z[:350]) >= 0.045
        assert max(r_foot_z[:350]) >= 0.045
        assert -0.006 <= min(l_foot_z) <= 0.006
        assert -0.006 <= min(r_foot_z) <= 0.006

        # 验证停稳 1 s 后双脚回到对称贴地站立高度
        assert abs(l_foot_z[-1]) < 0.006 and abs(r_foot_z[-1]) < 0.006
        assert abs(l_knees[-1] - r_knees[-1]) < 0.02
    finally:
        env.close()


def test_leg_ctrl_isolation_from_arms_and_base() -> None:
    """验证 set_leg_ctrl 严格仅写入下肢 12 个执行器，绝不污染底座、双臂与头部控制信号。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(ROOT / "scene" / "factory_scene.xml", scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, fixed_baseline=True)
        assert env.data is not None
        env.set_base_ctrl(0.15, -0.05, 0.2)
        env.set_arm_ctrl([-0.4, 0.1, 0.0, -1.0, 0.0, 0.0, 0.0], [-0.4, -0.1, 0.0, -1.0, 0.0, 0.0, 0.0])
        env.set_head_ctrl(0.0, 0.3)

        before_base = env.data.ctrl[env._base_act_ids].copy()
        before_l_arm = env.data.ctrl[env._left_act_ids].copy()
        before_r_arm = env.data.ctrl[env._right_act_ids].copy()
        before_head = env.data.ctrl[env._head_act_ids].copy()

        ql = solve_leg_ik_6dof("left", 0.08, 0.0, 0.06, 0.0)
        qr = solve_leg_ik_6dof("right", -0.08, 0.0, 0.0, 0.0)
        env.set_leg_ctrl(ql, qr)

        assert np.allclose(env.data.ctrl[env._base_act_ids], before_base)
        assert np.allclose(env.data.ctrl[env._left_act_ids], before_l_arm)
        assert np.allclose(env.data.ctrl[env._right_act_ids], before_r_arm)
        assert np.allclose(env.data.ctrl[env._head_act_ids], before_head)
        assert np.allclose(env.data.ctrl[env._left_leg_act_ids], ql)
        assert np.allclose(env.data.ctrl[env._right_leg_act_ids], qr)
    finally:
        env.close()
