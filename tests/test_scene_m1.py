"""M1（真实 Kuavo biped_s45 场景模型、环境封装与非阻塞底座控制）单元测试。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from control.base_controller import BaseController
from interfaces import StandPose
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> tuple[FactoryEnv, dict, dict]:
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(ROOT / "scene" / "factory_scene.xml", scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    return env, scene_cfg, ctrl_cfg


def test_kuavo_scene_load_and_ee_conventions() -> None:
    """验证真实 Kuavo biped_s45 + 两层料架成功加载，且 ee_left/ee_right 朝向与高度正确。"""
    env, scene_cfg, _ = _load_env()
    try:
        state = env.get_robot_state()
        assert not state["collision_detected"]
        # 严格数据隔离：get_robot_state() 不得包含箱体真值字段
        for forbidden_key in ("box", "blue_box", "box_pose", "center_world"):
            assert not any(forbidden_key in k for k in state.keys())

        Tl = state["T_world_ee_left"]
        Tr = state["T_world_ee_right"]
        shelf_h = float(scene_cfg["rack"]["pick_shelf_height_m"])
        assert Tl[2, 3] > shelf_h
        assert Tr[2, 3] > shelf_h
        assert Tl[1, 3] > 0.20 and Tr[1, 3] < -0.20
        # 局部 +X 应大致朝前方 (+X_world)
        assert Tl[0, 0] > 0.85 and Tr[0, 0] > 0.85
    finally:
        env.close()


def test_reset_reproducibility_bounds_and_settling() -> None:
    """验证相同随机种子复位可完全复现，不同种子施加合法安全区扰动。"""
    env, scene_cfg, _ = _load_env()
    try:
        info_a1 = env.reset(seed=101, run_set="dev")
        info_a2 = env.reset(seed=101, run_set="dev")
        info_b = env.reset(seed=102, run_set="dev")
        info_fixed = env.reset(seed=0, run_set="dev", fixed_baseline=True)

        assert info_a1["settled"] and info_a2["settled"] and info_fixed["settled"]
        np.testing.assert_allclose(info_a1["init_box_pose"], info_a2["init_box_pose"], atol=1e-6)
        assert not np.allclose(info_a1["init_box_pose"], info_b["init_box_pose"])

        rx, ry = scene_cfg["rack"]["position_world"][:2]
        assert abs(info_fixed["init_box_pose"][0] - rx) < 0.005
        assert abs(info_fixed["init_box_pose"][1] - ry) < 0.005
        assert abs(info_fixed["init_box_pose"][3]) < 0.02
    finally:
        env.close()


def test_cameras_render_rgbd_and_blue_box() -> None:
    """验证主相机 head_cam 与辅助相机 aux_rack_cam 均输出有效 RGB-D 与蓝箱像素。"""
    env, _, _ = _load_env()
    try:
        env.reset(seed=0, run_set="dev", fixed_baseline=True)
        for cam_id in ("head_cam", "aux_rack_cam"):
            rgb, depth_m, ext = env.get_camera(cam_id)
            assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
            assert depth_m.shape == (480, 640)
            assert ext["R_world_cam"].shape == (3, 3)
            assert ext["t_world_cam"].shape == (3,)
            blue_px = int(((rgb[:, :, 2] > 120) & (rgb[:, :, 0] < 80)).sum())
            assert blue_px > 500, f"{cam_id} 蓝箱像素不足: {blue_px}"
    finally:
        env.close()


def test_base_controller_nonblocking_and_isolation() -> None:
    """验证 BaseController 非阻塞限速、跨 ±pi 航向追随、急停及对双臂控制的权限隔离。"""
    env, _, ctrl_cfg = _load_env()
    try:
        env.reset(seed=0, run_set="dev", fixed_baseline=True)
        q_arm_init_l = env.get_robot_state()["q_left"].copy()
        ctrl = BaseController(mode="planar_3dof_base", control_config=ctrl_cfg)

        target = StandPose(x=0.72, y=0.0, yaw=-0.5 * math.pi)
        ctrl.set_target(target, carrying=False)
        dt = float(ctrl_cfg["simulation"]["control_dt_s"])

        for _ in range(300):
            rstate = env.get_robot_state()
            cmd_pose = ctrl.compute_step_ctrl(rstate["base_pose"], dt)
            env.set_base_ctrl(cmd_pose[0], cmd_pose[1], cmd_pose[2])
            sim_t = env.step()
            st = ctrl.get_status(env.get_robot_state()["base_pose"], elapsed_s=sim_t)
            if st.reached:
                break

        final_st = ctrl.get_status(env.get_robot_state()["base_pose"], elapsed_s=env.sim_time_s)
        assert final_st.reached
        assert final_st.position_error_m <= 0.015
        assert final_st.yaw_error_rad <= 0.03
        # 双臂关节应保持初始位姿（未被底座移动干扰）
        np.testing.assert_allclose(env.get_robot_state()["q_left"], q_arm_init_l, atol=0.03)

        # 验证持箱低速档与 stop() 急停
        ctrl.set_target(StandPose(x=0.0, y=0.0, yaw=0.0), carrying=True)
        step1 = ctrl.compute_step_ctrl(env.get_robot_state()["base_pose"], dt)
        assert math.hypot(step1[0] - 0.72, step1[1] - 0.0) <= 0.25 * dt + 1e-3
        ctrl.stop(env.get_robot_state()["base_pose"])
        step_stopped = ctrl.compute_step_ctrl(env.get_robot_state()["base_pose"], dt)
        np.testing.assert_allclose(
            step_stopped,
            [env.get_robot_state()["base_pose"].x, env.get_robot_state()["base_pose"].y, env.get_robot_state()["base_pose"].yaw],
            atol=1e-4,
        )
    finally:
        env.close()
