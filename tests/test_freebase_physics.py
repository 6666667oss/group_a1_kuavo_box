"""全真物理自由浮动双足（Kuavo s45 freejoint + 官方 AMP-RL 50 Hz 策略）验证测试。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from control.dual_arm_ik import DualArmIK
from control.freebase_navigator import FreebaseNavigator
from control.grasp_controller import GraspController
from experiments.runner import _FREEBASE_Q_READY_14, EpisodeConfig, run_episode
from interfaces import BoxDetection, StandPose
from planning.grasp_points import GraspPointGenerator
from planning.state_machine import TaskState
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent


def test_freebase_amp_rl_standing_walking_and_turning() -> None:
    """验证 freebase 场景使用真实 freejoint 且无平面轨道关节，AMP-RL 策略支持静立、前后走与转向不摔倒。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    xml_path = ROOT / scene_cfg["robot_model"]["xml_path"]

    env = FactoryEnv(xml_path=xml_path, scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        assert env.is_freebase is True
        assert env.model is not None
        assert mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "base_freejoint") >= 0
        for planar_joint in ("base_x", "base_y", "base_yaw"):
            assert mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, planar_joint) < 0

        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        foot_forces = []

        def _run_phase(vx: float, vy: float, wz: float, stance: float, duration_s: float):
            steps = int(round(duration_s / float(ctrl_cfg["simulation"]["control_dt_s"])))
            for _ in range(steps):
                env.step_freebase_control(cmd_vx=vx, cmd_vy=vy, cmd_wz=wz, cmd_stance=stance)
                st = env.get_robot_state()
                assert st["base_height_m"] > 0.72, f"高度失稳: {st['base_height_m']}"
                assert st["base_tilt_deg"] < 20.0, f"倾角失稳: {st['base_tilt_deg']}"
                foot_forces.append(float(st["foot_ground_force_n"]))
            return env.get_robot_state()

        # 1. 静立平衡 1.0 s
        st_stand = _run_phase(0.0, 0.0, 0.0, 1.0, 1.0)
        p0 = st_stand["base_pose"]

        # 2. 前向行走 2.0 s 并立定刹车 0.6 s
        st_fwd = _run_phase(0.32, 0.0, 0.0, 0.0, 2.0)
        p1 = st_fwd["base_pose"]
        dx_fwd = math.cos(p0.yaw) * (p1.x - p0.x) + math.sin(p0.yaw) * (p1.y - p0.y)
        assert dx_fwd > 0.30, f"前行位移过小: {dx_fwd:.3f} m"
        st_brake = _run_phase(0.0, 0.0, 0.0, 1.0, 0.6)
        p_brake = st_brake["base_pose"]

        # 3. 后退行走 2.0 s（在 AMP-RL 有效后退指令区间 -0.35 m/s）
        st_bck = _run_phase(-0.35, 0.0, 0.0, 0.0, 2.0)
        p2 = st_bck["base_pose"]
        dx_bck = math.cos(p_brake.yaw) * (p2.x - p_brake.x) + math.sin(p_brake.yaw) * (p2.y - p_brake.y)
        assert dx_bck < -0.15, f"后退位移不足: {dx_bck:.3f} m"

        # 4. 立定收稳后原地左转 1.5 s
        _run_phase(0.0, 0.0, 0.0, 1.0, 0.4)
        st_turn = _run_phase(0.0, 0.0, 0.65, 0.0, 1.5)
        p3 = st_turn["base_pose"]
        dyaw = (p3.yaw - p2.yaw + math.pi) % (2.0 * math.pi) - math.pi
        assert dyaw > 0.40, f"转向角变化不足: {dyaw:.3f} rad"

        mean_fz = float(np.mean(foot_forces))
        assert mean_fz > 400.0, f"真实双足足底地面反力过小: {mean_fz:.1f} N"
    finally:
        env.close()


def test_freebase_full_e2e_pure_vision_pure_physics(tmp_path: Path) -> None:
    """在全真物理自由浮动双足模式跑通固定基准位纯相机视觉+纯物理全 18 状态闭环。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))

    ev_dir = tmp_path / "freebase_e2e_fixed"
    ep_cfg = EpisodeConfig(
        trial_id=1,
        seed=0,
        run_set="demo",
        fixed_baseline=True,
        debug_gt=False,
        assistance_mode="none",
        record_video=False,
        evidence_dir=ev_dir,
        physics_mode="freebase",
    )
    outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    rec = outcome.record

    assert outcome.final_state == TaskState.DONE, f"freebase 闭环未完成 DONE: state={outcome.final_state}, note={rec.note}"
    assert rec.perception == "SUCCESS"
    assert rec.grasp == "SUCCESS"
    assert rec.transport == "SUCCESS"
    assert rec.place == "SUCCESS"
    assert rec.return_home == "SUCCESS"
    assert rec.observation_source == "camera_vision"
    assert rec.assistance == "none"

    checks = outcome.offline_checks
    assert checks["physics_mode"] == "freebase_amp_rl"
    assert checks["place_gt_inside"] is True
    assert checks["place_gt_tilt_deg"] < 10.0
    assert checks["max_lift_height_m"] >= 0.10
    assert checks["min_base_height_m"] > 0.70
    assert checks["mean_foot_ground_force_n"] > 400.0


def test_freebase_full_body_table_collision_blocks_penetration() -> None:
    """验证 Kuavo 全身 10 处刚体碰撞体与双桌(conaffinity=15)配置正确，直走撞击起始料架时会被真实物理阻挡且不穿模。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    xml_path = ROOT / scene_cfg["robot_model"]["xml_path"]

    env = FactoryEnv(xml_path=xml_path, scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        assert env.model is not None and env.data is not None
        body_cols = (
            "torso_col",
            "torso_shoulder_col",
            "torso_waist_col",
            "torso_pelvis_col",
            "l_thigh_col",
            "r_thigh_col",
            "l_shin_col",
            "r_shin_col",
            "l_upperarm_col",
            "r_upperarm_col",
            "l_forearm_col",
            "r_forearm_col",
            "head_col",
        )
        for gname in body_cols:
            gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            assert gid >= 0, f"缺少全身刚体碰撞体: {gname}"
            assert int(env.model.geom_contype[gid]) == 8, f"{gname} contype 应为 8"

        table_geoms = (
            "rack_pick_shelf",
            "rack_lower_shelf",
            "rack_post_fl",
            "workbench_top_geom",
            "wb_leg_fl",
        )
        rack_ids = set()
        for tname in table_geoms:
            gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, tname)
            assert gid >= 0, f"缺少桌体碰撞几何: {tname}"
            assert (int(env.model.geom_conaffinity[gid]) & 15) == 15, f"{tname} 未覆盖全部碰撞掩码 bit1..bit8"
        for tname in ("rack_pick_shelf", "rack_lower_shelf", "rack_post_fl", "rack_post_fr", "rack_post_bl", "rack_post_br"):
            rack_ids.add(int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, tname)))

        robot_body_ids = set()
        hand_cols = tuple(scene_cfg["robot_model"]["left_palm_geoms"]) + tuple(
            scene_cfg["robot_model"]["right_palm_geoms"]
        )
        for gname in body_cols + hand_cols:
            robot_body_ids.add(int(mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, gname)))
        for gid in range(env.model.ngeom):
            if int(env.model.geom_contype[gid]) == 2:
                robot_body_ids.add(gid)

        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        steps = int(round(3.5 / float(ctrl_cfg["simulation"]["control_dt_s"])))
        hit_rack = False
        max_base_x = -99.0
        for _ in range(steps):
            env.step_freebase_control(cmd_vx=0.40, cmd_vy=0.0, cmd_wz=0.0, cmd_stance=0.0)
            st = env.get_robot_state()
            max_base_x = max(max_base_x, float(st["base_pose"].x))
            for i in range(int(env.data.ncon)):
                c = env.data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in rack_ids and g2 in robot_body_ids) or (g2 in rack_ids and g1 in robot_body_ids):
                    hit_rack = True

        assert hit_rack is True, "直走迎向起始料架未能产生机器人与料架的真实刚体碰撞接触"
        assert max_base_x < 0.96, f"躯干疑似穿模穿过料架前缘(x=1.00 m): max_base_x={max_base_x:.3f} m"
    finally:
        env.close()


def test_freebase_hand_box_zero_visual_penetration_and_real_contact() -> None:
    """验证左右手 5 块手形碰撞体配置正确，纯物理无焊抱箱抬升时双掌接触力充分且手掌网格视觉零穿模。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    xml_path = ROOT / scene_cfg["robot_model"]["xml_path"]

    left_geoms = tuple(scene_cfg["robot_model"]["left_palm_geoms"])
    right_geoms = tuple(scene_cfg["robot_model"]["right_palm_geoms"])
    assert len(left_geoms) == 9 and len(right_geoms) == 9

    env = FactoryEnv(xml_path=xml_path, scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        assert env.model is not None and env.data is not None
        m, d = env.model, env.data
        for gname in left_geoms + right_geoms:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
            assert gid >= 0, f"缺少手部刚体碰撞体: {gname}"
            assert int(m.geom_contype[gid]) == 4, f"{gname} contype 应为 4"
            assert int(m.geom_conaffinity[gid]) == 4, f"{gname} conaffinity 应为 4"

        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        # 将机器人置入料架前标准站位，初始化双臂并站稳 0.5 s
        d.qpos[0] = 0.79
        d.qpos[1] = 0.0
        d.qpos[2] = 0.87
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        for adr, val in zip(env._left_qpos_adrs + env._right_qpos_adrs, _FREEBASE_Q_READY_14):
            d.qpos[adr] = float(val)
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(50):
            env.step_freebase_control(0.0, 0.0, 0.0, 1.0, (0.0, 0.08), _FREEBASE_Q_READY_14)

        box_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "blue_box")
        init_z = float(d.xpos[box_bid][2])
        bp = d.xpos[box_bid].copy()
        det = BoxDetection(
            valid=True,
            center_world=bp.tolist(),
            yaw_world=0.0,
            box_size=list(scene_cfg["blue_box"]["size_m"]),
            confidence=1.0,
            frame_time_s=0.0,
            camera_id="head_cam",
            source="camera_vision",
        )
        gpg = GraspPointGenerator(scene_config=scene_cfg, control_config=ctrl_cfg)
        ik = DualArmIK(
            control_config=ctrl_cfg,
            left_joint_names=scene_cfg["robot_model"]["left_arm_joints"],
            right_joint_names=scene_cfg["robot_model"]["right_arm_joints"],
        )
        gc = GraspController(control_config=ctrl_cfg)
        gc.reset()

        t_pre = gpg.make_pre_grasp_targets(det)
        t_cls = gpg.make_close_targets(det)
        t_lift = gpg.make_lift_targets(t_cls)

        q_cur = _FREEBASE_Q_READY_14.copy()
        res_pre = ik.solve(m, d, t_pre.T_frame_left, t_pre.T_frame_right, q_seed_left=q_cur[:7], q_seed_right=q_cur[7:])
        q_pre = np.concatenate([res_pre.q_left, res_pre.q_right])
        for i in range(80):
            a = min(1.0, (i + 1) / 60.0)
            env.step_freebase_control(0.0, 0.0, 0.0, 1.0, (0.0, 0.08), (1.0 - a) * q_cur + a * q_pre)

        ql, qr = res_pre.q_left.copy(), res_pre.q_right.copy()
        for i in range(120):
            a = min(1.0, (i + 1) / 100.0)
            tl = t_pre.T_frame_left.copy()
            tr = t_pre.T_frame_right.copy()
            tl[:3, 3] = (1.0 - a) * t_pre.T_frame_left[:3, 3] + a * t_cls.T_frame_left[:3, 3]
            tr[:3, 3] = (1.0 - a) * t_pre.T_frame_right[:3, 3] + a * t_cls.T_frame_right[:3, 3]
            res = ik.solve(m, d, tl, tr, q_seed_left=ql, q_seed_right=qr)
            ql, qr = res.q_left, res.q_right
            env.step_freebase_control(0.0, 0.0, 0.0, 1.0, (0.0, 0.08), np.concatenate([ql, qr]))

        for i in range(100):
            a = min(1.0, (i + 1) / 80.0)
            tl = t_cls.T_frame_left.copy()
            tr = t_cls.T_frame_right.copy()
            tl[:3, 3] = (1.0 - a) * t_cls.T_frame_left[:3, 3] + a * t_lift.T_frame_left[:3, 3]
            tr[:3, 3] = (1.0 - a) * t_cls.T_frame_right[:3, 3] + a * t_lift.T_frame_right[:3, 3]
            res = ik.solve(m, d, tl, tr, q_seed_left=ql, q_seed_right=qr)
            ql, qr = res.q_left, res.q_right
            env.step_freebase_control(0.0, 0.0, 0.0, 1.0, (0.0, 0.08), np.concatenate([ql, qr]))

        bp_end = d.xpos[box_bid].copy()
        bR_end = d.xmat[box_bid].reshape(3, 3).copy()
        lift_m = float(bp_end[2] - init_z)
        tilt_deg = math.degrees(math.acos(float(np.clip(bR_end[2, 2], -1.0, 1.0))))
        assert lift_m >= 0.10, f"蓝箱抬升不足: {lift_m:.4f} m"
        assert tilt_deg < 5.0, f"蓝箱倾角过大: {tilt_deg:.2f} deg"

        forces = gc.evaluate_mujoco_contacts(
            model=m,
            data=d,
            left_hand_geoms=left_geoms,
            right_hand_geoms=right_geoms,
            box_geoms=tuple(scene_cfg["robot_model"]["box_geoms"]),
        )
        assert forces["left_force_n"] >= 10.0, f"左掌接触力不足: {forces['left_force_n']:.2f} N"
        assert forces["right_force_n"] >= 10.0, f"右掌接触力不足: {forces['right_force_n']:.2f} N"

        # 核验左右手视觉网格侵入蓝箱内部的最大深度 < 2.0 mm（彻底消除穿模）
        box_half = np.array([0.12, 0.17, 0.09], dtype=np.float64)
        max_vis_pen_mm = 0.0
        for mesh_name in ("l_hand_pitch", "r_hand_pitch"):
            mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
            assert mid >= 0
            verts = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            gids = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] == mid]
            assert len(gids) == 1
            gid = gids[0]
            vw = verts @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
            vb = (vw - bp_end) @ bR_end
            margin = box_half - np.abs(vb)
            inside = np.all(margin > 0.0, axis=1)
            if inside.any():
                pen_mm = float(np.min(margin[inside], axis=1).max() * 1000.0)
                max_vis_pen_mm = max(max_vis_pen_mm, pen_mm)
        assert max_vis_pen_mm < 2.0, f"手部视觉网格侵入蓝箱过多: {max_vis_pen_mm:.2f} mm"
    finally:
        env.close()


def test_freebase_navigator_prevents_backward_runaway_and_requires_settle() -> None:
    """验证持箱倒退离架未刹稳禁止切换，以及前向搬运出现向后溜车/失控时能解锁恢复或立定急刹。"""
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    nav = FreebaseNavigator(control_config=ctrl_cfg)

    # 1. CLEAR_RACK (back_only=True, carrying=True)：走廊内高速倒退时必须继续立定刹车且不得提前 reached
    cur_rack = StandPose(0.42, 0.0, 0.0)
    nav.reset(current_pose=cur_rack)
    nav.set_target(
        StandPose(0.40, 0.0, 0.0),
        carrying=True,
        arm_raised=True,
        pos_tol_m=0.095,
        yaw_tol_rad=0.14,
        back_only=True,
    )
    t_s = 0.0
    for i in range(50):  # 0.50 s > settle_hold_s (0.35 s)
        t_s = (i + 1) * 0.01
        vx, vy, wz, stance = nav.compute_velocity_cmd(cur_rack, t_s, body_vx_mps=-0.40)
        assert stance == 1.0 and (vx, vy, wz) == (0.0, 0.0, 0.0)
        assert nav.get_status(cur_rack, t_s).reached is False

    # 速度降至 -0.05 m/s 并稳定保持 >= 0.35 s 后才允许报告 reached
    for j in range(15):
        t_s += 0.01
        nav.compute_velocity_cmd(cur_rack, t_s, body_vx_mps=-0.05)
    for j in range(40):
        t_s += 0.01
        nav.compute_velocity_cmd(cur_rack, t_s, body_vx_mps=-0.05)
    assert nav.get_status(cur_rack, t_s).reached is True

    # 2. TRANSPORT (back_only=False, carrying=True)：轻度向后溜车解锁前向恢复上限；重度倒车触发立定急刹
    cur_tr = StandPose(0.0, 0.0, -0.5 * math.pi)
    nav.reset(current_pose=cur_tr)
    nav.set_target(
        StandPose(0.0, -1.05, -0.5 * math.pi),
        carrying=True,
        arm_raised=True,
        pos_tol_m=0.075,
        yaw_tol_rad=0.12,
        back_only=False,
    )
    t_tr = 0.0
    vx_cmd_slip = 0.0
    stance_slip = 1.0
    for _ in range(15):
        t_tr += 0.01
        vx_cmd_slip, _, _, stance_slip = nav.compute_velocity_cmd(cur_tr, t_tr, body_vx_mps=-0.12)
    assert stance_slip == 0.0
    assert vx_cmd_slip > 0.12, f"轻度向后溜车未能破除饱和上限发出正向恢复指令: vx_cmd={vx_cmd_slip:.3f}"

    # 施加重度向后失控速度 -0.35 m/s 触发 _vx_lp < -0.24 急刹，并在后续 0.30 s 内保持 stance=1.0
    brake_triggered = False
    for _ in range(15):
        t_tr += 0.01
        vx_b, vy_b, wz_b, stance_b = nav.compute_velocity_cmd(cur_tr, t_tr, body_vx_mps=-0.35)
        if stance_b == 1.0 and (vx_b, vy_b, wz_b) == (0.0, 0.0, 0.0):
            brake_triggered = True
            break
    assert brake_triggered is True, "向后失控速度低于 -0.24 m/s 未触发立定急刹"

    for _ in range(25):  # 0.25 s < 0.35 s 急刹锁定期
        t_tr += 0.01
        vx_hold, vy_hold, wz_hold, stance_hold = nav.compute_velocity_cmd(cur_tr, t_tr, body_vx_mps=0.0)
        assert stance_hold == 1.0 and (vx_hold, vy_hold, wz_hold) == (0.0, 0.0, 0.0)

    # 3. CLEAR_RACK 已越过目标（目标位于机体前方）且存在侧向偏差时，应退出纯倒退分支并平滑转向目标
    cur_past = StandPose(0.37, -0.40, 0.0)
    nav.reset(current_pose=cur_past)
    nav.set_target(
        StandPose(0.37, 0.0, 0.0),
        carrying=True,
        arm_raised=True,
        pos_tol_m=0.095,
        yaw_tol_rad=0.14,
        back_only=True,
    )
    wz_recover = 0.0
    for k in range(35):
        _, _, wz_recover, stance_recover = nav.compute_velocity_cmd(cur_past, (k + 1) * 0.01, body_vx_mps=0.0)
    assert stance_recover == 0.0
    assert wz_recover > 0.35, f"越过目标后仍停留在纯倒退分支，未转向回收侧向误差: wz={wz_recover:.3f}"


def test_freebase_walking_stability_and_command_smoothness() -> None:
    """验证导航指令斜率限幅无阶跃冲击、连续转向无跳变，以及官方手臂观测隔离下端臂行走姿态平稳。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    assert ctrl_cfg["control"]["arm_obs_isolation"] is True

    # 1. 验证 FreebaseNavigator 起步与转向过渡期间 10ms 单步变化严格受斜率限幅约束
    nav = FreebaseNavigator(control_config=ctrl_cfg)
    cur = StandPose(0.0, 0.0, 0.0)
    nav.reset(current_pose=cur)
    nav.set_target(StandPose(0.0, -1.5, -0.5 * math.pi), carrying=True, arm_raised=True)
    cmds = []
    for i in range(60):
        t_s = (i + 1) * 0.01
        # 模拟机身平滑右转跨越纯转区 -> 余弦衰减弧线区 -> 直行区
        yaw_sim = -0.025 * i
        pose_i = StandPose(0.0, 0.0, yaw_sim)
        cmds.append(nav.compute_velocity_cmd(pose_i, t_s, body_vx_mps=0.0, body_vy_mps=0.0))
    arr = np.asarray(cmds, dtype=np.float64)
    assert np.all(arr[:, 3] == 0.0)
    max_dvx = float(np.max(np.abs(np.diff(arr[:, 0]))))
    max_dvy = float(np.max(np.abs(np.diff(arr[:, 1]))))
    max_dwz = float(np.max(np.abs(np.diff(arr[:, 2]))))
    assert max_dvx <= 0.025, f"cmd_vx 单步跳变过大: {max_dvx:.4f}"
    assert max_dvy <= 0.025, f"cmd_vy 单步跳变过大: {max_dvy:.4f}"
    assert max_dwz <= 0.025, f"cmd_wz 单步跳变过大: {max_dwz:.4f}"

    # 2. 验证 arm_obs_isolation=True 端臂静立与行走时无大角度前倾与高频滚转晃动
    xml_path = ROOT / scene_cfg["robot_model"]["xml_path"]
    env = FactoryEnv(xml_path=xml_path, scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    try:
        env.reset(seed=0, run_set="demo", fixed_baseline=True)
        assert env.model is not None and env.data is not None
        env.data.qpos[0] = -1.5
        env.data.qpos[1] = 1.5
        mujoco.mj_forward(env.model, env.data)

        pitches_deg = []
        rolls_deg = []
        wx_list = []
        for k in range(200):  # 2.0 s 端臂斜坡起步前向步行
            ramp = min(1.0, (k + 1) / 40.0)
            env.step_freebase_control(0.15 * ramp, 0.0, 0.0, 0.0, (0.0, 0.08), _FREEBASE_Q_READY_14)
            if k >= 50:
                R = env.data.xmat[env._base_body_id].reshape(3, 3)
                sy = math.sqrt(float(R[0, 0] ** 2 + R[1, 0] ** 2))
                roll_d = math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2])))
                pitch_d = math.degrees(math.atan2(float(-R[2, 0]), sy))
                rolls_deg.append(abs(roll_d))
                pitches_deg.append(abs(pitch_d))
                wx_list.append(float(env.data.qvel[3]))

        assert max(pitches_deg) < 2.5, f"端臂行走躯干俯仰角过大: max={max(pitches_deg):.2f} deg"
        assert max(rolls_deg) < 2.5, f"端臂行走躯干滚转角过大: max={max(rolls_deg):.2f} deg"
        wx_rms = float(np.sqrt(np.mean(np.square(wx_list))))
        assert wx_rms < 0.11, f"端臂行走滚转角速度抖动过大: wx_rms={wx_rms:.4f} rad/s"
    finally:
        env.close()


def test_frozen_resume_command_slew() -> None:
    """验证底盘经历 >0.5 s 冻结停顿后恢复起步的首步指令严格受 10 ms 斜率限幅约束（<= 0.025），无半偏置阶跃。"""
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    nav = FreebaseNavigator(control_config=ctrl_cfg)
    cur = StandPose(0.50, 0.0, 0.0)
    nav.reset(current_pose=cur)
    nav.set_target(StandPose(0.80, 0.0, 0.0), carrying=False, arm_raised=True)
    nav.compute_velocity_cmd(cur, 0.01, body_vx_mps=0.0, body_vy_mps=0.0)

    # 模拟 0.85 s 原地抬臂冻结
    nav.stop(current_pose=cur)
    nav.set_target(StandPose(0.80, 0.0, 0.0), carrying=False, arm_raised=True)
    vx1, vy1, wz1, st1 = nav.compute_velocity_cmd(cur, 0.86, body_vx_mps=0.0, body_vy_mps=0.0)
    assert st1 == 0.0
    assert abs(vx1) <= 0.025, f"冻结恢复首步 cmd_vx 跳变过大: {vx1:.4f}"
    assert abs(vy1) <= 0.025, f"冻结恢复首步 cmd_vy 跳变过大: {vy1:.4f}"
    assert abs(wz1) <= 0.025, f"冻结恢复首步 cmd_wz 跳变过大: {wz1:.4f}"


def test_target_change_preserves_velocity_estimator() -> None:
    """验证切换新路点时保留真实速度低通估计与指令滤波状态，不产生速度估计归零跳变。"""
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    nav = FreebaseNavigator(control_config=ctrl_cfg)
    cur = StandPose(0.0, 0.0, 0.0)
    nav.reset(current_pose=cur)
    nav.set_target(StandPose(1.0, 0.0, 0.0), carrying=True, arm_raised=True)
    for k in range(30):
        nav.compute_velocity_cmd(cur, (k + 1) * 0.01, body_vx_mps=0.22, body_vy_mps=0.02)
    vx_lp_before = nav._vx_lp
    cmd_before = nav._cmd_vx_filt
    assert vx_lp_before > 0.15

    # 切换新目标后速度滤波与指令平滑状态必须连续保留
    nav.set_target(StandPose(1.2, -0.2, -0.3), carrying=True, arm_raised=True)
    assert math.isclose(nav._vx_lp, vx_lp_before, abs_tol=1e-9)
    assert math.isclose(nav._cmd_vx_filt, cmd_before, abs_tol=1e-9)


def test_external_command_overspeed_guard() -> None:
    """验证 MPPI 外部速度通道共用底层超速急刹保护，持箱超速时能及时切 stance=1.0。"""
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    nav = FreebaseNavigator(control_config=ctrl_cfg)
    cur = StandPose(0.0, 0.0, -0.5 * math.pi)
    nav.reset(current_pose=cur)
    nav.set_target(StandPose(0.0, -1.0, -0.5 * math.pi), carrying=True, arm_raised=True)

    braked = False
    for k in range(25):
        vx, vy, wz, st = nav.filter_external_velocity_cmd(
            v_des=0.20,
            vy_des=0.0,
            wz_raw=0.0,
            current_pose=cur,
            sim_time_s=(k + 1) * 0.01,
            body_vx_mps=0.55,
            body_vy_mps=0.0,
        )
        if st == 1.0 and (vx, vy, wz) == (0.0, 0.0, 0.0):
            braked = True
            break
    assert braked is True, "外部 MPPI 速度通道未在持箱超速时触发底层急刹保护"


def test_brake_release_requires_velocity_recovery() -> None:
    """验证急刹保护超过最短时间窗口后，若实际速度仍未回落至安全区间，必须保持立定禁止提前释放。"""
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    nav = FreebaseNavigator(control_config=ctrl_cfg)
    cur = StandPose(0.0, 0.0, 0.0)
    nav.reset(current_pose=cur)
    nav.set_target(StandPose(1.5, 0.0, 0.0), carrying=True, arm_raised=True)

    t = 0.0
    for _ in range(15):
        t += 0.01
        _, _, _, st = nav.compute_velocity_cmd(cur, t, body_vx_mps=0.55, body_vy_mps=0.0)
        if st == 1.0:
            break
    assert nav._brake_active is True

    # 即使超过 0.25 s 最短急刹窗，只要速度仍停留在 0.34 m/s，必须保持 stance=1.0
    for _ in range(35):
        t += 0.01
        _, _, _, st = nav.compute_velocity_cmd(cur, t, body_vx_mps=0.34, body_vy_mps=0.0)
        assert st == 1.0

    # 速度回落至 0.05 m/s 并持续稳定 >= 0.08 s 后才允许解除急刹恢复行走
    released = False
    for _ in range(30):
        t += 0.01
        _, _, _, st = nav.compute_velocity_cmd(cur, t, body_vx_mps=0.05, body_vy_mps=0.0)
        if st == 0.0:
            released = True
            break
    assert released is True, "速度已安全回落并持续稳定后未能解除急刹保护"


def test_delayed_braking_reference_monotonic() -> None:
    """验证延迟补偿平方根制动曲线随距离严格单调，且在预留距离内归零。"""
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    nav = FreebaseNavigator(control_config=ctrl_cfg)
    for carrying in (False, True):
        ds = [0.0, 0.015, 0.05, 0.15, 0.30, 0.60, 1.20]
        vs = [nav.compute_delayed_braking_speed(d, carrying=carrying) for d in ds]
        assert vs[0] == 0.0
        for a, b in zip(vs, vs[1:]):
            assert b >= a - 1e-12
        assert vs[-1] > vs[2] > 0.0


def test_loaded_turn_to_forward_speed_peak(tmp_path: Path) -> None:
    """验证全真物理自由浮动持箱全流程中 100 Hz 峰速显著低于 0.624 m/s 失控基线、零急刹、机身与箱体倾角平稳且返程精准。"""
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    ep_cfg = EpisodeConfig(
        trial_id=201,
        seed=0,
        run_set="demo",
        fixed_baseline=True,
        debug_gt=False,
        assistance_mode="none",
        record_video=False,
        evidence_dir=tmp_path / "stage2_speed_peak",
        physics_mode="freebase",
    )
    outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
    assert outcome.final_state == TaskState.DONE
    checks = outcome.offline_checks
    assert checks["brake_trigger_count"] == 0, f"正常无障碍持箱不应触发急刹: {checks}"
    assert checks["transport_max_speed_100hz_mps"] <= 0.56, f"100Hz 持箱峰速过高: {checks}"
    assert checks["transport_max_speed_200ms_mps"] <= 0.49, f"200ms 均速过高: {checks}"
    assert checks["transport_max_base_tilt_deg"] <= 3.6, f"持箱行走机身倾角超限: {checks}"
    assert checks["max_base_tilt_deg"] <= 5.5, f"全回合机身倾角超限: {checks}"
    assert checks["transport_max_tilt_deg"] <= 3.6, f"持箱倾角超限: {checks}"
    assert checks["return_pos_err_m"] <= 0.05, f"返程位置误差超限: {checks}"
    assert checks["return_yaw_err_deg"] <= 5.0, f"返程偏航误差超限: {checks}"


_STAGE4_E2E_CACHE: dict = {}


def _get_stage4_e2e_run(tmp_path_factory: pytest.TempPathFactory) -> tuple:
    """复用单次完整 freebase 纯视觉纯物理 E2E 回合，加速多项 Stage 4 阶段衔接验证。"""
    if "run" not in _STAGE4_E2E_CACHE:
        import json

        scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_freebase_config.yaml").read_text(encoding="utf-8"))
        ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
        edir = tmp_path_factory.mktemp("stage4_e2e_shared")
        ep_cfg = EpisodeConfig(
            trial_id=401,
            seed=0,
            run_set="demo",
            fixed_baseline=True,
            debug_gt=False,
            assistance_mode="none",
            record_video=False,
            evidence_dir=edir,
            physics_mode="freebase",
        )
        outcome = run_episode(scene_config=scene_cfg, control_config=ctrl_cfg, episode_cfg=ep_cfg, repo_root=ROOT)
        events = json.loads((edir / "events.json").read_text(encoding="utf-8"))
        _STAGE4_E2E_CACHE["run"] = (outcome, events)
    return _STAGE4_E2E_CACHE["run"]


def test_head_settle_requires_continuous_stability() -> None:
    """验证头部稳定门禁同时校验俯仰角误差与俯仰角速度，任一帧失稳立即清零重计时，须连续稳定 >= 0.08 s。"""
    from experiments.runner import update_head_settle_timer

    since = None
    # 1. 角误差达标但角速度超限 (> 0.10 rad/s) 不得起算
    ready, since, settled = update_head_settle_timer(0.42, 0.25, 0.42, 1.00, since)
    assert not ready and since is None and not settled

    # 2. 连续 0.06 s 达标仍不足 0.08 s
    for k in range(7):
        ready, since, settled = update_head_settle_timer(0.415, 0.04, 0.42, 1.01 + k * 0.01, since)
        assert ready and not settled
    assert since == pytest.approx(1.01)

    # 3. 中途一帧角误差越限 -> 必须清零 since
    ready, since, settled = update_head_settle_timer(0.38, 0.02, 0.42, 1.08, since)
    assert not ready and since is None and not settled

    # 4. 重新连续稳定 0.08 s 才返回 settled=True
    for k in range(8):
        ready, since, settled = update_head_settle_timer(0.421, -0.03, 0.42, 1.10 + k * 0.01, since)
        assert ready and not settled
    ready, since, settled = update_head_settle_timer(0.420, 0.01, 0.42, 1.18, since)
    assert ready and settled


def test_dynamic_settle_resets_on_velocity_violation() -> None:
    """验证动态 settle 门禁在速度、偏航角速度或倾角超限时重置停稳计时，三项连续达标后才报告 reached。"""
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    nav = FreebaseNavigator(control_config=ctrl_cfg)
    tgt = StandPose(0.80, 0.0, 0.0)
    nav.reset(current_pose=tgt)
    nav.set_target(
        tgt,
        carrying=False,
        arm_raised=True,
        pos_tol_m=0.055,
        yaw_tol_rad=0.085,
        settle_hold_s=0.18,
        dynamic_settle=True,
        max_settle_speed_mps=0.08,
        max_settle_wz_rps=0.12,
        max_settle_tilt_deg=3.5,
    )

    t = 0.0
    # 高速滑入到位圈：必须停稳且不得提前 reached
    for _ in range(25):
        t += 0.01
        _, _, _, st = nav.compute_velocity_cmd(tgt, t, body_vx_mps=0.18, body_vy_mps=0.0, base_tilt_deg=1.5)
        assert st == 1.0
        assert nav.get_status(tgt, t).reached is False

    # 低速稳定 0.12 s 后突增倾角超限 (4.5 deg > 3.5 deg)，计时必须清零
    for _ in range(25):
        t += 0.01
        nav.compute_velocity_cmd(tgt, t, body_vx_mps=0.01, body_vy_mps=0.01, base_tilt_deg=1.5)
    # 确认速度滤波已收敛但中途插入倾角突变使计数复位
    nav._in_tol_since_s = t - 0.10
    nav._reached_stable = False
    for _ in range(15):
        t += 0.01
        nav.compute_velocity_cmd(tgt, t, body_vx_mps=0.01, body_vy_mps=0.01, base_tilt_deg=5.5)
    assert nav._in_tol_since_s is None and nav.get_status(tgt, t).reached is False

    # 速度、角速度、倾角连续稳定 >= 0.18 s 后报告 reached=True
    for _ in range(45):
        t += 0.01
        nav.compute_velocity_cmd(tgt, t, body_vx_mps=0.01, body_vy_mps=0.0, base_tilt_deg=1.2)
    assert nav.get_status(tgt, t).reached is True


def test_recheck_pregaze_uses_fresh_camera_frame(tmp_path_factory: pytest.TempPathFactory) -> None:
    """验证进架预瞄将 RECHECK 耗时压缩至 <= 0.25 s，且 RECHECK 仍严格在入态后采集全新相机视觉帧。"""
    outcome, events = _get_stage4_e2e_run(tmp_path_factory)
    assert outcome.final_state == TaskState.DONE
    assert outcome.record.observation_source == "camera_vision"
    tl = events["transition_log"]
    recheck_enter = next(tr["time_s"] for tr in tl if tr["to"] == "RECHECK")
    recheck_exit = next(tr["time_s"] for tr in tl if tr["from"] == "RECHECK")
    assert (recheck_exit - recheck_enter) <= 0.25, f"预瞄后 RECHECK 仍耗时过长: {recheck_exit - recheck_enter:.3f}s"

    percep_recs = events["perception_records"]
    recheck_recs = [r for r in percep_recs if r["state"] == "RECHECK"]
    assert len(recheck_recs) >= 1
    assert recheck_recs[0]["time_s"] >= round(recheck_enter, 3)
    assert recheck_recs[0]["camera_id"] == "head_cam"
    assert recheck_recs[0]["valid"] is True and recheck_recs[0]["center_err_m"] < 0.020


def test_approach_arm_raise_while_walking(tmp_path_factory: pytest.TempPathFactory) -> None:
    """验证 APPROACH_RACK 在低速行进间完成连续前馈调度端臂（无原地冻结阶跃），且单步指令变化 <= 0.025。"""
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    nav = FreebaseNavigator(control_config=ctrl_cfg)
    nav.reset(current_pose=StandPose(0.28, 0.0, 0.0))
    nav.set_target(StandPose(0.78, 0.0, 0.0), carrying=False, arm_raised=False)
    nav.set_speed_caps(max_lin_vel_mps=0.13, max_wz_rps=0.20)
    cmds = []
    for k in range(81):
        s = k / 80.0
        nav.set_arm_raise_blend(s)
        pose_k = StandPose(0.28 + 0.0012 * k, 0.0, 0.0)
        cmds.append(nav.compute_velocity_cmd(pose_k, (k + 1) * 0.01, body_vx_mps=0.10, body_vy_mps=0.0))
    arr = np.asarray(cmds, dtype=np.float64)
    assert float(np.max(np.abs(np.diff(arr[:, 0])))) <= 0.025

    outcome, _ = _get_stage4_e2e_run(tmp_path_factory)
    assert outcome.final_state == TaskState.DONE
    assert outcome.offline_checks["approach_raise_walk_ticks"] >= 20


def test_tuck_completes_during_retreat(tmp_path_factory: pytest.TempPathFactory) -> None:
    """验证 CLEAR_RACK 收箱与轻柔直退重叠正常运行，且收箱插值在退架完成前完整走完 100%、无滑脱。"""
    outcome, _ = _get_stage4_e2e_run(tmp_path_factory)
    assert outcome.final_state == TaskState.DONE
    ck = outcome.offline_checks
    assert ck["tuck_completed"] is True
    assert ck["tuck_overlap_ticks"] > 0
    assert ck["max_lift_height_m"] >= 0.10
    assert ck["place_gt_oob_m"] == 0.0


def test_freebase_preserves_required_settle_times(tmp_path_factory: pytest.TempPathFactory) -> None:
    """验证 Stage 4 提速后仍严格保留 1.0 s 放置后静置、1.0 s 终点安全姿态静置与 CLEAR_RACK 刹稳窗口。"""
    outcome, events = _get_stage4_e2e_run(tmp_path_factory)
    assert outcome.final_state == TaskState.DONE
    tl = events["transition_log"]

    def _stage_dur(name: str) -> float:
        t0 = next(tr["time_s"] for tr in tl if tr["to"] == name)
        t1 = next((tr["time_s"] for tr in tl if tr["from"] == name), outcome.record.duration_s)
        return float(t1 - t0)

    assert _stage_dur("RELEASE_RETREAT") >= 2.0, "RELEASE_RETREAT 必须保留张开/抬臂撤退与 1.0 s 静置"
    assert _stage_dur("SAFE_POSTURE") >= 1.0, "SAFE_POSTURE 必须保留 >= 1.0 s 安全姿态静置契约"
    assert _stage_dur("CLEAR_RACK") >= 1.35, "CLEAR_RACK 必须保留 1.0 s 完整收箱与 >= 0.35 s 刹稳"
    assert _stage_dur("VERIFY_RESULT") <= 0.25, "预瞄后 VERIFY_RESULT 应在 <= 0.25 s 内完成新鲜帧核验"

