"""全真物理自由浮动双足（Kuavo s45 freejoint + 官方 AMP-RL 50 Hz 策略）验证测试。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from experiments.runner import EpisodeConfig, run_episode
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
        for gname in body_cols + ("left_palm_geom", "right_palm_geom"):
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
