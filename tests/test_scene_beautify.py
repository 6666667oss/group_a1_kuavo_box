"""场景美化回归：料格箱结构契约、装饰件零碰撞属性与 freebase 视觉精度。"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import yaml

from experiments.eval_scene_vision import _aggregate, _eval_mode
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent

_MODES = {
    "planar": ("scene_config.yaml", "control_config.yaml"),
    "freebase": ("scene_freebase_config.yaml", "control_freebase_config.yaml"),
}
_STRUCT_GEOMS = {
    "blue_box_geom",
    "blue_box_wall_xp",
    "blue_box_wall_xn",
    "blue_box_wall_yp",
    "blue_box_wall_yn",
    "blue_box_rim_xp",
    "blue_box_rim_xn",
    "blue_box_rim_yp",
    "blue_box_rim_yn",
    "blue_box_div_long",
    "blue_box_div_cross_n",
    "blue_box_div_cross_p",
}


def _load_env(mode: str):
    scene_name, ctrl_name = _MODES[mode]
    scene_cfg = yaml.safe_load((ROOT / "configs" / scene_name).read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / ctrl_name).read_text(encoding="utf-8"))
    env = FactoryEnv(ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    return env, scene_cfg


def test_crate_compartments_envelope_mass_and_decor_are_visual_only() -> None:
    """料格箱必须是 2×3 真空腔结构、外廓/质量/惯量不变，所有装饰几何不得参与碰撞。"""
    for mode in _MODES:
        env, scene_cfg = _load_env(mode)
        try:
            model = env.model
            assert model is not None
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "blue_box")
            assert bid >= 0
            assert abs(float(model.body_mass[bid]) - 1.0) < 1e-9
            np.testing.assert_allclose(model.body_inertia[bid], [0.0123333333, 0.0075, 0.0144333333], rtol=1e-5)

            cfg_geoms = list(scene_cfg["robot_model"]["box_geoms"])
            assert set(cfg_geoms) == _STRUCT_GEOMS
            colliding = [
                gid
                for gid in range(model.ngeom)
                if int(model.geom_bodyid[gid]) == bid and int(model.geom_contype[gid]) != 0
            ]
            assert len(colliding) == len(_STRUCT_GEOMS)
            colliding_names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in colliding}
            assert colliding_names == _STRUCT_GEOMS

            # 外廓仍为 0.24(X) × 0.34(Y) × 0.18(Z) m
            lo = np.full(3, np.inf)
            hi = np.full(3, -np.inf)
            for gid in colliding:
                assert int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX)
                pos = np.asarray(model.geom_pos[gid], dtype=np.float64)
                size = np.asarray(model.geom_size[gid], dtype=np.float64)
                lo = np.minimum(lo, pos - size)
                hi = np.maximum(hi, pos + size)
            np.testing.assert_allclose(lo, [-0.12, -0.17, -0.09], atol=1e-7)
            np.testing.assert_allclose(hi, [0.12, 0.17, 0.09], atol=1e-7)

            # 2×3 六个料格中心处不应被任何结构碰撞体占据（确认真空腔而非实心方块）
            for cx in (-0.05, 0.05):
                for cy in (-0.10, 0.0, 0.10):
                    p = np.array([cx, cy, 0.0])
                    for gid in colliding:
                        pos = np.asarray(model.geom_pos[gid], dtype=np.float64)
                        size = np.asarray(model.geom_size[gid], dtype=np.float64)
                        assert not np.all(np.abs(p - pos) <= size), f"{mode}: 料格中心 {p} 被 {gid} 占据"

            # 其余蓝色周转箱 geom（内衬/筋条/把手/标签）必须是纯视觉件
            visual_only = [
                gid
                for gid in range(model.ngeom)
                if int(model.geom_bodyid[gid]) == bid and int(model.geom_contype[gid]) == 0
            ]
            assert len(visual_only) >= 15
            for gid in visual_only:
                assert int(model.geom_conaffinity[gid]) == 0

            # 场景装饰全部零碰撞，不改变既有物理/接触力统计
            decor_ids = [
                gid for gid in range(model.ngeom)
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("decor_")
            ]
            assert len(decor_ids) >= 40
            for gid in decor_ids:
                assert int(model.geom_contype[gid]) == 0, f"{mode}: decor geom {gid} contype != 0"
                assert int(model.geom_conaffinity[gid]) == 0, f"{mode}: decor geom {gid} conaffinity != 0"

            # 墙面大招牌、地面红框与白色导向虚线均已移除，仅保留必要工位极简铭牌与真实车间结构
            for removed in (
                "decor_sign_a1",
                "decor_sign_conveyor",
                "decor_rack_brace_back_a",
                "decor_start_s1_pad",
                "decor_guide_1",
            ):
                assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, removed) < 0

            for name in (
                "decor_sign_rack",
                "decor_sign_bench",
                "decor_sign_bench2",
                "decor_conveyor_belt",
                "decor_rack_brace_left_a",
                "decor_dock_door_panel_1",
                "decor_lane_east",
                "decor_east_lane_w",
                "decor_east_lane_n",
                "decor_r1_top_shelf",
            ):
                assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0

            # 4 联统一规格可碰撞取箱架 + 2 处放箱工作台 + 4 组 mocap 避障障碍物（堆叠箱/轮式机器人）均存在
            for r_shelf in ("rack_pick_shelf", "rack_2_pick_shelf", "rack_3_pick_shelf", "rack_4_pick_shelf"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, r_shelf)
                assert gid >= 0 and int(model.geom_contype[gid]) != 0
            for wb_top in ("workbench_top_geom", "workbench_east_top_geom"):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wb_top)
                assert gid >= 0 and int(model.geom_contype[gid]) != 0
            for obs_body in ("obs_box_stack_1", "obs_box_stack_2", "obs_wheeled_robot_1", "obs_wheeled_robot_2"):
                obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obs_body)
                assert obid >= 0 and int(model.body_mocapid[obid]) >= 0

            # 扩展后的搬运布局：料架与默认工作台直线距离 >= 3.5 m，且配置多货架/多颜色/多起点/多终点
            rack_xy = np.asarray(scene_cfg["rack"]["position_world"][:2], dtype=np.float64)
            wb_xy = np.asarray(scene_cfg["workbench"]["position_world"][:2], dtype=np.float64)
            assert float(np.linalg.norm(wb_xy - rack_xy)) >= 3.5
            assert len(scene_cfg.get("pick_racks", [])) == 4
            assert set(scene_cfg.get("blue_box", {}).get("random_colors", [])) == {"red", "blue", "green"}
            assert len(scene_cfg.get("start_poses", [])) >= 4
            assert len(scene_cfg.get("goal_stations", [])) >= 2
        finally:
            env.close()


def test_workbench_geometry_matches_mirrored_conveyor_stations() -> None:
    """两种场景中，放箱台、黄色目标区和导航工位须在输送线两端对称对齐。"""
    for mode in _MODES:
        env, scene_cfg = _load_env(mode)
        try:
            model, data = env.model, env.data
            mujoco.mj_forward(model, data)
            axis_x = data.geom("decor_conveyor_belt").xpos[0]
            stations = {s["id"]: s for s in scene_cfg["goal_stations"]}
            for sid, top, marker, x in (
                ("ST-01", "workbench_top_geom", "target_zone_marker", -1.60),
                ("ST-02", "workbench_east_top_geom", "target_zone_marker_east", 2 * axis_x + 1.60),
            ):
                station = stations[sid]
                np.testing.assert_allclose(station["position_world"], [x, -3.80, 0.0])
                np.testing.assert_allclose(station["facing_yaw_rad"], -np.pi / 2)
                for name, size in ((top, [0.90, 0.60]), (marker, station["target_zone_size_m"])):
                    geom = data.geom(name)
                    np.testing.assert_allclose(geom.xpos[:2], [x, -3.80])
                    half_extents = np.abs(geom.xmat.reshape(3, 3)) @ model.geom(name).size
                    np.testing.assert_allclose(2 * half_extents[:2], size)
                height = data.geom(top).xpos[2] + model.geom(top).size[2]
                np.testing.assert_allclose(height, station["surface_height_m"])
        finally:
            env.close()


def test_random_rack_rgb_color_and_multistart_reset_with_vision() -> None:
    """验证随机货架、红/蓝/绿随机颜色、多起点/多终点复位与三色纯视觉检测均正常。"""
    from perception.box_detector import BoxDetector
    from perception.camera_utils import compute_intrinsics_from_fovy

    env, scene_cfg = _load_env("freebase")
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_freebase_config.yaml").read_text(encoding="utf-8"))
    detector = BoxDetector(control_config=ctrl_cfg, scene_config=scene_cfg)
    try:
        seen_racks: set[str] = set()
        seen_colors: set[str] = set()
        for seed in range(1, 25):
            info = env.reset(seed=seed, run_set="dev", fixed_baseline=False)
            assert info["settled"]
            seen_racks.add(str(info["active_rack_id"]))
            seen_colors.add(str(info["active_box_color"]))
        assert len(seen_racks) >= 3, f"货架未在多个候选间随机分布: {seen_racks}"
        assert seen_colors == {"red", "blue", "green"}, f"颜色未覆盖红/蓝/绿: {seen_colors}"

        # 分别测试红/蓝/绿三色在 R-01 西侧与东侧（双向接近）的视觉定位精度
        for color in ("red", "blue", "green"):
            env.reset(seed=0, fixed_baseline=True, rack_id="R-01", box_color=color, start_id="S-01")
            rgb, depth_m, ext = env.get_camera("head_cam")
            intr = compute_intrinsics_from_fovy(ext["width"], ext["height"], ext["fovy_deg"])
            det = detector.detect(
                rgb=rgb,
                depth_m=depth_m,
                intrinsics=intr,
                R_world_cam=ext["R_world_cam"],
                t_world_cam=ext["t_world_cam"],
                frame_time_s=ext["frame_time_s"],
                camera_id="head_cam",
                rack_forward_world=np.array([1.0, 0.0, 0.0]),
            )
            gt = env.get_ground_truth_for_eval()
            assert det.valid, f"颜色 {color} 视觉检测失败: {detector.last_debug_info}"
            err_mm = float(np.linalg.norm(det.center_world - gt["center_world"])) * 1000.0
            assert err_mm <= 15.0, f"颜色 {color} 中心误差超标: {err_mm:.2f} mm"

        # 自由空间连续随机起点 + 4 组随机障碍物（堆叠箱 + 静止轮式机器人）摆放与无碰撞安全间距检查
        info_obs = env.reset(seed=7, fixed_baseline=False, randomize_start=True, num_obstacles=4)
        assert info_obs["active_start_id"].startswith("free_")
        assert len(info_obs["active_obstacles"]) == 4
        kinds = {o["kind"] for o in info_obs["active_obstacles"]}
        assert kinds == {"box_stack", "wheeled_robot"}
        assert info_obs["settled"]

        # fixed_baseline=True 默认不摆放障碍物（全部停放在地下）
        info_base = env.reset(seed=0, fixed_baseline=True)
        assert info_base["active_obstacles"] == []

        # 东侧反向待机起点 S-03 与输送线东端工位 ST-02 复位检查
        info_e = env.reset(seed=0, fixed_baseline=True, rack_id="R-04", box_color="green", start_id="S-03", goal_id="ST-02")
        assert info_e["active_approach_side"] == "east"
        assert info_e["active_goal_id"] == "ST-02"
        assert info_e["settled"]
    finally:
        env.close()


def test_freebase_vision_accuracy_after_scene_beautify(tmp_path: Path) -> None:
    """美化后的 freebase 场景：远/近距 8 工况全部有效且达到原视觉精度门槛。"""
    rows = _eval_mode("freebase", tmp_path)
    summary = _aggregate(rows)
    for key in ("freebase/far", "freebase/near"):
        s = summary[key]
        assert s["n"] == 8 and s["valid"] == 8, f"{key} 有效数不足: {s}"
        assert s["center_err_mm"]["mean"] <= 15.0, f"{key} 中心误差均值超标: {s}"
        assert s["center_err_mm"]["max"] <= 20.0, f"{key} 中心误差最大值超标: {s}"
        assert s["yaw_err_deg"]["max"] <= 5.0, f"{key} 偏航误差超标: {s}"
        assert s["left_grasp_err_mm"]["max"] <= 25.0, f"{key} 左抓点误差超标: {s}"
        assert s["right_grasp_err_mm"]["max"] <= 25.0, f"{key} 右抓点误差超标: {s}"
