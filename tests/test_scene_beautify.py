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

            # 代表性装饰件/贴图材质存在
            for name in ("decor_sign_a1", "decor_sign_conveyor", "decor_conveyor_belt", "decor_rack_brace_back_a"):
                assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0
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
