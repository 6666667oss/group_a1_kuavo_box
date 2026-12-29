"""扩展场景只改变模型。选架只绑定接触与评测，不搬动任何箱体。"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from scene.env import BOX_COLOR_PALETTE, FactoryEnv
from scene.inventory import BinSpec, load_bins, validate_bins, validate_size


ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "scene/factory_scene_freebase.xml"


@pytest.fixture
def settings():
    return [yaml.safe_load((ROOT / f"configs/{name}_freebase_config.yaml").read_text(encoding="utf8"))
            for name in ("scene", "control")]


def test_inventory_three_levels_selection_and_reset(tmp_path, settings):
    scene, control = settings
    inventory = tmp_path / "boxes.yaml"
    inventory.write_text("""
- {rack: R-01, color: red, size_m: [0.300, 0.200, 0.150], shelf_level: low}
- {rack: R-02, color: blue, size_m: [0.370, 0.250, 0.200], offset: [0.01, -0.03, 9]}
- {rack: R-04, color: green, size_m: [0.330, 0.230, 0.175], shelf_level: high}
""", encoding="utf8")
    bins = load_bins(inventory, scene)
    env = FactoryEnv(XML, scene, control, bins=bins)
    try:
        env.load()
        assert env.reset(0, fixed_baseline=True)["settled"]
        model, data = env.model, env.data
        before = data.qpos.copy()
        bodies = set()
        for spec, board_z in zip(bins, (.44, .82, 1.2)):
            env.select_bin(spec.rack)
            bid = model.body(env.box_body_name).id
            bodies.add(bid)
            assert env.active_shelf_level == spec.shelf_level
            assert len(env.box_geoms) == 12
            assert all(model.geom(name).bodyid[0] == bid for name in env.box_geoms)
            assert len(set(model.pair_geom2).intersection(model.geom(name).id for name in env.box_geoms)) > 0
            assert env.box_size_m == spec.size_m
            ground_truth = env.get_ground_truth_for_eval()
            assert ground_truth["box_pose_list"] == pytest.approx(env.initial_box_pose)
            assert ground_truth["lift_height_m"] == pytest.approx(0)
            span, depth, height = spec.size_m
            assert env.initial_box_pose[2] == pytest.approx(board_z + height / 2, abs=1e-4)
            assert model.geom(env.box_body_name + "_geom").size[:2] == pytest.approx([depth/2, span/2])
            assert model.geom(env.box_body_name + "_geom").rgba == pytest.approx(BOX_COLOR_PALETTE[spec.color]["main"])
        assert len(bodies) == len(bins)
        assert np.array_equal(data.qpos, before)
        assert all(b["max_motion_mm"] == 0. for b in env.stock_for_eval())
        with pytest.raises(ValueError):
            env.select_bin("R-03")
        # 即便当前反馈绑定 R-04，也要跟踪其他箱体的意外移动。
        data.joint("blue_box_freejoint").qvel[2] = .5
        env.step(n_substeps=5)
        assert env.stock_for_eval()[0]["max_motion_mm"] > 1.
        assert env.stock_for_eval()[2]["max_motion_mm"] < .1
        env.reset(0, fixed_baseline=True)
        assert env.active_rack_id == bins[0].rack
        assert all(b["max_motion_mm"] == 0. for b in env.stock_for_eval())
        assert data.qpos == pytest.approx(before, abs=1e-9)
        assert "inventory" not in env.get_robot_state()
    finally:
        env.close()


def test_single_custom_size_retains_original_parameters(settings):
    scene, control = settings
    dims = (.356, .248, .201)
    env = FactoryEnv(XML, scene, control, box_size=dims)
    try:
        env.load()
        for level, h in (("high", 1.20), ("low", .44), ("mid", .82)):
            info = env.reset(0, fixed_baseline=True, rack_id="R-04", shelf_level=level, box_color="red")
            assert info["active_rack_id"] == "R-04" and info["active_box_color"] == "red"
            assert info["init_box_pose"][2] == pytest.approx(h + dims[2]/2, abs=.0001)
            assert env.model.geom("blue_box_geom").size[:2] == pytest.approx([dims[1]/2, dims[0]/2])
        assert scene["blue_box"]["size_m"] == [.34, .24, .18]
    finally:
        env.close()


def test_force_pads_change_appearance_only(settings):
    base = FactoryEnv(XML, *settings)
    pads = FactoryEnv(XML, *settings, force_pads=True)
    try:
        base.load()
        pads.load()
        assert base.model.geom("left_ring_col").group[0] == 3
        assert pads.model.geom("left_ring_col").group[0] == 1
        assert pads.model.geom("right_ring_col").rgba[3] == 1
        for name in ("geom_size", "geom_pos", "geom_friction", "geom_contype", "geom_conaffinity"):
            np.testing.assert_array_equal(getattr(base.model, name), getattr(pads.model, name))
    finally:
        base.close()
        pads.close()


def test_inventory_bounds_and_invalid_combinations(settings):
    scene, control = settings
    dims = (.34, .24, .18)
    a = BinSpec("R-01", "red", dims)
    for bad_dims in ((True, .2, .17), (.34, np.nan, .17), (.34, .24, .8), (.20, .23, .16)):
        with pytest.raises(ValueError):
            validate_size(bad_dims)
    for bins in ((a, a), (BinSpec("R-02", "red", dims, shelf_level="unknown"),),
                 (BinSpec("R-02", "red", dims, (.05, .1, 20.)),)):
        with pytest.raises(ValueError):
            validate_bins(bins, scene)
    with pytest.raises(ValueError):
        FactoryEnv(XML, scene, control, bins=(a,), box_size=dims)
