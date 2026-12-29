"""独立验证箱沿测量、分层抓姿及真实指垫力门控，不运行完整搬运。"""
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from control.grasp_controller import GraspController
from interfaces import BoxDetection
from perception.box_detector import BoxDetector
from perception.camera_utils import CameraIntrinsics
from perception.rim_detector import detect_rim, measure_rims
from planning.grasp_points import GraspPointGenerator


def configs():
    root = Path(__file__).resolve().parents[1]/"configs"
    return tuple(yaml.safe_load((root/f"{kind}_freebase_config.yaml").read_text(encoding="utf8"))
                 for kind in ("scene", "control"))


def render_rims(bins):
    """解析针孔投影的水平开口箱沿。相机直视下方，深度为沿光轴的距离。"""
    intr = CameraIntrinsics(840, 700, 620., 620., 420., 350.)
    v, u = np.indices((intr.height, intr.width))
    rgb = np.zeros((*v.shape, 3), np.uint8)
    depth = np.full(v.shape, np.nan)
    palette = dict(red=[228, 14, 14], green=[15, 212, 10], blue=[30, 60, 225])
    for y, shelf_z, color, (span, width, height), angle in bins:
        distance = 2.6 - shelf_z - height
        xw = (u+.5-intr.cx)*distance/intr.fx
        yw = -(v+.5-intr.cy)*distance/intr.fy-y
        c, s = np.cos(angle), np.sin(angle)
        x, lat = np.abs(c*xw+s*yw), np.abs(c*yw-s*xw)
        rim = (x <= width/2) & (lat <= span/2) & ((x >= width/2-.018) | (lat >= span/2-.018))
        rgb[rim] = palette[color]
        depth[rim] = distance
    return dict(rgb=rgb, depth_m=depth, intrinsics=intr, R_world_cam=np.eye(3),
                t_world_cam=np.array([1.2, 0., 2.6]), rack_forward_world=np.array([1., 0., 0.]),
                frame_time_s=.42, camera_id="head_cam")


@pytest.mark.parametrize("tier,shelf_z", [("low", .44), ("mid", .82), ("high", 1.20)])
def test_adaptive_size_and_yaw_are_measured_not_read_from_scene(tier, shelf_z):
    scene, control = configs()
    scene["blue_box"]["size_m"] = [.5, .4, .32]
    detector = BoxDetector(control, scene)
    actual = [.379, .247, .203]
    frame = render_rims([(0., shelf_z, "green", actual, -.173)])
    d = detect_rim(detector, scene, "green", rack_id="R-01", shelf_level=tier, **frame)
    assert d.valid and d.source == "camera_vision"
    assert d.box_size == pytest.approx(actual, abs=.001)
    assert d.center_world == pytest.approx([1.2, 0., shelf_z + actual[2]/2], abs=.001)
    assert d.yaw_world == pytest.approx(-.173, abs=.005)
    assert not detect_rim(detector, scene, "blue", **frame).valid
    assert not detect_rim(detector, scene, "green", rack_id="R-03", **frame).valid
    frame["depth_m"].fill(np.nan)
    assert not detect_rim(detector, scene, "green", **frame).valid


def test_multiple_racks_are_fitted_independently_even_with_the_same_color():
    scene, control = configs()
    scene["pick_racks"] = [dict(id="A", position_world=[1.2, -.32, 0.]),
                           dict(id="B", position_world=[1.2, .32, 0.])]
    detector = BoxDetector(control, scene)
    frame = render_rims([(-.32, .82, "red", [.322, .209, .177], -.12),
                         (.32, .82, "red", [.371, .244, .192], .11)])
    observed = {o.rack: o for o in measure_rims(detector, scene, "red", **frame)}
    assert set(observed) == {"A", "B"}
    assert observed["A"].detection.box_size[0] == pytest.approx(.322, abs=.001)
    assert observed["B"].detection.box_size[0] == pytest.approx(.371, abs=.001)
    frame = render_rims([(-.32, .82, "green", [.321, .210, .176], -.09),
                         (.32, .82, "red", [.435, .245, .180], .12)])
    assert len(measure_rims(detector, scene, **frame)) == 2
    assert not detect_rim(detector, scene, "red", **frame).valid
    assert detector.last_debug_info["candidates"][0]["size_m"][0] > .42
    assert detect_rim(detector, scene, "green", **frame).valid


@pytest.mark.parametrize("size", [[.300, .200, .144], [.378, .247, .205]])
def test_adaptive_mid_opening_and_height_track_measured_rim(size):
    scene, control = configs()
    control["planning"]["adaptive_grasp"] = True
    generator = GraspPointGenerator(scene, control)
    span, _, height = size
    d = BoxDetection(True, np.array([1.2, 0., .82+height/2]), .18, np.array(size),
                     .98, "camera_vision", .2, "head_cam")
    pre, close = generator.make_pre_grasp_targets(d), generator.make_close_targets(d)
    for target, expected in [(pre, span+.090), (close, span-.050)]:
        gap = np.linalg.norm(target.T_frame_left[:3, 3]-target.T_frame_right[:3, 3])
        assert gap == pytest.approx(expected)
        assert target.T_frame_left[2, 3] == pytest.approx(.82+min(height+.009,.169))
        assert target.T_frame_right[2, 3] == pytest.approx(.82+min(height+.009,.169))
    lower = generator.make_lower_targets([0., 0., .8], 0., size, .8)
    assert lower.T_frame_left[2, 3] == pytest.approx(.8+min(height+.009,.169))


@pytest.mark.parametrize("shelf_z", [.44, 1.2])
def test_standard_box_preserves_low_and_high_grasp_profiles(shelf_z):
    scene, control = configs()
    old = GraspPointGenerator(scene, control)
    control["planning"]["adaptive_grasp"] = True
    new = GraspPointGenerator(scene, control)
    d = BoxDetection(True, np.array([1.2, 0., shelf_z+.09]), -.07, np.array([.34, .24, .18]),
                     .96, "camera_vision", 0., "head_cam")
    for method in ("make_pre_grasp_targets", "make_close_targets"):
        before = getattr(old, method)(d)
        after = getattr(new, method)(d)
        assert np.allclose(before.T_frame_left, after.T_frame_left)
        assert np.allclose(before.T_frame_right, after.T_frame_right)


def evaluate_grip(right_part, *, check):
    # 两个静态触点夹住自由刚体。调用 MuJoCo 实际求解接触法向力。
    model = mujoco.MjModel.from_xml_string(f"""
      <mujoco><option gravity="0 0 0"/><worldbody>
        <geom name="left_ring_col" type="sphere" size=".02" pos="0 .117 0"/>
        <geom name="{right_part}" type="sphere" size=".02" pos="0 -.117 0"/>
        <body><freejoint/><geom name="target" size=".09 .1 .09" type="box" mass="1"/></body>
      </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    gc = GraspController({"control": {"force_check": check}})

    def read(t, shift=0.):
        data.qpos[1] = shift
        mujoco.mj_forward(model, data)
        return gc.update_feedback(model, data, t, True, True, 0., 0.,
                                  ["left_ring_col"], [right_part], ["target"])
    return read


def test_force_gate_excludes_thumb_base_without_changing_legacy_contact_logic():
    original = evaluate_grip("right_thumb_base_col", check=False)
    original(0.)
    assert original(.31).both_contact_stable
    check = evaluate_grip("right_thumb_base_col", check=True)
    check(0.)
    result = check(.31)
    assert result.left_contact and result.right_contact
    assert not result.both_contact_stable
    assert result.extra["left_pad_force_n"] > 1. and result.extra["right_pad_force_n"] == 0.


def test_pad_force_must_be_continuous_and_bilateral():
    check = evaluate_grip("right_middle_col", check=True)
    assert not check(0.).both_contact_stable
    assert check(.31).both_contact_stable
    assert not check(.32, .01).both_contact_stable
    assert not check(.33).both_contact_stable
    assert not check(.56).both_contact_stable
    assert check(.64).both_contact_stable
