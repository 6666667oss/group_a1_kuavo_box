"""M2（纯视觉蓝箱检测、三维位姿估计与工作台放置核验）单元测试。"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from perception.box_detector import BoxDetector
from perception.camera_utils import compute_intrinsics_from_fovy, project_world_to_pixel
from perception.place_checker import PlaceChecker
from planning.grasp_points import GraspPointGenerator
from planning.stand_planner import wrap_angle_rad
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent


def _build_env_and_perception() -> tuple[FactoryEnv, BoxDetector, PlaceChecker, dict, dict]:
    scene_cfg = yaml.safe_load((ROOT / "configs" / "scene_config.yaml").read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / "control_config.yaml").read_text(encoding="utf-8"))
    env = FactoryEnv(ROOT / "scene" / "factory_scene.xml", scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    detector = BoxDetector(control_config=ctrl_cfg, scene_config=scene_cfg)
    checker = PlaceChecker(scene_config=scene_cfg, control_config=ctrl_cfg)
    return env, detector, checker, scene_cfg, ctrl_cfg


def test_box_detector_multi_pose_accuracy_on_kuavo_scene() -> None:
    """在居中、左右偏移、正负偏航及组合工况下验证起点远距与到架近距纯视觉定位精度。"""
    env, detector, _, scene_cfg, ctrl_cfg = _build_env_and_perception()
    try:
        gen = GraspPointGenerator(scene_config=scene_cfg, control_config=ctrl_cfg)
        cases = [
            (0.0, 0.0, 0.0),
            (0.0, 0.10, 0.0),
            (0.0, -0.10, 0.0),
            (0.03, 0.02, 18.0),
            (-0.04, -0.05, -18.0),
            (0.04, 0.08, -12.0),
        ]

        center_errors: list[float] = []
        yaw_errors_deg: list[float] = []
        grasp_errors: list[float] = []

        for view_name, bx_robot, head_pitch in (
            ("far_home", 0.0, 0.05),
            # 三层货架上层隔板 (z=1.20m) 存在物理遮挡，近距复测取无遮挡预停靠视点 x=0.50m
            ("near_rack", 0.50, 0.36),
        ):
            for dx, dy, dyaw_deg in cases:
                env.reset(seed=0, run_set="dev", fixed_baseline=True)
                assert env.model is not None and env.data is not None

                # 设置机器人站位与头部俯角
                env.data.qpos[env._base_qpos_adrs[0]] = bx_robot
                env.data.qpos[env._base_qpos_adrs[1]] = 0.0
                env.data.qpos[env._base_qpos_adrs[2]] = 0.0
                env.data.qpos[env._head_qpos_adrs[1]] = head_pitch

                # 直接设置蓝箱在料架上的多工况测试位姿
                yaw_rad = math.radians(dyaw_deg)
                shelf_h = float(scene_cfg["rack"]["pick_shelf_height_m"])
                box_h = float(scene_cfg["blue_box"]["size_m"][2])
                env.data.qpos[env._box_qpos_adr : env._box_qpos_adr + 7] = [
                    1.20 + dx,
                    dy,
                    shelf_h + 0.5 * box_h,
                    math.cos(0.5 * yaw_rad),
                    0.0,
                    0.0,
                    math.sin(0.5 * yaw_rad),
                ]
                mujoco.mj_forward(env.model, env.data)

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

                assert det.valid, f"{view_name} 工况 {(dx, dy, dyaw_deg)} 检测失败: {detector.last_debug_info}"
                assert det.source == "camera_vision"

                c_err = float(np.linalg.norm(det.center_world - gt["center_world"]))
                y_err_deg = abs(math.degrees(wrap_angle_rad(det.yaw_world - gt["yaw_world"])))
                center_errors.append(c_err)
                yaw_errors_deg.append(y_err_deg)

                # 校验左右抓点偏差
                from interfaces import BoxDetection

                gt_det = BoxDetection(
                    valid=True,
                    center_world=gt["center_world"],
                    yaw_world=gt["yaw_world"],
                    box_size=det.box_size,
                    confidence=1.0,
                    source="debug_gt",
                    frame_time_s=0.0,
                    camera_id="gt",
                )
                pred_close = gen.make_close_targets(det)
                gt_close = gen.make_close_targets(gt_det)
                l_err = float(np.linalg.norm(pred_close.T_frame_left[:3, 3] - gt_close.T_frame_left[:3, 3]))
                r_err = float(np.linalg.norm(pred_close.T_frame_right[:3, 3] - gt_close.T_frame_right[:3, 3]))
                grasp_errors.extend([l_err, r_err])

        mean_c = float(np.mean(center_errors))
        max_c = float(np.max(center_errors))
        max_y = float(np.max(yaw_errors_deg))
        max_g = float(np.max(grasp_errors))
        assert mean_c <= 0.015, f"中心误差均值超标: {mean_c:.4f} m"
        assert max_c <= 0.020, f"中心误差最大值超标: {max_c:.4f} m"
        assert max_y <= 5.0, f"偏航角误差超标: {max_y:.2f} deg"
        assert max_g <= 0.025, f"左右抓点误差超标: {max_g:.4f} m"
    finally:
        env.close()


def test_box_detector_returns_invalid_when_box_missing() -> None:
    """视野内无蓝箱时必须返回 valid=False。"""
    env, detector, _, _, _ = _build_env_and_perception()
    try:
        env.reset(seed=0, run_set="dev", fixed_baseline=True)
        assert env.model is not None and env.data is not None
        # 将蓝箱移到机器人背后，相机不可见
        env.data.qpos[env._box_qpos_adr : env._box_qpos_adr + 3] = [-2.0, 0.0, 0.5]
        mujoco.mj_forward(env.model, env.data)
        rgb, depth_m, ext = env.get_camera("head_cam")
        intr = compute_intrinsics_from_fovy(ext["width"], ext["height"], ext["fovy_deg"])
        det = detector.detect(rgb, depth_m, intr, ext["R_world_cam"], ext["t_world_cam"], 0.0, "head_cam")
        assert not det.valid
        assert det.source == "camera_vision"
    finally:
        env.close()


def test_place_checker_normal_tilt_and_oob_and_overlay(tmp_path: Path) -> None:
    """在工作台真实渲染工况下验证：正放通过、大倾角失败、明显越界失败与叠图保存不改原图。"""
    env, _, checker, scene_cfg, _ = _build_env_and_perception()
    try:
        env.reset(seed=0, run_set="dev", fixed_baseline=True)
        assert env.model is not None and env.data is not None

        # 机器人站至工作台撤退后的复核位置（按 scene_cfg 中 workbench 坐标与朝向动态计算）
        wb_cfg = scene_cfg["workbench"]
        wb_x, wb_y = float(wb_cfg["position_world"][0]), float(wb_cfg["position_world"][1])
        wb_yaw = float(wb_cfg["facing_yaw_rad"])
        verify_dist = float(wb_cfg["stand_dist_m"]) + float(wb_cfg["retreat_dist_m"])
        env.data.qpos[env._base_qpos_adrs[0]] = wb_x - verify_dist * math.cos(wb_yaw)
        env.data.qpos[env._base_qpos_adrs[1]] = wb_y - verify_dist * math.sin(wb_yaw)
        env.data.qpos[env._base_qpos_adrs[2]] = wb_yaw
        env.data.qpos[env._head_qpos_adrs[1]] = 0.28

        wb_z = float(wb_cfg["surface_height_m"])
        box_h = float(scene_cfg["blue_box"]["size_m"][2])

        def _set_box_pose(x: float, y: float, z: float, yaw_deg: float, roll_deg: float = 0.0) -> None:
            r = math.radians(roll_deg)
            yw = math.radians(yaw_deg)
            cy, sy = math.cos(0.5 * yw), math.sin(0.5 * yw)
            cr, sr = math.cos(0.5 * r), math.sin(0.5 * r)
            # q = q_z(yaw) * q_x(roll)
            qw = cy * cr
            qx = cy * sr
            qy = sy * sr
            qz = sy * cr
            env.data.qpos[env._box_qpos_adr : env._box_qpos_adr + 7] = [x, y, z, qw, qx, qy, qz]
            mujoco.mj_forward(env.model, env.data)

        # 1. 正放在目标区中心，朝向 wb_yaw -> 必须通过
        _set_box_pose(wb_x, wb_y, wb_z + 0.5 * box_h, math.degrees(wb_yaw), roll_deg=0.0)
        rgb, depth_m, ext = env.get_camera("head_cam")
        res_ok = checker.verify_placement(rgb, depth_m, ext["R_world_cam"], ext["t_world_cam"])
        assert res_ok.passed, f"正放应通过: {res_ok}"
        assert res_ok.tilt_deg < 3.0
        assert res_ok.out_of_bounds_m <= 0.005

        # 2. 明显倾斜 22°（非偏航） -> 必须失败
        _set_box_pose(wb_x, wb_y, wb_z + 0.5 * box_h + 0.02, math.degrees(wb_yaw), roll_deg=22.0)
        rgb_tilt, depth_tilt, ext_tilt = env.get_camera("head_cam")
        res_tilt = checker.verify_placement(rgb_tilt, depth_tilt, ext_tilt["R_world_cam"], ext_tilt["t_world_cam"])
        assert not res_tilt.passed and res_tilt.tilt_deg > 10.0

        # 3. 水平明显偏移出目标框 (dx=+0.15 m) -> 必须失败
        _set_box_pose(wb_x + 0.15, wb_y, wb_z + 0.5 * box_h, math.degrees(wb_yaw), roll_deg=0.0)
        rgb_oob, depth_oob, ext_oob = env.get_camera("head_cam")
        res_oob = checker.verify_placement(rgb_oob, depth_oob, ext_oob["R_world_cam"], ext_oob["t_world_cam"])
        assert not res_oob.passed and res_oob.out_of_bounds_m > 0.05

        # 4. 保存叠图验证原图未篡改且 PNG 非空
        rgb_before = rgb.copy()
        intr = compute_intrinsics_from_fovy(ext["width"], ext["height"], ext["fovy_deg"])
        gt_uv = project_world_to_pixel(np.array([wb_x, wb_y, wb_z + 0.5 * box_h]), intr, ext["R_world_cam"], ext["t_world_cam"])
        out_png = tmp_path / "overlay_test.png"
        PlaceChecker.save_debug_overlay(
            rgb=rgb,
            output_path=out_png,
            pred_center_uv=gt_uv,
            gt_center_uv=gt_uv,
            text_lines=["VERIFY_RESULT: PASS"],
        )
        np.testing.assert_array_equal(rgb, rgb_before)
        assert out_png.exists() and out_png.stat().st_size > 1000
    finally:
        env.close()
