"""美化后场景视觉回归评估：在 planar 与 freebase 场景上遍历远/近距多扰动位姿。

输出：
  - <out-dir>/vision_cases.csv     每个 (mode, view, 扰动) 的中心/偏航/左右抓点误差
  - <out-dir>/vision_summary.json  分 mode/view 的均值、最大值、有效率
  - <out-dir>/frames/              固定基准位的 raw / mask / overlay 代表帧

运行（WSL/Linux，需先设置 MUJOCO_GL=glfw）：
  MUJOCO_GL=glfw ../.venv/bin/python -m experiments.eval_scene_vision \
      --output-dir experiments/results/scene_vision_eval
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
import yaml

from interfaces import BoxDetection
from perception.box_detector import BoxDetector
from perception.camera_utils import compute_intrinsics_from_fovy, project_world_to_pixel
from perception.place_checker import PlaceChecker
from planning.grasp_points import GraspPointGenerator
from planning.stand_planner import wrap_angle_rad
from scene.env import FactoryEnv

ROOT = Path(__file__).resolve().parent.parent

MODES: dict[str, dict[str, Any]] = {
    "planar": {
        "scene_config": "scene_config.yaml",
        "control_config": "control_config.yaml",
        "far": {"base": (0.0, 0.0, 0.0), "pitch": 0.05},
        "near": {"base": (0.74, 0.0, 0.0), "pitch": 0.40},
    },
    "freebase": {
        "scene_config": "scene_freebase_config.yaml",
        "control_config": "control_freebase_config.yaml",
        "far": {"base": (0.0, 0.0, 0.0), "pitch": 0.08},
        "near": {"base": (0.80, 0.0, 0.0), "pitch": 0.42},
    },
}

# (dx, dy, dyaw_deg)：包含现有 test_perception_m2 的 6 个工况 + 2 个安全区极限组合
CASES: list[tuple[float, float, float]] = [
    (0.0, 0.0, 0.0),
    (0.0, 0.10, 0.0),
    (0.0, -0.10, 0.0),
    (0.03, 0.02, 18.0),
    (-0.04, -0.05, -18.0),
    (0.04, 0.08, -12.0),
    (0.06, 0.12, 20.0),
    (-0.06, -0.12, -20.0),
]


def _set_robot_pose(env: FactoryEnv, base_xyz_yaw: tuple[float, float, float], pitch: float) -> None:
    assert env.model is not None and env.data is not None
    bx, by, yaw = base_xyz_yaw
    if env.is_freebase:
        adr = env._base_free_qpos_adr
        z = float(env.data.qpos[adr + 2])
        env.data.qpos[adr : adr + 7] = [bx, by, z, math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
    else:
        env.data.qpos[env._base_qpos_adrs[0]] = bx
        env.data.qpos[env._base_qpos_adrs[1]] = by
        env.data.qpos[env._base_qpos_adrs[2]] = yaw
    env.data.qpos[env._head_qpos_adrs[1]] = pitch
    env.data.qvel[:] = 0.0


def _set_box_pose(env: FactoryEnv, dx: float, dy: float, dyaw_deg: float) -> None:
    assert env.data is not None
    rack = env.scene_config["rack"]
    box_h = float(env.scene_config["blue_box"]["size_m"][2])
    shelf_h = float(rack["pick_shelf_height_m"])
    rx, ry = float(rack["position_world"][0]), float(rack["position_world"][1])
    yaw = math.radians(dyaw_deg)
    env.data.qpos[env._box_qpos_adr : env._box_qpos_adr + 7] = [
        rx + dx,
        ry + dy,
        shelf_h + 0.5 * box_h,
        math.cos(0.5 * yaw),
        0.0,
        0.0,
        math.sin(0.5 * yaw),
    ]
    mujoco.mj_forward(env.model, env.data)


def _eval_mode(mode: str, out_dir: Path) -> list[dict[str, Any]]:
    spec = MODES[mode]
    scene_cfg = yaml.safe_load((ROOT / "configs" / spec["scene_config"]).read_text(encoding="utf-8"))
    ctrl_cfg = yaml.safe_load((ROOT / "configs" / spec["control_config"]).read_text(encoding="utf-8"))
    env = FactoryEnv(ROOT / scene_cfg["robot_model"]["xml_path"], scene_config=scene_cfg, control_config=ctrl_cfg)
    env.load()
    detector = BoxDetector(control_config=ctrl_cfg, scene_config=scene_cfg)
    generator = GraspPointGenerator(scene_config=scene_cfg, control_config=ctrl_cfg)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    try:
        for view_name in ("far", "near"):
            view = spec[view_name]
            for dx, dy, dyaw_deg in CASES:
                env.reset(seed=0, run_set="dev", fixed_baseline=True)
                _set_robot_pose(env, view["base"], float(view["pitch"]))
                _set_box_pose(env, dx, dy, dyaw_deg)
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
                is_fixed = dx == 0.0 and dy == 0.0 and dyaw_deg == 0.0
                row: dict[str, Any] = {
                    "mode": mode,
                    "view": view_name,
                    "dx_m": dx,
                    "dy_m": dy,
                    "dyaw_deg": dyaw_deg,
                    "valid": bool(det.valid),
                    "confidence": round(float(det.confidence), 4),
                    "center_err_mm": None,
                    "yaw_err_deg": None,
                    "left_grasp_err_mm": None,
                    "right_grasp_err_mm": None,
                    "fit_long_mm": None,
                    "fit_short_mm": None,
                    "mask_pixels": int(detector.last_debug_info.get("mask_pixels", 0)),
                    "reason": str(detector.last_debug_info.get("reason", "")),
                }
                if det.valid:
                    center_err = float(np.linalg.norm(det.center_world - gt["center_world"]))
                    yaw_err_deg = abs(math.degrees(wrap_angle_rad(det.yaw_world - gt["yaw_world"])))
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
                    pred_close = generator.make_close_targets(det)
                    gt_close = generator.make_close_targets(gt_det)
                    left_err = float(np.linalg.norm(pred_close.T_frame_left[:3, 3] - gt_close.T_frame_left[:3, 3]))
                    right_err = float(np.linalg.norm(pred_close.T_frame_right[:3, 3] - gt_close.T_frame_right[:3, 3]))
                    row.update(
                        center_err_mm=round(center_err * 1000.0, 3),
                        yaw_err_deg=round(yaw_err_deg, 4),
                        left_grasp_err_mm=round(left_err * 1000.0, 3),
                        right_grasp_err_mm=round(right_err * 1000.0, 3),
                    )
                    dims = detector.last_debug_info.get("fit_dims_m")
                    if dims:
                        row["fit_long_mm"] = round(float(max(dims)) * 1000.0, 1)
                        row["fit_short_mm"] = round(float(min(dims)) * 1000.0, 1)
                    if is_fixed:
                        pred_R = np.array([[math.cos(det.yaw_world), -math.sin(det.yaw_world), 0.0],
                                           [math.sin(det.yaw_world), math.cos(det.yaw_world), 0.0],
                                           [0.0, 0.0, 1.0]])
                        half_span = 0.5 * float(det.box_size[0])
                        pred_left = det.center_world + pred_R @ np.array([0.0, half_span, 0.0])
                        pred_right = det.center_world + pred_R @ np.array([0.0, -half_span, 0.0])
                        pred_uv = project_world_to_pixel(det.center_world, intr, ext["R_world_cam"], ext["t_world_cam"])
                        gt_uv = project_world_to_pixel(gt["center_world"], intr, ext["R_world_cam"], ext["t_world_cam"])
                        left_uv = project_world_to_pixel(pred_left, intr, ext["R_world_cam"], ext["t_world_cam"])
                        right_uv = project_world_to_pixel(pred_right, intr, ext["R_world_cam"], ext["t_world_cam"])
                        tag = f"{mode}_{view_name}"
                        cv2.imwrite(str(frames_dir / f"{tag}_raw.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        cv2.imwrite(str(frames_dir / f"{tag}_mask.png"), detector.last_debug_info["mask"])
                        PlaceChecker.save_debug_overlay(
                            rgb=rgb,
                            output_path=frames_dir / f"{tag}_overlay.png",
                            pred_center_uv=pred_uv,
                            gt_center_uv=gt_uv,
                            grasp_left_uv=left_uv,
                            grasp_right_uv=right_uv,
                            text_lines=[
                                f"{tag} valid={det.valid} err={center_err*1000:.2f}mm yaw={yaw_err_deg:.3f}deg",
                                f"grasp L={left_err*1000:.2f}mm R={right_err*1000:.2f}mm",
                            ],
                        )
                rows.append(row)
                print(
                    f"[{mode}/{view_name}] offset=({dx:+.2f},{dy:+.2f},{dyaw_deg:+.0f}deg) "
                    f"valid={row['valid']} center={row['center_err_mm']}mm yaw={row['yaw_err_deg']}deg "
                    f"reason={row['reason']}",
                    flush=True,
                )
    finally:
        env.close()
    return rows


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for mode in MODES:
        for view in ("far", "near"):
            group = [r for r in rows if r["mode"] == mode and r["view"] == view]
            valid = [r for r in group if r["valid"]]
            def stat(key: str) -> dict[str, float | None]:
                vals = [float(r[key]) for r in valid if r[key] is not None]
                if not vals:
                    return {"mean": None, "max": None}
                return {"mean": round(float(np.mean(vals)), 3), "max": round(float(np.max(vals)), 3)}
            summary[f"{mode}/{view}"] = {
                "n": len(group),
                "valid": len(valid),
                "center_err_mm": stat("center_err_mm"),
                "yaw_err_deg": stat("yaw_err_deg"),
                "left_grasp_err_mm": stat("left_grasp_err_mm"),
                "right_grasp_err_mm": stat("right_grasp_err_mm"),
                "confidence_min": min((float(r["confidence"]) for r in valid), default=None),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="场景美化后视觉回归评估")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/results/scene_vision_eval")
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for mode in MODES:
        rows.extend(_eval_mode(mode, out_dir))
    csv_path = out_dir / "vision_cases.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary = _aggregate(rows)
    summary_path = out_dir / "vision_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[vision-eval] csv={csv_path} summary={summary_path}")


if __name__ == "__main__":
    main()
