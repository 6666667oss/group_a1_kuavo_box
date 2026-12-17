"""A1 组模块接口契约与纯算法核心自检测试（不依赖重型仿真资源即可运行）。"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from control.trajectory import cosine_interp, quintic_interp
from experiments.analyze_results import compute_summary
from experiments.run_batch_trials import append_trial_record
from interfaces import BoxDetection, DualArmTargets, StandPose, TrialRecord
from planning.state_machine import TaskState, TaskStateMachine

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    HAS_NUMPY = False


class TestInterfacesAndStateMachine(unittest.TestCase):
    """验证共享契约与正式模式数据隔离红线。"""

    def test_state_machine_rejects_debug_gt_in_formal_mode(self) -> None:
        fsm = TaskStateMachine(formal_mode=True)
        fsm.step(now_s=0.0)
        self.assertEqual(fsm.state, TaskState.PERCEIVE_BOX)

        fake_gt = BoxDetection(
            valid=True,
            center_world=[1.2, 0.0, 0.89] if not HAS_NUMPY else np.array([1.2, 0.0, 0.89]),
            yaw_world=0.0,
            box_size=[0.34, 0.24, 0.18] if not HAS_NUMPY else np.array([0.34, 0.24, 0.18]),
            confidence=1.0,
            source="debug_gt",
            frame_time_s=0.1,
            camera_id="gt",
        )
        next_state = fsm.step(now_s=0.2, detection=fake_gt)
        self.assertEqual(next_state, TaskState.FAIL_SAFE)
        self.assertEqual(fsm.fail_stage, TaskState.PERCEIVE_BOX.value)

    def test_state_machine_accepts_camera_vision_in_formal_mode(self) -> None:
        fsm = TaskStateMachine(formal_mode=True)
        fsm.step(now_s=0.0)
        cam_det = BoxDetection(
            valid=True,
            center_world=[1.2, 0.0, 0.89] if not HAS_NUMPY else np.array([1.2, 0.0, 0.89]),
            yaw_world=0.1,
            box_size=[0.34, 0.24, 0.18] if not HAS_NUMPY else np.array([0.34, 0.24, 0.18]),
            confidence=0.95,
            source="camera_vision",
            frame_time_s=0.1,
            camera_id="head_cam",
        )
        next_state = fsm.step(now_s=0.2, detection=cam_det)
        self.assertEqual(next_state, TaskState.PLAN_STAND)

    def test_trajectory_interpolation_bounds(self) -> None:
        self.assertAlmostEqual(cosine_interp(0.0, 1.2), 0.0)
        self.assertAlmostEqual(cosine_interp(1.2, 1.2), 1.0)
        self.assertAlmostEqual(cosine_interp(2.0, 1.2), 1.0)
        self.assertAlmostEqual(quintic_interp(-0.5, 1.0), 0.0)
        self.assertAlmostEqual(quintic_interp(0.5, 1.0), 0.5)
        self.assertAlmostEqual(quintic_interp(1.0, 1.0), 1.0)

    def test_trial_record_csv_and_summary(self) -> None:
        rec = TrialRecord(
            trial_id=1,
            seed=1001,
            init_box_pose=[1.2, 0.02, 0.89, 0.15],
            run_set="formal",
            version="test-v1",
            perception="SUCCESS",
            grasp="SUCCESS",
            transport="FAILED",
            place="NOT_EXECUTED",
            return_home="NOT_EXECUTED",
            duration_s=18.5,
            human_intervention=0,
            fail_stage="TRANSPORT",
            note="mock failure",
            assistance="none",
            evidence_dir="experiments/results/trial_01",
            observation_source="camera_vision",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "trials.csv"
            append_trial_record(csv_path, rec)
            with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            summary = compute_summary(rows)
            self.assertEqual(summary["n_total"], 1)
            self.assertEqual(summary["autonomous_success_count"], 0)
            self.assertEqual(summary["fail_stage_counts"], {"TRANSPORT": 1})

        # 确认其余契约类可正常构造
        _ = StandPose(x=0.72, y=0.0, yaw=0.0)
        _ = DualArmTargets(
            phase="预抱",
            frame="box",
            T_frame_left=[[1, 0, 0, 0]],
            T_frame_right=[[1, 0, 0, 0]],
            duration_s=1.2,
        )


@unittest.skipUnless(HAS_NUMPY, "需要 numpy 验证相机反投影与坐标转换")
class TestPerceptionGeometry(unittest.TestCase):
    """验证 MuJoCo <-> OpenCV 坐标系转换与内参计算。"""

    def test_camera_deprojection_and_world_transform(self) -> None:
        from perception.camera_utils import (
            compute_intrinsics_from_fovy,
            deproject_pixel_to_optical,
            optical_to_world,
        )

        intr = compute_intrinsics_from_fovy(640, 480, 60.0)
        self.assertEqual(intr.cx, 320.0)
        self.assertEqual(intr.cy, 240.0)

        # 光轴中心像素深度 2.0 m 对应光学系 (0, 0, 2)
        p_opt = deproject_pixel_to_optical(320.0, 240.0, 2.0, intr)
        np.testing.assert_allclose(p_opt, np.array([0.0, 0.0, 2.0]), atol=1e-9)

        # 单位外参下，OpenCV +Z 对应 MuJoCo 相机 -Z（即朝前 2 m）
        p_world = optical_to_world(p_opt, np.eye(3), np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(p_world, np.array([1.0, 2.0, 1.0]), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
