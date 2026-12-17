"""M1 + M4 运动与双臂/双足控制模块。"""

from control.gait_controller import BipedalGaitController, solve_leg_ik_6dof
from control.trajectory import (
    DualArmTrajectory,
    cosine_interp,
    interpolate_pose,
    quat_slerp,
    quat_to_rotmat,
    quintic_interp,
    rotation_error_vec,
    rotmat_to_quat,
)

__all__ = [
    "BipedalGaitController",
    "solve_leg_ik_6dof",
    "DualArmTrajectory",
    "cosine_interp",
    "quintic_interp",
    "rotmat_to_quat",
    "quat_to_rotmat",
    "quat_slerp",
    "rotation_error_vec",
    "interpolate_pose",
]
