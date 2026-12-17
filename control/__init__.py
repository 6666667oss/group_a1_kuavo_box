"""M1 + M4 运动与双臂控制模块。"""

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
    "DualArmTrajectory",
    "cosine_interp",
    "quintic_interp",
    "rotmat_to_quat",
    "quat_to_rotmat",
    "quat_slerp",
    "rotation_error_vec",
    "interpolate_pose",
]
