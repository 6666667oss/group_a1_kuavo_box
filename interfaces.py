"""A1 组共享数据结构与模块间接口契约（Day 2 初定，Day 4 联调冻结）。

单位与坐标系铁律（全仓库通用）：
1. 长度单位统一使用米（m），角度内部计算统一使用弧度（rad），时间使用仿真秒（s）。
2. 所有 4x4 齐次变换矩阵统一命名为 T_A_B，表示将 B 系坐标变换到 A 系：p_A = T_A_B @ p_B。
3. 明确定义的全局坐标系：world、base（机器人基座）、ee_left / ee_right（左右手末端 Site）、camera。
4. MuJoCo 相机默认坐标系为 (+X 右, +Y 上, -Z 朝前)，OpenCV 光学坐标系为 (+X 右, +Y 下, +Z 朝前)，
   二者转换修正矩阵为 R_mj_from_opt = diag(1, -1, -1)。
5. Day 2 联调前须在 docs/integration.md 与 configs/scene_config.yaml 中锁定以下两项约定：
   - 箱体局部坐标系各轴方向（如 +X 朝前/长边法向、+Y 朝左、+Z 朝上，消除 180° 歧义后左右手分配固定）；
   - ee_left / ee_right 末端 Site 的掌心法向轴与手指朝向轴。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional

if TYPE_CHECKING:
    import numpy as np

Result = Literal["SUCCESS", "FAILED", "NOT_EXECUTED"]
RunSet = Literal["dev", "formal", "demo"]
DetectionSource = Literal["camera_vision", "debug_gt"]
TargetFrame = Literal["box", "world", "base", "target"]


@dataclass
class BoxDetection:
    """模块二（视觉感知）输出的箱体识别结果。"""

    valid: bool
    center_world: np.ndarray  # shape (3,), 单位 m
    yaw_world: float  # 单位 rad, 绕 world Z 轴
    box_size: np.ndarray  # shape (3,), [长L, 宽W, 高H], 单位 m
    confidence: float  # 0.0 ~ 1.0
    source: str  # "camera_vision" 或 "debug_gt"（正式验收必为前者）
    frame_time_s: float
    camera_id: str


@dataclass
class DualArmTargets:
    """模块三（任务规划）下发给模块四（双臂控制）的同一时刻左右手目标位姿。"""

    phase: str  # 预抱、闭合、抬升、离架、搬运、落台、撤臂等
    frame: TargetFrame
    T_frame_left: np.ndarray  # shape (4, 4), 齐次变换矩阵
    T_frame_right: np.ndarray  # shape (4, 4), 齐次变换矩阵
    duration_s: float


@dataclass
class StandPose:
    """机器人基座平面站位目标。"""

    x: float  # m
    y: float  # m
    yaw: float  # rad


@dataclass
class BaseStatus:
    """非阻塞移动控制器（M1）在每个控制 tick 返回的当前状态。"""

    reached: bool
    timed_out: bool
    current_pose: StandPose
    position_error_m: float
    yaw_error_rad: float
    collision_detected: bool = False
    mode: str = "official_gait"  # "official_gait" 或 "teacher_whole_body"


@dataclass
class GraspFeedback:
    """双臂与抓持控制器（M4）在每个控制 tick 返回的状态反馈。"""

    targets_reached: bool
    left_contact: bool
    right_contact: bool
    both_contact_stable: bool
    box_slip_detected: bool
    ik_converged: bool
    left_tracking_error_m: float = 0.0
    right_tracking_error_m: float = 0.0
    assistance_active: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialRecord:
    """单次仿真试验记录（对应任务书表 B.1）。"""

    trial_id: int
    seed: int
    init_box_pose: List[float]  # [x, y, z, yaw]
    run_set: RunSet
    version: str  # 代码提交号及配置快照编号
    perception: Result
    grasp: Result
    transport: Result
    place: Result
    return_home: Result
    duration_s: float
    human_intervention: int
    fail_stage: str  # 首个终止失败状态，成功填 "NONE"
    note: str
    assistance: str  # 实际辅助方式，未启用填 "none"
    evidence_dir: str  # 原始帧、轨迹、事件和评测结果目录
    observation_source: Optional[str] = None  # "camera_vision" 或 "debug_gt"
