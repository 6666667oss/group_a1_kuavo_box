"""M1：MuJoCo 仿真环境封装（load / reset(seed) / step / get_camera）。

数据隔离原则：
- 感知与规划路径只能调用 get_camera() 与 get_robot_state()。
- get_ground_truth_for_eval() 仅限离线评测记录初始位姿与回合误差，或开发期显式开启 debug_gt 时使用。
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import mujoco
import numpy as np

from control.amp_rl_controller import (
    AMP_DEFAULT_JOINT_POS,
    AMP_TORQUE_LIMITS,
    EXTERNAL_ARM_KD,
    EXTERNAL_ARM_KP,
    HEAD_KD,
    HEAD_KP,
    HEAD_TORQUE_LIMITS,
    KuavoAmpRLController,
)
from control.gait_controller import BipedalGaitController
from control.squat_controller import FreebaseSquatController
from interfaces import StandPose
from scene.inventory import BinSpec, body_name, compile_bins, validate_size
from scene.path_visualizer import PathVisData, draw_paths_to_mjv_scene

DEFAULT_LEFT_ARM_JOINTS = (
    "zarm_l1_joint",
    "zarm_l2_joint",
    "zarm_l3_joint",
    "zarm_l4_joint",
    "zarm_l5_joint",
    "zarm_l6_joint",
    "zarm_l7_joint",
)
DEFAULT_RIGHT_ARM_JOINTS = (
    "zarm_r1_joint",
    "zarm_r2_joint",
    "zarm_r3_joint",
    "zarm_r4_joint",
    "zarm_r5_joint",
    "zarm_r6_joint",
    "zarm_r7_joint",
)
DEFAULT_BASE_JOINTS = ("base_x", "base_y", "base_yaw")
DEFAULT_BASE_ACTUATORS = ("act_base_x", "act_base_y", "act_base_yaw")
DEFAULT_HEAD_JOINTS = ("zhead_1_joint", "zhead_2_joint")
DEFAULT_HEAD_ACTUATORS = ("act_zhead_1_joint", "act_zhead_2_joint")
DEFAULT_LEFT_LEG_JOINTS = (
    "leg_l1_joint",
    "leg_l2_joint",
    "leg_l3_joint",
    "leg_l4_joint",
    "leg_l5_joint",
    "leg_l6_joint",
)
DEFAULT_RIGHT_LEG_JOINTS = (
    "leg_r1_joint",
    "leg_r2_joint",
    "leg_r3_joint",
    "leg_r4_joint",
    "leg_r5_joint",
    "leg_r6_joint",
)
DEFAULT_ARM_INIT_Q_LEFT = (-0.55, 0.20, 0.0, -1.10, 0.0, 0.0, 0.0)
DEFAULT_ARM_INIT_Q_RIGHT = (-0.55, -0.20, 0.0, -1.10, 0.0, 0.0, 0.0)

BOX_COLOR_PALETTE: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {
    "blue": {
        "main": (0.08, 0.32, 0.92, 1.0),
        "rib": (0.05, 0.24, 0.72, 1.0),
        "liner": (0.025, 0.12, 0.42, 1.0),
    },
    "red": {
        "main": (0.86, 0.12, 0.12, 1.0),
        "rib": (0.66, 0.08, 0.08, 1.0),
        "liner": (0.38, 0.04, 0.04, 1.0),
    },
    "green": {
        "main": (0.10, 0.72, 0.22, 1.0),
        "rib": (0.07, 0.54, 0.16, 1.0),
        "liner": (0.03, 0.30, 0.08, 1.0),
    },
}


def _wrap_angle_rad(angle_rad: float) -> float:
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi else wrapped


class FactoryEnv:
    """Kuavo 周转箱搬运产线 MuJoCo 环境封装。"""

    def __init__(
        self,
        xml_path: str | Path,
        scene_config: Optional[Dict[str, Any]] = None,
        control_config: Optional[Dict[str, Any]] = None,
        *,
        bins: tuple[BinSpec, ...] = (),
        box_size: tuple[float, float, float] | None = None,
        force_pads: bool = False,
    ) -> None:
        self.xml_path = Path(xml_path)
        self.scene_config = scene_config or {}
        self.control_config = control_config or {}
        if bins and box_size is not None:
            raise ValueError("不能同时提供单箱尺寸与多箱清单")
        self.bins = bins
        self._box_size = validate_size(box_size) if box_size is not None else None
        self._force_pads = force_pads
        self._initial_bins: dict[str, list[float]] = {}
        self._bin_motion: dict[str, float] = {}
        self.initial_box_pose: list[float] = []
        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.sim_time_s: float = 0.0
        self._time_offset_s: float = 0.0
        self._loaded: bool = False
        self._renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}

        sim_cfg = self.control_config.get("simulation", {})
        self.n_substeps: int = int(sim_cfg.get("n_substeps", 5))

        rm_cfg = self.scene_config.get("robot_model", {})
        self.physics_mode: str = str(rm_cfg.get("physics_mode", "planar_3dof"))
        self.base_freejoint_name: str = str(rm_cfg.get("base_freejoint", "base_freejoint"))
        self.policy_path_str: str = str(rm_cfg.get("policy_path", "robots/kuavo/policy_v45_amp.onnx"))
        self.is_freebase: bool = False
        self.amp_ctrl: Optional[KuavoAmpRLController] = None
        self.squat_ctrl: FreebaseSquatController = FreebaseSquatController()
        self._was_squat_active: bool = False
        self._base_free_qpos_adr: int = -1
        self._base_free_dof_adr: int = -1
        self._floor_geom_id: int = -1
        self._left_arm_dof_adrs: list[int] = []
        self._right_arm_dof_adrs: list[int] = []
        self._head_dof_adrs: list[int] = []
        self._left_leg_dof_adrs: list[int] = []
        self._right_leg_dof_adrs: list[int] = []
        self.base_joint_names = tuple(rm_cfg.get("base_joints", DEFAULT_BASE_JOINTS))
        self.base_actuator_names = tuple(rm_cfg.get("base_actuators", DEFAULT_BASE_ACTUATORS))
        self.left_arm_joint_names = tuple(rm_cfg.get("left_arm_joints", DEFAULT_LEFT_ARM_JOINTS))
        self.right_arm_joint_names = tuple(rm_cfg.get("right_arm_joints", DEFAULT_RIGHT_ARM_JOINTS))
        self.head_joint_names = tuple(rm_cfg.get("head_joints", DEFAULT_HEAD_JOINTS))
        self.head_actuator_names = tuple(rm_cfg.get("head_actuators", DEFAULT_HEAD_ACTUATORS))
        self.left_leg_joint_names = tuple(rm_cfg.get("left_leg_joints", DEFAULT_LEFT_LEG_JOINTS))
        self.right_leg_joint_names = tuple(rm_cfg.get("right_leg_joints", DEFAULT_RIGHT_LEG_JOINTS))
        self.left_foot_sole_site_name: str = str(rm_cfg.get("left_foot_sole_site", "l_foot_sole"))
        self.right_foot_sole_site_name: str = str(rm_cfg.get("right_foot_sole_site", "r_foot_sole"))
        self.left_ee_site_name: str = str(rm_cfg.get("left_ee_site", "ee_left"))
        self.right_ee_site_name: str = str(rm_cfg.get("right_ee_site", "ee_right"))
        self.base_body_name: str = str(rm_cfg.get("base_body", "base_link"))
        self.box_body_name: str = str(rm_cfg.get("box_body", "blue_box"))
        self.box_joint_name: str = str(rm_cfg.get("box_joint", "blue_box_freejoint"))
        self.left_palm_geoms = tuple(rm_cfg.get("left_palm_geoms", ("left_palm_geom",)))
        self.right_palm_geoms = tuple(rm_cfg.get("right_palm_geoms", ("right_palm_geom",)))
        self.box_geoms = tuple(rm_cfg.get("box_geoms", ("blue_box_geom",)))
        self.workbench_geoms = tuple(rm_cfg.get("workbench_geoms", ("workbench_top_geom",)))
        self.obstacle_geoms = tuple(
            rm_cfg.get(
                "obstacle_geoms",
                (
                    "rack_post_fl",
                    "rack_post_fr",
                    "rack_post_bl",
                    "rack_post_br",
                    "rack_lower_shelf",
                    "rack_pick_shelf",
                    "workbench_top_geom",
                ),
            )
        )
        self.arm_init_q_left = np.asarray(rm_cfg.get("arm_init_q_left", DEFAULT_ARM_INIT_Q_LEFT), dtype=np.float64)
        self.arm_init_q_right = np.asarray(rm_cfg.get("arm_init_q_right", DEFAULT_ARM_INIT_Q_RIGHT), dtype=np.float64)

        self._base_qpos_adrs: list[int] = []
        self._base_act_ids: list[int] = []
        self._left_qpos_adrs: list[int] = []
        self._right_qpos_adrs: list[int] = []
        self._left_act_ids: list[int] = []
        self._right_act_ids: list[int] = []
        self._head_qpos_adrs: list[int] = []
        self._head_act_ids: list[int] = []
        self._left_leg_qpos_adrs: list[int] = []
        self._right_leg_qpos_adrs: list[int] = []
        self._left_leg_act_ids: list[int] = []
        self._right_leg_act_ids: list[int] = []
        self._left_foot_site_id: int = -1
        self._right_foot_site_id: int = -1
        self._leg_init_q_left, self._leg_init_q_right = BipedalGaitController.nominal_standing_q()
        self._base_body_id: int = -1
        self._box_body_id: int = -1
        self._box_qpos_adr: int = -1
        self._box_dof_adr: int = -1
        self._left_ee_site_id: int = -1
        self._right_ee_site_id: int = -1
        self._head_lidar_site_id: int = -1
        self._lidar_dirs_local: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._lidar_min_range_m: float = 0.10
        self._lidar_max_range_m: float = 40.0
        self._lidar_noise_std_m: float = 0.008
        self._lidar_rng: np.random.Generator = np.random.default_rng(0)
        self._palm_geom_ids: set[int] = set()
        self._obstacle_geom_ids: set[int] = set()
        self._corridor_obs_mocap_id: int = -1
        self._corridor_obs_geom_id: int = -1
        self._pedestrian_mocap_id: int = -1
        self._pedestrian_geom_id: int = -1
        self._random_obs_geom_ids: set[int] = set()
        self._workshop_obs_geom_ids: set[int] = set()
        self._workshop_obs_z_max: Dict[str, float] = {}
        self._corridor_collision_tracking_enabled: bool = False
        self._corridor_collision_substeps: int = 0
        self._corridor_collision_events: int = 0
        self._corridor_in_collision_prev_substep: bool = False
        self._corridor_first_contact_time_s: Optional[float] = None
        self._corridor_max_penetration_mm: float = 0.0
        self._corridor_contact_geom_pairs: set[Tuple[str, str]] = set()
        self._corridor_collision_this_step: bool = False
        self._workshop_collision_substeps: int = 0
        self._workshop_collision_events: int = 0
        self._workshop_in_collision_prev_substep: bool = False
        self._workshop_first_contact_time_s: Optional[float] = None
        self._workshop_max_penetration_mm: float = 0.0
        self._workshop_contact_geom_pairs: set[Tuple[str, str]] = set()
        self._workshop_collision_this_step: bool = False
        self._arm_geom_mask: Optional[np.ndarray] = None
        self._rack_geom_mask: Optional[np.ndarray] = None
        self._arm_rack_contact_max_n: float = 0.0
        self._robot_geom_mask: Optional[np.ndarray] = None
        self._body_contact_max_n: Dict[str, float] = {}
        self._init_box_z_m: float = 0.0
        self.active_box_color: str = "blue"
        self.active_rack_id: str = "R-01"
        self.active_shelf_level: str = "mid"
        self.active_shelf_height_m: float = 0.82
        self.active_start_id: str = "S-01"
        self.active_goal_id: str = "ST-01"
        self.active_obstacles: list[Dict[str, Any]] = []

    def _require_loaded(self) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        if not self._loaded or self.model is None or self.data is None:
            raise RuntimeError("FactoryEnv 尚未加载，请先调用 load()")
        return self.model, self.data

    def _resolve_joint_adr(self, name: str) -> int:
        assert self.model is not None
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"MJCF 中未找到关节: {name}")
        return int(self.model.jnt_qposadr[jid])

    def _resolve_joint_dof_adr(self, name: str) -> int:
        assert self.model is not None
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"MJCF 中未找到关节: {name}")
        return int(self.model.jnt_dofadr[jid])

    def _resolve_actuator_id(self, name: str) -> int:
        assert self.model is not None
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0:
            raise ValueError(f"MJCF 中未找到执行器: {name}")
        return int(aid)

    def _resolve_joint_actuator_id(self, joint_name: str) -> int:
        assert self.model is not None
        for cand in (f"act_{joint_name}", f"{joint_name}_motor"):
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, cand)
            if aid >= 0:
                return int(aid)
        raise ValueError(f"MJCF 中未找到关节 {joint_name} 对应的执行器")

    def load(self) -> None:
        """加载 MJCF 模型、缓存 ID 映射并初始化仿真数据。"""
        self.close()
        if not self.xml_path.exists():
            raise FileNotFoundError(f"未找到场景 MJCF 文件: {self.xml_path}")

        if self.bins or self._box_size is not None:
            self.model = compile_bins(self.xml_path, self.bins, self.scene_config, self._box_size)
        else:
            self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        if self._force_pads:
            # 仅显示原有受力胶囊，不改形状、位置、质量、摩擦或碰撞过滤。
            for side in ("left", "right"):
                for finger in ("index", "middle", "ring", "pinky"):
                    pad = self.model.geom(f"{side}_{finger}_col")
                    pad.group[0] = 1
                    pad.rgba[:] = [.12, .20, .25, 1.]
        self.data = mujoco.MjData(self.model)

        free_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.base_freejoint_name)
        self.is_freebase = free_jid >= 0
        if self.is_freebase:
            self._base_free_qpos_adr = int(self.model.jnt_qposadr[free_jid])
            self._base_free_dof_adr = int(self.model.jnt_dofadr[free_jid])
            self._base_qpos_adrs = []
            self._base_act_ids = []
            p_cand = Path(self.policy_path_str)
            if not p_cand.exists():
                p_cand = self.xml_path.resolve().parent.parent / self.policy_path_str
            arm_iso = bool(self.control_config.get("control", {}).get("arm_obs_isolation", False))
            self.amp_ctrl = KuavoAmpRLController(p_cand, arm_obs_isolation=arm_iso, decimation=10)
        else:
            self._base_qpos_adrs = [self._resolve_joint_adr(n) for n in self.base_joint_names]
            self._base_act_ids = [self._resolve_actuator_id(n) for n in self.base_actuator_names]
            self.amp_ctrl = None

        self._floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        obs_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "corridor_obstacle")
        self._corridor_obs_mocap_id = int(self.model.body_mocapid[obs_bid]) if obs_bid >= 0 else -1
        self._corridor_obs_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "corridor_obstacle_geom")
        ped_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "dyn_pedestrian")
        self._pedestrian_mocap_id = int(self.model.body_mocapid[ped_bid]) if ped_bid >= 0 else -1
        self._pedestrian_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "dyn_pedestrian_col")
        self._random_obs_geom_ids = set()
        self._workshop_obs_geom_ids = set()
        if self._pedestrian_geom_id >= 0:
            self._random_obs_geom_ids.add(int(self._pedestrian_geom_id))
            self._workshop_obs_geom_ids.add(int(self._pedestrian_geom_id))
        self._workshop_obs_z_max = {}
        for spec in self.scene_config.get("obstacles", {}).get("pool", []):
            bname = str(spec.get("body", ""))
            rbid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if rbid >= 0:
                z_top = 0.0
                for gid in range(int(self.model.ngeom)):
                    if int(self.model.geom_bodyid[gid]) == rbid and int(self.model.geom_contype[gid]) > 0:
                        self._random_obs_geom_ids.add(gid)
                        self._workshop_obs_geom_ids.add(gid)
                        g_pos_z = float(self.model.geom_pos[gid][2])
                        g_sz = self.model.geom_size[gid]
                        g_type = int(self.model.geom_type[gid])
                        if g_type == int(mujoco.mjtGeom.mjGEOM_BOX):
                            z_top = max(z_top, g_pos_z + float(g_sz[2]))
                        elif g_type in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                            z_top = max(
                                z_top,
                                g_pos_z + float(g_sz[1]) + (float(g_sz[0]) if g_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0),
                            )
                        else:
                            z_top = max(z_top, g_pos_z + float(g_sz[0]))
                self._workshop_obs_z_max[bname] = z_top if z_top > 0.0 else 0.96

        self._left_qpos_adrs = [self._resolve_joint_adr(n) for n in self.left_arm_joint_names]
        self._right_qpos_adrs = [self._resolve_joint_adr(n) for n in self.right_arm_joint_names]
        self._left_arm_dof_adrs = [self._resolve_joint_dof_adr(n) for n in self.left_arm_joint_names]
        self._right_arm_dof_adrs = [self._resolve_joint_dof_adr(n) for n in self.right_arm_joint_names]
        self._left_act_ids = [self._resolve_joint_actuator_id(n) for n in self.left_arm_joint_names]
        self._right_act_ids = [self._resolve_joint_actuator_id(n) for n in self.right_arm_joint_names]

        self._head_qpos_adrs = [self._resolve_joint_adr(n) for n in self.head_joint_names]
        self._head_dof_adrs = [self._resolve_joint_dof_adr(n) for n in self.head_joint_names]
        self._head_act_ids = [self._resolve_joint_actuator_id(n) for n in self.head_joint_names]

        self._left_leg_qpos_adrs = [self._resolve_joint_adr(n) for n in self.left_leg_joint_names]
        self._right_leg_qpos_adrs = [self._resolve_joint_adr(n) for n in self.right_leg_joint_names]
        self._left_leg_dof_adrs = [self._resolve_joint_dof_adr(n) for n in self.left_leg_joint_names]
        self._right_leg_dof_adrs = [self._resolve_joint_dof_adr(n) for n in self.right_leg_joint_names]
        self._left_leg_act_ids = [self._resolve_joint_actuator_id(n) for n in self.left_leg_joint_names]
        self._right_leg_act_ids = [self._resolve_joint_actuator_id(n) for n in self.right_leg_joint_names]
        self._left_foot_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.left_foot_sole_site_name)
        self._right_foot_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.right_foot_sole_site_name)

        self._base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.base_body_name)
        self._box_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.box_body_name)
        box_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.box_joint_name)
        if self._base_body_id < 0 or self._box_body_id < 0 or box_jid < 0:
            raise ValueError("MJCF 中缺少 base_link / blue_box / blue_box_freejoint")
        self._box_qpos_adr = int(self.model.jnt_qposadr[box_jid])
        self._box_dof_adr = int(self.model.jnt_dofadr[box_jid])
        self._bin_bodies = {s.rack: self.model.body(body_name(i)).id for i, s in enumerate(self.bins)}

        self._left_ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.left_ee_site_name)
        self._right_ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.right_ee_site_name)
        if self._left_ee_site_id < 0 or self._right_ee_site_id < 0:
            raise ValueError("MJCF 中缺少 ee_left / ee_right site")

        lidar_cfg = self.scene_config.get("head_lidar", {})
        lidar_site_name = str(lidar_cfg.get("site_name", "head_lidar_site"))
        self._head_lidar_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, lidar_site_name)
        hfov_deg = float(lidar_cfg.get("hfov_deg", 360.0))
        vfov_deg = lidar_cfg.get("vfov_deg", [-52.0, 7.0])
        num_az = max(16, int(lidar_cfg.get("num_azimuth", 144)))
        num_rings = max(2, int(lidar_cfg.get("num_rings", 12)))
        self._lidar_min_range_m = float(lidar_cfg.get("min_range_m", 0.10))
        self._lidar_max_range_m = float(lidar_cfg.get("max_range_m", 40.0))
        self._lidar_noise_std_m = float(lidar_cfg.get("range_noise_std_m", 0.008))
        az = np.linspace(0.0, math.radians(hfov_deg), num_az, endpoint=(hfov_deg < 359.9))
        el = np.radians(np.linspace(float(vfov_deg[0]), float(vfov_deg[1]), num_rings))
        aa, ee = np.meshgrid(az, el)
        self._lidar_dirs_local = np.stack(
            [np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)],
            axis=-1,
        ).reshape(-1, 3).astype(np.float64)

        self._palm_geom_ids = set()
        for gn in self.left_palm_geoms + self.right_palm_geoms:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gn)
            if gid >= 0:
                self._palm_geom_ids.add(int(gid))

        self._obstacle_geom_ids = set()
        for gn in self.obstacle_geoms:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gn)
            if gid >= 0:
                self._obstacle_geom_ids.add(int(gid))

        self._loaded = True
        self._apply_nominal_robot_pose()
        mujoco.mj_forward(self.model, self.data)
        self._init_box_z_m = float(self.data.xpos[self._box_body_id][2])
        self.sim_time_s = 0.0
        self._time_offset_s = 0.0
        self.reset_corridor_collision_stats()
        self._corridor_collision_tracking_enabled = True

    def close(self) -> None:
        """释放已打开的 MuJoCo 离屏渲染器资源。"""
        for renderer in self._renderers.values():
            try:
                renderer.close()
            except Exception:
                pass
        self._renderers.clear()

    def _get_renderer(self, width: int, height: int, tag: str = "cam") -> mujoco.Renderer:
        model, _ = self._require_loaded()
        key = (str(tag), int(width), int(height))
        if key not in self._renderers:
            # 离屏渲染禁用 MSAA，消除跨平台 WGL/EGL 多重采样 resolve 带来的 ±1 LSB 非确定性与深度边缘错位
            prev_offsamples = int(model.vis.quality.offsamples)
            model.vis.quality.offsamples = 0
            try:
                renderer = mujoco.Renderer(model, height=height, width=width)
            finally:
                model.vis.quality.offsamples = prev_offsamples
            self._renderers[key] = renderer
        return self._renderers[key]

    def _apply_nominal_robot_pose(self, home_override: Optional[Sequence[float]] = None) -> None:
        model, data = self._require_loaded()
        ws_cfg = self.scene_config.get("robot_workspace", {})
        home = [float(v) for v in (home_override if home_override is not None else ws_cfg.get("home_pose", [0.0, 0.0, 0.0]))]

        if self.is_freebase:
            data.qpos[self._base_free_qpos_adr : self._base_free_qpos_adr + 7] = [
                home[0],
                home[1],
                0.870,
                math.cos(0.5 * home[2]),
                0.0,
                0.0,
                math.sin(0.5 * home[2]),
            ]
            for adr, val in zip(self._left_leg_qpos_adrs, AMP_DEFAULT_JOINT_POS[0:6]):
                data.qpos[adr] = float(val)
            for adr, val in zip(self._right_leg_qpos_adrs, AMP_DEFAULT_JOINT_POS[6:12]):
                data.qpos[adr] = float(val)
            for adr, val in zip(self._left_qpos_adrs, self.arm_init_q_left):
                data.qpos[adr] = float(val)
            for adr, val in zip(self._right_qpos_adrs, self.arm_init_q_right):
                data.qpos[adr] = float(val)
            for adr in self._head_qpos_adrs:
                data.qpos[adr] = 0.0
            data.ctrl[:] = 0.0
            if self.amp_ctrl is not None:
                self.amp_ctrl.reset()
            self.squat_ctrl.reset()
            self._was_squat_active = False
        else:
            for adr, aid, val in zip(self._base_qpos_adrs, self._base_act_ids, home):
                data.qpos[adr] = val
                data.ctrl[aid] = val

            for adr, aid, val in zip(self._left_qpos_adrs, self._left_act_ids, self.arm_init_q_left):
                data.qpos[adr] = float(val)
                data.ctrl[aid] = float(val)

            for adr, aid, val in zip(self._right_qpos_adrs, self._right_act_ids, self.arm_init_q_right):
                data.qpos[adr] = float(val)
                data.ctrl[aid] = float(val)

            for adr, aid in zip(self._head_qpos_adrs, self._head_act_ids):
                data.qpos[adr] = 0.0
                data.ctrl[aid] = 0.0

            for adr, aid, val in zip(self._left_leg_qpos_adrs, self._left_leg_act_ids, self._leg_init_q_left):
                data.qpos[adr] = float(val)
                data.ctrl[aid] = float(val)

            for adr, aid, val in zip(self._right_leg_qpos_adrs, self._right_leg_act_ids, self._leg_init_q_right):
                data.qpos[adr] = float(val)
                data.ctrl[aid] = float(val)

        # 默认关闭门控 weld 辅助约束
        eq_name = str(self.control_config.get("control", {}).get("weld_eq_name", "box_grasp_weld"))
        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        if eq_id >= 0:
            data.eq_active[eq_id] = 0

    @property
    def box_size_m(self) -> tuple[float, float, float]:
        """真实箱体尺寸仅用于场景布置和离线误差核验，不传给规划器。"""
        if self.bins:
            return next(b.size_m for b in self.bins if b.rack == self.active_rack_id)
        return self._box_size or tuple(self.scene_config.get("blue_box", {}).get("size_m", [.34, .24, .18]))

    def select_bin(self, rack_id: str) -> None:
        """视觉选架后绑定物理接触反馈和评测对象。保持所有刚体的实际状态不变。"""
        if not self.bins:
            return
        model, _ = self._require_loaded()
        if rack_id not in self._bin_bodies:
            raise ValueError(f"无法绑定架位 {rack_id} 的物理接触")
        spec = next(b for b in self.bins if b.rack == rack_id)
        self.active_rack_id = rack_id
        self.active_box_color = spec.color
        self.active_shelf_level = spec.shelf_level
        self.active_shelf_height_m = spec.shelf_height(self.scene_config)
        bid = self._bin_bodies[rack_id]
        self._box_body_id = bid
        self.box_body_name = model.body(bid).name
        jid = model.body_jntadr[bid]
        self.box_joint_name = model.joint(jid).name
        self._box_qpos_adr = int(model.jnt_qposadr[jid])
        self._box_dof_adr = int(model.jnt_dofadr[jid])
        self.box_geoms = tuple(model.geom(gid).name for gid in np.flatnonzero(
            (model.geom_bodyid == bid) & (model.geom_contype != 0)
        ))
        if rack_id in self._initial_bins:
            self.initial_box_pose = self._initial_bins[rack_id].copy()
            self._init_box_z_m = self.initial_box_pose[2]

    def _bin_pose_for_eval(self, rack_id: str) -> list[float]:
        _, data = self._require_loaded()
        bid = self._bin_bodies[rack_id]
        rotation = data.xmat[bid].reshape(3, 3)
        return [*data.xpos[bid].tolist(), math.atan2(rotation[1, 0], rotation[0, 0])]

    def stock_for_eval(self) -> list[dict]:
        """离线核验全部箱体，包含任务过程中未搬箱体的最大位移。"""
        return [
            dict(**asdict(spec), initial=self._initial_bins[spec.rack].copy(),
                 final=self._bin_pose_for_eval(spec.rack),
                 max_motion_mm=round(self._bin_motion[spec.rack] * 1000., 3))
            for spec in self.bins
        ]

    def set_box_color(self, color_name: str) -> str:
        """动态切换料格周转箱颜色（支持 red / blue / green），保留把手与白色标签配色。"""
        self.active_box_color = self._paint_bin(self._box_body_id, color_name)
        return self.active_box_color

    def _paint_bin(self, body_id: int, color_name: str) -> str:
        model, _ = self._require_loaded()
        cname = str(color_name).strip().lower()
        if cname not in BOX_COLOR_PALETTE:
            raise ValueError(f"不支持的料箱颜色: {color_name}，可选 {sorted(BOX_COLOR_PALETTE)}")
        pal = BOX_COLOR_PALETTE[cname]
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) != body_id:
                continue
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if "handle" in gname or "label" in gname:
                continue
            if "liner" in gname:
                model.geom_rgba[gid] = pal["liner"]
            elif "rib" in gname:
                model.geom_rgba[gid] = pal["rib"]
            else:
                model.geom_rgba[gid] = pal["main"]
        return cname

    def _park_all_obstacles(self) -> None:
        """将全部随机避障 mocap 障碍物收至地下 z=-10 m（关闭状态不干扰场景）。"""
        model, data = self._require_loaded()
        pool = list(self.scene_config.get("obstacles", {}).get("pool", []))
        for idx, item in enumerate(pool):
            bname = str(item["body"])
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                continue
            mid = int(model.body_mocapid[bid])
            if mid >= 0:
                data.mocap_pos[mid] = [float(idx) * 2.0, 0.0, -10.0]
                data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]
        self.active_obstacles = []

    def _place_random_obstacles(
        self,
        rng: np.random.Generator,
        num_obstacles: int,
        robot_xy: Tuple[float, float],
        pick_racks: Sequence[Dict[str, Any]],
        goal_stations: Sequence[Dict[str, Any]],
        active_rack_xy: Tuple[float, float],
    ) -> list[Dict[str, Any]]:
        """在东西开阔通道中无碰撞随机摆放指定数量的障碍物（堆叠纸箱与静止轮式机器人）。"""
        model, data = self._require_loaded()
        self._park_all_obstacles()
        obs_cfg = self.scene_config.get("obstacles", {})
        pool = list(obs_cfg.get("pool", []))
        zones = list(obs_cfg.get("zones", []))
        if num_obstacles <= 0 or not pool or not zones:
            return []

        count = min(int(num_obstacles), len(pool))
        order = rng.permutation(len(pool))[:count]
        placed: list[Dict[str, Any]] = []

        rx_a, ry_a = float(active_rack_xy[0]), float(active_rack_xy[1])
        hx, hy = float(robot_xy[0]), float(robot_xy[1])

        def _point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
            abx, aby = bx - ax, by - ay
            denom = abx * abx + aby * aby
            if denom < 1e-9:
                return math.hypot(px - ax, py - ay)
            t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
            return math.hypot(px - (ax + t * abx), py - (ay + t * aby))

        for pool_idx in order:
            spec = pool[int(pool_idx)]
            bname = str(spec["body"])
            rad = float(spec.get("radius_m", 0.45))
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid < 0:
                continue
            mid = int(model.body_mocapid[bid])
            if mid < 0:
                continue

            found = None
            for _ in range(120):
                z = zones[int(rng.integers(0, len(zones)))]
                ox = float(rng.uniform(float(z["x_range"][0]), float(z["x_range"][1])))
                oy = float(rng.uniform(float(z["y_range"][0]), float(z["y_range"][1])))
                if math.hypot(ox - hx, oy - hy) < 1.05:
                    continue
                if math.hypot(hx - rx_a, hy - ry_a) < 2.2:
                    if _point_to_seg_dist(ox, oy, hx, hy, rx_a, ry_a) < (rad + 0.35):
                        continue
                if any(
                    abs(ox - float(r["position_world"][0])) < (0.78 + rad)
                    and abs(oy - float(r["position_world"][1])) < (0.60 + rad)
                    for r in pick_racks
                ):
                    continue
                if any(
                    math.hypot(ox - float(g["position_world"][0]), oy - float(g["position_world"][1])) < (0.95 + rad)
                    for g in goal_stations
                ):
                    continue
                if any(
                    math.hypot(ox - float(p["pos"][0]), oy - float(p["pos"][1])) < max(1.15, rad + float(p["radius_m"]) + 0.35)
                    for p in placed
                ):
                    continue
                found = (ox, oy)
                break

            if found is not None:
                ox, oy = found
                oyaw = float(rng.uniform(-math.pi, math.pi))
                data.mocap_pos[mid] = [ox, oy, 0.0]
                data.mocap_quat[mid] = [math.cos(0.5 * oyaw), 0.0, 0.0, math.sin(0.5 * oyaw)]
                placed.append(
                    {
                        "body": bname,
                        "kind": str(spec.get("kind", "obstacle")),
                        "pos": [round(ox, 4), round(oy, 4), 0.0],
                        "yaw_rad": round(oyaw, 4),
                        "radius_m": rad,
                        "z_max": round(float(self._workshop_obs_z_max.get(bname, 0.96)), 4),
                    }
                )

        self.active_obstacles = placed
        return placed

    def _box_pose_is_safe(
        self,
        bx: float,
        by: float,
        yaw_rad: float,
        rack_xy: Optional[Tuple[float, float]] = None,
    ) -> bool:
        """检查扰动后的箱体完全支撑于目标料架顶面且与四根立柱保持净空。"""
        rack_cfg = self.scene_config.get("rack", {})
        default_rx, default_ry = [float(v) for v in rack_cfg.get("position_world", [1.20, 0.0, 0.0])[:2]]
        rx, ry = (float(rack_xy[0]), float(rack_xy[1])) if rack_xy is not None else (default_rx, default_ry)
        front_x = float(rack_cfg.get("front_edge_x_m", 1.00))
        half_x = abs(default_rx - front_x)
        half_y = float(rack_cfg.get("half_width_y_m", 0.50))
        pillar_margin = float(rack_cfg.get("pillar_margin_m", 0.08))

        if self._box_size is not None and self.active_shelf_level == "high":
            half_x = min(half_x, .185)
        box_size = self.box_size_m
        hx = 0.5 * float(box_size[1])
        hy = 0.5 * float(box_size[0])
        c, s = abs(math.cos(yaw_rad)), abs(math.sin(yaw_rad))
        proj_hx = hx * c + hy * s
        proj_hy = hx * s + hy * c

        if (bx - proj_hx) < (rx - half_x + 0.01) or (bx + proj_hx) > (rx + half_x - 0.01):
            return False
        if (by - proj_hy) < (ry - half_y + pillar_margin) or (by + proj_hy) > (ry + half_y - pillar_margin):
            return False
        return True

    def _get_shelf_levels(self) -> list[Dict[str, Any]]:
        rack_cfg = self.scene_config.get("rack", {})
        levels = list(rack_cfg.get("shelf_levels", []))
        if levels:
            return [dict(item) for item in levels]
        default_h = float(rack_cfg.get("pick_shelf_height_m", 0.82))
        return [{"id": "mid", "label": "L2", "height_m": default_h, "requires_squat": False, "squat_depth_m": 0.0}]

    @staticmethod
    def _match_shelf_level(levels: Sequence[Dict[str, Any]], spec: str) -> Optional[Dict[str, Any]]:
        key = str(spec).strip().lower()
        alias_map = {"1": "low", "l1": "low", "lower": "low", "bottom": "low",
                     "2": "mid", "l2": "mid", "middle": "mid", "center": "mid",
                     "3": "high", "l3": "high", "upper": "high", "top": "high"}
        canon = alias_map.get(key, key)
        for item in levels:
            if str(item.get("id", "")).lower() == canon or str(item.get("label", "")).lower() == key:
                return dict(item)
        return None

    def reset(
        self,
        seed: int,
        run_set: str = "dev",
        fixed_baseline: bool = False,
        custom_offset: Optional[Tuple[float, float, float]] = None,
        allow_unsafe_custom: bool = False,
        rack_id: Optional[str] = None,
        shelf_level: Optional[str] = None,
        box_color: Optional[str] = None,
        start_id: Optional[str] = None,
        goal_id: Optional[str] = None,
        randomize_rack: Optional[bool] = None,
        randomize_level: Optional[bool] = None,
        randomize_color: Optional[bool] = None,
        randomize_start: bool = False,
        randomize_goal: bool = False,
        num_obstacles: Optional[int] = None,
    ) -> Dict[str, Any]:
        """按随机种子或指定参数复位场景：支持 4 联货架 × 上中下三层随机料箱、红/蓝/绿随机颜色、自由空间随机起点、多终点与随机避障障碍物。"""
        model, data = self._require_loaded()
        self._corridor_collision_tracking_enabled = False
        mujoco.mj_resetData(model, data)
        self.hide_corridor_obstacle()

        rng = np.random.default_rng(int(seed))
        if self.bins:
            if any(v is not None for v in (rack_id, shelf_level, box_color, custom_offset)):
                raise ValueError("请勿同时提供料箱清单和单箱布置信息")
            self._initial_bins.clear()
            self.select_bin(self.bins[0].rack)
            rack_id, shelf_level, box_color = self.active_rack_id, self.active_shelf_level, self.active_box_color
        rack_cfg = self.scene_config.get("rack", {})
        pick_racks = list(self.scene_config.get("pick_racks", []))
        if not pick_racks:
            pick_racks = [{"id": "R-01", "position_world": list(rack_cfg.get("position_world", [1.20, 0.0, 0.0]))}]

        start_poses = list(self.scene_config.get("start_poses", []))
        if not start_poses:
            ws_home = list(self.scene_config.get("robot_workspace", {}).get("home_pose", [0.0, 0.0, 0.0]))
            start_poses = [{"id": "S-01", "pose": ws_home}]
        start_zones = list(self.scene_config.get("start_zones", []))

        goal_stations = list(self.scene_config.get("goal_stations", []))
        if not goal_stations:
            wb_cfg = self.scene_config.get("workbench", {})
            goal_stations = [
                {
                    "id": "ST-01",
                    "position_world": list(wb_cfg.get("position_world", [-1.60, -3.80, 0.0])),
                    "facing_yaw_rad": float(wb_cfg.get("facing_yaw_rad", -0.5 * math.pi)),
                    "surface_height_m": float(wb_cfg.get("surface_height_m", 0.80)),
                    "target_zone_size_m": list(wb_cfg.get("target_zone_size_m", [0.46, 0.36])),
                }
            ]

        box_cfg = self.scene_config.get("blue_box", {})
        default_color = str(box_cfg.get("default_color", "blue")).lower()
        random_colors = [str(c).lower() for c in box_cfg.get("random_colors", ["red", "blue", "green"])]

        # 1. 选择初始起点（randomize_start=True 时在东西通道自由连续采样）
        if start_id is not None:
            sel_start = next((s for s in start_poses if str(s["id"]).upper() == str(start_id).upper()), None)
            if sel_start is None:
                raise ValueError(f"未找到指定起点 ID: {start_id}")
            self.active_start_id = str(sel_start["id"])
            selected_home = [float(v) for v in sel_start["pose"]]
        elif (not fixed_baseline) and randomize_start and start_zones:
            sz = start_zones[int(rng.integers(0, len(start_zones)))]
            sx = float(rng.uniform(float(sz["x_range"][0]), float(sz["x_range"][1])))
            sy = float(rng.uniform(float(sz["y_range"][0]), float(sz["y_range"][1])))
            syaw = float(rng.uniform(-math.pi, math.pi))
            self.active_start_id = f"free_{sz.get('name', 'aisle')}"
            selected_home = [sx, sy, syaw]
        elif (not fixed_baseline) and randomize_start:
            sel_start = start_poses[int(rng.integers(0, len(start_poses)))]
            self.active_start_id = str(sel_start["id"])
            selected_home = [float(v) for v in sel_start["pose"]]
        else:
            sel_start = start_poses[0]
            self.active_start_id = str(sel_start["id"])
            selected_home = [float(v) for v in sel_start["pose"]]
        self._apply_nominal_robot_pose(home_override=selected_home)

        # 2. 选择终点工位
        if goal_id is not None:
            sel_goal = next((g for g in goal_stations if str(g["id"]).upper() == str(goal_id).upper()), None)
            if sel_goal is None:
                raise ValueError(f"未找到指定终点 ID: {goal_id}")
        elif (not fixed_baseline) and randomize_goal:
            sel_goal = goal_stations[int(rng.integers(0, len(goal_stations)))]
        else:
            sel_goal = goal_stations[0]
        self.active_goal_id = str(sel_goal["id"])

        # 3. 选择料箱所在货架
        do_rand_rack = (not fixed_baseline and custom_offset is None) if randomize_rack is None else bool(randomize_rack)
        if rack_id is not None:
            sel_rack = next((r for r in pick_racks if str(r["id"]).upper() == str(rack_id).upper()), None)
            if sel_rack is None:
                raise ValueError(f"未找到指定货架 ID: {rack_id}")
        elif do_rand_rack and len(pick_racks) > 1:
            sel_rack = pick_racks[int(rng.integers(0, len(pick_racks)))]
        else:
            sel_rack = pick_racks[0]
        self.active_rack_id = str(sel_rack["id"])
        rx, ry = [float(v) for v in sel_rack["position_world"][:2]]

        # 3b. 选择料箱所在货架层（low=L1 / mid=L2 / high=L3）；使用独立子流避免扰动原有障碍物/行人随机种子序列
        shelf_levels = self._get_shelf_levels()
        default_level_id = str(rack_cfg.get("default_shelf_level", "mid")).lower()
        do_rand_level = (not fixed_baseline and custom_offset is None) if randomize_level is None else bool(randomize_level)
        if shelf_level is not None:
            sel_level = self._match_shelf_level(shelf_levels, shelf_level)
            if sel_level is None:
                raise ValueError(f"未找到指定货架层: {shelf_level}，可选 {[lv.get('id') for lv in shelf_levels]}")
        elif do_rand_level and len(shelf_levels) > 1:
            rng_level = np.random.default_rng(int(seed) + 10007)
            sel_level = dict(shelf_levels[int(rng_level.integers(0, len(shelf_levels)))])
        else:
            sel_level = self._match_shelf_level(shelf_levels, default_level_id) or dict(shelf_levels[0])
        self.active_shelf_level = str(sel_level.get("id", "mid")).lower()
        self.active_shelf_height_m = float(sel_level.get("height_m", rack_cfg.get("pick_shelf_height_m", 0.82)))

        # 4. 选择料箱颜色
        do_rand_color = (not fixed_baseline and custom_offset is None) if randomize_color is None else bool(randomize_color)
        if box_color is not None:
            chosen_color = str(box_color).lower()
        elif do_rand_color and random_colors:
            chosen_color = random_colors[int(rng.integers(0, len(random_colors)))]
        else:
            chosen_color = default_color
        self.set_box_color(chosen_color)

        # 5. 随机摆放通道避障障碍物（堆叠纸箱 + 静止轮式机器人）
        obs_cfg = self.scene_config.get("obstacles", {})
        if num_obstacles is not None:
            n_obs = int(num_obstacles)
        elif (not fixed_baseline) and (custom_offset is None) and obs_cfg.get("pool"):
            lo_hi = obs_cfg.get("default_random_count_range", [2, 4])
            n_obs = int(rng.integers(int(lo_hi[0]), int(lo_hi[1]) + 1))
        else:
            n_obs = 0
        placed_obstacles = self._place_random_obstacles(
            rng=rng,
            num_obstacles=n_obs,
            robot_xy=(selected_home[0], selected_home[1]),
            pick_racks=pick_racks,
            goal_stations=goal_stations,
            active_rack_xy=(rx, ry),
        )

        shelf_h = float(self.active_shelf_height_m)
        box_h = float(self.box_size_m[2])
        nom_z = shelf_h + 0.5 * box_h

        pert_cfg = self.scene_config.get("perturbation_bounds", {})
        dx_bounds = [float(v) for v in pert_cfg.get("dx_m", [-0.06, 0.06])]
        dy_bounds = [float(v) for v in pert_cfg.get("dy_m", [-0.12, 0.12])]
        dyaw_bounds_deg = [float(v) for v in pert_cfg.get("dyaw_deg", [-20.0, 20.0])]
        if self.active_shelf_level == "low":
            # 下层受中层隔板高度与深蹲臂展约束，将随机扰动限定在双臂深蹲稳定可达包络内
            dx_bounds = [max(dx_bounds[0], -0.020), min(dx_bounds[1], 0.008)]
            dy_bounds = [max(dy_bounds[0], -0.045), min(dy_bounds[1], 0.045)]
            dyaw_bounds_deg = [max(dyaw_bounds_deg[0], -6.0), min(dyaw_bounds_deg[1], 6.0)]
        elif self.active_shelf_level == "high":
            # 上层受肩高上举可达包络与立柱净空约束，适度收紧偏航与横偏边界
            dx_bounds = [max(dx_bounds[0], -0.025), min(dx_bounds[1], 0.025)]
            dy_bounds = [max(dy_bounds[0], -0.075), min(dy_bounds[1], 0.075)]
            dyaw_bounds_deg = [max(dyaw_bounds_deg[0], -12.0), min(dyaw_bounds_deg[1], 12.0)]

        self._lidar_rng = np.random.default_rng(int(seed) + 7919)
        resample_count = 0
        if self.bins:
            # 编译前已校验所有尺寸、偏置及支撑边界。
            dx, dy, angle = self.bins[0].offset
            dyaw_rad = math.radians(angle)
            pose_is_safe = True
        elif fixed_baseline:
            dx, dy, dyaw_rad = 0.0, 0.0, 0.0
            pose_is_safe = True
        elif custom_offset is not None:
            dx = float(custom_offset[0])
            dy = float(custom_offset[1])
            dyaw_deg = float(custom_offset[2])
            dyaw_rad = math.radians(dyaw_deg)
            pose_is_safe = self._box_pose_is_safe(rx + dx, ry + dy, dyaw_rad, rack_xy=(rx, ry))
            if not pose_is_safe and not allow_unsafe_custom:
                raise ValueError(f"自定义箱体扰动超出料架安全边界: dx={dx}, dy={dy}, dyaw_deg={dyaw_deg}")
        else:
            while True:
                dx = float(rng.uniform(dx_bounds[0], dx_bounds[1]))
                dy = float(rng.uniform(dy_bounds[0], dy_bounds[1]))
                dyaw_rad = math.radians(float(rng.uniform(dyaw_bounds_deg[0], dyaw_bounds_deg[1])))
                if self._box_pose_is_safe(rx + dx, ry + dy, dyaw_rad, rack_xy=(rx, ry)):
                    break
                resample_count += 1
                if resample_count >= 50:
                    dx = max(-0.03, min(0.03, dx))
                    dy = max(-0.10, min(0.10, dy))
                    break
            pose_is_safe = self._box_pose_is_safe(rx + dx, ry + dy, dyaw_rad, rack_xy=(rx, ry))

        if self._box_size is not None and not pose_is_safe and not allow_unsafe_custom:
            raise ValueError("指定尺寸的箱体在当前扰动范围内没有安全放置位置")
        bx = rx + dx
        by = ry + dy
        data.qpos[self._box_qpos_adr : self._box_qpos_adr + 7] = [
            bx,
            by,
            nom_z,
            math.cos(0.5 * dyaw_rad),
            0.0,
            0.0,
            math.sin(0.5 * dyaw_rad),
        ]
        for spec in self.bins:
            self._paint_bin(self._bin_bodies[spec.rack], spec.color)
        data.qvel[:] = 0.0
        self.hide_pedestrian()
        mujoco.mj_forward(model, data)

        # 前向步进直至箱体和机器人静置稳定
        settled = False
        for step_i in range(250):
            if self.is_freebase and self.amp_ctrl is not None:
                self._apply_freebase_500hz_step(0.0, 0.0, 0.0, 1.0, (0.0, 0.0), None)
            else:
                mujoco.mj_step(model, data)
            if step_i >= 40 and not self.is_freebase:
                lin_v = float(np.linalg.norm(data.qvel[self._box_dof_adr : self._box_dof_adr + 3]))
                ang_v = float(np.linalg.norm(data.qvel[self._box_dof_adr + 3 : self._box_dof_adr + 6]))
                if lin_v < 0.005 and ang_v < 0.02:
                    settled = True
                    break
        if self.is_freebase:
            lin_v = float(np.linalg.norm(data.qvel[self._box_dof_adr : self._box_dof_adr + 3]))
            ang_v = float(np.linalg.norm(data.qvel[self._box_dof_adr + 3 : self._box_dof_adr + 6]))
            settled = (lin_v < 0.01 and ang_v < 0.04)

        self._time_offset_s = float(data.time)
        self.sim_time_s = 0.0
        self._initial_bins = {r: self._bin_pose_for_eval(r) for r in self._bin_bodies}
        self._bin_motion = {r: 0. for r in self._bin_bodies}
        self._init_box_z_m = float(data.xpos[self._box_body_id][2])
        self.reset_corridor_collision_stats()
        self._corridor_collision_tracking_enabled = True
        gt = self.get_ground_truth_for_eval()
        self.initial_box_pose = gt["box_pose_list"].copy()
        approach_side = "east" if selected_home[0] > rx else "west"

        return {
            "seed": int(seed),
            "run_set": str(run_set),
            "fixed_baseline": bool(fixed_baseline),
            "custom_offset": (
                [float(custom_offset[0]), float(custom_offset[1]), float(custom_offset[2])]
                if custom_offset is not None
                else None
            ),
            "pose_is_safe": bool(pose_is_safe),
            "init_box_pose": gt["box_pose_list"],
            "home_pose": self.get_robot_state()["base_pose"],
            "active_rack_id": self.active_rack_id,
            "active_rack_pos": [rx, ry, 0.0],
            "active_shelf_level": self.active_shelf_level,
            "active_shelf_height_m": self.active_shelf_height_m,
            "active_box_color": self.active_box_color,
            "active_start_id": self.active_start_id,
            "active_goal_id": self.active_goal_id,
            "active_goal_station": dict(sel_goal),
            "active_approach_side": approach_side,
            "active_obstacles": placed_obstacles,
            "resample_count": resample_count,
            "settled": settled,
        }

    def set_base_ctrl(self, x: float, y: float, yaw: float) -> None:
        """仅更新 3-DOF 平面底座执行器，严禁改写双臂与头部控制量。"""
        _, data = self._require_loaded()
        for aid, val in zip(self._base_act_ids, (x, y, yaw)):
            data.ctrl[aid] = float(val)

    def set_arm_ctrl(self, q_left: Sequence[float], q_right: Sequence[float]) -> None:
        """仅更新左右 7-DOF 手臂执行器。"""
        _, data = self._require_loaded()
        if len(q_left) != len(self._left_act_ids) or len(q_right) != len(self._right_act_ids):
            raise ValueError("左右臂控制角维度与配置执行器数不一致")
        for aid, val in zip(self._left_act_ids, q_left):
            data.ctrl[aid] = float(val)
        for aid, val in zip(self._right_act_ids, q_right):
            data.ctrl[aid] = float(val)

    def set_head_ctrl(self, yaw: float = 0.0, pitch: float = 0.0) -> None:
        """更新头部偏航与俯仰伺服目标。"""
        _, data = self._require_loaded()
        data.ctrl[self._head_act_ids[0]] = float(yaw)
        data.ctrl[self._head_act_ids[1]] = float(pitch)

    def set_leg_ctrl(self, q_left_leg: Sequence[float], q_right_leg: Sequence[float]) -> None:
        """仅更新左右 6-DOF 下肢执行器（共 12-DOF），严禁改写底座、双臂与头部。"""
        _, data = self._require_loaded()
        if len(q_left_leg) != len(self._left_leg_act_ids) or len(q_right_leg) != len(self._right_leg_act_ids):
            raise ValueError("左右腿控制角维度与配置执行器数不一致")
        for aid, val in zip(self._left_leg_act_ids, q_left_leg):
            data.ctrl[aid] = float(val)
        for aid, val in zip(self._right_leg_act_ids, q_right_leg):
            data.ctrl[aid] = float(val)

    def _apply_freebase_500hz_step(
        self,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        cmd_stance: float,
        head_target: Sequence[float],
        external_arm_q_14: Optional[np.ndarray],
        squat_depth_m: Optional[float] = None,
        extra_load_mass_kg: float = 0.0,
        com_fwd_bias_m: float = 0.0,
    ) -> None:
        model, data = self._require_loaded()
        assert self.amp_ctrl is not None
        R_wb = data.xmat[self._base_body_id].reshape(3, 3)
        ang_vel = data.qvel[self._base_free_dof_adr + 3 : self._base_free_dof_adr + 6]
        q26_idx = self._left_leg_qpos_adrs + self._right_leg_qpos_adrs + self._left_qpos_adrs + self._right_qpos_adrs
        d26_idx = self._left_leg_dof_adrs + self._right_leg_dof_adrs + self._left_arm_dof_adrs + self._right_arm_dof_adrs
        q_26 = np.array([data.qpos[a] for a in q26_idx], dtype=np.float64)
        qd_26 = np.array([data.qvel[a] for a in d26_idx], dtype=np.float64)
        qh = np.array([data.qpos[a] for a in self._head_qpos_adrs], dtype=np.float64)
        dqh = np.array([data.qvel[a] for a in self._head_dof_adrs], dtype=np.float64)
        arm_gcomp_14: Optional[np.ndarray] = None
        if external_arm_q_14 is not None:
            arm_dof_idx = self._left_arm_dof_adrs + self._right_arm_dof_adrs
            arm_gcomp_14 = np.array([data.qfrc_bias[a] for a in arm_dof_idx], dtype=np.float64)

        if squat_depth_m is not None:
            tau_leg = self.squat_ctrl.compute_leg_torques_500hz(
                model=model,
                data=data,
                squat_depth_m=float(squat_depth_m),
                base_body_id=self._base_body_id,
                base_free_dof_adr=self._base_free_dof_adr,
                left_foot_site_id=self._left_foot_site_id,
                right_foot_site_id=self._right_foot_site_id,
                left_leg_qpos_adrs=self._left_leg_qpos_adrs,
                right_leg_qpos_adrs=self._right_leg_qpos_adrs,
                left_leg_dof_adrs=self._left_leg_dof_adrs,
                right_leg_dof_adrs=self._right_leg_dof_adrs,
                extra_load_mass_kg=float(extra_load_mass_kg),
                com_fwd_bias_m=float(com_fwd_bias_m),
            )
            if external_arm_q_14 is not None:
                q_arm_ref = np.asarray(external_arm_q_14, dtype=np.float64).reshape(14)
                tau_arm = EXTERNAL_ARM_KP * (q_arm_ref - q_26[12:26]) - EXTERNAL_ARM_KD * qd_26[12:26]
                if arm_gcomp_14 is not None:
                    tau_arm = tau_arm + arm_gcomp_14
            else:
                tau_arm = np.zeros(14, dtype=np.float64)
            tau_26 = np.clip(np.concatenate([tau_leg, tau_arm]), -AMP_TORQUE_LIMITS, AMP_TORQUE_LIMITS)
            tau_head = np.clip(
                HEAD_KP * (np.asarray(head_target, dtype=np.float64).reshape(2) - qh) - HEAD_KD * dqh,
                -HEAD_TORQUE_LIMITS,
                HEAD_TORQUE_LIMITS,
            )
            tau = np.concatenate([tau_26, tau_head])
            self._was_squat_active = True
        else:
            if self._was_squat_active:
                self.squat_ctrl.reset()
                self.amp_ctrl.reset()
                self._was_squat_active = False
            tau = self.amp_ctrl.step_500hz_torques(
                body_ang_vel=ang_vel,
                R_world_base=R_wb,
                cmd_vx=cmd_vx,
                cmd_vy=cmd_vy,
                cmd_wz=cmd_wz,
                cmd_stance=cmd_stance,
                q_26=q_26,
                qd_26=qd_26,
                q_head_2=qh,
                qd_head_2=dqh,
                head_target_2=np.asarray(head_target, dtype=np.float64),
                external_arm_q_14=external_arm_q_14,
                arm_gravity_comp_14=arm_gcomp_14,
            )
        act_ids = (
            self._left_leg_act_ids
            + self._right_leg_act_ids
            + self._left_act_ids
            + self._right_act_ids
            + self._head_act_ids
        )
        for aid, val in zip(act_ids, tau):
            data.ctrl[aid] = float(val)
        mujoco.mj_step(model, data)
        self._record_corridor_substep_contacts()
        self._record_arm_rack_substep_contacts()

    def step_freebase_control(
        self,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        cmd_stance: float,
        head_target: Sequence[float] = (0.0, 0.0),
        external_arm_q_14: Optional[np.ndarray] = None,
        n_substeps: Optional[int] = None,
        squat_depth_m: Optional[float] = None,
        extra_load_mass_kg: float = 0.0,
        com_fwd_bias_m: float = 0.0,
    ) -> float:
        """在 freebase_amp_rl 模式下以 500 Hz 物理步推进并同步运行 50 Hz ONNX 步态推理（支持下蹲平衡接管）。"""
        if not self.is_freebase or self.amp_ctrl is None:
            raise RuntimeError("当前加载的场景不是 freebase 自由浮动物理模式")
        self._corridor_collision_this_step = False
        self._workshop_collision_this_step = False
        steps = self.n_substeps if n_substeps is None else int(n_substeps)
        for _ in range(steps):
            self._apply_freebase_500hz_step(
                cmd_vx,
                cmd_vy,
                cmd_wz,
                cmd_stance,
                head_target,
                external_arm_q_14,
                squat_depth_m=squat_depth_m,
                extra_load_mass_kg=extra_load_mass_kg,
                com_fwd_bias_m=com_fwd_bias_m,
            )
        _, data = self._require_loaded()
        self.sim_time_s = float(data.time) - self._time_offset_s
        return self.sim_time_s

    def _compute_foot_ground_force_n(self) -> float:
        model, data = self._require_loaded()
        if self._floor_geom_id < 0:
            return 0.0
        fbuf = np.zeros(6, dtype=np.float64)
        total = 0.0
        for i in range(int(data.ncon)):
            c = data.contact[i]
            if int(c.geom1) == self._floor_geom_id or int(c.geom2) == self._floor_geom_id:
                mujoco.mj_contactForce(model, data, i, fbuf)
                total += abs(float(fbuf[0]))
        return total

    def set_corridor_obstacle_pose(self, x: float, y: float, z: float = 0.0) -> None:
        """移动可选走廊避障演示障碍体（mocap body）到指定世界坐标。"""
        _, data = self._require_loaded()
        if self._corridor_obs_mocap_id >= 0:
            data.mocap_pos[self._corridor_obs_mocap_id] = [float(x), float(y), float(z)]
            data.mocap_quat[self._corridor_obs_mocap_id] = [1.0, 0.0, 0.0, 0.0]

    def hide_corridor_obstacle(self) -> None:
        """将可选走廊障碍体移至地下远端，保持默认无障碍基准 100% 不变。"""
        if self.model is not None and self.data is not None and getattr(self, "_corridor_obs_mocap_id", -1) >= 0:
            self.data.mocap_pos[self._corridor_obs_mocap_id] = [10.0, 10.0, -5.0]
            self.data.mocap_quat[self._corridor_obs_mocap_id] = [1.0, 0.0, 0.0, 0.0]

    def set_pedestrian_pose(self, x: float, y: float, yaw_rad: float = 0.0, z: float = 0.0) -> None:
        """移动车间随机巡游动态行人（mocap body）到指定世界坐标与朝向。"""
        _, data = self._require_loaded()
        if self._pedestrian_mocap_id >= 0:
            data.mocap_pos[self._pedestrian_mocap_id] = [float(x), float(y), float(z)]
            half = 0.5 * float(yaw_rad)
            data.mocap_quat[self._pedestrian_mocap_id] = [math.cos(half), 0.0, 0.0, math.sin(half)]

    def hide_pedestrian(self) -> None:
        """将动态行人移至地下远端（关闭时不参与任何碰撞或激光扫描）。"""
        if self.model is not None and self.data is not None and getattr(self, "_pedestrian_mocap_id", -1) >= 0:
            self.data.mocap_pos[self._pedestrian_mocap_id] = [10.0, 10.0, -10.0]
            self.data.mocap_quat[self._pedestrian_mocap_id] = [1.0, 0.0, 0.0, 0.0]

    def reset_corridor_collision_stats(self) -> None:
        """清零 500 Hz 走廊障碍与车间随机障碍碰撞锁存统计。"""
        self._corridor_collision_substeps = 0
        self._corridor_collision_events = 0
        self._corridor_in_collision_prev_substep = False
        self._corridor_first_contact_time_s = None
        self._corridor_max_penetration_mm = 0.0
        self._corridor_contact_geom_pairs = set()
        self._corridor_collision_this_step = False
        self._workshop_collision_substeps = 0
        self._workshop_collision_events = 0
        self._workshop_in_collision_prev_substep = False
        self._workshop_first_contact_time_s = None
        self._workshop_max_penetration_mm = 0.0
        self._workshop_contact_geom_pairs = set()
        self._workshop_collision_this_step = False

    def _record_arm_rack_substep_contacts(self) -> None:
        """在每个 500 Hz 子步锁存手臂与货架、以及全身与货架/随机障碍的最大接触力，仅用于离线评测。"""
        model, data = self._require_loaded()
        if self._arm_geom_mask is None or self._arm_geom_mask.shape[0] != model.ngeom:
            names = [model.geom(i).name for i in range(model.ngeom)]
            self._arm_geom_mask = np.array([n.endswith(("arm_col", "_wrist_col")) for n in names], dtype=bool)
            self._rack_geom_mask = np.array([n.startswith("rack_") for n in names], dtype=bool)
            root_id = int(model.body_rootid[self._base_body_id])
            self._robot_geom_mask = model.body_rootid[model.geom_bodyid] == root_id
        if int(data.ncon) == 0:
            return
        assert self._rack_geom_mask is not None and self._robot_geom_mask is not None
        obs_mask = np.zeros(model.ngeom, dtype=bool)
        obs_mask[list(self._workshop_obs_geom_ids)] = True
        g1, g2 = data.contact.geom1, data.contact.geom2
        robot = self._robot_geom_mask
        fbuf = np.zeros(6, dtype=np.float64)
        for kind, env_mask in (("rack", self._rack_geom_mask), ("obstacle", obs_mask)):
            for i in np.flatnonzero((robot[g1] & env_mask[g2]) | (robot[g2] & env_mask[g1])):
                mujoco.mj_contactForce(model, data, int(i), fbuf)
                force_n = float(np.linalg.norm(fbuf[:3]))
                self._body_contact_max_n[kind] = max(self._body_contact_max_n.get(kind, 0.0), force_n)
                if kind == "rack" and (self._arm_geom_mask[g1[i]] or self._arm_geom_mask[g2[i]]):
                    self._arm_rack_contact_max_n = max(self._arm_rack_contact_max_n, force_n)

    def pop_arm_rack_contact_max_n(self) -> float:
        """返回自上次调用以来手臂与货架的最大接触力（N）并清零。"""
        val = self._arm_rack_contact_max_n
        self._arm_rack_contact_max_n = 0.0
        return val

    def pop_body_contact_max_n(self) -> Dict[str, float]:
        """返回自上次调用以来全身与货架（rack）/随机障碍（obstacle）的最大接触力（N）并清零。"""
        val = self._body_contact_max_n
        self._body_contact_max_n = {}
        return val

    def _tracked_obstacle_geom_ids(self) -> set[int]:
        obs_gids = set(getattr(self, "_random_obs_geom_ids", set()))
        cid = getattr(self, "_corridor_obs_geom_id", -1)
        if cid >= 0:
            obs_gids.add(cid)
        return obs_gids

    def _record_corridor_substep_contacts(self) -> None:
        """在每个 500 Hz 物理子步结束后记录各箱位移并锁存障碍物接触。"""
        if not self._corridor_collision_tracking_enabled:
            return
        if self.model is None or self.data is None:
            return
        for rack, pose in self._initial_bins.items():
            drift = math.dist(self.data.xpos[self._bin_bodies[rack]], pose[:3])
            self._bin_motion[rack] = max(self._bin_motion[rack], drift)
        gid = getattr(self, "_corridor_obs_geom_id", -1)
        ws_gids = self._workshop_obs_geom_ids
        if gid < 0 and not ws_gids:
            return
        hit = False
        ws_hit = False
        model, data = self.model, self.data
        corridor_obs_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}") if gid >= 0 else ""
        for i in range(int(data.ncon)):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if gid >= 0 and ((g1 == gid and g2 != self._floor_geom_id) or (g2 == gid and g1 != self._floor_geom_id)):
                hit = True
                other_gid = g2 if g1 == gid else g1
                other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_gid) or f"geom_{other_gid}"
                self._corridor_contact_geom_pairs.add((other_name, corridor_obs_name))
                pen_mm = max(0.0, -float(c.dist) * 1000.0)
                if pen_mm > self._corridor_max_penetration_mm:
                    self._corridor_max_penetration_mm = pen_mm
            if ws_gids:
                g1_ws = g1 in ws_gids
                g2_ws = g2 in ws_gids
                if (g1_ws or g2_ws) and not (g1_ws and g2_ws):
                    other_gid = g2 if g1_ws else g1
                    obs_gid = g1 if g1_ws else g2
                    if other_gid != self._floor_geom_id:
                        ws_hit = True
                        other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_gid) or f"geom_{other_gid}"
                        ws_obs_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, obs_gid) or f"geom_{obs_gid}"
                        self._workshop_contact_geom_pairs.add((other_name, ws_obs_name))
                        pen_mm = max(0.0, -float(c.dist) * 1000.0)
                        if pen_mm > self._workshop_max_penetration_mm:
                            self._workshop_max_penetration_mm = pen_mm
        if hit:
            self._corridor_collision_substeps += 1
            self._corridor_collision_this_step = True
            if not self._corridor_in_collision_prev_substep:
                self._corridor_collision_events += 1
            if self._corridor_first_contact_time_s is None:
                self._corridor_first_contact_time_s = max(0.0, float(data.time) - self._time_offset_s)
            self._corridor_in_collision_prev_substep = True
        else:
            self._corridor_in_collision_prev_substep = False

        if ws_hit:
            self._workshop_collision_substeps += 1
            self._workshop_collision_this_step = True
            if not self._workshop_in_collision_prev_substep:
                self._workshop_collision_events += 1
            if self._workshop_first_contact_time_s is None:
                self._workshop_first_contact_time_s = max(0.0, float(data.time) - self._time_offset_s)
            self._workshop_in_collision_prev_substep = True
        else:
            self._workshop_in_collision_prev_substep = False

    def get_corridor_collision_stats(self) -> Dict[str, Any]:
        """返回自上次 reset 以来的完整 500 Hz 物理子步走廊障碍接触统计。"""
        pairs_sorted = sorted(f"{a} <-> {b}" for a, b in self._corridor_contact_geom_pairs)
        return {
            "collision_substeps": int(self._corridor_collision_substeps),
            "collision_events": int(self._corridor_collision_events),
            "first_contact_time_s": (
                None if self._corridor_first_contact_time_s is None else round(float(self._corridor_first_contact_time_s), 4)
            ),
            "max_penetration_mm": round(float(self._corridor_max_penetration_mm), 4),
            "contact_geom_pairs": pairs_sorted,
            "collided_last_step": bool(self._corridor_collision_this_step),
        }

    def get_workshop_collision_stats(self) -> Dict[str, Any]:
        """返回自上次 reset 以来的完整 500 Hz 物理子步车间随机障碍物接触统计。"""
        pairs_sorted = sorted(f"{a} <-> {b}" for a, b in self._workshop_contact_geom_pairs)
        return {
            "workshop_collision_substeps": int(self._workshop_collision_substeps),
            "workshop_collision_events": int(self._workshop_collision_events),
            "workshop_first_contact_time_s": (
                None if self._workshop_first_contact_time_s is None else round(float(self._workshop_first_contact_time_s), 4)
            ),
            "workshop_max_penetration_mm": round(float(self._workshop_max_penetration_mm), 4),
            "workshop_contact_geom_pairs": pairs_sorted,
            "workshop_collided_last_step": bool(self._workshop_collision_this_step),
        }

    def has_workshop_obstacle_collision(self, latched: bool = False) -> bool:
        """检查当前物理步（或 latched=True 时上一控制周期全部 500 Hz 子步）是否与车间随机障碍发生真实接触。"""
        _, data = self._require_loaded()
        if latched and self._workshop_collision_this_step:
            return True
        ws_gids = self._workshop_obs_geom_ids
        if not ws_gids:
            return False
        for i in range(int(data.ncon)):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            g1_ws, g2_ws = (g1 in ws_gids), (g2 in ws_gids)
            if (g1_ws or g2_ws) and not (g1_ws and g2_ws):
                other_gid = g2 if g1_ws else g1
                if other_gid != self._floor_geom_id:
                    return True
        return False

    def has_corridor_obstacle_collision(self, latched: bool = False) -> bool:
        """检查当前物理步（或若 latched=True 则含上一控制周期全部 500 Hz 子步）是否与走廊障碍体发生真实刚体接触。"""
        _, data = self._require_loaded()
        if latched and self._corridor_collision_this_step:
            return True
        gid = getattr(self, "_corridor_obs_geom_id", -1)
        if gid < 0:
            return False
        for i in range(int(data.ncon)):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == gid and g2 != self._floor_geom_id) or (g2 == gid and g1 != self._floor_geom_id):
                return True
        return False

    def has_any_obstacle_collision(self, latched: bool = False) -> bool:
        """检查当前物理步（或若 latched=True 则含上一控制周期全部 500 Hz 子步）是否与任意走廊/随机障碍体发生真实刚体接触。"""
        if latched and (self._corridor_collision_this_step or self._workshop_collision_this_step):
            return True
        return self.has_corridor_obstacle_collision(latched=latched) or self.has_workshop_obstacle_collision(latched=latched)

    def step(self, ctrl: Optional[np.ndarray] = None, n_substeps: Optional[int] = None) -> float:
        """写入控制量（若提供）并推进一个上层控制周期，返回重置后相对仿真时间（s）。"""
        model, data = self._require_loaded()
        if ctrl is not None:
            ctrl_arr = np.asarray(ctrl, dtype=np.float64).reshape(-1)
            if ctrl_arr.shape[0] != model.nu:
                raise ValueError(f"ctrl 长度应为 {model.nu}，实际为 {ctrl_arr.shape[0]}")
            data.ctrl[:] = ctrl_arr

        self._corridor_collision_this_step = False
        self._workshop_collision_this_step = False
        steps = self.n_substeps if n_substeps is None else int(n_substeps)
        for _ in range(steps):
            mujoco.mj_step(model, data)
            self._record_corridor_substep_contacts()

        self.sim_time_s = float(data.time) - self._time_offset_s
        return self.sim_time_s

    def get_camera(self, camera_id: str = "head_cam") -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """返回指定相机的同帧 (rgb, depth_m, extrinsics) 数据。"""
        model, data = self._require_loaded()
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_id)
        if cid < 0:
            raise ValueError(f"MJCF 中未找到相机: {camera_id}")

        cam_cfg = self.scene_config.get("cameras", {}).get(camera_id, {})
        width = int(cam_cfg.get("width", 640))
        height = int(cam_cfg.get("height", 480))
        renderer = self._get_renderer(width=width, height=height, tag="cam")

        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=camera_id)
        rgb = renderer.render().copy()

        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=camera_id)
        depth_m = renderer.render().astype(np.float64, copy=True)
        renderer.disable_depth_rendering()

        extrinsics = {
            "camera_id": camera_id,
            "R_world_cam": data.cam_xmat[cid].reshape(3, 3).copy(),
            "t_world_cam": data.cam_xpos[cid].copy(),
            "fovy_deg": float(model.cam_fovy[cid]),
            "width": width,
            "height": height,
            "frame_time_s": self.sim_time_s,
        }
        return rgb, depth_m, extrinsics

    def get_head_lidar_scan(self, add_noise: bool = True) -> Dict[str, Any]:
        """从实机 Kuavo 4 Pro 头顶 Livox Mid-360 位姿执行真实 MuJoCo 3D 射线扫描（严禁泄露任何障碍真值/geomid）。"""
        model, data = self._require_loaded()
        if self._head_lidar_site_id < 0 or len(self._lidar_dirs_local) == 0:
            return {
                "points_world": np.zeros((0, 3), dtype=np.float64),
                "points_lidar": np.zeros((0, 3), dtype=np.float64),
                "origin_world": np.zeros(3, dtype=np.float64),
                "R_world_lidar": np.eye(3, dtype=np.float64),
                "scan_time_s": self.sim_time_s,
                "num_rays": 0,
                "num_hits": 0,
            }

        origin = data.site_xpos[self._head_lidar_site_id].copy().astype(np.float64)
        R_wl = data.site_xmat[self._head_lidar_site_id].reshape(3, 3).copy().astype(np.float64)
        dirs_world = np.ascontiguousarray(self._lidar_dirs_local @ R_wl.T, dtype=np.float64)
        nray = int(dirs_world.shape[0])
        vec = np.ascontiguousarray(dirs_world.ravel(), dtype=np.float64)
        # 仅扫描 group=0 物理环境几何体（地面/墙体/料架/工作台/蓝箱/走廊障碍），自然跳过机器人自身视觉(group=1)与碰撞体(group=3)
        geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        geomid = np.empty(nray, dtype=np.int32)
        dist = np.empty(nray, dtype=np.float64)
        mujoco.mj_multiRay(
            model,
            data,
            origin,
            vec,
            geomgroup,
            1,
            -1,
            geomid,
            dist,
            nray,
            float(self._lidar_max_range_m),
        )
        valid = (geomid >= 0) & (dist >= self._lidar_min_range_m) & (dist <= self._lidar_max_range_m)
        hit_dist = dist[valid]
        hit_dirs = dirs_world[valid]
        if add_noise and self._lidar_noise_std_m > 0.0 and len(hit_dist) > 0:
            hit_dist = np.clip(
                hit_dist + self._lidar_rng.normal(0.0, self._lidar_noise_std_m, size=hit_dist.shape),
                self._lidar_min_range_m,
                self._lidar_max_range_m,
            )
        pts_world = origin[None, :] + hit_dist[:, None] * hit_dirs
        pts_lidar = (pts_world - origin[None, :]) @ R_wl
        return {
            "points_world": pts_world,
            "points_lidar": pts_lidar,
            "origin_world": origin,
            "R_world_lidar": R_wl,
            "scan_time_s": self.sim_time_s,
            "num_rays": nray,
            "num_hits": int(len(pts_world)),
        }

    def render_free_view(
        self,
        lookat: Sequence[float] = (-0.25, -1.75, 0.85),
        distance: float = 5.7,
        azimuth: float = -36.0,
        elevation: float = -23.0,
        width: int = 640,
        height: int = 480,
        path_vis: Optional[PathVisData] = None,
    ) -> np.ndarray:
        """渲染第三人称旁观视角 RGB 画面（仅用于可视化与演示录屏，可选叠加全局/局部 3D 路径）。"""
        _, data = self._require_loaded()
        renderer = self._get_renderer(width=width, height=height, tag="free_view")
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = np.asarray(lookat, dtype=np.float64).reshape(3)
        cam.distance = float(distance)
        cam.azimuth = float(azimuth)
        cam.elevation = float(elevation)

        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=cam)
        if path_vis is not None:
            draw_paths_to_mjv_scene(renderer.scene, path_vis, reset_scene=False)
        return renderer.render().copy()

    def _check_arm_obstacle_collision(self) -> bool:
        _, data = self._require_loaded()
        for i in range(int(data.ncon)):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._palm_geom_ids and g2 in self._obstacle_geom_ids) or (
                g2 in self._palm_geom_ids and g1 in self._obstacle_geom_ids
            ):
                if c.dist < -0.004:  # 超过 4 mm 明显压入障碍物才记为异常碰撞
                    return True
        return False

    def get_robot_state(self) -> Dict[str, Any]:
        """仅返回机器人本体位姿、关节角、末端 site 与安全接触监测，严禁泄露箱体真值。"""
        _, data = self._require_loaded()
        R_wb = data.xmat[self._base_body_id].reshape(3, 3)
        if self.is_freebase:
            pos_b = data.xpos[self._base_body_id]
            bx, by, bz = float(pos_b[0]), float(pos_b[1]), float(pos_b[2])
            byaw = math.atan2(float(R_wb[1, 0]), float(R_wb[0, 0]))
        else:
            bx, by, byaw = [float(data.qpos[adr]) for adr in self._base_qpos_adrs]
            bz = float(data.xpos[self._base_body_id][2])

        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R_wb[2, 2])))))
        T_wb = np.eye(4, dtype=np.float64)
        T_wb[:3, :3] = R_wb
        T_wb[:3, 3] = data.xpos[self._base_body_id]

        T_wl = np.eye(4, dtype=np.float64)
        T_wl[:3, :3] = data.site_xmat[self._left_ee_site_id].reshape(3, 3)
        T_wl[:3, 3] = data.site_xpos[self._left_ee_site_id]

        T_wr = np.eye(4, dtype=np.float64)
        T_wr[:3, :3] = data.site_xmat[self._right_ee_site_id].reshape(3, 3)
        T_wr[:3, 3] = data.site_xpos[self._right_ee_site_id]

        q_left_arm = np.array([data.qpos[adr] for adr in self._left_qpos_adrs], dtype=np.float64)
        q_right_arm = np.array([data.qpos[adr] for adr in self._right_qpos_adrs], dtype=np.float64)
        if self.is_freebase:
            vx_w = float(data.qvel[self._base_free_dof_adr])
            vy_w = float(data.qvel[self._base_free_dof_adr + 1])
            base_body_vx = float(math.cos(byaw) * vx_w + math.sin(byaw) * vy_w)
            base_body_vy = float(-math.sin(byaw) * vx_w + math.cos(byaw) * vy_w)
        else:
            base_body_vx = 0.0
            base_body_vy = 0.0

        return {
            "base_pose": StandPose(x=bx, y=by, yaw=_wrap_angle_rad(byaw)),
            "T_world_base": T_wb,
            "T_world_ee_left": T_wl,
            "T_world_ee_right": T_wr,
            "q_left": q_left_arm.copy(),
            "q_right": q_right_arm.copy(),
            "q_left_arm": q_left_arm,
            "q_right_arm": q_right_arm,
            "base_body_vx": base_body_vx,
            "base_body_vy": base_body_vy,
            "q_left_leg": np.array([data.qpos[adr] for adr in self._left_leg_qpos_adrs], dtype=np.float64),
            "q_right_leg": np.array([data.qpos[adr] for adr in self._right_leg_qpos_adrs], dtype=np.float64),
            "l_foot_sole_pos": (
                data.site_xpos[self._left_foot_site_id].copy()
                if self._left_foot_site_id >= 0
                else np.zeros(3, dtype=np.float64)
            ),
            "r_foot_sole_pos": (
                data.site_xpos[self._right_foot_site_id].copy()
                if self._right_foot_site_id >= 0
                else np.zeros(3, dtype=np.float64)
            ),
            "head_q": np.array([data.qpos[adr] for adr in self._head_qpos_adrs], dtype=np.float64),
            "head_qd": np.array([data.qvel[adr] for adr in self._head_dof_adrs], dtype=np.float64),
            "base_height_m": bz,
            "base_tilt_deg": tilt_deg,
            "foot_ground_force_n": self._compute_foot_ground_force_n() if self.is_freebase else 0.0,
            "sim_time_s": self.sim_time_s,
            "collision_detected": self._check_arm_obstacle_collision(),
        }

    def get_ground_truth_for_eval(self) -> Dict[str, Any]:
        """仅供评测端或 debug_gt 模式使用：读取箱体真实位姿、倾斜角与离架高度。"""
        _, data = self._require_loaded()
        pos = data.xpos[self._box_body_id].copy()
        R_wb = data.xmat[self._box_body_id].reshape(3, 3).copy()
        yaw = math.atan2(float(R_wb[1, 0]), float(R_wb[0, 0]))
        nz = max(-1.0, min(1.0, float(R_wb[2, 2])))
        tilt_deg = math.degrees(math.acos(nz))
        lin_v = float(np.linalg.norm(data.qvel[self._box_dof_adr : self._box_dof_adr + 3]))
        ang_v = float(np.linalg.norm(data.qvel[self._box_dof_adr + 3 : self._box_dof_adr + 6]))
        return {
            "center_world": pos,
            "yaw_world": yaw,
            "R_world_box": R_wb,
            "tilt_deg": tilt_deg,
            "lift_height_m": float(pos[2] - self._init_box_z_m),
            "lin_vel_norm": lin_v,
            "ang_vel_norm": ang_v,
            "box_pose_list": [float(pos[0]), float(pos[1]), float(pos[2]), float(yaw)],
        }
