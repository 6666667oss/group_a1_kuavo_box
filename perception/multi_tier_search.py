"""M2/M3：无真值泄漏的多货架 × 三层主动视觉搜索与货架/层高纯视觉推断。

严格数据隔离：
- 仅读取静态地图中的货架坐标列表（pick_racks）与三层标称高度（shelf_levels）；
- 绝不读取目标箱所在货架 ID、所在层高或箱体真值坐标；
- 根据视觉检出的 3D 箱体中心坐标反推目标所在货架、接近侧（西/东）与上/中/下层属性。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from interfaces import BoxDetection, StandPose
from perception.box_detector import compute_head_gaze_for_world_point


@dataclass(frozen=True)
class InferredBoxLocation:
    """仅由纯视觉 3D 检出结果反推的目标箱所在货架与层高信息。"""

    rack_id: str
    rack_pos: Tuple[float, float, float]
    approach_side: str  # "west" or "east"
    rack_facing_yaw: float  # 0.0 (west->+X) or pi (east->-X)
    shelf_level: str  # "low" | "mid" | "high"
    shelf_height_m: float
    requires_squat: bool
    squat_depth_m: float
    recheck_dist_m: float


@dataclass
class SearchViewpoint:
    """单个货架巡检观察点及其三层头部俯仰扫描序列。"""

    rack_id: str
    rack_pos: Tuple[float, float, float]
    approach_side: str
    rack_facing_yaw: float
    stand_pose: StandPose
    gaze_sequence: List[Tuple[float, float]]  # [(head_yaw, head_pitch), ...]


def get_recheck_dist_for_level(shelf_level: str) -> float:
    """返回各层无层板遮挡的高精度近距复测距离（机器人中心到货架中心距离 m）。"""
    lv = str(shelf_level).lower()
    if lv == "low":
        return 0.86
    if lv == "mid":
        return 0.72
    return 0.44


def infer_rack_and_tier_from_detection(
    detection: BoxDetection,
    robot_pose: StandPose,
    scene_config: Dict[str, Any],
) -> InferredBoxLocation:
    """仅根据相机检出的 3D 箱体中心与机器人当前位姿，推断目标所在货架、接近侧与三层层号。"""
    rack_cfg = scene_config.get("rack", {})
    pick_racks = list(scene_config.get("pick_racks", []))
    if not pick_racks:
        pick_racks = [{"id": "R-01", "position_world": list(rack_cfg.get("position_world", [1.20, 0.0, 0.0]))}]

    cx, cy, cz = float(detection.center_world[0]), float(detection.center_world[1]), float(detection.center_world[2])
    box_h = float(detection.box_size[2]) if len(detection.box_size) >= 3 else 0.18
    est_shelf_z = cz - 0.5 * box_h

    # 1. 匹配最近货架
    best_rack = min(
        pick_racks,
        key=lambda r: math.hypot(cx - float(r["position_world"][0]), cy - float(r["position_world"][1])),
    )
    rx = float(best_rack["position_world"][0])
    ry = float(best_rack["position_world"][1])
    rz = float(best_rack["position_world"][2]) if len(best_rack["position_world"]) >= 3 else 0.0
    rack_id = str(best_rack.get("id", "R-01"))

    # 2. 根据机器人所处通道侧确定接近方向（西侧面向 +X，东侧面向 -X）
    approach_side = "east" if float(robot_pose.x) > rx else "west"
    rack_facing_yaw = math.pi if approach_side == "east" else 0.0

    # 3. 匹配最近物理货架层（low / mid / high）
    levels = list(rack_cfg.get("shelf_levels", []))
    if not levels:
        levels = [
            {
                "id": "mid",
                "height_m": float(rack_cfg.get("pick_shelf_height_m", 0.82)),
                "requires_squat": False,
                "squat_depth_m": 0.0,
            }
        ]
    best_lv = min(levels, key=lambda lv: abs(est_shelf_z - float(lv.get("height_m", 0.82))))
    lv_id = str(best_lv.get("id", "mid")).lower()
    lv_h = float(best_lv.get("height_m", 0.82))
    req_squat = bool(best_lv.get("requires_squat", lv_id == "low"))
    sq_depth = float(best_lv.get("squat_depth_m", 0.16 if req_squat else 0.0))

    return InferredBoxLocation(
        rack_id=rack_id,
        rack_pos=(rx, ry, rz),
        approach_side=approach_side,
        rack_facing_yaw=rack_facing_yaw,
        shelf_level=lv_id,
        shelf_height_m=lv_h,
        requires_squat=req_squat,
        squat_depth_m=sq_depth,
        recheck_dist_m=get_recheck_dist_for_level(lv_id),
    )


class MultiTierRackSearcher:
    """未知货架与未知层高时的多货架 × 三层主动巡检与头部扫描规划器。"""

    def __init__(
        self,
        scene_config: Dict[str, Any],
        home_pose: StandPose,
        obs_dist_m: float = 1.18,
        base_z_nom: float = 0.87,
    ) -> None:
        self.scene_config = scene_config
        self.home_pose = home_pose
        self.obs_dist_m = float(obs_dist_m)
        self.base_z_nom = float(base_z_nom)

        rack_cfg = scene_config.get("rack", {})
        pick_racks = list(scene_config.get("pick_racks", []))
        if not pick_racks:
            pick_racks = [{"id": "R-01", "position_world": list(rack_cfg.get("position_world", [1.20, 0.0, 0.0]))}]
        self.pick_racks = pick_racks

        levels = list(rack_cfg.get("shelf_levels", []))
        self.tier_heights_m: List[float] = (
            [float(lv["height_m"]) for lv in levels]
            if levels
            else [float(rack_cfg.get("pick_shelf_height_m", 0.82))]
        )
        self.box_h = float(scene_config.get("blue_box", {}).get("size_m", [0.34, 0.24, 0.18])[2])

        self.viewpoints: List[SearchViewpoint] = self._build_patrol_plan()
        self.vp_idx: int = 0
        self._deferred_rack_ids: set[str] = set()
        self._revisited_rack_ids: set[str] = set()
        self._other_side_rack_ids: set[str] = set()
        self._box_rack_id: Optional[str] = None
        self.gaze_idx: int = 0

    def _gaze_sequence_for_rack(
        self,
        stand_pose: StandPose,
        rack_pos: Tuple[float, float, float],
    ) -> List[Tuple[float, float]]:
        """构造对准该货架中层 → 上层 → 下层的 3 段头部扫描序列（先扫最常用中层，再扫上/下层）。"""
        rx, ry, _ = rack_pos
        # 按中 -> 上 -> 下顺序排列扫描高度，尽量减少首帧发现耗时
        ordered_h = sorted(self.tier_heights_m)
        if len(ordered_h) == 3:
            scan_hs = [ordered_h[1], ordered_h[2], ordered_h[0]]
        else:
            scan_hs = list(ordered_h)
        seq: List[Tuple[float, float]] = []
        for sh in scan_hs:
            hy, hp = compute_head_gaze_for_world_point(
                base_x=stand_pose.x,
                base_y=stand_pose.y,
                base_yaw=stand_pose.yaw,
                base_z=self.base_z_nom,
                target_world=(rx, ry, sh + 0.5 * self.box_h),
            )
            seq.append((hy, hp))
        return seq

    def _build_patrol_plan(self) -> List[SearchViewpoint]:
        """按距离起点最近优先的贪心巡检顺序生成 4 联货架的观察点队列。"""
        # 确定机器人所在通道侧（西通道面向 +X，东通道面向 -X）
        rack_x_ref = float(self.pick_racks[0]["position_world"][0])
        side = "east" if float(self.home_pose.x) > rack_x_ref else "west"
        facing_yaw = math.pi if side == "east" else 0.0
        fwd_x, fwd_y = math.cos(facing_yaw), math.sin(facing_yaw)

        remaining = list(self.pick_racks)
        ordered: List[Dict[str, Any]] = []
        cur_x, cur_y = float(self.home_pose.x), float(self.home_pose.y)
        while remaining:
            nxt = min(
                remaining,
                key=lambda r: math.hypot(
                    (float(r["position_world"][0]) - self.obs_dist_m * fwd_x) - cur_x,
                    (float(r["position_world"][1]) - self.obs_dist_m * fwd_y) - cur_y,
                ),
            )
            ordered.append(nxt)
            remaining.remove(nxt)
            cur_x = float(nxt["position_world"][0]) - self.obs_dist_m * fwd_x
            cur_y = float(nxt["position_world"][1]) - self.obs_dist_m * fwd_y

        vps: List[SearchViewpoint] = []
        for r in ordered:
            rx = float(r["position_world"][0])
            ry = float(r["position_world"][1])
            rz = float(r["position_world"][2]) if len(r["position_world"]) >= 3 else 0.0
            sp = StandPose(
                x=rx - self.obs_dist_m * fwd_x,
                y=ry - self.obs_dist_m * fwd_y,
                yaw=facing_yaw,
            )
            vps.append(
                SearchViewpoint(
                    rack_id=str(r.get("id", "R-01")),
                    rack_pos=(rx, ry, rz),
                    approach_side=side,
                    rack_facing_yaw=facing_yaw,
                    stand_pose=sp,
                    gaze_sequence=self._gaze_sequence_for_rack(sp, (rx, ry, rz)),
                )
            )
        return vps

    def current_viewpoint(self) -> Optional[SearchViewpoint]:
        if 0 <= self.vp_idx < len(self.viewpoints):
            return self.viewpoints[self.vp_idx]
        return None

    def current_gaze(self) -> Tuple[float, float]:
        vp = self.current_viewpoint()
        if vp is None or not vp.gaze_sequence:
            return (0.0, 0.05)
        idx = min(self.gaze_idx, len(vp.gaze_sequence) - 1)
        return vp.gaze_sequence[idx]

    def update_current_stand_pose(self, new_pose: StandPose) -> None:
        """若激光雷达发现原观察点被通道障碍占据，更新当前观察点并重算三层注视序列。"""
        vp = self.current_viewpoint()
        if vp is None:
            return
        vp.stand_pose = new_pose
        vp.gaze_sequence = self._gaze_sequence_for_rack(new_pose, vp.rack_pos)

    def defer_current_viewpoint(self) -> bool:
        """当前观察点一时走不过去（如通道被障碍卡窄）时，把它移到队尾先去看别的货架；每个货架最多推迟一次。"""
        vp = self.current_viewpoint()
        if vp is None or vp.rack_id in self._deferred_rack_ids or self.vp_idx + 1 >= len(self.viewpoints):
            return False
        if vp.rack_id == self._box_rack_id:
            return False
        self._deferred_rack_ids.add(vp.rack_id)
        self.viewpoints.append(self.viewpoints.pop(self.vp_idx))
        self.gaze_idx = 0
        return True

    def view_from_other_side(self, rack_id: str, current_yaw: float, box_seen: bool = False) -> bool:
        """这一侧站不下或走不到时，改到同一货架的另一侧去看、去抓；每个货架最多一次。"""
        rack = next((r for r in self.pick_racks if str(r.get("id", "R-01")) == rack_id), None)
        if rack is None or rack_id in self._other_side_rack_ids:
            return False
        self._other_side_rack_ids.add(rack_id)
        if box_seen:
            self._box_rack_id = rack_id  # 已知箱子在这个货架上，不再去别的货架
        yaw = 0.0 if abs(math.cos(current_yaw) + 1.0) < 0.5 else math.pi
        pos = [float(v) for v in rack["position_world"]]
        rack_pos = (pos[0], pos[1], pos[2] if len(pos) >= 3 else 0.0)
        stand = StandPose(x=pos[0] - self.obs_dist_m * math.cos(yaw), y=pos[1], yaw=yaw)
        other = SearchViewpoint(
            rack_id=rack_id,
            rack_pos=rack_pos,
            approach_side="east" if yaw > 1.0 else "west",
            rack_facing_yaw=yaw,
            stand_pose=stand,
            gaze_sequence=self._gaze_sequence_for_rack(stand, rack_pos),
        )
        vp = self.current_viewpoint()
        if vp is not None and vp.rack_id == rack_id:
            self.viewpoints[self.vp_idx] = other
        else:
            self.viewpoints.insert(self.vp_idx, other)
        self.gaze_idx = 0
        return True

    def jump_to_rack(self, rack_id: str) -> bool:
        """在别的货架前斜着瞥见目标箱时，把该货架的观察点提为当前目标，走到正前方再精确定位；每个货架最多一次。"""
        idx = next((i for i, vp in enumerate(self.viewpoints) if vp.rack_id == rack_id), None)
        if idx is None or idx == self.vp_idx or rack_id in self._revisited_rack_ids:
            return False
        self._revisited_rack_ids.add(rack_id)
        vp = self.viewpoints.pop(idx)
        if idx < self.vp_idx:
            self.vp_idx -= 1
        self.viewpoints.insert(self.vp_idx, vp)
        self.gaze_idx = 0
        return True

    def advance_gaze_or_viewpoint(self) -> Tuple[bool, bool]:
        """推进当前观察点的下一俯仰角；若三层均扫完则切至下一货架观察点。

        Returns:
            (moved_to_next_viewpoint, search_exhausted)
        """
        vp = self.current_viewpoint()
        if vp is None:
            return False, True
        if self.gaze_idx + 1 < len(vp.gaze_sequence):
            self.gaze_idx += 1
            return False, False
        self.vp_idx += 1
        self.gaze_idx = 0
        if self.vp_idx >= len(self.viewpoints):
            return False, True
        return True, False
