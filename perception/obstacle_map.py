"""静止障碍的格子地图：按雷达真正看到的形状记录，替代“每个障碍一个大圆圈”。

思路移植自 opl_dynamic_avoidance 的 HybridScanLayer：
- 打到的格子记为占据，并记住看到的最高点；
- 射线从格子里穿过（且连续多帧没有再打到）才清空；
- 看不到的格子保留原样，因此走近进入雷达盲区、抱箱遮挡或背对时都不会忘记；
- 走动的行人不写入（由 LidarObstacleTracker 作为动态目标单独输出）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from control.local_mppi_avoidance import CircleObstacle
from control.robot_outline import SeenShape


@dataclass
class ObstacleMapConfig:
    x_min: float = -4.20
    x_max: float = 5.75
    y_min: float = -4.60
    y_max: float = 3.20
    resolution_m: float = 0.05
    grow_scans: int = 3        # 紧贴已知障碍的新格子要看到 3 帧才并入
    clear_scans: int = 5       # 连续 5 帧有射线穿过且没有打到才清空
    height_pad_m: float = 0.04  # 雷达线束有间隔，看到的最高点略低于真实顶面


class ObstacleMap:
    def __init__(self, cfg: ObstacleMapConfig | None = None) -> None:
        self.cfg = cfg or ObstacleMapConfig()
        c = self.cfg
        self.shape = (
            int(round((c.x_max - c.x_min) / c.resolution_m)),
            int(round((c.y_max - c.y_min) / c.resolution_m)),
        )
        self.reset()

    def reset(self) -> None:
        self._top = np.zeros(self.shape, dtype=np.float32)  # 各格看到的最高点，0 表示空
        self._seen = np.zeros(self.shape, dtype=np.int16)
        self._through = np.zeros(self.shape, dtype=np.int16)
        self._near = np.zeros(self.shape, dtype=bool)
        self._labels = np.zeros(self.shape, dtype=np.int32)
        self._empty_scans: Dict[int, int] = {}
        self._objects: List[CircleObstacle] = []
        self._next_id = 1

    # ---------- 写入 ----------
    def _cells(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self.cfg
        ix = np.floor((xy[:, 0] - c.x_min) / c.resolution_m).astype(np.int64)
        iy = np.floor((xy[:, 1] - c.y_min) / c.resolution_m).astype(np.int64)
        return ix, iy, (ix >= 0) & (ix < self.shape[0]) & (iy >= 0) & (iy < self.shape[1])

    def explains(self, pts: np.ndarray) -> np.ndarray:
        """哪些点落在已知障碍上（含紧邻的一圈格子）。"""
        ix, iy, ok = self._cells(pts)
        out = np.zeros(len(pts), dtype=bool)
        out[ok] = self._near[ix[ok], iy[ok]]
        return out

    def touches(self, pts: np.ndarray) -> bool:
        """这团点是否紧挨着某个已知障碍（0.15 m 内），即多半是它新露出来的一面。"""
        ix, iy, ok = self._cells(pts)
        return bool(np.any(self._labels[ix[ok], iy[ok]] > 0))

    def add(self, pts: np.ndarray) -> None:
        """把已确认静止的一团点直接写入地图。"""
        self._mark(pts, grow_scans=1)

    def update(self, pts_on_known: np.ndarray, all_points: np.ndarray, origin: np.ndarray) -> None:
        """一帧扫描：刷新已知障碍，再清掉已经看穿的格子。"""
        changed = self._mark(pts_on_known, grow_scans=self.cfg.grow_scans, rebuild=False)
        changed |= self._clear(pts_on_known, all_points, origin)
        if changed:
            self._rebuild()

    def _mark(self, pts: np.ndarray, grow_scans: int, rebuild: bool = True) -> bool:
        if len(pts) == 0:
            return False
        ix, iy, ok = self._cells(pts)
        ix, iy, z = ix[ok], iy[ok], pts[ok, 2].astype(np.float32)
        hit = np.zeros(self.shape, dtype=bool)
        hit[ix, iy] = True
        self._seen[hit] += 1
        self._through[hit] = 0
        accept = hit & ((self._top > 0.0) | (self._seen >= grow_scans))
        top = np.zeros(self.shape, dtype=np.float32)
        np.maximum.at(top, (ix, iy), z)
        higher = accept & (top > self._top + 0.01)
        self._top[higher] = top[higher]
        changed = bool(np.any(higher))
        if changed and rebuild:
            self._rebuild()
        return changed

    def _clear(self, hits: np.ndarray, all_points: np.ndarray, origin: np.ndarray) -> bool:
        if all_points is None or len(all_points) == 0 or not self._objects:
            return False
        o = np.asarray(origin, dtype=np.float64).reshape(3)
        d = np.asarray(all_points, dtype=np.float64).reshape(-1, 3) - o
        length = np.hypot(d[:, 0], d[:, 1])
        step = self.cfg.resolution_m
        s = np.arange(0.10, 6.0, step)  # 沿水平方向取样
        frac = s[None, :] / np.maximum(length[:, None], 1e-6)
        inside = s[None, :] < (length[:, None] - 0.10)  # 离打到的点还差 0.1 m 以上才算穿过
        r, k = np.nonzero(inside)
        f = frac[r, k]
        xy = o[None, :2] + f[:, None] * d[r, :2]
        z = o[2] + f * d[r, 2]
        ix, iy, ok = self._cells(xy)
        ix, iy, z = ix[ok], iy[ok], z[ok]
        passed = z < self._top[ix, iy] - 0.06
        through = np.zeros(self.shape, dtype=bool)
        through[ix[passed], iy[passed]] = True
        if len(hits):
            hx, hy, hok = self._cells(hits)
            through[hx[hok], hy[hok]] = False
        self._through[through] += 1
        gone = self._through >= self.cfg.clear_scans
        # 射线稀疏，未必每个格子都能扫到：整个障碍连续多帧被看穿且一个点都没打到，就整体清掉
        hit_labels = set(self._labels[hx[hok], hy[hok]].tolist()) if len(hits) else set()
        for lab in range(1, int(self._labels.max()) + 1):
            empty = lab not in hit_labels and np.count_nonzero(through & (self._labels == lab)) >= 3
            self._empty_scans[lab] = self._empty_scans.get(lab, 0) + 1 if empty else 0
            if self._empty_scans[lab] >= self.cfg.clear_scans:
                gone |= (self._labels == lab) & (self._top > 0.0)
        if not np.any(gone):
            return False
        self._top[gone] = 0.0
        self._seen[gone] = 0
        self._through[gone] = 0
        return True

    # ---------- 读出 ----------
    def _rebuild(self) -> None:
        """把相连的格子合成一个个障碍，形状就是格子本身。"""
        occ = (self._top > 0.0).astype(np.uint8)
        self._near = cv2.dilate(occ, np.ones((3, 3), dtype=np.uint8)).astype(bool)
        # 同一物体相邻部位高度互相补齐，避免线束间隔造成的“矮了一截”
        top = cv2.dilate(self._top, np.ones((5, 5), dtype=np.uint8))
        # 间隔 0.3 m 以内的格子算同一个障碍（雷达点稀疏，且这么窄的缝反正过不去）
        n, labels = cv2.connectedComponents(cv2.dilate(occ, np.ones((7, 7), dtype=np.uint8)), connectivity=8)
        self._labels, self._empty_scans = labels, {}
        c = self.cfg
        old = list(self._objects)
        objects: List[CircleObstacle] = []
        for lab in range(1, n):
            ix, iy = np.nonzero((labels == lab) & (occ > 0))
            if len(ix) < 2:
                continue
            xy = np.stack([c.x_min + (ix + 0.5) * c.resolution_m, c.y_min + (iy + 0.5) * c.resolution_m], axis=1)
            tops = top[ix, iy].astype(np.float64) + c.height_pad_m
            mid = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
            radius = float(np.max(np.hypot(*(xy - mid).T))) + 0.5 * c.resolution_m
            name = None
            for prev in old:
                if math.hypot(prev.x - mid[0], prev.y - mid[1]) < max(prev.radius, radius):
                    name = prev.name
                    old.remove(prev)
                    break
            if name is None:
                name = f"map_obs_{self._next_id}"
                self._next_id += 1
            objects.append(
                CircleObstacle(
                    x=float(mid[0]), y=float(mid[1]), radius=radius, name=name, z_max=float(np.max(tops)),
                    shape=SeenShape(xy, tops, 0.5 * c.resolution_m),
                )
            )
        self._objects = objects

    @property
    def objects(self) -> List[CircleObstacle]:
        return self._objects
