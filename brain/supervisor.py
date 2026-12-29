"""工单执行。只接收地图、机器人定位、视觉结果和已到达的工位消息。"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

from brain.mission import STRATEGIES
from brain.routing import SWITCH_MARGIN


def xy(pose):
    return [float(pose.x), float(pose.y)]


class Notifications:
    """模拟车间消息源，与调度器隔离，计划中的通知不提供给评价函数。"""

    def __init__(self, mission):
        self.timed = deque(sorted(mission.updates, key=lambda u: u.at_s))
        self.on_route = deque(sorted(mission.progress_updates, key=lambda u: u.transport_progress))

    def poll(self, now, station, progress):
        while self.timed and self.timed[0].at_s <= now + 1e-8:
            u = self.timed.popleft()
            yield u.station, u.available, "定时通知"
        while self.on_route and progress >= self.on_route[0].transport_progress and station:
            u = self.on_route.popleft()
            yield station if u.station == "current" else u.station, u.available, "运输进度通知"


class RouteProgress:
    """按持箱折线的弧长计进度。重规划仅改变未完成部分，不因转向或摆动反复累计。"""

    def __init__(self):
        self.segments = []
        self.length = 0.
        self.value = 0.
        self._origin = 0.

    def begin(self, pose, waypoints):
        self.value = 0.
        self.rebase(pose, waypoints)

    def rebase(self, pose, waypoints):
        """从当前位置续算剩余进度。例如 50% 改派，新路线中点即全程 75%。"""
        self._origin = self.value
        self.length = 0.
        self.segments.clear()
        a = xy(pose)
        for wp in waypoints:
            b = xy(wp)
            d = math.dist(a, b)
            if d > 1e-6:
                self.segments.append((a, (b[0]-a[0])/d, (b[1]-a[1])/d, d, self.length))
                self.length += d
            a = b

    def update(self, pose):
        if self.segments:
            candidates = []
            for a, dx, dy, d, offset in self.segments:
                x, y = pose.x - a[0], pose.y - a[1]
                u = max(0., min(d, dx*x + dy*y))
                candidates.append((math.hypot(x-dx*u, y-dy*u), offset+u))
            fraction = min(candidates)[1] / self.length
            self.value = max(self.value, self._origin + (1. - self._origin) * fraction)
        return self.value

    def finish(self):
        """控制器确认到站时完成进度，避免到站容差留下几厘米余程。"""
        self.segments.clear()
        self.length = 0.
        self._origin = self.value = 1.
        return self.value


class Supervisor:
    def __init__(self, mission, routing):
        self.mission = replace(mission, updates=(), progress_updates=())
        self.routing = routing
        self.busy = set()
        self.rack = self.tier = self.color = self.station = None
        self.size_mm = None
        self.frame_time_s = None
        self.events = []
        self.progress = RouteProgress()
        self.reserved = False
        self.failure = ""
        self.emit(0, "ORDER", "收到工单", mission.instruction)

    def emit(self, now, code, title, detail, **data):
        self.events.append(dict(t=round(now, 3), code=code, title=title, detail=detail, **data))
        if code in ("ALLOCATE", "SWITCH", "STOP", "UPDATE", "DEPART", "ARRIVE"):
            print(f"[decision {now:.2f}s] {title}  {detail}", flush=True)

    def stop(self, now, reason):
        if not self.failure:
            self.failure = reason
            self.emit(now, "STOP", "安全停止", reason)
        return False

    def receive(self, now, station, available, source):
        if station not in self.routing.stations:
            raise ValueError(f"未知工位 {station}")
        if self.failure:
            return False
        if self.reserved and station == self.station:
            self.emit(now, "RESERVED", "已到站", f"{station} 已进入放置流程，本单保留工位。")
            return False
        if available:
            self.busy.discard(station)
        else:
            self.busy.add(station)
        status = "可用" if available else "占用"
        self.emit(now, "UPDATE", f"{station} 转为{status}", source, station=station,
                  available=available, progress=round(self.progress.value, 4))
        return not self.reserved

    def schedule_search(self, now, searcher, pose, obstacles):
        """三层扫描仍由原控制器执行，仅对余下架位分配巡检顺序。"""
        if self.failure or self.reserved:
            return
        remaining = searcher.viewpoints[searcher.vp_idx:]
        ids = {v.rack_id for v in remaining}
        if self.mission.rack:
            ids.intersection_update([self.mission.rack])
        options = self.routing.search_options(pose, ids, obstacles)
        best = min((o for o in options if o.cost is not None), key=lambda o: o.cost, default=None)
        if best:
            order = list(best.order)
            remaining.sort(key=lambda v: order.index(v.rack_id) if v.rack_id in order else len(order))
            searcher.viewpoints[searcher.vp_idx:] = remaining
            self.emit(now, "SEARCH", "复算巡架顺序", "优先检查 " + best.id, order=order)

    def observe(self, now, detection, location, color, adaptive, recheck):
        if self.failure or self.reserved:
            return False
        if not detection.valid or detection.source != "camera_vision" or detection.camera_id != "head_cam":
            return self.stop(now, "无法确认有效机载观测")
        rack, tier = location.rack_id, location.shelf_level
        if ((self.mission.color and color != self.mission.color)
                or (self.mission.rack and rack != self.mission.rack)):
            return self.stop(now, "目标不符合工单")
        if recheck and (rack, tier, color) != (self.rack, self.tier, self.color):
            return self.stop(now, "复测与初检目标不一致")
        dims = [round(float(n)*1000., 1) for n in detection.box_size]
        if adaptive:
            if not all(lo <= v <= hi for lo, v, hi in zip((280, 190, 135), dims, (395, 270, 215))):
                return self.stop(now, f"实测 {dims} mm，超出抓取范围")
            if recheck and max(abs(x-y) for x, y in zip(dims, self.size_mm)) > 14:
                return self.stop(now, "复测尺寸变化超过 14 mm，取消伸手")
        self.rack, self.tier, self.color = rack, tier, color
        self.size_mm = dims if adaptive else None
        reused = recheck and detection.frame_time_s == self.frame_time_s
        self.frame_time_s = detection.frame_time_s
        title = "沿用初检观测" if reused else ("复测通过" if recheck else "选定料箱")
        self.emit(now, "RECHECK" if recheck else "FOUND", title,
                  f"{rack} / {tier} / {color}" + (f"  实测 {dims} mm" if adaptive else "  标称箱型"),
                  rack=rack, tier=tier, color=color, size_mm=self.size_mm,
                  frame_time_s=round(self.frame_time_s, 3), reused=reused)
        return True

    def allocate(self, now, pose, obstacles, cause):
        """无可行站时安全停止。普通消息可触发改派，直到进站对正时才预留。"""
        if self.failure:
            return False
        if self.reserved:
            return self.station is not None
        required = self.mission.destination(self.color)
        options = self.routing.station_options(pose, obstacles, required, self.busy, self.mission.strategy)
        viable = [o for o in options if o.cost is not None]
        evidence = dict(options=[o.summary() for o in options], pose=xy(pose),
                        progress=round(self.progress.value, 4), previous=self.station)
        if not viable:
            why = "，".join(f"{o.id} {o.reason}" for o in options)
            self.emit(now, "BLOCKED", "工位均不可用", why, **evidence)
            return self.stop(now, "没有符合工单的运输和退台路线")
        best = min(viable, key=lambda o: (o.cost, o.id))
        current = next((o for o in viable if o.id == self.station), None)
        if current and round(current.cost-best.cost, 4) < SWITCH_MARGIN:
            best = current
        code = "ALLOCATE" if not self.station else ("SWITCH" if self.station != best.id else "KEEP")
        title = ({"ALLOCATE": "预选 ", "SWITCH": f"改派 {self.station} → ", "KEEP": "保留 "}[code]
                 + best.id)
        self.station = best.id
        self.emit(now, code, title, f"{cause}。{best.id} {STRATEGIES[self.mission.strategy]} {best.cost:.2f}",
                  choice=best.id, **evidence)
        return True
