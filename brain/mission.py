"""可复现的中文搬运工单。拒绝歧义、未知条件和互相冲突的硬约束。"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml

COLORS = {"blue": "蓝", "red": "红", "green": "绿"}
STRATEGIES = {"balanced": "综合代价", "shortest": "短程优先", "safe": "净空优先"}
DEFAULT_TASK = "寻找周转箱，送到最优工位并返回起点"

# 只支持单箱、单次搬运。整句匹配防止把「不要送到 ST-01」当成正向指令。
_TASK = re.compile(
    r"(?:请)?(?:帮我)?(?:从|把|将|寻找|找到|查找|搬运|取)?"
    r"(?:(R-?\d{1,2})(?:号)?(?:料架|货架)?(?:上)?(?:的)?(?:寻找|找到|取出|取)?)?"
    r"(?:一[个只件])?(?:(红|蓝|绿)(?:色)?(?:的)?|任意(?:颜色的?)?)?(?:周转|料)?箱(?:子)?"
    r"(?:搬运|运送|搬送|转运|放|搬|送|运|配送)?(?:到|至|往)"
    r"(?:(?:指定)?(ST-?\d{1,2})(?:号)?(?:工位|工作台)?|"
    r"(最近|最短|最优|合适|最安全|安全|任意|空闲)?(?:的)?(?:可用|空闲)?(?:工位|工作台))"
    r"(?:(?:完成|放稳|放置|复核)?后?(?:然后|并|再)?(?:返回|回到|回)(?:起点|原点|待机位|原位))?"
)


class _OrderLoader(yaml.SafeLoader):
    """工单及其子节点仅接受唯一的字符串键，不允许 YAML 后项覆盖先前约束。"""

    def construct_mapping(self, node, deep=False):
        keys = set()
        for key, _ in node.value:
            name = self.construct_object(key, deep=deep)
            if not isinstance(name, str) or name in keys:
                raise ValueError(f"工单第 {key.start_mark.line + 1} 行含重复或非字符串字段")
            keys.add(name)
        return super().construct_mapping(node, deep)


@dataclass(frozen=True)
class StationUpdate:
    at_s: float
    station: str
    available: bool


@dataclass(frozen=True)
class ProgressUpdate:
    """达到持箱路程进度时才解析 current，指向当时正在前往的工位。"""

    transport_progress: float
    station: str
    available: bool


@dataclass(frozen=True)
class Mission:
    instruction: str
    color: str | None = None
    rack: str | None = None
    station: str | None = None
    strategy: str = "balanced"
    updates: tuple[StationUpdate, ...] = ()
    color_routes: tuple[tuple[str, str], ...] = ()
    progress_updates: tuple[ProgressUpdate, ...] = ()

    @classmethod
    def parse(cls, text: str = DEFAULT_TASK) -> Mission:
        if not isinstance(text, str) or len(text) > 120:
            raise ValueError("工单必须是一条 120 字以内的中文搬运指令")
        compact = re.sub(r"[\s,。.!、]", "", unicodedata.normalize("NFKC", text).upper())
        match = _TASK.fullmatch(compact)
        if not match:
            raise ValueError(
                f"无法唯一理解工单 {text!r}。示例「把 R-02 的蓝箱送到 ST-01」"
                "或「寻找周转箱，送到最安全的可用工位并返回起点」"
            )
        rack, color, station, choice = match.groups()
        strategy = {"最近": "shortest", "最短": "shortest", "安全": "safe", "最安全": "safe"}
        return cls(
            instruction=text.strip(),
            color=next((key for key, label in COLORS.items() if label == color), None),
            rack=_normalize_id(rack, "R") if rack else None,
            station=_normalize_id(station, "ST") if station else None,
            strategy=strategy.get(choice, "balanced"),
        )

    @classmethod
    def load(cls, path: Path) -> Mission:
        try:
            raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_OrderLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"无法解析 YAML 工单 {path}，请检查缩进与字段") from exc
        fields = {"instruction", "updates", "color_routes"}
        if not isinstance(raw, dict) or "instruction" not in raw or set(raw) - fields:
            raise ValueError("工单 YAML 须含 instruction，可选 updates 和 color_routes")
        mission = cls.parse(raw["instruction"])
        routes = raw.get("color_routes", {})
        if not isinstance(routes, dict) or set(routes) - COLORS.keys():
            raise ValueError("color_routes 只接受 blue、red、green 到工位 ID 的映射")
        changes = raw.get("updates", [])
        if not isinstance(changes, list):
            raise ValueError("updates 应为工位消息列表")
        updates = []
        progress_updates = []
        seen: dict[tuple[str, float], set[str]] = {}
        for item in changes:
            if not isinstance(item, dict) or set(item) not in (
                {"at_s", "station", "available"}, {"transport_progress", "station", "available"},
            ):
                raise ValueError("工位消息须含 station、available，并且只选 at_s 或 transport_progress")
            trigger = "at_s" if "at_s" in item else "transport_progress"
            value, station, available = item[trigger], item["station"], item["available"]
            if type(available) is not bool:
                raise ValueError("available 必须是布尔值")
            if type(value) not in (int, float) or not 0 <= value < math.inf:
                raise ValueError(f"{trigger} 必须是非负有限数值")
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f"{trigger} 数值过大") from exc
            if trigger == "at_s":
                station = _normalize_id(station, "ST")
                updates.append(StationUpdate(value, station, available))
            else:
                if not 0 < value < 1:
                    raise ValueError("transport_progress 必须大于 0 且小于 1")
                if station != "current":
                    station = _normalize_id(station, "ST")
                progress_updates.append(ProgressUpdate(value, station, available))
            # current 的实际指代在发布时才知道。同一进度不能同时设置 current 和具体编号。
            stations = seen.setdefault((trigger, value), set())
            if station in stations or "current" in stations or (station == "current" and stations):
                raise ValueError("同一触发点不能重复更新同一工位或混用 current")
            stations.add(station)
        return replace(
            mission,
            color_routes=tuple((color, _normalize_id(sid, "ST")) for color, sid in routes.items()),
            updates=tuple(sorted(updates, key=lambda update: update.at_s)),
            progress_updates=tuple(sorted(progress_updates, key=lambda update: update.transport_progress)),
        )

    def require_station(self, station: str) -> Mission:
        """显式 --goal-id 始终是硬约束。"""
        station = _normalize_id(station, "ST")
        if self.station and self.station != station:
            raise ValueError("--goal-id 与工单指定工位冲突")
        return replace(self, station=station)

    def validate(self, rack_ids: set[str], station_ids: set[str]) -> None:
        if not rack_ids or not station_ids:
            raise ValueError("任务大脑需要已知料架和工位布局")
        if self.rack is not None and self.rack not in rack_ids:
            raise ValueError(f"工单料架 {self.rack} 不在车间地图中")
        if self.strategy not in STRATEGIES or (self.color is not None and self.color not in COLORS):
            raise ValueError("未知调度策略或颜色")
        for color, destination in self.color_routes:
            if color not in COLORS:
                raise ValueError(f"未知分拣颜色 {color}")
            if self.station and destination != self.station and self.color in (None, color):
                raise ValueError("颜色分拣规则与指定工位冲突")
        ids = {u.station for u in self.updates} | {sid for _, sid in self.color_routes}
        ids.update(u.station for u in self.progress_updates if u.station != "current")
        if self.station:
            ids.add(self.station)
        if ids - station_ids:
            raise ValueError(f"未知工位 {sorted(ids - station_ids)}")

    def destination(self, observed_color: str) -> str | None:
        return self.station or dict(self.color_routes).get(observed_color)

    def public_spec(self) -> dict:
        # 在线调度和可视化只接收已到达的工位通知。
        return {k: v for k, v in asdict(self).items() if k not in {"updates", "progress_updates"}}


def _normalize_id(raw: str, prefix: str) -> str:
    if not isinstance(raw, str) or not re.fullmatch(rf"{prefix}-?\d{{1,2}}", raw.strip().upper()):
        raise ValueError(f"无法识别编号 {raw!r}，请使用 {prefix}-01 等格式")
    number = int(raw.strip().upper().removeprefix(prefix).lstrip("-"))
    return f"{prefix}-{number:02d}"
