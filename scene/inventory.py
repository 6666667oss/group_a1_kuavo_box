"""可选的料箱清单与场景编译，仅用于布置 MuJoCo 和核验结果。"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml


def _triple(values, label):
    if (not isinstance(values, (list, tuple)) or len(values) != 3
            or not all(type(x) in (int, float) and math.isfinite(x) for x in values)):
        raise ValueError(f"{label} 需要三个有限数")
    return tuple(float(x) for x in values)


def validate_size(size_m) -> tuple[float, float, float]:
    """建模范围包含超出双臂作业范围的尺寸，以便测试拒抓。"""
    length, depth, height = _triple(size_m, "size_m")
    if not (.22 <= length <= .50 and .16 <= depth <= .32 and .11 <= height <= .27
            and length >= depth + .025 - 1e-9):
        raise ValueError("料箱跨度、深度、高度分别需在 0.22–0.50、0.16–0.32、0.11–0.27 m 内，跨度须比深度多至少 25 mm")
    return length, depth, height


@dataclass(frozen=True)
class BinSpec:
    rack: str
    color: str
    size_m: tuple[float, float, float]  # 夹持跨度、深度、高度（m）
    offset: tuple[float, float, float] = (0., 0., 0.)  # dx, dy (m), yaw (deg)
    shelf_level: str = "mid"

    @classmethod
    def parse(cls, row: dict) -> BinSpec:
        required = {"rack", "color", "size_m"}
        if (not isinstance(row, dict) or not required <= row.keys()
                or row.keys() - required - {"offset", "shelf_level"}):
            raise ValueError("每个料箱需有 rack、color、size_m，可选 offset 和 shelf_level")
        return cls(row["rack"], row["color"], validate_size(row["size_m"]),
                   _triple(row.get("offset", (0., 0., 0.)), "offset"), row.get("shelf_level", "mid"))

    def shelf_height(self, scene: dict) -> float:
        rack = scene["rack"]
        for level in rack.get("shelf_levels", ()):
            if level["id"] == self.shelf_level:
                return float(level["height_m"])
        if self.shelf_level == "mid" and not rack.get("shelf_levels"):
            return float(rack["pick_shelf_height_m"])
        raise ValueError(f"未找到货架层 {self.shelf_level}")

    def validate(self, scene: dict) -> None:
        if (self.rack not in [r["id"] for r in scene["pick_racks"]]
                or self.color not in ("red", "green", "blue")):
            raise ValueError("无效架号或箱色")
        self.shelf_height(scene)
        length, depth, _ = validate_size(self.size_m)
        dx, dy, yaw = _triple(self.offset, "offset")
        if not (abs(dx) <= .06 and abs(dy) <= .12 and abs(yaw) <= 20.):
            raise ValueError("箱体偏移或偏航超出场景扰动范围")
        c, s = math.cos(math.radians(yaw)), abs(math.sin(math.radians(yaw)))
        rack = scene["rack"]
        hx = abs(rack["position_world"][0] - rack["front_edge_x_m"])
        if self.shelf_level == "high":
            hx = min(hx, .185)  # 三层模型 L3 板半深度
        if (abs(dx) + .5 * (depth*c + length*s) > hx - .01 + 1e-8
                or abs(dy) + .5 * (length*c + depth*s) > rack["half_width_y_m"] - rack["pillar_margin_m"]):
            raise ValueError(f"{self.rack} 的箱体底面超出架板安全边界")

    def pose(self, scene: dict) -> list[float]:
        x, y, _ = next(r["position_world"] for r in scene["pick_racks"] if r["id"] == self.rack)
        dx, dy, yaw_deg = self.offset
        z = self.shelf_height(scene) + self.size_m[2] / 2
        a = math.radians(yaw_deg) / 2
        return [x + dx, y + dy, z, math.cos(a), 0., 0., math.sin(a)]


def validate_bins(bins: tuple[BinSpec, ...], scene: dict) -> None:
    if not 1 <= len(bins) <= len(scene["pick_racks"]):
        raise ValueError("请选择 1 至 4 只料箱")
    for spec in bins:
        spec.validate(scene)
    if len({item.rack for item in bins}) != len(bins):
        raise ValueError("每个架位只能布置一个箱体")


def load_bins(path: Path, scene: dict) -> tuple[BinSpec, ...]:
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("请提供料箱列表")
    bins = tuple(BinSpec.parse(row) for row in rows)
    validate_bins(bins, scene)
    return bins


def body_name(i: int) -> str:
    # 编号仅表示建模顺序。第一只保留原名，兼容原有关节映射。
    return f"crate_{i+1}" if i else "blue_box"


def _numbers(values) -> str:
    return " ".join(f"{v:.12g}" for v in values)


def compile_bins(path: Path, bins: tuple[BinSpec, ...], scene: dict,
                 box_size: tuple[float, float, float] | None = None) -> mujoco.MjModel:
    """编译独立惯量、刚体、双手摩擦对。单箱变尺寸时仍由原有 reset 选择架位、层高和颜色。"""
    if bins:
        validate_bins(bins, scene)
    # 原始 MJCF 注释含命令行选项（两个连字符），MuJoCo 接受但 ElementTree 会拒收。
    text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf8"), flags=re.DOTALL)
    xml = ET.fromstring(text)
    world = xml.find("worldbody")
    template = world.find("body[@name='blue_box']")
    if template is None:
        raise ValueError("当前场景缺少周转箱模板")
    contact = xml.find("contact")
    pairs = list(contact.findall("pair")) if contact is not None else []
    compiler = xml.find("compiler")
    for key in ("meshdir", "texturedir"):
        if key in compiler.attrib:
            compiler.set(key, (path.parent / compiler.get(key)).resolve().as_posix() + "/")
    for include in xml.iter("include"):
        include.set("file", (path.parent / include.get("file")).resolve().as_posix())

    # 从同一份未缩放模板生成各箱，保持库存顺序与每箱尺寸无关。
    original = deepcopy(template)
    sizes = [s.size_m for s in bins] if bins else [validate_size(box_size)]
    for i, size in enumerate(sizes):
        name = body_name(i)
        body = template if not i else deepcopy(original)
        if i:
            world.append(body)
            for pair in pairs:
                if any(pair.get(k, "").startswith("blue_box_") for k in ("geom1", "geom2")):
                    copy = deepcopy(pair)
                    for k in ("geom1", "geom2"):
                        copy.set(k, pair.get(k).replace("blue_box", name, 1))
                    contact.append(copy)
        body.set("name", name)
        body.find("freejoint").set("name", name + "_freejoint")
        if bins:
            xyz = bins[i].pose(scene)
            body.set("pos", _numbers(xyz[:3]))
            body.set("quat", _numbers(xyz[3:]))
        length, depth, height = size
        scale = np.array([depth/.24, length/.34, height/.18])
        inertia = body.find("inertial")
        if not np.all(scale == 1.):
            mass = float(inertia.get("mass"))
            inertia.set("diaginertia", _numbers(mass / 12 * np.array([
                length**2 + height**2, depth**2 + height**2, depth**2 + length**2,
            ])))
        for g in body.findall("geom"):
            g.set("name", g.get("name").replace("blue_box", name, 1))
            for attr in ("size", "pos"):
                g.set(attr, _numbers(np.fromstring(g.get(attr), sep=" ") * scale))
    return mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
