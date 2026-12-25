"""生成工业厂房、箱体/托盘/输送带/工作台材质与极简工位铭牌纹理。

在 WSL/Linux 下运行：
    python scene/assets/generate_assets.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WIN_FONT_BOLD = Path("/mnt/c/Windows/Fonts/msyhbd.ttc")
WIN_FONT = Path("/mnt/c/Windows/Fonts/msyh.ttc")
LINUX_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    for candidate in (WIN_FONT_BOLD if bold else WIN_FONT, WIN_FONT_BOLD, WIN_FONT, LINUX_FONT):
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


def fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, start_size: int, bold: bool = True):
    size = start_size
    while size > 10:
        fnt = font(size, bold=bold)
        box = draw.textbbox((0, 0), text, font=fnt)
        if box[2] - box[0] <= max_width:
            return fnt
        size -= 1
    return font(10, bold=bold)


def left_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fnt, fill) -> None:
    box = draw.textbbox((0, 0), text, font=fnt)
    draw.text((xy[0], xy[1] - box[1]), text, font=fnt, fill=fill)


def make_floor_epoxy() -> None:
    """明亮哑光工业环氧/混凝土地坪：柔和浅灰 + 伸缩缝网格。"""
    w = h = 512
    img = Image.new("RGB", (w, h), "#d4d8dc")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 255, 255], fill="#d6dade")
    d.rectangle([256, 0, 511, 255], fill="#d1d5d9")
    d.rectangle([0, 256, 255, 511], fill="#d2d6da")
    d.rectangle([256, 256, 511, 511], fill="#d5d9dd")
    for pos in (0, 256, 511):
        d.line([(pos, 0), (pos, h)], fill="#b8bfc6", width=2)
        d.line([(0, pos), (w, pos)], fill="#b8bfc6", width=2)
    for pos in (128, 384):
        d.line([(pos, 0), (pos, h)], fill="#c8ced4", width=1)
        d.line([(0, pos), (w, pos)], fill="#c8ced4", width=1)
    img.save(HERE / "floor_epoxy.png")


def make_wall_tile() -> None:
    """明亮浅灰工业夹芯墙板纹理：竖向板缝 + 铆钉细节。"""
    w = h = 512
    img = Image.new("RGB", (w, h), "#dfe3e7")
    d = ImageDraw.Draw(img)
    for x in (0, 128, 256, 384, 511):
        d.line([(x, 0), (x, h)], fill="#c5ccd3", width=2)
    for y in (12, 500):
        d.line([(0, y), (w, y)], fill="#cdd3d9", width=2)
    for x in range(64, w, 128):
        for y in (24, 488):
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill="#a5aeb7")
    img.save(HERE / "wall_panel.png")


def make_carton_box() -> None:
    """瓦楞纸箱纹理：牛皮纸纤维纹 + 封箱胶带 + 白色物流条码签（零高饱和红蓝绿）。"""
    w = h = 512
    img = Image.new("RGB", (w, h), "#b8956a")
    d = ImageDraw.Draw(img)
    # 轻微瓦楞纸横纹
    for y in range(0, h, 8):
        col = "#b49166" if (y // 8) % 2 == 0 else "#bc9a6f"
        d.line([(0, y), (w, y)], fill=col, width=2)
    # 边沿微暗折痕
    d.rectangle([4, 4, w - 5, h - 5], outline="#9a7a52", width=6)
    # 中央封箱透明/浅褐胶带带
    d.rectangle([0, h // 2 - 22, w, h // 2 + 22], fill="#cbb089")
    d.line([(0, h // 2), (w, h // 2)], fill="#8a6c48", width=3)
    d.line([(0, h // 2 - 22), (w, h // 2 - 22)], fill="#a78a63", width=2)
    d.line([(0, h // 2 + 22), (w, h // 2 + 22)], fill="#a78a63", width=2)
    # 右上角白色物流标签与条码线
    d.rectangle([330, 56, 466, 156], fill="#eceae4", outline="#7a746c", width=2)
    d.rectangle([344, 70, 452, 86], fill="#4a4845")
    for bx in range(346, 450, 7):
        bw = 3 if (bx // 7) % 2 == 0 else 2
        d.rectangle([bx, 98, bx + bw, 142], fill="#2e2d2b")
    img.save(HERE / "carton_box.png")


def make_pallet_wood() -> None:
    """木托盘板材纹理：暖木色 + 木板拼缝 + 钉头点。"""
    w = h = 512
    img = Image.new("RGB", (w, h), "#a8875b")
    d = ImageDraw.Draw(img)
    plank_h = 102
    tones = ("#ab8a5e", "#a28156", "#ae8e62", "#9f7e53", "#a7865a")
    for idx in range(5):
        y0 = idx * plank_h
        y1 = min(h, y0 + plank_h - 6)
        d.rectangle([0, y0, w, y1], fill=tones[idx])
        for gy in range(y0 + 10, y1, 14):
            d.line([(0, gy), (w, gy)], fill="#96764d", width=1)
        # 钉点
        for nx in (36, 256, 476):
            d.ellipse([nx - 4, y0 + 24, nx + 4, y0 + 32], fill="#5c4b37")
            d.ellipse([nx - 4, y1 - 32, nx + 4, y1 - 24], fill="#5c4b37")
        d.rectangle([0, y1, w, min(h, y0 + plank_h)], fill="#6c563b")
    img.save(HERE / "pallet_wood.png")


def make_bench_top() -> None:
    """工业工作台防静电复合木纹台面纹理。"""
    w = h = 512
    img = Image.new("RGB", (w, h), "#a79986")
    d = ImageDraw.Draw(img)
    for y in range(0, h, 12):
        tone = "#a49683" if (y // 12) % 2 == 0 else "#ab9d8a"
        d.line([(0, y), (w, y)], fill=tone, width=4)
    d.rectangle([6, 6, w - 7, h - 7], outline="#857867", width=6)
    img.save(HERE / "bench_top.png")


def make_conveyor_belt() -> None:
    """工业输送带纹理：深灰哑光橡胶 + 横向防滑筋条 + 两侧导向边。"""
    w = h = 512
    img = Image.new("RGB", (w, h), "#282b30")
    d = ImageDraw.Draw(img)
    for x in range(0, w, 32):
        d.rectangle([x, 0, x + 6, h], fill="#353940")
    d.rectangle([0, 0, w, 18], fill="#1e2126")
    d.rectangle([0, h - 18, w, h], fill="#1e2126")
    img.save(HERE / "conveyor_belt.png")


def make_hazard() -> None:
    w, h = 512, 64
    img = Image.new("RGB", (w, h), "#d9a72e")
    d = ImageDraw.Draw(img)
    stripe = 48
    for x in range(-h, w + h, stripe * 2):
        d.polygon([(x, h), (x + stripe, h), (x + stripe + h, 0), (x + h, 0)], fill="#2b2926")
    d.rectangle([0, 0, w - 1, h - 1], outline="#23211e", width=2)
    img.save(HERE / "hazard_stripe.png")


def make_station_tag(
    filename: str,
    code: str,
    label: str,
    width: int = 512,
    height: int = 160,
    accent: str = "#d6982e",
) -> None:
    img = Image.new("RGB", (width, height), "#262b31")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 18, height], fill=accent)
    d.rectangle([1, 1, width - 2, height - 2], outline="#4b535c", width=3)
    code_font = fit_font(d, code, width - 60, int(height * 0.44), bold=True)
    label_font = fit_font(d, label, width - 60, int(height * 0.20), bold=False)
    left_text(d, (38, 16), code, code_font, "#eef0f2")
    left_text(d, (40, int(height * 0.65)), label, label_font, "#b0b8c0")
    img.save(HERE / filename)


def main() -> None:
    make_floor_epoxy()
    make_wall_tile()
    make_carton_box()
    make_pallet_wood()
    make_bench_top()
    make_conveyor_belt()
    make_hazard()
    make_station_tag("sign_rack.png", "R-01", "PICK RACK  ·  BAY 01", accent="#d9962b")
    make_station_tag("sign_rack_02.png", "R-02", "PICK RACK  ·  BAY 02", accent="#d9962b")
    make_station_tag("sign_rack_03.png", "R-03", "PICK RACK  ·  BAY 03", accent="#d9962b")
    make_station_tag("sign_rack_04.png", "R-04", "PICK RACK  ·  BAY 04", accent="#d9962b")
    make_station_tag("sign_bench.png", "ST-01", "LINE BENCH  ·  DROP 01", accent="#d9a62b")
    make_station_tag("sign_bench_02.png", "ST-02", "EAST STATION  ·  DROP 02", accent="#d9a62b")
    print("generated:", sorted(p.name for p in HERE.glob("*.png")))


if __name__ == "__main__":
    main()
