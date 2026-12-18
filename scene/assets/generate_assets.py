"""生成场景标识/警示条纹理（已生成 PNG 随仓库提交，可重复运行覆盖）。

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


def centered_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fnt, fill) -> None:
    box = draw.textbbox((0, 0), text, font=fnt)
    w = box[2] - box[0]
    h = box[3] - box[1]
    draw.text((xy[0] - w / 2, xy[1] - h / 2 - box[1]), text, font=fnt, fill=fill)


def fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, start_size: int, bold: bool = True):
    """从 start_size 开始缩小字号，直到文本宽度不超过 max_width。"""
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


def make_hazard() -> None:
    w, h = 512, 64
    img = Image.new("RGB", (w, h), "#e7b12a")
    d = ImageDraw.Draw(img)
    stripe = 48
    for x in range(-h, w + h, stripe * 2):
        d.polygon([(x, h), (x + stripe, h), (x + stripe + h, 0), (x + h, 0)], fill="#25221d")
    d.rectangle([0, 0, w - 1, h - 1], outline="#1c1a16", width=2)
    img.save(HERE / "hazard_stripe.png")


def make_sign(filename: str, title: str, subtitle: str, width: int, height: int, accent: str = "#e8a12f") -> None:
    img = Image.new("RGB", (width, height), "#20252b")
    d = ImageDraw.Draw(img)
    # subtle panel border
    d.rounded_rectangle([8, 8, width - 9, height - 9], radius=18, outline="#5c646d", width=3)
    d.rectangle([0, 0, 26, height], fill=accent)
    d.rectangle([width - 18, 0, width, height], fill="#3b434c")
    d.line([(46, height - 22), (width - 40, height - 22)], fill=accent, width=4)
    title_font = fit_font(d, title, width - 130, int(height * 0.38), bold=True)
    subtitle_font = fit_font(d, subtitle, width - 130, int(height * 0.15), bold=False)
    left_text(d, (56, 16), title, title_font, "#f3f0e8")
    left_text(d, (58, int(height * 0.66)), subtitle, subtitle_font, "#b9c1c7")
    img.save(HERE / filename)


def make_wall_tile() -> None:
    """可平铺的工业墙板纹理：浅灰墙板 + 细接缝 + 铆钉点。"""
    w = h = 512
    img = Image.new("RGB", (w, h), "#cdd3d8")
    d = ImageDraw.Draw(img)
    # vertical panel joints
    for x in (0, 255, 256, 511):
        d.line([(x, 0), (x, h)], fill="#aeb7bf", width=2)
    # horizontal seam + rivets
    for y in (18, 494):
        d.line([(0, y), (w, y)], fill="#b7c0c7", width=2)
    for x in range(32, w, 64):
        for y in (30, 482):
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill="#8e99a2")
    # subtle panel highlight in the center of each tile
    d.rectangle([6, 6, w - 7, h - 7], outline="#d9dfe4", width=2)
    img.save(HERE / "wall_panel.png")


def main() -> None:
    make_hazard()
    make_sign("sign_a1_cell.png", "A1 智能上料单元", "SMART INBOUND CELL  ·  LINE A → B → C", 1024, 320)
    make_sign("sign_rack.png", "R-01  原料架", "MATERIAL RACK  ·  PICK LEVEL 02", 640, 200)
    make_sign("sign_bench.png", "ST-02  检测上料台", "INSPECTION & PLACEMENT STATION", 640, 200, accent="#58b7a2")
    make_sign("sign_conveyor.png", "B → C  输送线", "CONVEYOR  ·  ASSEMBLY FEED", 640, 200, accent="#d9823b")
    make_wall_tile()
    print("generated:", sorted(p.name for p in HERE.glob("*.png")))


if __name__ == "__main__":
    main()
