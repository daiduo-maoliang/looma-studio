"""Print-resolution order-16 evidence plate. No plots are inferred or imputed."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

BG = "#f7f6f0"
INK, MUTED = "#162e35", "#4c6568"
RULE, TEAL, OCHRE = "#cfdbd8", "#087768", "#b96533"
LIGHT, DARK = "#ffffff", "#14282e"
SCENES = (("garden8", "Garden", 8), ("building12", "Building", 12))


@lru_cache(maxsize=48)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _text(draw: ImageDraw.ImageDraw, x: int, y: int, value: str, size: int, *,
          fill: str = INK, bold: bool = False, anchor: str = "lt") -> None:
    draw.text((x, y), value, font=_font(size, bold), fill=fill, anchor=anchor)


def _read(file: Path) -> Image.Image:
    with Image.open(file) as im:
        return im.convert("RGB")


def _cut_detail(im: Image.Image) -> Image.Image:
    """Same fixed equator-centred 120x48 native pixels for every solution."""
    half, h = 60, 48
    if im.width < 2 * half or im.height < h:
        raise ValueError("Not enough native pixels to present matching 4x crops")
    top = (im.height - h) // 2
    strip = Image.new("RGB", (2 * half, h))
    strip.paste(im.crop((im.width - half, top, im.width, top + h)))
    strip.paste(im.crop((0, top, half, top + h)), (half, 0))
    return strip.resize((480, 192), Image.Resampling.NEAREST)


def _scene(canvas: Image.Image, draw: ImageDraw.ImageDraw, y: int, root: Path, idx: int) -> None:
    scene, name, count = SCENES[idx]
    folder = root / scene
    pano = _read(folder / "ba_circular.png")
    planet = _read(folder / "planet.png")
    chain = _read(folder / "chain_flat.png")
    if chain.size != pano.size:
        raise ValueError("Pairwise crop comparison requires same-size panoramas")
    x = 70
    draw.rounded_rectangle((x, y, x + 47, y + 41), radius=8, fill=INK)
    _text(draw, x + 23, y + 20, f"{idx+1:02}", 22, fill=LIGHT, bold=True, anchor="mm")
    _text(draw, x + 63, y + 7, name, 30, bold=True)
    _text(draw, x + 267, y + 12, f"{count} virtual pinholes   /   360° sweep", 21, fill=MUTED)
    top = y + 64
    # Use the entire 2:1 plate, not a cylindrical crop of the equatorial belt.
    pw, ph = 1060, 530
    plate = ImageOps.pad(pano, (pw, ph), Image.Resampling.LANCZOS, color=DARK)
    canvas.paste(plate, (x, top))
    _text(draw, x, top + ph + 13, "01 / GLOBAL BA + CIRCULAR BLEND", 19, bold=True, fill=TEAL)
    _text(draw, x + pw, top + ph + 13, f"Equirectangular   •   {pano.width} × {pano.height} px",
          19, anchor="rt", fill=MUTED)

    px, side = 1153, 530
    canvas.paste(ImageOps.contain(planet, (side, side), Image.Resampling.LANCZOS), (px, top))
    _text(draw, px, top + ph + 13, "02 / NADIR STEREOGRAPHIC", 19, bold=True, fill=TEAL)

    dx = 1716
    for offs, source, title, colour in [(0, chain, "CHAIN   /   FLAT FEATHER", OCHRE),
                                         (277, pano, "GLOBAL BA   /   CIRCULAR", TEAL)]:
        sy = top + offs
        _text(draw, dx, sy + 2, title, 19, bold=True, fill=colour)
        # Marker is outside the data. One centre column to either side of it
        # belongs to opposite ends of the original raster.
        cx = dx + 240
        draw.polygon([(cx - 6, sy + 27), (cx + 6, sy + 27), (cx, sy + 35)], fill=colour)
        canvas.paste(_cut_detail(source), (dx, sy + 37))
    _text(draw, dx, top + ph + 13, "03 / MERIDIAN DETAIL", 19, bold=True, fill=TEAL)
    _text(draw, dx + 480, top + ph + 13, "native 4×", 19, fill=MUTED, anchor="rt")


def _chart(draw: ImageDraw.ImageDraw, x: int, y: int, index: dict,
           title: str, units: str, key: str, geometric: bool) -> None:
    methods = ("chain_flat", "ba_flat") if geometric else ("ba_flat", "ba_circular")
    labels = ("Chain", "Global BA") if geometric else ("Flat", "Circular")
    values = [(name, [index[scene, m][key] for m in methods]) for scene, name, _ in SCENES]
    numbers = [float(v) for _, vs in values for v in vs if v not in (None, "")]
    maximum = max(numbers, default=0) or 1.
    draw.rounded_rectangle((x, y, x + 515, y + 305), radius=13, fill=LIGHT, outline=RULE, width=2)
    _text(draw, x + 21, y + 17, title, 25, bold=True)
    _text(draw, x + 21, y + 54, units, 19, fill=MUTED)
    for i, (name, vs) in enumerate(values):
        top = y + 93 + i * 102
        _text(draw, x + 21, top, name, 17, fill=MUTED, bold=True)
        for j, (val, lbl, color) in enumerate(zip(vs, labels, (OCHRE, TEAL))):
            sy = top + 32 + j * 27
            _text(draw, x + 21, sy, lbl, 17, anchor="lm")
            left = x + 114
            draw.line((left, sy, left + 277, sy), fill=RULE, width=1)
            finite = val not in (None, "")
            if finite:
                length = round(277 * float(val) / maximum)
                if length > 0:
                    draw.rectangle((left, sy - 5, left + length, sy + 5), fill=color)
            _text(draw, x + 494, sy, f"{float(val):.3g}" if finite else "n/a", 19,
                  bold=True, anchor="rm")


def overview(out: Path, rows: list[dict]) -> None:
    """Compose both full plates, planets, matched 4x cut strips and CSV metrics."""
    out = Path(out)
    index = {(r["scene"], r["method"]): r for r in rows}
    canvas = Image.new("RGB", (2266, 1975), BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 2266, 13), fill=TEAL)
    _text(draw, 70, 45, "XIYUAN    /    COMPUTATIONAL PHOTOGRAPHY", 22, bold=True, fill=TEAL)
    _text(draw, 2196, 45, "FIELD NOTES     /     ORDER 16", 22, anchor="rt", fill=MUTED)
    _text(draw, 66, 96, "Closing the spherical loop", 74, bold=True)
    _text(draw, 70, 197,
          "Real photographic textures, virtual 360° camera rings. Black polar caps are unobserved; they are not filled.",
          27, fill=MUTED)
    draw.line((70, 254, 2196, 254), fill=RULE, width=2)
    _scene(canvas, draw, 278, out, 0)
    draw.line((70, 922, 2196, 922), fill=RULE, width=2)
    _scene(canvas, draw, 945, out, 1)
    draw.line((70, 1590, 2196, 1590), fill=RULE, width=2)
    _text(draw, 70, 1608, "Paired measurements", 29, bold=True)
    _text(draw, 2196, 1617,
          "Independent zero-based scale per panel   /   Seam comparisons use the same BA poses",
          20, fill=MUTED, anchor="rt")
    for i, (title, units, key, geo) in enumerate([
        ("Feature reprojection", "RMSE   /   sensor px", "reprojection_rmse_px", True),
        ("Loop closure", "angular discrepancy   /   deg", "loop_error_deg", True),
        ("Cut luminance", "absolute jump   /   luma levels", "boundary_luma_jump", False),
        ("Chart-cut sensitivity", "same rays, relocated   /   MAE (DN)", "relocated_cut_mae_dn", False),
    ]):
        _chart(draw, 70 + 537 * i, 1654, index, title, units, key, geo)
    canvas.save(out / "spherical_360_overview.png", dpi=(160, 160))
