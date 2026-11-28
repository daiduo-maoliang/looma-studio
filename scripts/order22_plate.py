"""Render the Order 22 evidence plate from measured results only (Pillow + CV)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG, PANEL, FG, DIM = "#111C28", "#172635", "#EDF2F3", "#A5B7C6"
MST, OPT, HAIR = "#F6B17B", "#71DFC5", "#355067"


@dataclass
class PlateRow:
    label: str
    rows: int
    cols: int
    tiles: list[np.ndarray]
    graph: dict[str, Any]
    mosaic: np.ndarray
    mask: np.ndarray
    aligned: list[np.ndarray]
    reference_junction: np.ndarray
    scores: list[dict]
    output_to_reference: np.ndarray


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Use a system sans where available; Pillow's embedded font is the fallback."""
    try:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def put(draw: ImageDraw.ImageDraw, xy: tuple[int, int], s: str,
        size: int = 20, color: str = FG, bold: bool = False) -> None:
    draw.text(xy, s, fill=color, font=font(size, bold))


def rgb(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def fit(page: Image.Image, im: Image.Image, box: tuple[int, int, int, int]) -> tuple[int, int, float]:
    x, y, w, h = box
    k = min(w/im.width, h/im.height)
    wh = tuple(max(1, round(k*p)) for p in im.size)
    origin = (x+(w-wh[0])//2, y+(h-wh[1])//2)
    page.paste(im.resize(wh, Image.Resampling.LANCZOS), origin)
    return *origin, k


def inputs(page: Image.Image, d: ImageDraw.ImageDraw, row: PlateRow, y: int) -> None:
    ncols = row.cols
    w, h = 273//ncols, 254//row.rows
    for k, tile in enumerate(row.tiles):
        x, yy = 40 + k % ncols*w, y + k//ncols*h
        fit(page, rgb(tile), (x, yy, w-5, h-5))
        d.rounded_rectangle((x+2, yy+2, x+27, yy+27), radius=5, fill=BG)
        put(d, (x+7, yy+4), str(k), 17, FG, True)
    put(d, (40, y+269), "Input index, not grid ID", 17, DIM)


def topology(d: ImageDraw.ImageDraw, row: PlateRow, y: int) -> None:
    nodes = row.graph["nodes"]
    centers = np.array([v["center"] for v in nodes])
    delta = np.ptp(centers, axis=0)
    scale = min(205/max(1,delta[0]), 188/max(1,delta[1]))
    pts = (centers-(centers.max(0)+centers.min(0))*.5)*scale + [458, y+117]
    coords = {v["id"]: tuple(map(int, p)) for p, v in zip(pts, nodes)}
    edges = row.graph["edges"]
    for e in sorted(edges, key=lambda e: e["tree"]):
        d.line([coords[e["i"]], coords[e["j"]]], fill=MST if e["tree"] else OPT,
               width=4 if e["tree"] else 2)
    for i, (x, yy) in coords.items():
        d.ellipse((x-14, yy-14, x+14, yy+14), fill=FG, outline=BG, width=2)
        d.text((x, yy), str(i), anchor="mm", font=font(15, True), fill=BG)
    put(d, (332, y+242), f"{len(edges)} edges   /   rank {len(edges)-len(nodes)+1}", 19, FG, True)
    put(d, (332, y+269), "Tree", 17, MST, True)
    put(d, (388, y+269), "+  loop constraints", 17, OPT)


def final_view(page: Image.Image, d: ImageDraw.ImageDraw, row: PlateRow, y: int) -> None:
    bgr = row.mosaic.copy()
    bgr[row.mask == 0] = (53, 38, 23)
    x, yy, scale = fit(page, rgb(bgr), (607, y-5, 565, 300))
    ctr = row.reference_junction.round().astype(int)
    # Draw actual projection of the detail window into the unaligned result.
    corners = ctr + np.array([[-32,-32], [32,-32], [32,32], [-32,32]], dtype=float)
    hull = cv2.perspectiveTransform(corners.reshape(-1,1,2),
                                     np.linalg.inv(row.output_to_reference)).reshape(-1,2)
    polygon = [tuple(np.round([x,yy]+pt*scale).astype(int)) for pt in hull]
    d.line([*polygon, polygon[0]], fill=MST, width=3)


def zoom(page: Image.Image, d: ImageDraw.ImageDraw, row: PlateRow, y: int) -> None:
    x, yy = row.reference_junction.round().astype(int)
    for arm, im, xx, col in zip(("MST / MEAN", "GLOBAL / MB"), row.aligned, (1208, 1480), (MST, OPT)):
        patch = rgb(im[yy-32:yy+32, x-32:x+32])
        if patch.size != (64, 64):
            raise ValueError("Detail crop lacks support")
        page.paste(patch.resize((256, 256), Image.Resampling.NEAREST), (xx, y+4))
        d.rectangle((xx, y+3, xx+255, y+259), outline=col, width=2)
        put(d, (xx, y+269), arm, 18, col, True)


def chart(d: ImageDraw.ImageDraw, row: PlateRow, y: int) -> None:
    a,b = row.scores
    for idx,(key,title,prec,unit) in enumerate((
            ("loop_rmse_px","Loop RMSE",3," px"), ("gt_junction_rmse_px","GT crossing",3," px"),
            ("ssim","SSIM",4,""), ("psnr_db","PSNR",2," dB"))):
        vals = [a[key], b[key]]
        maxv = 1. if key == "ssim" else max(max(vals)*1.07, 1e-8)
        yy = y+idx*73
        put(d, (1780, yy), title, 18, DIM)
        for j,(v,col) in enumerate(zip(vals, (MST, OPT))):
            yb = yy+28+j*17
            d.line((1781,yb,2018,yb), fill=HAIR, width=3)
            d.line((1781,yb,1781+max(1,round(237*v/maxv)),yb), fill=col, width=7)
            put(d, (2045, yb-11), f"{v:.{prec}f}{unit}", 16, col, True)
    put(d, (2211, y+30), "Loops / crossing", 17, DIM)
    put(d, (2211, y+57), "Lower is better", 18, FG)
    put(d, (2211, y+146), "SSIM / PSNR", 17, DIM)
    put(d, (2211, y+173), "Higher is better", 18, FG)
    put(d, (2211, y+244), "Matched scales", 17, DIM)
    put(d, (2211, y+267), "within each pair", 17, DIM)


def draw_overview(rows: list[PlateRow], dest: Path) -> None:
    """No generated imagery or invented feature positions; each mark is data driven."""
    page = Image.new("RGB", (2432, 272+415*len(rows)), BG)
    d = ImageDraw.Draw(page)
    put(d,(40,16),"XIYUAN   /   VISION SYSTEMS                                     EVALUATION NOTE    022",17,OPT,True)
    put(d,(37,44),"Unordered 2D mosaic   /   Closing the loop",48,FG,True)
    put(d,(40,110),"Three native photographic rasters   •   Controlled captures with known geometry   •   Independent MST and global runs",
        23,DIM)
    for x, label in ((40,"01   SHUFFLED TILES"), (332,"02   OVERLAP GRAPH"), (607,"03   GLOBAL MOSAIC"),
                     (1208,"04   SAME CROSSING   /   4x"), (1780,"05   MEASURED COMPARISON")):
        put(d, (x, 164), label, 18, OPT, True)
    for i, r in enumerate(rows):
        y = 204 + i*415
        d.rounded_rectangle((20,y,2410,y+397),radius=12,fill=PANEL)
        put(d, (40,y+16), f"0{i+1}    {r.label}    /    {r.rows} x {r.cols}", 26, FG, True)
        put(d, (1208,y+21), "64 x 64 reference pixels   •   nearest-neighbor enlargement", 18, DIM)
        d.line((40,y+59,2390,y+59),fill=HAIR)
        body = y+78
        inputs(page,d,r,body)
        topology(d,r,body)
        final_view(page,d,r,body)
        zoom(page,d,r,body)
        chart(d,r,body)
    put(d,(40,page.height-50),"Amber = MST + uncorrected mean.   Mint = all-edge optimization + exposure + multiband.   Same GT support for both image scores; all four-way junctions scored, first shown.",
        20, DIM)
    page.save(dest)
