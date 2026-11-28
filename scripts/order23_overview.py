"""PIL press sheet built from measured segments and native, lossless eraser outputs."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xiyuan_mvp.image_io import read_image


PAPER, INK, MUTE = "#f5f3ec", "#182c32", "#526366"
LINE, TEAL, RUST = "#c4cbc4", "#00675e", "#a63923"


@lru_cache(maxsize=32)
def _font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _label(d, x, y, msg, size=20, color=INK, bold=False):
    d.text((x,y), msg, font=_font(size, bold), fill=color, anchor="lt")


def _place(canvas, im, box):
    x, y, w, h = box
    frac = min(w/im.shape[1], h/im.shape[0])
    size = max(1, round(im.shape[1]*frac)), max(1, round(im.shape[0]*frac))
    im = cv2.resize(im, size, interpolation=cv2.INTER_AREA if frac <= 1 else cv2.INTER_LINEAR)
    ImageDraw.Draw(canvas).rectangle((x,y,x+w-1,y+h-1), fill="#e5e7df")
    canvas.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)),
                 (x+(w-size[0])//2, y+(h-size[1])//2))


def _overlay(im, lines, color):
    im = im.copy()
    # Display a limited number of long lines; metrics use the entire measured family.
    for x,y,u,v in sorted(lines, key=lambda q: -np.hypot(q[0]-q[2],q[1]-q[3]))[:42]:
        cv2.line(im, (round(x),round(y)), (round(u),round(v)), color,
                 max(2,round(im.shape[1]/560)), cv2.LINE_AA)
    return im


def _context(im, xyxy):
    """One identical native-pixel detail window for all methods in a row."""
    x,y,r,b = xyxy
    h,w = im.shape[:2]
    hh = min(h, max(round((b-y)*1.75), round((r-x)*1.65/1.62)))
    ww = min(w, round(1.62*hh))
    l = np.clip((x+r-ww)//2, 0, w-ww)
    t = np.clip((y+b-hh)//2, 0, h-hh)
    return np.s_[t:t+hh, l:l+ww]


def build_overview(out, geom, views, edits):
    plate = Image.new("RGB", (1892, 1984), PAPER)
    d = ImageDraw.Draw(plate)
    _label(d, 48, 37, "XIYUAN  /  PHOTOGRAPHIC SYSTEMS                                      FIELD STUDY    23", 21, TEAL, True)
    _label(d, 46, 77, "Straight lines, locked pixels", 61, INK, True)
    _label(d, 50, 155, "Measured corrections on real photography    /    native-image diagnostics, matched detail windows", 22, MUTE)
    d.line((48,203,1844,203), fill=INK, width=3)
    _label(d, 48, 226, "01   /   UPRIGHT", 24, TEAL, True)
    _label(d, 415, 229, "SOURCE     /     red consensus edges", 20, RUST, True)
    _label(d, 1138, 229, "RECTIFIED     /     green redetections", 20, TEAL, True)
    descriptions = ("Native stitched tilt", "Controlled extra roll", "Known upward camera")
    for j, ((a,b), row) in enumerate(zip(views[:3],geom["cases"][:3])):
        y = 276 + j*249
        _label(d, 48,y+7, f"A.{j+1:02}", 19, MUTE, True)
        _label(d, 48,y+41,row["title"],29, INK, True)
        _label(d, 48,y+84,descriptions[j],19, MUTE)
        for k,(lbl,key) in enumerate((("Vertical","vertical_mean_deg"),("Median V","vertical_median_deg"),
                                       ("Horizontal","horizontal_mean_deg"))):
            a0,b0 = (row[s][key] for s in ("before","after"))
            _label(d, 48,y+122+32*k, lbl,18,MUTE)
            _label(d, 181,y+119+32*k, f"{a0:.2f}°  →  {b0:.2f}°", 21, INK, True)
        for x, img, s, col in ((407,a,"before",(41,54,255)), (1134,b,"after",(79,248,103))):
            _place(plate, _overlay(img, row[s]["vertical_lines"], col), (x,y,710,224))
        d.line((48,y+235,1844,y+235), fill=LINE)

    y = 1033
    guard = geom["cases"][3]
    lev = geom["level_only_control"]["physical_roll_abs_deg"]
    _place(plate, views[3][0], (48,y,186,93))
    _label(d, 254,y+7,"NATURAL SCENE   /   NO VERTICAL CONSENSUS",17,TEAL,True)
    _label(d, 254,y+41, f"Kloofendal hills   ·   {'byte-identical return' if guard['byte_identical'] else 'output changed'}",23,INK,True)
    _label(d, 989,y+7,"CALIBRATED LEVEL-ONLY CONTROL   /   SAME COURTYARD",17,TEAL,True)
    _label(d, 989,y+41,f"Physical roll error   {lev['before']:.2f}°  →  {lev['after']:.2f}°",23,INK,True)
    _label(d, 48,1151,"Horizontal image edges can recede with depth; they are not always a physical horizon. Gray margins are the page, not output pixels.",19,MUTE)
    d.line((48,1196,1844,1196),fill=INK,width=3)
    _label(d, 48,1217,"02   /   SELECTIVE OBJECT REMOVAL",25,TEAL,True)
    xs = [48,501,954,1407]
    for x,title in zip(xs, ("01   /   Original target", "02   /   Offline repair",
                            "03   /   Cloud GPT-2.6", "04   /   Absolute difference")):
        _label(d,x,1271,title,22,INK,True)
    for j,row in enumerate(edits["cases"]):
        y = 1312+294*j
        original = read_image(out/row["original"])
        offline = read_image(out/row["offline"])
        cloud = read_image(out/row["cloud"]) if row["cloud"] else None
        sl = _context(original, row["roi_xyxy"])
        source = original.copy()
        x,t,r,b = row["roi_xyxy"]
        cv2.rectangle(source, (x,t), (r-1,b-1), (48,48,250), 2)
        delta = cv2.absdiff(original, cloud if cloud is not None else offline).max(axis=2)
        mask = read_image(out/row["mask"])[...,0] != 0
        thermal = cv2.applyColorMap(np.minimum(255, delta.astype("int32")*4).astype("uint8"), cv2.COLORMAP_INFERNO)
        thermal[delta == 0] = 0
        for cx,im in zip(xs, (source, offline, cloud, thermal)):
            if im is None:
                _label(d, cx+17, y+60, "No verified cloud result",22,RUST,True)
                _label(d, cx+17, y+102,row.get("cloud_error",row["cloud_status"]),17,MUTE)
            else:
                _place(plate, im[sl], (cx,y,437,222))
        _label(d, 48,y+240,row["target"],20,INK,True)
        for cx,stats in ((xs[1],row["offline_stats"]), (xs[2],row["cloud_stats"])):
            if stats:
                _label(d,cx,y+240,f"{stats['elapsed_s']:.2f} s   /   outside {stats['outside_changed_pixels']} px",20,TEAL,True)
        which = "Cloud" if cloud is not None else "Offline"
        _label(d,xs[3],y+240,f"{which} ×4   /   outside {np.count_nonzero(delta[~mask])} px",20,TEAL,True)
    d.line((48,1918,1844,1918),fill=INK,width=2)
    _label(d,48,1941,"Difference: maximum absolute channel change, ×4, clipped at 255. Black = exact match. Drift counts cover the entire input, not just the detail shown.",19,MUTE)
    plate.save(out/"upright_and_eraser_overview.png", optimize=True)
