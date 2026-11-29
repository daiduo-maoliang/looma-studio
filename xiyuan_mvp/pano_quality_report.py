"""Offline presentation for the panorama auditor (no dependency on scoring or reference data)."""
from __future__ import annotations

import base64
import html
import io
import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Fixed key order is shared by the radar, bars, hotspot tags, and HTML evidence list.
AXES = {
    "structural_continuity": ("结构连续性", "Structure"),
    "ghost_free": ("抗重影纯净度", "Ghost-free"),
    "photometric_uniformity": ("光照色温一致性", "Exposure"),
    "sharpness_consistency": ("清晰度均衡性", "Sharpness"),
    "geometric_uprightness": ("几何端正度", "Geometry"),
    "border_integrity": ("边界完整度", "Borders"),
}
EXPLANATIONS = {
    "structural_continuity": "比较候选接缝处与邻域的梯度阶跃。墙角、窗沿也可产生类似响应。",
    "ghost_free": "在有效图块内寻找相似轮廓的非零位移回声；重复纹理可能与真实重影混淆。",
    "photometric_uniformity": "检查相邻条带的 Lab 变化，以及四角相对中央的亮度衰减。",
    "sharpness_consistency": "比较分块梯度与拉普拉斯响应。天空等缺少纹理的区域不能提供可靠的对焦依据。",
    "geometric_uprightness": "检查近竖直线段的倾斜角和画幅上下边缘变化；没有有效竖线时不能据此确定水平。",
    "border_integrity": "按当前成片的有效像素与边缘形状评估画幅利用率；高分不代表填充的内容真实。",
}
PAPER = "#F5F5EF"
INK = "#173238"
MUTED = "#466066"
LINE = "#CCD8D2"
TEAL = "#007B74"
GOLD = "#EEAC58"
WHITE = "#FFFFFF"


@lru_cache(maxsize=32)
def _font(size, bold=False):
    for name in ("msyhbd.ttc" if bold else "msyh.ttc",
                 "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc",
                 "NotoSansCJKsc-Regular.otf", "PingFang.ttc", "wqy-microhei.ttc",
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _label(draw, xy, text, size, *, color=INK, bold=False, anchor="lm"):
    draw.text(xy, text, font=_font(size, bold), fill=color, anchor=anchor)


def _wrap(text, width, font):
    """Wrap CJK (without requiring spaces) and Latin text to a measured pixel width."""
    lines = []
    for paragraph in text.splitlines():
        line = ""
        for char in paragraph:
            if line and font.getlength(line + char) > width:
                lines.append(line.rstrip())
                line = ""
            line += char
        lines.append(line)
    return lines or [""]


def _indexed_defects(audit):
    # Stable ordering lets HTML labels refer back to the image without exposing paths.
    return sorted(audit["defects"], key=lambda d: -float(d["severity"]))


def _heat_preview(bgr, defects, size):
    """Smooth illustration of box-level evidence, *not* a pixel-wise probability map."""
    h, w = bgr.shape[:2]
    ratio = min(size[0] / w, size[1] / h)
    pw, ph = max(1, round(w * ratio)), max(1, round(h * ratio))
    small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    heat = np.zeros((ph, pw), dtype=np.float32)
    outlines = []
    for i, item in enumerate(defects, 1):
        x, y, bw, bh = item["box"]
        x0, x1 = max(0, math.floor(x * pw / w)), min(pw, math.ceil((x + bw) * pw / w))
        y0, y1 = max(0, math.floor(y * ph / h)), min(ph, math.ceil((y + bh) * ph / h))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        u = (2 * xx + 1 - x0 - x1) / (x1 - x0)
        v = (2 * yy + 1 - y0 - y1) / (y1 - y0)
        # Compact raised-cosine kernel: taper to zero at the box, so an
        # artificial rectangle is never mistaken for a seam in the panorama.
        envelope = ((.5 + .5*np.cos(np.pi*u)) * (.5 + .5*np.cos(np.pi*v))
                    * np.clip(item["severity"], 0, 1))
        patch = heat[y0:y1, x0:x1]
        np.maximum(patch, envelope, out=patch)
        outlines.append((i, (x0, y0, x1 - 1, y1 - 1)))
    alpha = (0.72 * np.sqrt(heat))[..., None]
    overlay = rgb * (1-alpha) + alpha * np.array([255, 100, 47], dtype=np.float32)
    preview = Image.fromarray(overlay.astype(np.uint8))
    draw = ImageDraw.Draw(preview)
    for i, bounds in reversed(outlines[:4]):
        draw.rectangle(bounds, outline=GOLD, width=2)
        if pw >= 36 and ph >= 24:
            x, y = min(bounds[0], pw-34), min(bounds[1], ph-22)
            draw.rectangle((x, y, x+33, y+21), fill=INK)
            _label(draw, (x+16, y+10), f"{i:02d}", 14, bold=True, color=WHITE, anchor="mm")
    return preview


def build_hotspot_preview(bgr, audit, *, size=(1200, 600)):
    """Standalone RGB visualization, indexed identically to the certificate."""
    return _heat_preview(bgr, _indexed_defects(audit), size)


def _radar(image, center, radius, scores):
    # Render the plot at 2x sampling to keep the polygons and ring strokes crisp.
    cx, cy = center
    s = 2
    side = 2*(radius+5)
    mid = side*s/2
    tile = Image.new("RGB", (side*s, side*s), WHITE)
    draw = ImageDraw.Draw(tile)

    def vertices(values):
        return [(mid+s*radius*v*math.sin(i*math.pi/3), mid-s*radius*v*math.cos(i*math.pi/3))
                for i, v in enumerate(values)]

    for frac in (.25, .5, .75, 1):
        points = vertices([frac]*6)
        draw.line(points + points[:1], fill=LINE, width=s)
    for p in vertices([1]*6):
        draw.line([(mid, mid), p], fill=LINE, width=s)
    points = vertices([scores[k]/100 for k in AXES])
    draw = ImageDraw.Draw(tile, "RGBA")
    draw.polygon(points, fill=(2, 131, 123, 62))
    draw.line(points+points[:1], fill=TEAL, width=3*s, joint="curve")
    for x, y in points:
        draw.ellipse((x-4*s, y-4*s, x+4*s, y+4*s), fill=TEAL)
    image.paste(tile.resize((side, side), Image.Resampling.LANCZOS), (cx-side//2, cy-side//2))
    draw = ImageDraw.Draw(image)
    for i, (_, label) in enumerate(AXES.values()):
        sx, sy = math.sin(i*math.pi/3), -math.cos(i*math.pi/3)
        x, y = cx+(radius+12)*sx, cy+(radius+16)*sy
        _label(draw, (x, y), label, 16, bold=True,
               anchor="lm" if sx > .1 else ("rm" if sx < -.1 else "mm"))


def build_audit_card(bgr, audit, *, title="全景质量体检卡"):
    """Return a high-resolution RGB card; box coordinates use original-image pixels."""
    scores = audit["scores"]
    defects = _indexed_defects(audit)
    recs = audit["recommendations"] or ["未触发修复建议。交付前请以原始分辨率复核细节。"]
    groups = [_wrap(str(rec), 1248, _font(20)) for rec in recs]
    advice_height = sum(len(lines)*32+9 for lines in groups)
    width, height = 1440, 885+advice_height
    card = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(card)
    d.rectangle((0, 0, width, 155), fill=INK)
    d.rectangle((0, 0, 13, 155), fill=GOLD)
    _label(d, (46, 34), "XIYUAN   /   IMAGING LAB      •      QUALITY SERIES   025", 17,
           bold=True, color="#A6DBCC")
    # Fit long caller-supplied titles inside the header, away from the score badge.
    heading = str(title)
    if _font(41, True).getlength(heading) > 888:
        heading = _wrap(heading, 825, _font(41, True))[0] + "…"
    _label(d, (44, 82), heading, 41, bold=True, color=WHITE)
    _label(d, (46, 130), "NO-REFERENCE  /  全景六维检测     ·     单图分析", 18, color="#C4DAD3")
    d.line((1035, 26, 1035, 130), fill="#69847C", width=2)
    _label(d, (1062, 45), "综合评分   /   100", 19, color="#A6DBCC")
    _label(d, (1060, 97), f"{audit['overall_score']:.1f}", 54, bold=True, color=WHITE)
    d.rounded_rectangle((1288, 33, 1389, 123), radius=14, fill=GOLD)
    _label(d, (1339, 78), str(audit["grade"]), 50, bold=True, anchor="mm")

    for bounds in [(36, 177, 855, 555), (873, 177, 1404, 555), (36, 572, 1404, 783)]:
        d.rounded_rectangle(bounds, radius=14, fill=WHITE, outline=LINE, width=2)
    _label(d, (60, 205), "01   /   缺陷定位", 23, bold=True)
    _label(d, (831, 205), "SPATIAL INSPECTION", 15, bold=True, color=MUTED, anchor="rm")
    h, w = bgr.shape[:2]
    d.rectangle((60, 234, 831, 499), fill="#1F3335")
    preview = _heat_preview(bgr, defects, (772, 266))
    card.paste(preview, (60+(772-preview.width)//2, 234+(266-preview.height)//2))
    _label(d, (60, 526), f"{w} × {h} px     ·     {len(defects)} 处提示", 17, color=MUTED)
    _label(d, (831, 526), "暖色表示局部风险；框选最强四处", 16, color=MUTED, anchor="rm")

    _label(d, (897, 205), "02   /   健康轮廓", 23, bold=True)
    _radar(card, (1139, 369), 112, scores)
    _label(d, (1139, 526), "由内向外  0 → 100     /     四圈等距", 17, color=MUTED, anchor="mm")
    _label(d, (60, 602), "03   /   分项读数", 23, bold=True)
    _label(d, (1378, 602), "DIMENSION SCORES   •   越高越好", 15, bold=True, color=MUTED, anchor="rm")
    for i, (key, (name, _)) in enumerate(AXES.items()):
        x, y = 60 + 677*(i//3), 650 + 49*(i%3)
        value = scores[key]
        _label(d, (x, y), name, 19, bold=True)
        l, r = x+166, x+550
        d.rounded_rectangle((l, y-5, r, y+5), radius=5, fill="#E4ECE8")
        if value > 0:
            d.rounded_rectangle((l, y-5, l+(r-l)*value/100, y+5), radius=5,
                                fill=TEAL if value >= 75 else "#B66B2F")
        _label(d, (x+633, y), f"{value:.1f}", 21, anchor="rm")
    _label(d, (60, 819), "04   /   复核与修复建议", 23, bold=True)
    y = 859
    for i, lines in enumerate(groups, 1):
        _label(d, (61, y), f"{i:02d}", 17, color=TEAL, bold=True)
        for line in lines:
            _label(d, (105, y), line, 20)
            y += 32
        y += 9
    return card


def render_audit_card_png(bgr, audit, output_path, *, title="全景质量体检卡") -> Path:
    """Write the card as a PNG without copying EXIF or other source-image metadata."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    build_audit_card(bgr, audit, title=title).save(path, format="PNG", dpi=(180, 180))
    return path


_CSS = """
*{box-sizing:border-box}body{margin:0;background:#f5f5ef;color:#173238;
font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif}main{max-width:1120px;margin:auto;padding:32px}
header{border-top:6px solid #007b74;padding:22px 0}.kicker,small{color:#45635d;letter-spacing:.1em}
h1{margin:.18em 0;font-size:clamp(28px,4vw,44px)}h2{font-size:23px}figure{margin:0}
img{width:100%;height:auto;display:block;border:1px solid #cbd9d3;border-radius:6px}
figcaption,footer{font-size:14px;color:#45635d}figcaption{padding:12px 0}
details{border-top:1px solid #baccc5;background:white;padding:0 20px}
summary{display:flex;gap:12px;align-items:center;cursor:pointer;padding:15px 0;font-weight:bold}
summary::before{content:'＋';color:#007b74}details[open]>summary::before{content:'－'}
summary strong{margin-left:auto}summary span{color:#007b74}summary:hover,summary:focus-visible{color:#007b74}
pre{background:#eef4f1;padding:12px;white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 monospace}
details ul{padding-bottom:16px}footer{margin-top:24px;border-top:1px solid #baccc5;padding-top:14px}
@media(max-width:600px){main{padding:14px}details{padding:0 10px}
summary{flex-wrap:wrap;gap:6px}summary strong{white-space:nowrap}h2 small{font-size:14px}}
@media print{@page{size:A4;margin:12mm}body{background:white}main{padding:0}
header{padding:6px 0}img{max-height:205mm;object-fit:contain}
details,figure{break-inside:avoid}details::details-content{display:block;content-visibility:visible}
details>:not(summary){display:block}summary::before{display:none}summary{padding:5px 0}}
"""


def build_audit_report_html(audit, card_png: bytes, *, title="全景质量证书") -> str:
    """Build a script-free certificate around the already rendered, metadata-free card."""
    inline = base64.b64encode(card_png).decode("ascii")
    esc = html.escape
    panels = []
    indexed = _indexed_defects(audit)
    for i, (key, (name, short)) in enumerate(AXES.items(), 1):
        evidence = json.dumps(audit["details"][key], ensure_ascii=False, indent=2, allow_nan=False)
        rows = []
        for tag, defect in enumerate(indexed, 1):
            if defect["dimension"] == key:
                box = ", ".join(str(v) for v in defect["box"])
                rows.append(f"<li>#{tag:02d}　原图框 (x, y, 宽, 高)：{esc(box)} px"
                            f"　·　响应强度：{defect['severity']:.3f}</li>")
        locations = "".join(rows) or "<li>未标记疑似区域</li>"
        panels.append(f'<details><summary><span>{i:02d}</span>{name} / {short}'
                      f'<strong>{audit["scores"][key]:.2f} 分</strong></summary>'
                      f'<p>{EXPLANATIONS[key]}</p><b>测量依据</b><pre>{esc(evidence)}</pre><b>定位</b><ul>{locations}</ul></details>')
    suggestions = "".join(f"<li>{esc(str(s))}</li>" for s in audit["recommendations"])
    suggestions = suggestions or "<li>未触发修复建议。</li>"
    safe_title = esc(str(title))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>{safe_title}</title><style>{_CSS}</style></head><body><main>
<header><div class="kicker">XIYUAN STUDIO　 /　 TECHNICAL CERTIFICATE　 № 025</div>
<h1>{safe_title}</h1>单张全景 · 无参考体检　 /　 综合 {audit['overall_score']:.2f} 分 · 等级 {esc(audit['grade'])}</header>
<figure><img alt="六维雷达图、局部热点和修复建议体检卡" src="data:image/png;base64,{inline}">
<figcaption>热点是疑似缺陷框的示意，不是像素级标注或置信概率。各轴均为高分更好。</figcaption></figure>
<section><h2>测量记录 <small> / EVIDENCE</small></h2>
<p>展开各项查看原始观测值与原图坐标。按 Ctrl+P 或使用浏览器菜单打印。</p>{''.join(panels)}</section>
<section><h2>修复建议 <small> / NEXT STEPS</small></h2><ol>{suggestions}</ol></section>
<footer>无需网络或参考图像。分数反映单图可观测线索，不等同于人工验收；天然边缘、照明与透视也可能触发提示。</footer>
</main></body></html>"""


def export_audit_report_html(bgr, audit, output_path, *, title="全景质量证书") -> Path:
    """Write a standalone, script-free, printable certificate with native disclosures."""
    png = io.BytesIO()
    build_audit_card(bgr, audit, title=title).save(png, format="PNG")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_audit_report_html(audit, png.getvalue(), title=title), encoding="utf-8")
    return path
