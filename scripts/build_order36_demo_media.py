"""Offline evidence reel. From repo root: python -m scripts.build_order36_demo_media

Build only: imageio-ffmpeg, Pillow with WebP, Microsoft YaHei or Noto Sans CJK.
No models, source downloads, browser automation or external services.
"""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from xiyuan_mvp.web_demos import _pinhole  # actual Web Studio camera

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FLOW = OUT / "order27-local-flow-snap-20261129"
UI = OUT / "order33-looma-rebrand-20261129"
BRUSH = OUT / "order18-interactive-web-studio-20261128"
FILL = OUT / "order28-offline-sdxl-outpaint-v2-20261129"
MP4 = ROOT / "docs/结题交付大礼包/02-结题答辩材料/LoomaStudio-v3.0-答辩演示视频.mp4"
WEBP = ROOT / "docs/assets/looma-demo-loop.webp"
AUDIT = OUT / "order36-demo-video-20261129/video_keyframes_audit.png"
SIZE, FPS, SECONDS = (1280, 720), 24, 50
INK, PAPER, MUTED, COPPER = "#151a1a", "#fff3e5", "#c3cccc", "#ffad79"
TABS = (
    ("tab1_pair_brush.png", "双图精修", "PAIR EDITOR", "约束接缝，保留指定来源。"),
    ("tab2_multi_360.png", "球面漫游", "SPHERICAL VIEW", "拖动视角，检查首尾闭合。"),
    ("tab3_video_pano.png", "视频扫拍", "VIDEO SWEEP", "从扫拍序列中挑选关键帧。"),
    ("tab4_mosaic_audit.png", "拼图与体检", "MOSAIC + AUDIT", "看拼图，再读六维雷达图。"),
)


@lru_cache(None)
def font(size, bold):
    for name in (("msyhbd.ttc" if bold else "msyh.ttc"),
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK to render Chinese captions")


def label(im, x, y, value, size, color=PAPER, bold=False):
    ImageDraw.Draw(im).text((x, y), value, font=font(size, bold), fill=color, anchor="lt")


@lru_cache(None)
def rgb(path):
    with Image.open(path) as src:
        return src.convert("RGB")


def ease(u):
    u = max(0., min(1., u))
    return u*u*(3-2*u)


def wipe(before, after, u):
    x = round(before.width * ease(u))
    im = before.copy()
    if x:
        im.paste(after.crop((0, 0, x, im.height)))
    if 0 < x < im.width:
        d = ImageDraw.Draw(im)
        d.line((x-1, 0, x-1, im.height), fill=INK, width=5)
        d.line((x, 0, x, im.height), fill=COPPER, width=3)
    return im


def fit(im, size):
    return ImageOps.contain(im, size, Image.Resampling.LANCZOS)


@lru_cache(None)
def flow_pair(q):
    # order27_plates.render_review places the old native pixels at 4x in col 0.
    after = rgb(FLOW / "native" / f"{q}_new.png")
    w, h = after.size
    plate = rgb(FLOW / "detail" / f"{q}_full_4x.png")
    old = plate.crop((16, 60, 16+4*w, 60+4*h)).resize((w, h), Image.Resampling.NEAREST)
    box = (0, (h-w*2//3)//2, w, (h+w*2//3)//2)
    return tuple(fit(i.crop(box), (850, 545)) for i in (old, after))


@lru_cache(None)
def brush_triplet():
    plate = rgb(BRUSH / "interactive_brush_steering_overview.png")
    # First row of run_order18_web_studio.draw_figure: same 317x209 ROI in
    # three 459x245 cells. Input overlay, recorded keep-left mask, guided cut.
    w = round(317*245/209)
    xs = [x+(459-w)//2 for x in (48, 527, 1006)]
    return tuple(fit(plate.crop((x, 324, x+w, 569)), (846, 542)) for x in xs)


@lru_cache(None)
def fills():
    # Registered first row of order28.report: source / v1 / v2 / cloud.
    plate = rgb(FILL / "offline_outpaint_v1_vs_v2_overview.png")
    h = round(1100*1041/1800)
    return tuple(fit(plate.crop((x, 280, x+1100, 280+h)), (868, 540)) for x in (44, 2280, 3398))


@lru_cache(None)
def panorama():
    return np.asarray(rgb(ROOT / "data/order23/urban_courtyard_3k.jpg"))


def camera(yaw, size, fov):
    # Projection is channel independent; RGB input preserves PIL order.
    return Image.fromarray(_pinhole(panorama(), yaw, 4., *size, fov=fov))


@lru_cache(None)
def tab(i):
    return fit(rgb(UI / TABS[i][0]), (918, 574))


@lru_cache(None)
def rail(n, slug, title, english, metric, note, caption, foot):
    im = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(im)
    d.line((40, 70, 1240, 70), fill="#56625f")
    d.line((40, 636, 1240, 636), fill="#56625f")
    label(im, 40, 24, "LOOMA   /   STUDIO", 23, PAPER, True)
    label(im, 956, 26, f"FIELD NOTES     /     {n:02d} — 05", 18, MUTED)
    label(im, 40, 112, slug, 18, COPPER, True)
    label(im, 38, 181, title, 46, PAPER, True)
    label(im, 40, 250, english, 20, MUTED)
    label(im, 38, 414, metric, 43, COPPER, True)
    label(im, 40, 484, note, 21, MUTED)
    label(im, 40, 662, caption, 24)
    label(im, 724, 668, foot, 17, MUTED)
    return im


def display(base, art, left=370):
    im = base.copy()
    im.paste(art, (left+(1280-left-24-art.width)//2, 354-art.height//2))
    return im


@lru_cache(None)
def title_card(end):
    im = Image.new("RGB", SIZE, INK)
    ImageDraw.Draw(im).line((48, 88, 513, 88), fill=COPPER, width=2)
    label(im, 48, 49, "LOOMA     /     FIELD NOTES", 20, COPPER, True)
    label(im, 48, 162, "05   /   RELEASE" if end else "01   /   PRODUCT FILM", 20, MUTED)
    label(im, 43, 222, "Looma Studio", 65, PAPER, True)
    label(im, 48, 328, "织幕   /   v3.0", 42, PAPER)
    label(im, 48, 463, "904 Tests Passed" if end else "Geometry-First", 40, COPPER, True)
    label(im, 48, 526, "v3.0 发布版回归记录" if end else "+ Surgical AI", 28, MUTED)
    label(im, 48, 650, "github.com/patimaheira283-hash/looma-studio" if end else "全景拼接与局部修复     /     研究演示", 20)
    return im


@lru_cache(1)
def closing_view():
    return camera(177, (710, 720), 76)


def shot(t):
    """Return shot ID and untransitioned frame on the editorial timeline."""
    if t < 6 or t >= 46:
        end = t >= 46
        im = title_card(end).copy()
        im.paste(closing_view() if end else camera(18+9*ease(t/6), (710, 720), 76), (570, 0))
        return ("end" if end else "open"), im
    if t < 16:
        station = t >= 10.5
        q, u = ("q09", (t-10.9)/4.4) if station else ("q05", (t-6.45)/3.55)
        base = rail(2, q.upper()+"   /   LOCAL FLOW", "站台金属沿口" if station else "砖墙硬缝",
                    "RAILWAY PLATFORM" if station else "BRICK TEXTURE", "9 → 0 px" if station else "01 / 02",
                    "固定剖面 · 中位边缘差" if station else "受控纹理 · 原始双观测",
                    "沿同一条边，看扫描线左侧的新结果。" if station else "用两侧原始观测重拼，留意砖缝的连续性。",
                    "AFTER  ←   comparison line   →  BEFORE")
        return q, display(base, wipe(*flow_pair(q), u))
    if t < 20:
        old, mask, new = brush_triplet()
        if t < 17.8:
            art = old.copy()
            h = round(old.height*ease((t-16.4)/1.1))
            if h:
                art.paste(mask.crop((0, 0, mask.width, h)))
        else:
            art = wipe(mask, new, (t-18)/1.1)
        base = rail(3, "SEAM   /   BRUSH STEERING", "让接缝绕行", "SHOPPING GALLERY", "24 ms",
                    "CPU 缓存重切 · 约数", "在卷帘门前保留左图，让缝绕开行人。",
                    "Overlay   /   keep-left stroke   /   guided seam")
        return "brush", display(base, art)
    if t < 26:
        i = int((t-20)/1.5)
        _, title, en, desc = TABS[i]
        base = rail(3, "TOUR   /   WEB STUDIO", title, en, f"0{i+1} / 04",
                    "本地工作台 · 实机截图", desc, "Captured in Looma Web Studio   /   four workspaces")
        return f"tab{i}", display(base, tab(i), left=326)
    if t < 38:
        u = (t-26)/(12-1/FPS)
        yaw = 180*(.78*u+.22*ease(u))
        im = Image.new("RGB", SIZE, INK)
        im.paste(camera(yaw, (1280, 566), 92-9*ease(u)), (0, 68))
        label(im, 36, 22, "04   /   球面漫游", 26, PAPER, True)
        label(im, 875, 25, f"CAMERA     /     YAW   {yaw:05.1f}°", 22, COPPER)
        label(im, 36, 660, "庭院环视   /   从球面逐帧投影到透视相机", 25)
        label(im, 842, 667, "Urban Courtyard   ·   Poly Haven / CC0", 18, MUTED)
        return "sphere", im
    src, v2, cloud = fills()
    compare = t >= 43
    art = wipe(v2, cloud, (t-43.2)/1.9) if compare else wipe(src, v2, (t-38.6)/3.4)
    base = rail(5, "EDGE   /   OUTPAINT", "黑边之外", "OUTSIDE THE FOOTPRINT",
                "CLOUD" if compare else "5.30 GiB", "云端生成 · 对照结果" if compare else "T4 峰值分配 · 低于 8 GiB",
                "新增纹理不是实拍真值，注意观察路缘。" if compare else "只补覆盖区外的黑楔，有效区像素不变。",
                "Offline v2  →  cloud comparison" if compare else "Original footprint  →  offline SDXL v2")
    return ("cloud" if compare else "sdxl"), display(base, art)


def edit():
    last_id = last = tail = None
    for n in range(FPS*SECONDS):
        current, im = shot(n/FPS)
        if current != last_id:
            start, tail = n, last
        if tail is not None and n-start < 7:
            im = Image.blend(tail, im, ease((n-start+1)/8))
        last, last_id = im, current
        yield im


def highlight(j):
    """12 s at 12 fps: platform, real-time camera pan, four-page tour."""
    if j < 48:
        return 11 + 4.5*j/47
    if j < 96:
        return 29 + (j-48)/12
    return 20 + (j-96)*6/48


def review(mp4, webp, audit):
    samples = {round(s*FPS): i for i, s in enumerate((2, 13, 18.9, 25.5, 32, 40.4))}
    want = {round(highlight(j)*FPS): j for j in range(144)}
    loop = [None]*144
    sheet = Image.new("RGB", (1280, 1080))
    cap = cv2.VideoCapture(str(mp4))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-FPS) > .01:
            raise RuntimeError("Invalid video stream or frame rate")
        n = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if bgr.shape[:2] != SIZE[::-1] or bgr[::12, ::12].max() < 48:
                raise RuntimeError(f"Empty or wrong-size video frame: {n}")
            if n in want or n in samples:
                im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if n in want:
                    loop[want[n]] = im.resize((960, 540), Image.Resampling.LANCZOS)
                if n in samples:
                    i = samples[n]
                    sheet.paste(im.resize((640, 360), Image.Resampling.LANCZOS), (640*(i%2), 360*(i//2)))
            n += 1
    finally:
        cap.release()
    if n != FPS*SECONDS:
        raise RuntimeError(f"Decoded {n} frames, expected {FPS*SECONDS}")
    for k in (48, 96, 144):  # include the loop boundary
        for j in range(4):
            loop[k-4+j] = Image.blend(loop[k-4+j], loop[k%144], ease((j+1)/5))
    durations = [round((i+1)*1000/12)-round(i*1000/12) for i in range(144)]
    for quality in (78, 65, 52, 40):
        loop[0].save(webp, save_all=True, append_images=loop[1:], loop=0,
                     duration=durations, quality=quality, method=4)
        if webp.stat().st_size < 3_500_000:
            break
    else:
        raise RuntimeError("Animated preview exceeds budget")
    sheet.save(audit)


def main():
    import imageio_ffmpeg
    with TemporaryDirectory(dir=ROOT) as tmp:
        paths = [Path(tmp)/p.name for p in (MP4, WEBP, AUDIT)]
        writer = imageio_ffmpeg.write_frames(str(paths[0]), SIZE, fps=FPS, codec="libx264",
            pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=None,
            output_params=["-crf", "20", "-maxrate", "1750k", "-bufsize", "3000k", "-movflags", "+faststart"])
        writer.send(None)
        try:
            for frame in edit():
                writer.send(np.asarray(frame))
        finally:
            writer.close()
        if paths[0].stat().st_size >= 12_000_000:
            raise RuntimeError("MP4 exceeds budget")
        review(*paths)
        for src, dst in zip(paths, (MP4, WEBP, AUDIT)):
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)
            print(dst.relative_to(ROOT), dst.stat().st_size)


if __name__ == "__main__":
    main()
