"""Render the exhibition from checked-in, measured experiments (no inference or network)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from html import escape
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables/final-showcase"
TEMPLATE = Path(__file__).with_name("final_showcase.html.in")

# Each metric describes its own frozen cohort, not the entire benchmark corpus.
GALLERY = [
    (12, "离线双程精修", "SDXL Pro / Cloud GPT-2.6", "0.4986 LPIPS · < 8 GiB",
     "八例硬断缝，同一冻结掩膜：离线双程 0.4986，云端 0.3981（越低越好）。图为三例补边的离线与云端对照。", "figures/offline_vs_cloud_outpaint_3.png"),
    (13, "消除分身，分层对齐", "MOTION / PARALLAX", "102.6 → 2.07 px",
     "动态掩膜引导归属，双平面处理前后景视差。庭院杯子留出地标的配准 RMSE 由全局单应降至 2.07 px。", "dynamic_parallax_4_overview.png"),
    (14, "从手持扫拍到全景", "VIDEO TO PANORAMA", "240/240 模糊帧剔除",
     "四段受控扫拍片段各注入 60 帧模糊；关键帧选择器全部剔除，再进行多帧拼接与曝光均衡。", "video_pano_4_overview.png"),
    (15, "极端光比与色温融合", "HDR / WHITE BALANCE", "ΔE76 60.97 → 0.73",
     "受控红砖样例中，重叠区白平衡对齐前后的中位色差。图版另列实拍场景；该数值不是六景平均。", "hdr_exposure_6_overview.png"),
    (16, "走进真 360° 球面", "SPHERE / LITTLE PLANET", "3072 px 球面图",
     "首尾闭环后输出等距柱状投影，也可展开小行星。进入离线 WebGL 查看器，拖拽环视、缩放或切换投影。", "spherical_360_overview.png"),
    (17, "把 8K 拼缝切成块", "TILED PERFORMANCE", "3.24× · 峰值内存 −78.5%",
     "8K 切缝与融合加速，相比基线降低进程峰值 RSS。变形区按需增强，12 对验证样本的锚区改动 0 px。", "perf_8k_scaling.png"),
    (18, "用画笔决定拼缝", "BRUSH / WEB STUDIO", "约 24 ms · 100% 满足率",
     "在标定后的画布重切，不重新配准。保留左图、右图或绕开障碍；.looma 工程让桌面与 Web Studio 延续编辑。", "interactive_brush_steering_overview.png"),
    (20, "让困难拍摄重新匹配", "LENS / EXTREME MATCH", "k1 MAE 0.0004 · 2/7 → 7/7",
     "四对受控非零畸变估计 k1，无需标定板。极暗、浓雾及大倾角等七组压力样例中，分级救援额外找回五组。", "extreme_matching_overview.png"),
    (22, "从无序图块到二维网格", "2D GRID MOSAIC", "PSNR +9.88 dB",
     "2×2、2×3、3×3 不靠文件顺序组网。红砖 2×2 在同一真值支撑区由 25.14 提至 35.02 dB。", "mosaic_2d_overview.png"),
    (23, "扶正建筑，再做后期", "UPRIGHT / POSTPROCESS", "9.32° → 0.70°",
     "三组建筑的竖线角度偏差均值。双模式智能擦除可移走行人；五款胶片预设与 GPano 元数据完成交付。", "upright_and_eraser_overview.png"),
    (25, "六维无参考质量体检", "PANORAMA QUALITY AUDIT", "6 个维度 · 106 条实测记录",
     "分别检查结构、重影、光度、清晰度、垂直度与边界。雷达图与热点解释评分，离线证书可分享给没有原图的读者。", "quality_audit_showcase.png"),
]
# Current catalogue entries keep their release numbers; the original eleven
# continue to use their stable asset URLs and folios.
CURRENT = [
    (27, "重看五道盲测难题", "LOCAL FLOW", "站台边缘台阶 9 → 0 px",
     "三道受控纹理从双观测重拼，两道实拍在历史视窗重放。光流网格无翻折；这是几何复核，不是第二轮用户投票。", "blind_5_failures_fixed_overview.png"),
    (28, "补亮黑楔，再看透视", "OFFLINE SDXL V2", "T4 峰值分配 5442.9 MiB < 8 GiB · 原有效区变化 0 px",
     "原空洞内近黑率（RGB 最大通道 ≤16），v1 → v2：intersection_apap 83.36% → 0.0001%；building 78.84% → 0.04%；santamaria 41.51% → 2.42%。CPU 纹理先验在扩散前已补亮大部分空洞。对比第三、四列：离线版在深角处仍拉伸路面、折断钟楼；建筑透视不及云端 GPT-2.6，云端也不是真值。",
     "offline_outpaint_v1_vs_v2_overview.png"),
    (29, "看懂自动模式的取舍", "SMART AUTO-PRO", "10 / 10 场景通过配准",
     "四组独立曝光、六组受控照片对：阅读逐项启用矩阵。配准不等于路由全对，预设任务标签完全命中为 6 / 10。", "smart_auto_pro_overview.png"),
    (30, "走读四个工作空间", "WEB STUDIO", "4 个标签页 · 本机 Chromium",
     "同一次离屏实机记录：双图画笔、多图球面、视频扫拍与网格体检。这里是界面图版，实际拼接请启动本地 Web Studio。", "showcase-web-studio-v3.png"),
]
PAGES = {
    16: ("viewer_demo.html", "viewer_360.html", "进入 360° 查看器"),
    25: ("sample_quality_certificate.html", "quality_certificate.html", "阅读离线质量证书"),
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def refresh_companions():
    """Reissue the two published examples from frozen observations, not a new audit."""
    from scripts.order25_archive import bgr, local_fill_pair, rgb
    from xiyuan_mvp.pano_viewer_export import export_spherical_viewer_html
    from xiyuan_mvp.pano_quality_report import export_audit_report_html

    sphere = ROOT / "outputs/order16-spherical-360-20261128"
    records = json.loads((sphere / "spherical_360_report.json").read_text("utf8"))
    metrics = next(r for r in records["rows"] if (r["scene"], r["method"]) == ("santamaria", "ba_circular"))
    export_spherical_viewer_html(
        bgr(rgb(sphere / "santamaria/ba_circular.png")), sphere / PAGES[16][0],
        title="Looma Studio · 织幕 — Santa Maria / 360°",
        metadata=dict(scene=metrics["scene"], cameras=metrics["frames"],
                      longitude_coverage_deg=metrics["longitude_coverage_deg"],
                      raster_coverage_fraction=metrics["coverage_fraction"],
                      black_regions="Unobserved; no synthetic fill."))

    quality = ROOT / "outputs/order25-quality-audit-20261128"
    rows = json.loads((quality / "quality_audit_report.json").read_text("utf8"))["rows"]
    row = next(r for r in rows if (r["cohort"], r["scene"], r["method"]) ==
               ("order1_native_outpaint", "railtracks", "after"))
    _, after, _, _ = local_fill_pair()
    if hashlib.sha256(after.tobytes()).hexdigest() != row["audited_bgr_sha256"]:
        raise ValueError("Cannot reissue certificate for different pixels")
    target = quality / PAGES[25][0]
    export_audit_report_html(after, row["audit"], target, title="Railtracks / 本地补边后")
    # Exhibition masthead; leave the printable card's scene title and evidence intact.
    target.write_text(target.read_text("utf8").replace("<h1>", "<h1>Looma Studio · 织幕 — ", 1),
                      "utf8", newline="\n")


def render(template, data):
    """Rebuild thumbnails without altering the original comparison atlases or evidence."""
    sources, archive, current = {}, [], []
    for index, (order, title, tag, badge, note, figure) in enumerate([*GALLERY, *CURRENT], 1):
        is_new = index > len(GALLERY)
        date = "20261129" if is_new else "20261128"
        (directory,) = (ROOT / "outputs").glob(f"order{order}-*-{date}")
        # Keep the published gallery URL, but use the current edition's live captures.
        src = (ROOT / "docs/assets" if order == 30 else directory) / figure
        edition = "v30" if is_new else "v24"
        rel = f"assets/{edition}-order{order}.webp"
        dst = OUT / rel
        with Image.open(src) as im:
            image = im.convert("RGB")
        limit = 2300 if is_new else 1800
        image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        image.save(dst, quality=88, method=6)
        sources[rel] = {"source": src.relative_to(ROOT).as_posix(), "source_sha256": digest(src),
                        "sha256": digest(dst), "display_wh": list(image.size)}
        link = ""
        if order in PAGES:
            original, target, label = PAGES[order]
            shutil.copyfile(directory / original, OUT / target)
            sources[target] = {"source": (directory / original).relative_to(ROOT).as_posix(),
                               "sha256": digest(OUT / target)}
            link = f'<a class="open-demo" href="{target}">{label} <span aria-hidden="true">↗</span></a>'
        (current if is_new else archive).append(f'''
<article class="engine" data-order="{order}">
  <header><span class="engine-index">{index:02d}</span><span>ORDER {order} &nbsp;/&nbsp; {tag}</span></header>
  <button class="figure-button" data-full="{rel}" aria-label="放大实验图：{title}" type="button">
    <img src="{rel}" width="{image.width}" height="{image.height}" alt="{title}实验图版">
    <span aria-hidden="true">放大图版 ↗</span>
  </button>
  <div class="engine-body"><h3>{title}</h3><strong class="engine-stat">{escape(badge)}</strong>
  <p>{note}</p>{link}</div>
</article>''')
    (OUT / "flagship_sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n", "utf-8", newline="\n")
    html = (template.replace("__FLAGSHIP_CARDS__", "\n".join(archive))
            .replace("__CURRENT_CARDS__", "\n".join(current))
            .replace("__PLATE_COUNT__", str(len(archive) + len(current))).replace("__EXHIBIT_DATA__", data))
    (OUT / "interactive_showcase.html").write_text(html, "utf-8", newline="\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-companions", action="store_true",
                        help="reissue the branded viewer and certificate from their original observations")
    if parser.parse_args().refresh_companions:
        refresh_companions()
    # The historical benchmark's raw working images are not all distributed.
    # A release checkout can rebuild the new wing using its sealed classic JSON.
    existing = (OUT / "interactive_showcase.html").read_text("utf-8")
    (data,) = re.findall(r'<script id="exhibit-data" type="application/json">(.*?)</script>', existing, re.S)
    json.loads(data)
    render(TEMPLATE.read_text("utf-8"), data)
