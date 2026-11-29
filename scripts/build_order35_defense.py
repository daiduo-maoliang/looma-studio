"""Render the v3 editorial Markdown to Word and the offline, editable defense master.

From the repository root: python scripts/build_order35_defense.py
Optional --ballot re-unblinds the private original; only the aggregate is published.
"""
from __future__ import annotations

import argparse
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from PIL import Image

from _defense_ooxml import write_deck
from build_final_report import el, image_p, link, rfont, styled, table
from summarize_blind_eval import DEFAULT_KEY, markdown, read, summarize

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "docs/结题交付大礼包"
REPORT = PACKAGE / "01-结题研究报告/复旦曦源结题研究报告-v3.0.md"
DEFENSE = PACKAGE / "02-结题答辩材料"
SPEECH = DEFENSE / "8分钟答辩逐字讲稿-v3.0.md"
PPT = DEFENSE / "复旦曦源结题答辩-v3.0.pptx"
VOTES = ROOT / "outputs/blind-eval-summary-20261129/blind_eval_summary.md"
SITE = "https://patimaheira283-hash.github.io/looma-studio/"
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
FIG = re.compile(r"!\[([^\]]+)\]\(([^)]+)\)")


def check_votes(ballot):
    published = VOTES.read_text(encoding="utf-8-sig").strip()
    if ballot:
        tally = summarize(read(DEFAULT_KEY), [read(ballot)])
        if markdown(tally).strip() != published:
            raise ValueError("原始答卷揭盲与发表汇总不一致")
    return published


def references(line):
    links = LINK.findall(line)
    for _, url in links:
        if not url.startswith("https://") and not (REPORT.parent / url).is_file():
            raise ValueError(f"证据文件不存在：{url}")
    return links


def body(doc, line):
    p = styled(doc, line, size=12, after=8, line=1.46)
    p.paragraph_format.widow_control = True
    return p


def build_word(dest, source):
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21)
    sec.left_margin = sec.right_margin = Cm(2.1)
    sec.top_margin, sec.bottom_margin = Cm(2), Cm(1.9)
    sec.header_distance = sec.footer_distance = Cm(.8)
    sec.different_first_page_header_footer = True
    rfont(sec.header.paragraphs[0].add_run("LOOMA STUDIO     /     复旦曦源本科生研究项目"), 9, color="39665F")
    foot = sec.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rfont(foot.add_run("织幕全景图像拼接研究   ·   v3.0.0       /       "), 9, color="39665F")
    foot._p.append(el("fldSimple", instr="PAGE"))
    doc.core_properties.created = doc.core_properties.modified = datetime.now(timezone.utc)
    doc.core_properties.author = "Looma Studio"
    doc.core_properties.title = "织幕全景图像拼接研究报告"
    doc.core_properties.comments = ""
    pr = doc.styles["Title"]._element.get_or_add_pPr()
    for item in pr.findall(qn("w:pBdr")):
        pr.remove(item)
    lines = source.splitlines()
    pages = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        i += 1
        if not s:
            continue
        if s.startswith("# "):
            styled(doc, s[2:], 27, "黑体", bold=True, color="000000", style="Title", before=68, after=16)
        elif s.startswith("## "):
            pages.append(s[3:])
            p = styled(doc, s[3:], 21, "黑体", bold=True, color="154F49", style="Heading 1", after=16)
            p.paragraph_format.page_break_before = True
        elif s.startswith("### "):
            styled(doc, s[4:], 13, "黑体", bold=True, color="154F49", style="Heading 2", after=5)
        elif s.startswith("|"):
            rows = [s]
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            rows = [[x.strip() for x in l.strip("|").split("|")] for l in rows if "---" not in l]
            cols = len(rows[0])
            widths = {3: [.19, .39, .42], 4: [.34, .18, .18, .3], 6: [.30] + [.14]*5}[cols]
            table(doc, "", rows[0], rows[1:], widths)
        elif (pic := FIG.fullmatch(s)):
            cap, src = pic.groups()
            path = REPORT.parent / src
            # Two illustrations share section 11; cap their printed heights, not resolution.
            max_height = {12: 6.5, 13: 9.1}.get(int(cap.split()[1]), 10.1)
            with Image.open(path) as im:
                width = min(16.7, max_height * im.width / im.height)
            image_p(doc, path, cap, width)
        elif s.startswith("证据："):
            p = styled(doc, "核查记录    ", 9.5, "黑体", bold=True, color="215C58", before=5)
            for j, (label, url) in enumerate(references(s)):
                if j:
                    p.add_run("  /  ")
                link(p, label, url)
            remainder = s[s.rfind(")")+1:].strip("。； ")
            if remainder:
                rfont(p.add_run("。" + remainder), 9)
        elif not pages:
            styled(doc, s, 13, "黑体", color="214B49", after=12)
        else:
            body(doc, s)
    doc.save(dest)


# Figure IDs refer to the numbered, full-resolution plates in the report Markdown.
# Each slide has a single evidence visual, a take-away and a scope note.
CARDS = [
    ("研究题目", 1, "Looma Studio", "织幕全景图像拼接软件 V3.0", "复旦大学 FDUROP 曦源本科生研究项目   ·   汇报人：[请本人核对填写]", 1),
    ("问题", "deliverables/final-blind-eval/images/7bb7f7bbcaa04598.png", "一条金属沿口", "两侧都清楚，接起来却有台阶。\\n抹平纹理不能纠正坐标。", "q09 原题基线裁窗   /   真实站台图对，无独立真值", 8),
    ("方法", 2, "Geometry-First", "缺陷检测", "Surgical AI   /   贴回时锁定本次底图的非编辑区，不承诺掩膜内内容属实", 1),
    ("几何", 3, "−49.5%", "8 组实拍的平均配准 RMSE\\n杯子留出点：102.6 → 2.07 px", "切缝另测 30 例：25 组实拍 + 5 组受控；双平面数字仅指杯子案例", 2),
    ("统计证据", 4, "12 : 0", "GPT-2.6 对 SDXL-25   ·   掩膜 LPIPS 更低   ·   Holm 校正 p = 0.0073", "20 组基准 = 12 个受控真值例 + 8 组无真值实拍；不混合排名", 3),
    ("智能路由", 5, "83.3%", "是否启用 AI：10 / 12\\n比始终上云省 32.1% 时间", "冻结案例决策回放；估计服务时间，不是用户端全程。归档候选保护区 0 px 漂移。", 4),
    ("资源实验", 6, "3.87 GiB", "4K 固定分块峰值分配 < 4 GiB\\n4096 × 2304   /   66 块", "Kaggle T4   ·   压力画布为周期砖墙；已分配峰值不等于整卡占用", 5),
    ("离线消融", 7, "0.5096 → 0.4986", "硬缝 LPIPS：SDXL-25 → Pro 双程\\n归档峰值分配 5499.5 MiB", "断网 T4   ·   8 个冻结硬缝窗   ·   云端对照 0.3981；双程并非所有指标更好", 6),
    ("匿名盲评", 8, "5 胜 · 1 负", "另有 1 平、5 题都不好\\n传统羽化与泊松各 0 胜", "1 人 × 12 题   /   总胜率 5/12；唯一对照胜来自只做切缝、不追加 GPT 的底图", 7),
    ("原题重放", 9, "9 → 0 px", "站台固定剖面中位垂直差   ·   仅 APAP 为 2 px   ·   五题采用网格均 0 折叠", "三道砖木题 CPU 约 0.3–0.4 s；站台约 11.3 s。工程重放并非第二轮盲投。", 8),
    ("离线补边", 10, "原空洞近黑率", "路口    83.36% → 0.0001%\\n建筑    78.84% → 0.04%\\n街景    41.51% → 2.42%", "T4 峰值 5442.9 MiB；原有效区 0 px 漂移。CPU 纹理先验贡献显著，深角仍会变形。", 9),
    ("投影与性能", 11, "3.24×", "8K 寻缝与融合内核加速\\n峰值 RSS 降低 78.5%", "3–8 图宽幅   /   真 360° 球面与离线 WebGL 查看器   /   2D 乱序网格", 10),
    ("输入条件", 12, "先检查观测", "扫拍：按清晰度与重叠选帧\\n广角与弱光：先救配准\\nHDR：协调曝光与色温", "视频功能面向手持扫拍；四段归档验收序列由真实全景受控构造", 11),
    ("一键总控", 14, "10 / 10", "Auto-Pro 十例均返回有效配准\\n引擎选择精确率仅 57.1%", "4 组独立曝光对 + 6 组受控构造；召回率 88.9%，成功出图不是策略全对", 12),
    ("现场演示", 15, "约 24 ms", "三组实拍图对的缓存重切\\n笔画与参数保存为 .looma 工程", "四标签页本机 Web Studio   /   无 Node、无外部 CDN   /   不把编码与刷新计入重切", 13),
    ("软件交付", 16, "904 / 904", "v3.0.0 冻结回归全部通过\\nWindows 免安装包 · 六维体检\\nV3.0 软著申报包已备齐", "打开 Looma Studio 开源主页  ↗", 14),
    ("结论与致谢", "outputs/order28-offline-sdxl-outpaint-v2-20261129/results/santamaria.png", "谢谢各位老师", "看原图、查剖面、保留拒选。\\n下一步：未见场景、多评委复盲。", "深角钟楼仍有折断；生成区域不作为测量依据。", 15),
]


def make_slides(source):
    figures = [REPORT.parent / src for _, src in FIG.findall(source)]
    blocks = re.split(r"(?m)^## ", SPEECH.read_text(encoding="utf-8"))[1:]
    chapters = re.split(r"(?m)^## ", source)[2:]
    slides = []
    for n, (card, block) in enumerate(zip(CARDS, blocks, strict=True), 1):
        group, fid, metric, detail, scope, ch = card
        heading, spoken = block.split("\n", 1)
        page, stamp, title = heading.split("｜")
        assert int(page) == n
        evidence = [u for _, u in references(chapters[ch-1])]
        image = figures[fid-1] if isinstance(fid, int) else ROOT / fid
        dark = n in (1, 3, 9, 10, 17)
        bg, ink, accent = ("103D3C", "FFFAEB", "ACDECB") if dark else ("FAF7EF", "172E30", "00665C")
        e = []

        def txt(x, y, w, h, t, size, bold=False, color=ink, url=None):
            e.append(("text", (x, y, w, h), (t.replace("\\n", "\n"), size, bold, color, "l", url)))

        def pic(x, y, w, h):
            e.append(("image", (x, y, w, h), (image, title)))

        txt(60, 30, 1155, 27, f"LOOMA  /  STUDIO     ·     {group}", 18, True, accent)
        txt(60, 75, 1170, 67, title, 42, True)
        if n == 3:
            pic(60, 155, 511, 324)
            txt(60, 485, 530, 55, metric, 35, True, accent)
            txt(60, 552, 550, 47, "铁轨实拍  /  已配准的融合底图", 23)
            for k, (name, action) in enumerate([
                ("01   两源观测", "匹配、局部网格与几何回退"),
                ("02   共享画布", "绕障择缝，再多频段融合"),
                ("03   " + detail, "无缺陷 → 保留底图"),
                ("04   局部候选", "有缺陷 → 掩膜内修复与锁区检查"),
            ]):
                y = 162 + 108*k
                txt(628, y, 580, 38, name, 27, True, accent)
                txt(628, y+44, 590, 39, action, 25)
        elif n in (1, 5, 10):
            pic(60, 156, 1160, 320)
            txt(60, 488, 1160, 66, metric, 47, True, accent)
            txt(60, 565, 1160, 57, detail, 25)
        else:
            pic(52, 158, 745, 449)
            txt(820, 245, 412, 68, metric, 38 if len(metric)>12 else 46, True, accent)
            txt(820, 346, 413, 148, detail, 22)
        txt(60, 650, 1140, 41, scope, 18, False, accent, SITE if n==16 else None)
        txt(1202, 651, 43, 32, f"{n:02}", 19, True)
        slides.append(dict(bg=bg, elements=e, note=stamp+"\n"+spoken.strip()+"\n报告证据："+
                           "；".join(u.replace("../../../", "") for u in evidence)))
    return slides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ballot", type=Path)
    args = parser.parse_args()
    check_votes(args.ballot)
    # Export only the evidenced frame strip and panorama, excluding desktop path bars.
    video = ROOT / "outputs/order14-video-pano-20261128/studio_video_preview.png"
    with Image.open(video) as im:
        im.crop((8, 101, 1144, 593)).save(REPORT.parent / "figures/v3-video-keyframes.png")
    source = REPORT.read_text(encoding="utf-8")
    with TemporaryDirectory(dir=PACKAGE) as tmp:
        doc, deck = Path(tmp)/REPORT.with_suffix(".docx").name, Path(tmp)/PPT.name
        build_word(doc, source)
        write_deck(make_slides(source), deck, title="Looma Studio · 复旦曦源结题答辩 V3.0")
        os.replace(doc, REPORT.with_suffix(".docx"))
        os.replace(deck, PPT)


if __name__ == "__main__":
    main()
