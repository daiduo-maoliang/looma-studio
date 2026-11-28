"""Build the V1.0 source deposit and illustrated operating manual, without network access.

Usage: .venv/Scripts/python.exe scripts/build_copyright_materials.py
--refresh-screenshots captures the shipping PySide6 MainWindow on a local CPU run.
Source deposit: sort project-owned .py files by relative name, GUI entry point last;
remove blank lines only, then take the first and last 1,500 source lines.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.capture_order6_gui import capture

SOFTWARE = "曦源图像无缝拼接系统V1.0"
OUT = ROOT / "docs/结题交付大礼包/04-软件著作权材料"
ASSETS = ROOT / "outputs/order6-delivery"
ROWS = 50
HALF = 30
SHOTS = ("input", "overview", "mask", "sdxl_settings", "cloud_settings", "export")


def rgb(color):
    return RGBColor.from_string(color)


def typography(style, name, east_asia, size, color="182A38", bold=False):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.color.rgb = rgb(color)
    style.font.bold = bold
    style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east_asia)


def set_styles(doc):
    normal = doc.styles["Normal"]
    typography(normal, "Calibri", "宋体", 10.5)
    body = normal.paragraph_format
    body.space_after = Pt(4)
    body.line_spacing = Pt(16.5)
    body.widow_control = False
    for name, font, east, size, color, bold, spacing, after in (
        ("Title", "Calibri", "微软雅黑", 25, "121A25", True, 35, 4),
        ("Heading 1", "Calibri", "微软雅黑", 23, "172834", True, 32, 6),
        ("Heading 2", "Calibri", "微软雅黑", 12, "145D63", True, 19, 1),
        ("ManualCaption", "Calibri", "微软雅黑", 8.5, "40586C", False, 13, 7),
        ("SectionIndex", "Calibri", "微软雅黑", 9, "146765", True, 16, 1),
        ("SourceRow", "Consolas", "等线", 8, "141A20", False, 11.3, 0),
        ("SourceLocation", "Consolas", "微软雅黑", 8.5, "45666A", False, 15, 6),
        ("ManualCommand", "Consolas", "微软雅黑", 9, "1D4557", False, 14.5, 1),
    ):
        style = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        typography(style, font, east, size, color, bold)
        pf = style.paragraph_format
        pf.line_spacing, pf.space_after, pf.space_before = Pt(spacing), Pt(after), Pt(0)
        pf.keep_with_next = False
        pf.keep_together = False
        pf.widow_control = False
        # Asian Word defaults otherwise snap short source lines to an oversized grid.
        el = OxmlElement("w:snapToGrid")
        el.set(qn("w:val"), "0")
        style.element.get_or_add_pPr().append(el)
        pr = style.element.get_or_add_pPr()
        for border in pr.findall(qn("w:pBdr")):
            pr.remove(border)


def add_field(p, code):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), code)
    p._p.append(fld)


def new_document(label):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(1.9), Cm(1.9)
    sec.left_margin = sec.right_margin = Cm(1.85)
    sec.header_distance = sec.footer_distance = Cm(.9)
    for grid in sec._sectPr.findall(qn("w:docGrid")):
        sec._sectPr.remove(grid)
    set_styles(doc)
    data = doc.core_properties
    data.title = SOFTWARE + " " + label
    data.author, data.last_modified_by = "曦源项目组", "曦源项目组"
    data.subject = label
    data.comments = ""
    data.created = data.modified = datetime(2026, 11, 28, tzinfo=timezone.utc)
    for style_name in ("Header", "Footer"):
        typography(doc.styles[style_name], "Calibri", "微软雅黑", 9, "42525E")
    header = sec.header.paragraphs[0]
    header.paragraph_format.tab_stops.add_tab_stop(Cm(17.3), WD_TAB_ALIGNMENT.RIGHT)
    # Use an explicit right-aligned tab; do not inherit Word's default center tab.
    header.style = doc.styles["Normal"]
    header.paragraph_format.space_after = Pt(0)
    r = header.add_run(SOFTWARE + "\t第 ")
    r.font.size = Pt(9)
    add_field(header, "PAGE")
    header.add_run(" 页").font.size = Pt(9)
    footer = sec.footer.paragraphs[0]
    footer.style = doc.styles["Footer"]
    footer.add_run(label)
    return doc


def read_source():
    folder = ROOT / "xiyuan_mvp"
    files = sorted(folder.rglob("*.py"), key=lambda p: (p == folder / "gui.py", p.relative_to(folder).as_posix()))
    rows, hashes = [], {}
    for f in files:
        path = f.relative_to(ROOT).as_posix()
        content = f.read_bytes()
        hashes[path] = hashlib.sha256(content).hexdigest()
        for i, line in enumerate(content.decode("utf-8-sig").splitlines(), start=1):
            if line.strip():
                rows.append((path, i, line))
    if len(rows) < 2*ROWS*HALF:
        raise ValueError("Not enough non-blank project source for two distinct 30-page sections.")
    return rows, hashes


def build_source(path):
    records, hashes = read_source()
    k = ROWS * HALF
    selected = records[:k] + records[-k:]
    # Fail rather than publishing a real secret, personal phone or hard-coded profile.
    scrub = re.compile(r"(?:sk-(?:proj-)?[A-Za-z0-9_-]{18,}|gh[pousr]_[A-Za-z0-9_]{25,}|"
                       r"(?<![\w.])1[3-9]\d{9}(?![\w.])|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                       r"(?i:[A-Z]:[\\/]+Users[\\/]+[^\\/]+[\\/]))")
    for f, line_no, content in selected:
        if scrub.search(content):
            raise ValueError(f"Review potentially sensitive original line before deposit: {f}:{line_no}")
    doc = new_document("源程序鉴别材料")
    ledger = []
    for p in range(2*HALF):
        batch = selected[p*ROWS:(p+1)*ROWS]
        first, last = batch[0], batch[-1]
        loc = doc.add_paragraph(style="SourceLocation")
        loc.paragraph_format.page_break_before = p > 0
        tag = "前段" if p < HALF else "后段"
        loc.add_run(f"{tag}  /  {first[0]}:{first[1]}  —  {last[0]}:{last[1]}")
        for _, _, line in batch:
            doc.add_paragraph(line, style="SourceRow")
        ledger.append({"page": p+1, "first": first[:2], "last": last[:2], "source_lines": len(batch)})
    doc.save(path)
    reread = Document(path)
    recovered = [x.text for x in reread.paragraphs if x.style.name == "SourceRow"]
    if recovered != [r[2] for r in selected] or selected[-1] != records[-1]:
        raise ValueError("The deposited source is not byte-text faithful to the original non-blank rows.")
    return {"source_root": "xiyuan_mvp", "file_sha256": hashes,
            "source_nonblank_lines": len(records), "selected_source_lines": len(selected),
            "order": "relative path ascending, desktop entry point gui.py last", "pages": ledger}


def lead(doc, index, title, text, *, first=False):
    p = doc.add_paragraph(index, "SectionIndex")
    p.paragraph_format.page_break_before = not first
    doc.add_paragraph(title, style="Title" if first else "Heading 1")
    doc.add_paragraph(text)


def figure(doc, shots, index, key, title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    image = run.add_picture(str(shots / f"gui_{key}.png"), width=Cm(16.8))
    image._inline.docPr.set("descr", title)
    cap = doc.add_paragraph(f"图 {index}  {title}", style="ManualCaption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def item(doc, label, text):
    p = doc.add_paragraph()
    r = p.add_run(label + "　")
    r.bold = True
    r.font.color.rgb = rgb("125D63")
    p.add_run(text)


def build_manual(path, shots):
    doc = new_document("用户操作说明书")
    lead(doc, "01  /  曦源图像无缝拼接系统V1.0　·　软件概述与启动", "用户操作说明书",
         "本系统将相邻、有重叠的照片拼成同一画布，允许在指定接缝局部修复，再按原尺寸保存。首次使用可只做配准与融合：不必配置模型或云端账号。", first=True)
    figure(doc, shots, 1, "input", "导入路口实拍图后查看原图 A；窗口右上角显示软件版本")
    item(doc, "安装", "使用 Windows x64 与 Python 3.12。在项目根目录打开 PowerShell，依次执行下列两条命令。首次安装依赖需要网络，基础配准与融合随后可离线使用。")
    doc.add_paragraph(r".\scripts\Setup.ps1", "ManualCommand")
    doc.add_paragraph(r".\.venv\Scripts\python.exe -m xiyuan_mvp.gui", "ManualCommand")
    item(doc, "导入", "点击工具栏「导入图片 A」「导入图片 B」，依次选择相邻视角的 PNG、JPEG 等图像。检查顶部文件名；在原图页确认相邻照片有共同建筑或边缘。")
    item(doc, "多图", "点击「导入多图序列」，按重叠方向拖动列表；改变顺序后需重新配准。光流结构修复面向两图，不宜把整段序列直接作为光流任务。")

    lead(doc, "02  /  几何配准与底图", "配准照片并选择融合方式",
         "先决定图片 B 如何变形，再决定重叠区如何拼接。初次检查可保留默认最优切缝，几何选择使用全局单应性；近处与远处无法同时对齐时改选 APAP。")
    figure(doc, shots, 2, "overview", "街口照片的 APAP 与最优切缝结果；滑块左侧为传统羽化，右侧为当前底图")
    item(doc, "开始配准", "选「APAP 局部网格自适应」并点「开始配准」。在下方状态栏检查实际采用的变形、独立核验提示；局部证据不足或网格不可靠时会退回全局，不要仅凭下拉框认定已使用 APAP。")
    item(doc, "最优切缝", "让接缝绕开不一致的纹理或边缘，再分频融合；适合栏杆、墙体等容易出现重影的画面。")
    item(doc, "经典清晰融合", "倾向保留可靠的清晰侧纹理；用于对照历史工作流。")
    item(doc, "羽化和泊松", "羽化沿重叠区平滑改变权重；泊松通过梯度域融合缓和色调接缝。两者也可作为同画布的滑块基线。改变几何或融合模式后，重新点击「开始配准」。")

    lead(doc, "03  /  掩膜与局部保护", "把修复范围限定在接缝",
         "配准完成后先看融合底图。若结构已连续，可跳过修复直接导出。若仍有断边或重复纹理，进入「接缝编辑」；红色叠层标示允许处理的区域，不是最终图片。")
    figure(doc, shots, 3, "mask", "自动接缝区域覆盖在融合底图上；左侧可改变画笔或恢复自动区域")
    item(doc, "加减区域", "在「接缝画笔」调整像素直径；用「画笔」左键拖动扩展红色区域，用「橡皮」避开人脸、文字与本来清晰的边缘。只保留真正需要修复的窄带。")
    item(doc, "恢复", "「撤销」或 Ctrl+Z 回退上一步，「清空」删除选区，「自动区域」重新生成接缝。若界面提示接缝区域为空，先画出选区或恢复自动区域。")
    item(doc, "放大核对", "滚轮缩放，中键或右键拖动，双击适应窗口。放大观察遮罩是否覆盖断边两侧；不要用扩大选区代替重新配准。")
    item(doc, "保护逻辑", "局部处理不等于全图重画。SDXL 与云端引擎贴回后保留掩膜外像素；遇到整条建筑边界错开，应先核查原图、重叠区与几何模式。")

    lead(doc, "04  /  本地修复引擎", "在本机运行轻量或高精扩散",
         "在「修复方式」中选择本地分支。照片不上传；设备必须具备对应依赖与缓存。下图展示 SDXL 设置，右侧仍是待修复底图，而非生成结果。")
    figure(doc, shots, 4, "sdxl_settings", "选择本地 SDXL 后，可查看模型位置与独立的 LCM 选项")
    item(doc, "准备环境", "在 CUDA 主机准备相容的 PyTorch、项目 ai 依赖与离线权重。SDXL 的备料命令见下；回到工作台，在 SDXL 模型字段指定已缓存标识或本地目录。")
    doc.add_paragraph(r".\.venv\Scripts\python.exe -m xiyuan_mvp.model_setup --config configs/sdxl-inpaint.yaml", "ManualCommand")
    item(doc, "轻量分支", "选「本地轻量扩散」。Tile 倾向延续邻域材质；Canny 约束边缘。原尺寸重叠分块让小块依次处理；保留边界保护。若纹理已有细节，先缩小掩膜，而不是提高重绘强度。")
    item(doc, "高精分支", "SDXL 对局部方窗修复，默认 CPU Offload 与 VAE 分块；仍需 CUDA GPU。LCM 开关只在备妥对应 LoRA 后启用。点「运行修复」并查看「AI 结果」；显存不足先关闭其他 GPU 任务。")

    lead(doc, "05  /  云端局部修复", "只发送确认过的局部裁窗",
         "当本机没有适合的生成显卡，或希望另一种局部候选结果时，在「修复方式」选云端高精语义重绘。选择选项本身不会发起请求。")
    figure(doc, shots, 5, "cloud_settings", "云端修复方式和裁窗说明；此处只展示设置，未发送图像")
    item(doc, "发送前", "确认照片允许提交远程处理，裁窗可能含接缝周围的上下文。在本机完成项目服务商配置；不要把凭据填进提示词、任务 ZIP、运行记录或共享文档。")
    item(doc, "单次确认", "检查红色掩膜后点「运行修复」。缺少本地配置时，状态栏提示云端未就绪；配置就绪才出现费用与发送确认。选择「否」即取消本次发送。")
    item(doc, "接收与核查", "服务处理局部方窗后，系统以邻域作色彩锚定，多频段贴回，并锁住保护区。查看「AI 结果」，放大核对文字、直线及纹理；局部生成仍可能偏离真实结构。")
    item(doc, "备选路径", "网络不可用或画质不满意时，切回融合底图导出；也可选择本地分支、缩小掩膜后再试。没有 GPU 不影响 SIFT 配准、传统融合和已有运行记录查看。")

    lead(doc, "06  /  对比、导出与复查", "确认当前视图后再导出",
         "在同一坐标系比较候选结果。先观察轮廓有无双线，再观察色差与纹理，最后决定保存哪一页；界面缩放只影响显示，不影响导出分辨率。")
    figure(doc, shots, 6, "export", "从融合底图导出原尺寸 PNG 后，左侧显示导出入口，底部日志确认已保存")
    item(doc, "滑块检查", "勾选「滑块对比模式」并选择左侧羽化或泊松基线；右侧是当前底图或 AI 结果。拖动竖线，或聚焦画布按左右方向键移动。切换到其他页会退出对比。")
    item(doc, "保存图片", "选中「融合底图」或「AI 结果」后，点「导出当前结果」或「导出当前查看的图片」。建议用 PNG；JPEG 有损。保存的是当前标签的底层原图，不包含分割线、红色编辑叠层或界面。")
    item(doc, "复查运行", "桌面实际运行会将参数、输入和图像写入 outputs/gui/ 下的独立目录。点「打开运行记录」选 run.json；不要移动或单独重命名配套 PNG。文件缺失或校验失败时从原目录恢复。")
    item(doc, "转到 GPU", "本地引擎可在非空掩膜下点「导出免费 GPU 任务」，将 ZIP 交给自己的受控算力环境，下载结果后打开 run.json。任务包含输入照片，分享前检查授权。")

    doc.save(path)
    check = Document(path)
    if len(check.inline_shapes) != len(SHOTS):
        raise ValueError("Incomplete real GUI screenshot set")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--assets-dir", type=Path, default=ASSETS)
    p.add_argument("--refresh-screenshots", action="store_true")
    args = p.parse_args()
    dest = args.output_dir.resolve()
    assets = args.assets_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    if args.refresh_screenshots or any(not (assets / f"gui_{s}.png").is_file() for s in SHOTS):
        capture(assets, missing_only=not args.refresh_screenshots)
    ledger = build_source(dest / f"{SOFTWARE}-源程序鉴别材料.docx")
    build_manual(dest / f"{SOFTWARE}-用户操作说明书.docx", assets)
    (assets / "copyright-source-map.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Source: {len(ledger['pages'])} pages x {ROWS} nonblank original lines; manual: {len(SHOTS)} GUI screenshots.")


if __name__ == "__main__":
    main()
