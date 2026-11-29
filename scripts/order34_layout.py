"""Print layout shared by the filing kit. Distances in the source listing are mm."""

from html import escape
from itertools import groupby
from pathlib import Path
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
TITLE = "织幕全景图像拼接软件 V3.0"
STEM = TITLE.replace(" ", "")
KIT = ROOT / "docs" / "软件著作权申报包-织幕V3.0"
WORK = ROOT / ".work" / "order34"
AUDIT = ROOT / "outputs" / "order34-cpcc-copyright-20261129" / "pdf_visual_audit.png"
SOURCE = STEM + "-源程序鉴别材料.pdf"
MANUAL = STEM + "-用户操作说明书.pdf"
GUIDE = "中国版权保护中心-网报逐项复制填表指南.md"
REPORT = "cpcc_compliance_check.json"


def source_html(pages):
    # Width accommodates 120 Consolas columns at 8 pt without losing original indents.
    sections = []
    for i, rows in enumerate(pages, 1):
        locators = []
        for module, block in groupby(rows, key=lambda row: row.module):
            block = list(block)
            locators.append(f"{module}:{block[0].number}–{block[-1].number}")
        modules = "  /  ".join(locators)
        lines = []
        for j, row in enumerate(rows):
            width = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in row.text)
            size = min(9.5, 945 / max(1, width))
            mark = " boundary" if j and row.module != rows[j - 1].module else ""
            lines.append(f'<div class="row{mark}" style="font-size:{size:.2f}pt">{escape(row.text)}</div>')
        side = "起始连续段" if i <= 30 else "末尾连续段"
        sections.append(f"""<section>
          <header><b>{TITLE}</b><span>第 {i} 页 / 共 {len(pages)} 页</span></header>
          <div class="kicker"><b>源程序鉴别材料</b><i></i>{side}</div>
          <main>{''.join(lines)}</main>
          <footer><span>{escape(modules)}</span><span>有效行序　{rows[0].ordinal} – {rows[-1].ordinal}</span></footer>
        </section>""")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <title>{TITLE}｜源程序鉴别材料</title><style>
    @page {{size:A4 portrait;margin:0}}
    * {{box-sizing:border-box}} body {{margin:0;font-family:'Microsoft YaHei',sans-serif;color:#16262c}}
    section {{width:210mm;height:296mm;position:relative;break-after:page}} section:last-child {{break-after:auto}}
    header, footer {{position:absolute;left:12mm;right:12mm;display:flex;justify-content:space-between;align-items:baseline}}
    header {{top:8mm;height:10mm;border-bottom:1pt solid #206369;font-size:10.5pt}}
    header span {{font-size:9pt}} .kicker {{position:absolute;left:12mm;top:21mm;font-size:9pt;color:#28585a}}
    .kicker i {{display:inline-block;height:8pt;margin:0 3mm;border-left:1px solid #93aaac}}
    main {{position:absolute;left:12mm;right:12mm;top:31mm}}
    .row {{height:4.76mm;line-height:4.76mm;white-space:pre;color:#101820;
           font-family:Consolas,'Microsoft YaHei',monospace;font-variant-ligatures:none}}
    .boundary {{box-shadow:-1.7mm 0 0 -0.7mm #438287}}
    footer {{top:284mm;border-top:.5pt solid #aab9bb;padding-top:2mm;font:7.7pt 'Microsoft YaHei',sans-serif;color:#42575b}}
    </style>{''.join(sections)}</html>"""


def print_html(html, path):
    """Load a *local document*, check resources, then wait for the Qt PDF callback."""
    from PySide6.QtCore import QEventLoop, QMarginsF, QTimer, QUrl
    from PySide6.QtGui import QPageLayout, QPageSize
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(["order34"])
    profile = QWebEngineProfile(app)  # off-the-record; no browser identity or history
    page = QWebEnginePage(profile, app)
    page.settings().setAttribute(QWebEngineSettings.WebAttribute.PrintElementBackgrounds, True)
    page.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
    stage = WORK / (path.stem + ".html")
    stage.parent.mkdir(parents=True, exist_ok=True)
    stage.write_text(html, encoding="utf-8")
    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    errors = []

    def fail(reason):
        errors.append(reason)
        loop.quit()

    def printed(_path, ok):
        if not ok:
            errors.append("Chromium 打印失败")
        loop.quit()

    def ready(finding):
        if finding != "ok":
            fail(f"打印前版面检查失败：{finding}")
            return
        layout = QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait,
                             QMarginsF(0, 0, 0, 0), QPageLayout.Unit.Millimeter)
        page.printToPdf(str(path), layout)

    def loaded(ok):
        if not ok:
            fail("本地排版稿加载失败")
            return
        page.runJavaScript("""
          (() => {
            if ([...document.images].some(i => !i.complete || !i.naturalWidth)) return "未载入插图";
            const sheets = [...document.querySelectorAll('.sheet, body > section')];
            if (!sheets.length) return "未找到分页容器";
            for (const [idx, sheet] of sheets.entries()) {
              const box = sheet.getBoundingClientRect();
              const main = sheet.querySelector('main'), foot = sheet.querySelector('footer');
              if (main && foot && main.getBoundingClientRect().bottom > foot.getBoundingClientRect().top - 3)
                return "第 " + (idx+1) + " 页正文与页脚间距不足";
              const walker = document.createTreeWalker(sheet, NodeFilter.SHOW_TEXT);
              const rects = [...sheet.querySelectorAll('img')].map(el => el.getBoundingClientRect());
              for (let node; node = walker.nextNode();) {
                if (!node.textContent.trim()) continue;
                const range = document.createRange();
                range.selectNodeContents(node);
                rects.push(...range.getClientRects());
              }
              for (const r of rects) {
                if (r.left < box.left - 1 || r.right > box.right + 1 ||
                    r.top < box.top - 1 || r.bottom > box.bottom + 1)
                  return "第 " + (idx+1) + " 页图文越过纸面";
              }
            }
            return "ok";
          })()
        """, ready)

    timer.timeout.connect(lambda: fail("Chromium 打印超时"))
    page.loadFinished.connect(loaded)
    page.pdfPrintingFinished.connect(printed)
    timer.start(120_000)
    page.load(QUrl.fromLocalFile(str(stage)))
    loop.exec()
    timer.stop()
    # Tear down the page before its ephemeral profile.
    import shiboken6
    shiboken6.delete(page)
    shiboken6.delete(profile)
    if errors:
        raise RuntimeError("; ".join(errors))
    # Skia's standalone /Info dictionary is outside compressed streams. Drop
    # wall-clock creation/modification metadata, keeping all xref offsets intact.
    # No applicant dates are inferred. Other PDF producers are left untouched.
    import re
    data = path.read_bytes()
    info = re.search(rb"(?m)^\d+ 0 obj\n<</Creator \(Chromium\)\n/Producer \(Skia/PDF [^)]*\)"
                     rb"(?:\n/(?:CreationDate|ModDate) \(D:[^)]*\)){2}>>\nendobj", data[:2048])
    if info:
        fixed = re.sub(rb"/(?:CreationDate|ModDate) \(D:[^)]*\)", lambda m: b" " * len(m[0]), info[0])
        path.write_bytes(data[:info.start()] + fixed + data[info.end():])
