"""Offline structural verification; use together with native Office pagination/rendering."""
from __future__ import annotations

import hashlib
from pathlib import Path
import json
import re
from zipfile import ZipFile

from docx import Document
from openpyxl import load_workbook
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from inject_blind_eval_to_report import PACKAGE, ROOT, REPORT, DECK, MD, DOCX, PPTX, SPEECH, QA


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root=PACKAGE):
    root = Path(root)
    files = [f for f in root.rglob("*") if f.suffix in (".docx", ".pptx", ".xlsx") and not f.name.startswith("~$")]
    require(sorted(f.suffix for f in files) == [".docx"]*3+[".pptx", ".xlsx"], "Office 文件清单不完整")
    for f in files:
        with ZipFile(f) as z:
            require(z.testzip() is None, f"{f.name} ZIP 校验失败")
    report = Document(root/REPORT/DOCX)
    body = (root/REPORT/MD).read_text(encoding="utf-8")
    headings = re.findall(r"^## 第 (\d+) 章", body, re.M)
    images = [root/REPORT/p for p in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body)]
    require(headings == list("123456") and len(images) == len(report.inline_shapes) >= 13, "报告章节、插图不完整")
    charts = []
    for p in images:
        with Image.open(p) as im:
            if "chart_" in p.name:
                require(min(im.info["dpi"]) >= 299, f"{p.name} 分辨率不足")
                charts.append(p.name)
            im.verify()
    require(len(charts) >= 5 and len(report.tables) >= 8, "报告图表缺失")
    deck = Presentation(root/DECK/PPTX)
    require(len(deck.slides) == 16 and deck.slide_width*9 == deck.slide_height*16, "幻灯片数或比例不符")
    pics = 0
    for i, slide in enumerate(deck.slides, 1):
        for sh in slide.shapes:
            require(sh.left >= 0 and sh.top >= 0 and sh.left + sh.width <= deck.slide_width+1
                    and sh.top + sh.height <= deck.slide_height+1, f"第 {i} 页形状超出版心：{sh.name}")
            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                require(bool(sh.image.blob), f"第 {i} 页有空图")
                pics += 1
    timing = re.findall(r"^## 第 \d+ 页.*?（(\d+) 秒", (root/DECK/SPEECH).read_text(encoding="utf-8"), re.M)
    questions = re.findall(r"^## (\d+)｜", (root/DECK/QA).read_text(encoding="utf-8"), re.M)
    require(len(timing) == 16 and sum(map(int, timing)) == 480 and len(questions) == 25, "讲稿或问答不完整")
    require(pics > 0, "答辩无嵌图")
    wb = load_workbook(next(root.glob("03-*/*.xlsx")), data_only=False)
    require(wb.sheetnames == ["预算与决算汇总", "逐笔支出明细日志"], "财务日志工作表错误")
    require(all(wb.active[f"C{i}"].data_type == "f" for i in range(6, 10)), "决算必须由公式汇总")
    require([wb.active[f"B{i}"].value for i in range(6, 9)] == [3000, 3500, 1000], "预算科目与申请不符")
    source = Document(next(root.glob("04-*/*源程序鉴别材料.docx")))
    original = []
    folder = ROOT/"xiyuan_mvp"
    for f in sorted(folder.rglob("*.py"), key=lambda p: (p == folder/"gui.py", p.relative_to(folder).as_posix())):
        original.extend(v for v in f.read_text(encoding="utf-8-sig").splitlines() if v.strip())
    pages = []
    for p in source.paragraphs:
        if p.style.name == "SourceLocation":
            pages.append([])
        elif p.style.name == "SourceRow":
            pages[-1].append(p.text)
    require([len(p) for p in pages] == [50]*60, "源程序分段或行数错误")
    require(sum(pages, []) == original[:1500]+original[-1500:], "鉴别材料与源码不一致")
    manual = Document(next(root.glob("04-*/*用户操作说明书.docx")))
    require(len(manual.inline_shapes) == 6, "手册截图不完整")
    return {"office_sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(files)},
            "report": {"chapters": len(headings), "pictures": len(images), "tables": len(report.tables),
                       "charts_300_dpi": len(charts)}, "defense": {"slides": len(deck.slides), "pictures": pics,
                       "seconds": sum(map(int, timing)), "questions": len(questions)}, "finance": wb.sheetnames,
            "source": {"sections": len(pages), "nonblank_original_lines": sum(map(len, pages))},
            "manual_screenshots": len(manual.inline_shapes)}


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
