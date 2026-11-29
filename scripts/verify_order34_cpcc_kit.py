"""Audit the submitted binaries (not the HTML); run from the repo with PYTHONPATH=.

Requires Poppler pdftotext, pdfimages and pdftoppm on PATH, plus Pillow.
The JSON receipt and sample images are review aids, never registration attachments.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageDraw, ImageFont

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.order34_layout import AUDIT, GUIDE, KIT, MANUAL, REPORT, SOURCE, TITLE, WORK
from scripts.order34_source import source_pages, source_stats


class AuditError(ValueError):
    pass


def require(test, reason):
    if not test:
        raise AuditError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def poppler(name, args, data):
    command = shutil.which(name)
    if not command:
        raise AuditError(f"请先安装 Poppler 并将 {name} 加入 PATH")
    result = subprocess.run([command, *args], input=data, capture_output=True, timeout=120)
    require(result.returncode == 0, f"{name} 无法解析 PDF（退出码 {result.returncode}）")
    return result.stdout


# Match data/signatures, not benign identifiers such as access_token_count or cv2.
SENSITIVE = {
    "license_notice": r"(?<![\w./-])copyright\b(?![-_.])|©\s*\d{4}|版权所有|all rights reserved|SPDX-License-Identifier|permission is hereby granted|\b(?:MIT|Apache|BSD)\s+Licen[cs]e\b",
    "mobile": r"(?<![0-9])1[3-9]\d{9}(?![0-9])",
    "identity": r"(?<![0-9])\d{6}(?:19|20)\d{2}[01]\d[0-3]\d\d{3}[\dXx](?![0-9])",
    "student_number": r"(?:学号|student[ _-]*id)\s*[:：=#]?\s*['\"]?\d{5,}",
    "email": r"(?<![\w.])[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
    "home_path": r"[a-z]:[\\/]users[\\/]|/(?:home|Users)/[^\s/]+/",
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "service_key": r"\b(?:sk-[\w-]{16,}|gh[pousr]_[A-Za-z\d]{20,}|github_pat_[A-Za-z\d_]{20,}|AKIA[A-Z\d]{16}|AIza[\w-]{30,})",
    "assigned_secret": r"""(?:api[_ -]?key|access[_ -]?token|refresh[_ -]?token|auth[_ -]?token|secret|password|token)\s*['"]?\s*[:=]\s*['"][^'"\s]{6,}['"]|\bBearer\s+[a-z\d._~-]{12,}""",
}


def scan(text, *, brand=True):
    patterns = dict(SENSITIVE)
    if brand:
        patterns["legacy_brand"] = r"曦\s*源|xi\s*yuan"
    # Never include a matched secret or a personal value in the public receipt.
    return [label for label, pattern in patterns.items() if re.search(pattern, text, re.IGNORECASE)]


def compact(text):
    return "".join(text.split())


@dataclass(frozen=True)
class Word:
    text: str
    x: float
    y: float
    right: float
    bottom: float

    @property
    def mid(self):
        return (self.y + self.bottom) / 2


def read_pages(data):
    xml = ET.fromstring(poppler("pdftotext", ["-enc", "UTF-8", "-bbox", "-", "-"], data))
    meta = " ".join(entry.get("content", "") for entry in xml.findall(".//{*}meta"))
    require(not scan(meta), "PDF 元数据含须复核的标记")
    pages = []
    for node in xml.findall(".//{*}page"):
        width, height = float(node.attrib["width"]), float(node.attrib["height"])
        require(abs(width - 595.28) < 1 and abs(height - 841.89) < 1, "非 A4 纵向页面")
        words = [Word(el.text or "", *(float(el.attrib[k]) for k in ("xMin", "yMin", "xMax", "yMax")))
                 for el in node.findall("{*}word")]
        require(words and all(w.x > 5 and w.y > 5 and w.right < width - 5 and w.bottom < height - 5
                              for w in words), f"第 {len(pages) + 1} 页空白或文本触及裁切区")
        pages.append(words)
    return pages


def rows(words, tolerance=2.8):
    """Group painted words by their physical baseline, independent of XML reading order."""
    groups = []
    for word in sorted(words, key=lambda w: w.mid):
        if not groups or abs(groups[-1][0].mid - word.mid) > tolerance:
            groups.append([])
        groups[-1].append(word)
    return [sorted(group, key=lambda w: w.x) for group in groups]


def wording(row):
    return " ".join(w.text for w in row)


def check_header(words, page, count):
    top = [w for w in words if w.mid < 48]
    left = wording(sorted((w for w in top if w.x < 330), key=lambda w: w.x))
    right = wording(sorted((w for w in top if w.x >= 330), key=lambda w: w.x))
    require(left == TITLE, f"第 {page} 页左页眉不等于登记名称与版本")
    require(right == f"第 {page} 页 / 共 {count} 页", f"第 {page} 页右页眉页码不匹配")


def check_code(words, expected, n):
    # Source layout: listing at 31..279 mm; caption and footer are outside the band.
    lines = rows([w for w in words if 83 < w.mid < 795])
    require(len(lines) == 52 == len(expected), f"源程序第 {n} 页正文非 52 个物理行")
    for row, ref in zip(lines, expected, strict=True):
        require(compact(wording(row)) == compact(ref.text),
                f"源程序第 {n} 页有效行序 {ref.ordinal} 的文字与工作树不符")
        require(row[0].x >= 32 and row[-1].right <= 563, f"源程序第 {n} 页列宽越界")
    return len(lines)


def image_inventory(data):
    listing = poppler("pdfimages", ["-list", "-"], data).decode("ascii", "replace")
    per_page = {}
    for line in listing.splitlines():
        f = line.split()
        if len(f) >= 5 and f[0].isdigit() and f[2] == "image":
            per_page.setdefault(int(f[0]), []).append((int(f[3]), int(f[4])))
    return per_page


class ManualProof(HTMLParser):
    """Expected text/figures per A4 sheet; does not predict PDF geometry."""

    def __init__(self):
        super().__init__()
        self.sheets = []
        self.inside = False

    def handle_starttag(self, tag, attrs):
        if tag == "section":
            self.sheets.append(([], []))
            self.inside = True
        if tag == "img" and self.inside:
            uri = urlsplit(dict(attrs)["src"])
            require(uri.scheme == "file", "手册插图不是本地文件")
            self.sheets[-1][1].append(Path(unquote(uri.path)).name)

    def handle_endtag(self, tag):
        if tag == "section":
            self.inside = False

    def handle_data(self, text):
        if self.inside:
            self.sheets[-1][0].append(text)


def manual_evidence(data, pages, entry):
    from scripts.order34_manual import ASSETS, manual_html

    images = image_inventory(data)
    # Check actual painted image objects, and check that native, visually reviewed
    # JPEG bytes survived printing without substitution/re-encoding or resampling.
    used = set()
    proof = ManualProof()
    proof.feed(manual_html())
    for i, ((text, figures), words) in enumerate(zip(proof.sheets, pages, strict=True), 1):
        # Poppler orders two-column text spatially, not in DOM order. Compare
        # the multiset of ALL non-whitespace characters, not just the headings.
        require(Counter(compact("".join(text))) == Counter(compact("".join(w.text for w in words))),
                f"说明书第 {i} 页的 PDF 印字与排版稿不符")
        sizes = []
        for name in figures:
            raw = (ASSETS / name).read_bytes()
            require(raw in data, f"说明书第 {i} 页未保留插图原始 JPEG")
            with Image.open(io.BytesIO(raw)) as im:
                require(not im.getexif() and not im.info.get("comment"), "插图含额外的相机元数据或注释")
                sizes.append(im.size)
            used.add(name)
        require(Counter(sizes) == Counter(images.get(i, [])), f"说明书第 {i} 页插图数量或尺寸不符")
    require({"desktop_pair.jpg", "desktop_multi.jpg", "desktop_batch.jpg", "desktop_video.jpg",
             "web_pair.jpg", "web_sphere.jpg", "web_video.jpg", "web_grid.jpg", "audit_detail.jpg"} <= used,
            "缺少桌面、浏览器工作区或体检示例")
    entry["full_text_pages_compared"] = len(pages)
    entry["native_jpegs_verified"] = sorted(used)
    entry["pages_with_raster_figures"] = sorted(images)

    # Layout lines, not whitespace counts: separate columns are separate text
    # runs. Exclude the running title/page number, never OCR or count screenshot
    # pixels as text. This metric is a print-layout check, not a legal opinion.
    xml = ET.fromstring(poppler("pdftotext", ["-bbox-layout", "-enc", "UTF-8", "-", "-"], data))
    counts = [sum(float(line.attrib["yMin"]) >= 45 for line in p.findall(".//{*}line"))
              for p in xml.findall(".//{*}page")]
    for i, count in enumerate(counts, 1):
        require(count >= 30, f"说明书第 {i} 页除页眉外版面文本行不足 30（实测 {count}）")
    entry["layout_text_lines_excluding_running_header"] = counts
    # Additional conservative check for text-only sheets: don't count each
    # cell of a table row as a separate horizontal line; don't count footers.
    plain = {str(i): len(rows([w for w in words if 45 < w.mid < 795]))
             for i, words in enumerate(pages, 1) if i not in images}
    for page, count in plain.items():
        require(count >= 30, f"说明书无插图第 {page} 页不足 30 个正文基线（实测 {count}）")
    entry["distinct_body_rows_on_text_only_pages"] = plain


def render_sample(data, number, path):
    ppm = poppler("pdftoppm", ["-q", "-f", str(number), "-l", str(number),
                              "-scale-to", "1600", "-singlefile", "-"], data)
    with Image.open(io.BytesIO(ppm)) as opened:
        img = opened.convert("RGB")
    require(img.getextrema()[0][0] < 100, f"抽查第 {number} 页光栅为空")
    img.save(path, optimize=True)


def visual_audit(source, manual, target):
    sample_dir = WORK / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    groups = {"source": (source, [1, 30, 60]), "manual": (manual, [1, 4, 5, 8, 10, 12, 15])}
    for group, (data, indices) in groups.items():
        for i in indices:
            render_sample(data, i, sample_dir / f"{group}-{i:02}.png")
    # 2x4 reviewer contact sheet; individual samples remain zoomable in .work.
    w, h, dx, dy = 400, 565, 424, 620
    board = Image.new("RGB", (4 * dx + 16, 2 * dy + 16), "#e9eff0")
    draw = ImageDraw.Draw(board)
    try:
        font = ImageFont.truetype("msyh.ttc", 18)
        title_font = ImageFont.truetype("msyhbd.ttc", 24)
    except OSError:
        font = ImageFont.truetype("Microsoft YaHei", 18)
        title_font = font
    draw.text((34, 110), "鉴别材料 · 版面抽查", font=title_font, fill="#14545c")
    for j, label in enumerate(["织幕全景图像拼接软件 V3.0", "源程序　01 / 30 / 60",
                               "说明书　01 / 05 / 10 / 15", "按实际 PDF 页面等比缩印"]):
        draw.text((36, 165 + j * 42), label, font=font, fill="#384f58")
    for k, (group, i) in enumerate([("source", 1), ("source", 30), ("source", 60), ("manual", 1),
                                    ("manual", 5), ("manual", 10), ("manual", 15)], 1):
        x, y = 16 + k % 4 * dx, 16 + k // 4 * dy
        with Image.open(sample_dir / f"{group}-{i:02}.png") as img:
            img.thumbnail((w, h), Image.Resampling.LANCZOS)
            board.paste(img, (x, y))
        label = "源程序" if group == "source" else "说明书"
        draw.text((x, y + h + 7), f"{label}   /   第 {i} 页", font=font, fill="#14545c")
    target.parent.mkdir(parents=True, exist_ok=True)
    board.save(target, optimize=True)


def verify(kit=KIT, *, plate=AUDIT, render=True):
    from scripts.order34_guide import guide_text
    from scripts.order34_manual import manual_page_endings, manual_page_titles

    stats, expected = source_stats(), source_pages()
    lengths = []
    files = {}
    report = {"software": TITLE, "passed": True, "source_inventory": stats, "pdf": files}
    buffers = {}
    for name in (SOURCE, MANUAL):
        data = (kit / name).read_bytes()
        buffers[name] = data
        require(0 < len(data) < 30_000_000, f"{name} 文件大小超限")
        pages = read_pages(data)
        n = len(pages)
        is_code = name == SOURCE
        titles, endings = manual_page_titles(), manual_page_endings()
        require(n == 60 if is_code else 16 <= n == len(titles) == len(endings) <= 20, f"{name} 页数不符：{n}")
        entry = files[name] = {"pages": n, "bytes": len(data), "sha256": digest(data), "paper": "A4"}
        for i, words in enumerate(pages, 1):
            check_header(words, i, n)
            lines = [wording(row) for row in rows(words)]
            text = "\n".join(lines)
            require("\ufffd" not in text and "\u25a1" not in text, f"{name} 第 {i} 页含不可识别字符")
            findings = scan(text)
            require(not findings, f"{name} 第 {i} 页触发扫描：{','.join(findings)}")
            if is_code:
                lengths.append(check_code(words, expected[i - 1], i))
            else:
                require(compact(titles[i - 1]) in compact(text), f"说明书第 {i} 页缺标题")
                require(compact(endings[i - 1]) in compact(text), f"说明书第 {i} 页缺正文末句")
        entry["headers_verified"] = n
        entry["privacy_and_notice_text_matches"] = 0
        if is_code:
            entry.update(code_lines_per_page=lengths, code_lines_compared=sum(lengths),
                         ordinal_ranges=[[expected[0][0].ordinal, expected[29][-1].ordinal],
                                         [expected[30][0].ordinal, expected[-1][-1].ordinal]],
                         final_line={"module": expected[-1][-1].module, "line": expected[-1][-1].number,
                                     "text": expected[-1][-1].text.strip()})
        else:
            manual_evidence(data, pages, entry)
            entry["titles_and_endings_verified"] = n
    require(sum(map(len, buffers.values())) < 15_000_000, "两份 PDF 总容量超出申报包的体积预算")
    guide = (kit / GUIDE).read_text(encoding="utf-8")
    require(guide == guide_text(stats["effective_lines"]), "指南不匹配当前源程序量或字段草稿")
    require(not scan(guide, brand=False), "指南触发隐私或版权声明扫描")
    report["guide"] = {"filename": GUIDE, "matches_current_template_and_line_count": True}
    report["scope"] = "格式及文本规则核验，不核证权属、发表事实、截图内全部隐私或登记结论。"
    if render:
        visual_audit(buffers[SOURCE], buffers[MANUAL], plate)
        report["visual_audit"] = {"plate": AUDIT.name, "sha256": digest(plate.read_bytes()),
                                  "source_samples": [1, 30, 60], "manual_samples": [1, 4, 5, 8, 10, 12, 15]}
    return report


def write_report(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    try:
        report = verify()
    except (AuditError, OSError, ValueError) as exc:
        write_report(KIT / REPORT, {"software": TITLE, "passed": False, "reason": str(exc)})
        raise SystemExit(str(exc)) from exc
    write_report(KIT / REPORT, report)
    print("PASS:", KIT / REPORT)


if __name__ == "__main__":
    main()
