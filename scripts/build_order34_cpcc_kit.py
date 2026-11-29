"""重建 织幕全景图像拼接软件 V3.0 申报包，不访问网络或登记账号。

Windows PowerShell（仓库根目录，已激活 Python 3.12 环境）：
  $env:PYTHONPATH = (Get-Location).Path
  python scripts/build_order34_cpcc_kit.py
  python scripts/verify_order34_cpcc_kit.py
依赖：Git、PySide6（含 QtWebEngine）、Pillow、Microsoft YaHei、Consolas，
以及 PATH 中的 Poppler：pdftotext、pdfimages、pdftoppm。
真实截图使用已审定的仓库素材；每次重建不需要联网下载或重跑算法。
"""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.order34_guide import write_guide
from scripts.order34_layout import AUDIT, GUIDE, KIT, MANUAL, REPORT, SOURCE, WORK, print_html, source_html
from scripts.order34_manual import manual_html
from scripts.order34_source import source_pages, source_stats
from scripts.verify_order34_cpcc_kit import verify, write_report


def main():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    WORK.mkdir(exist_ok=True, parents=True)
    # Publish nothing until both PDFs, their current worksheet and the visual
    # proof pass together. A failed rebuild leaves the last good kit in place.
    with TemporaryDirectory(dir=WORK, prefix="build-") as scratch:
        stage = Path(scratch)
        print_html(source_html(source_pages()), stage / SOURCE)
        print_html(manual_html(), stage / MANUAL)
        write_guide(stage / GUIDE, source_stats()["effective_lines"])
        report = verify(stage, plate=stage / AUDIT.name)
        write_report(stage / REPORT, report)
        KIT.mkdir(exist_ok=True, parents=True)
        AUDIT.parent.mkdir(exist_ok=True, parents=True)
        for name in (SOURCE, MANUAL, GUIDE, REPORT):
            (stage / name).replace(KIT / name)
        (stage / AUDIT.name).replace(AUDIT)
    print("PASS:", KIT)
    for name, info in report["pdf"].items():
        print(f"  {name}: {info['pages']} 页 / {info['bytes']:,} 字节")


if __name__ == "__main__":
    main()
