"""Reproduce the four v2 workbench plates from local photographs, without any model or network.

Run with .venv/Scripts/python.exe scripts/capture_order11_studio.py. The HTML/CSV and
full-size PNGs used in the queue plate remain beside screenshots/ in batch-example/.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT = ROOT / "outputs/order11-v2-release/screenshots"
PAIR_DATA = ROOT / "outputs/midterm-survey"
MULTI_DATA = ROOT / "data/gpt-fusion-library/originals/openpano/example-data/zijing"


def prepare_inputs(pair_data, multi_data):
    import cv2
    from xiyuan_mvp.image_io import read_image, write_image

    root = Path("演示场景")
    groups = []
    for name, folder, files in [
        ("01 庭园 · 双图", pair_data / "ges-apap-01-garden-b6f9916a", ("input_a.png", "input_b.png")),
        ("02 路口 · 接缝诊断", pair_data / "rew-anap-intersection-88514d1e", ("input_a.png", "input_b.png")),
        ("03 紫荆校园 · 三图", multi_data, ("medium01.jpg", "medium02.jpg", "medium03.jpg")),
    ]:
        targets = []
        for n, filename in enumerate(files, 1):
            photo = read_image(folder / filename)
            ratio = 890 / max(photo.shape[:2])
            small = cv2.resize(photo, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            target = root / name / f"镜头_{n:02d}.png"
            write_image(target, small)
            targets.append(str(target))
        groups.append(targets)
    invalid = root / "04 损坏文件 · 隔离示例"
    invalid.mkdir()
    (invalid / "损坏帧.png").write_bytes(b"corrupted image fixture")
    shutil.copyfile(groups[0][0], invalid / "完好帧.png")
    return root, groups


def verify_report(directory):
    from xiyuan_mvp.image_io import read_image

    class Assets(HTMLParser):
        def __init__(self):
            super().__init__()
            self.urls = set()

        def handle_starttag(self, tag, attrs):
            self.urls.update(v for k, v in attrs if k in ("href", "src"))

    parser = Assets()
    parser.feed((directory / "batch_report.html").read_text(encoding="utf-8"))
    assert len(parser.urls) == 7, parser.urls  # CSV + three full views + three thumbnails
    for url in parser.urls:
        u = urlsplit(url)
        assert not u.scheme and not u.netloc and not u.query
        target = directory / unquote(u.path)
        assert target.resolve().is_relative_to(directory.resolve()) and target.is_file(), target
        if target.suffix in (".jpg", ".png"):
            assert read_image(target).size, target
    with (directory / "batch_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["status"] for r in rows] == ["ok", "ok", "ok", "failed"], rows
    assert all((directory / r["output"]).is_file() for r in rows if r["status"] == "ok")


def capture(directory=DEFAULT, *, pair_data=PAIR_DATA, multi_data=MULTI_DATA):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_SCALE_FACTOR", "1.5")
    import cv2
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import MainWindow

    cv2.setNumThreads(2)
    directory = Path(directory).resolve()
    pair_data, multi_data = Path(pair_data).resolve(), Path(multi_data).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    app = QApplication.instance() or QApplication(["xiyuan-studio-capture"])
    app.setStyle("Fusion")
    initial = Path.cwd()
    with TemporaryDirectory(prefix="xiyuan-v2-plates-") as scratch:
        os.chdir(scratch)
        win = None
        try:
            inputs, (garden, street, campus) = prepare_inputs(pair_data, multi_data)
            win = MainWindow(output_root="工作记录")
            win.resize(1520, 1010)
            win.show()

            def choose(widget, value):
                i = widget.findData(value)
                assert i >= 0
                widget.setCurrentIndex(i)

            def wait_job():
                worker = win.worker
                if worker is None or not worker.wait(180_000):
                    raise RuntimeError("Studio worker did not finish: " + win.log.toPlainText())
                for _ in range(3):
                    app.processEvents()
                assert not win._is_busy(), win.log.toPlainText()

            def shot(filename):
                # Keep the real audit/log messages; redact ONLY the temporary Windows user path.
                win.log.setPlainText(win.log.toPlainText().replace(str(Path.cwd()) + os.sep, ""))
                win.log.verticalScrollBar().setValue(win.log.verticalScrollBar().maximum())
                QTest.qWait(80)
                pix = win.grab()
                out = directory / filename
                assert pix.width() >= 1500 and pix.height() >= 900
                if not pix.save(str(out), "PNG"):
                    raise OSError(f"Could not save {out}")
                print(f"{filename}: {pix.width()} x {pix.height()}", flush=True)

            def pair(paths):
                win.set_input("a", paths[0])
                win.set_input("b", paths[1])
                choose(win.warp_mode, "apap")
                choose(win.fusion_mode, "optimal_multiband")
                choose(win.outpaint_mode, "fast_local")
                win.auto_router.setChecked(True)
                choose(win.router_policy, "local_only")
                win.run_button.click()
                wait_job()
                r = win.result
                assert r and not r.metrics["use_ai"] and r.metrics["warp_mode_applied"] == "apap"
                assert r.metrics["outpainting"]["mode"] == "fast_local"
                return r

            pair(garden)
            win.quad_toggle.setChecked(True)
            assert all(v._image is not None for v in win.quad_view.views)
            shot("01_quad.png")

            win.quad_toggle.setChecked(False)
            r = pair(street)
            assert r.metrics["auto_router_boxes"], "expected real detector boxes in the street scene"
            win.defect_preview.setChecked(True)
            assert win.tabs.currentWidget() == win.defect_view
            # Inspect the actual detector output at the same zoom an editor would
            # use. No drawing, labeling or recoloring is done to the grabbed widget.
            view = win.defect_view
            QTest.qWait(80)
            view.fit_image()
            view._auto_fit = False
            view.scale(3.0, 3.0)
            boxes = r.metrics["auto_router_boxes"]
            view.centerOn(sum(x+w/2 for x,y,w,h in boxes)/len(boxes),
                          sum(y+h/2 for x,y,w,h in boxes)/len(boxes))
            shot("02_defects.png")
            win.defect_preview.setChecked(False)
            win.seam_preview.setChecked(False)

            choose(win.work_mode, "multi")
            win.set_sequence([campus[i] for i in (2, 0, 1)])
            win.auto_router.setChecked(False)
            win.straighten.setChecked(True)
            choose(win.outpaint_mode, "fast_local")
            win.run_button.click()
            wait_job()
            assert win.result and win.result.metrics["sequence_count"] == 3, win.log.toPlainText()
            assert win.result.metrics["outpainting"]["outpainted_area_pct"] > 0
            assert win.result.metrics["outpainting"]["core_valid_changed_pixels"] == 0
            win.tabs.setCurrentWidget(win.final_view)
            shot("03_panorama.png")

            choose(win.work_mode, "batch")
            win.batch_input.setText(str(inputs))
            win.batch_output.setText("batch-example")
            win.batch_auto_route.setChecked(True)
            win.batch_fast_outpaint.setChecked(True)
            win.batch_start.click()
            wait_job()
            assert win.batch_summary and win.batch_table.rowCount() == 4 and win.batch_report_button.isEnabled()
            shot("04_batch.png")
            dest = directory.parent / "batch-example"
            shutil.copytree(win.batch_summary.report_path.parent, dest, dirs_exist_ok=True)
            verify_report(dest)
        finally:
            if win is not None:
                if win.worker and win.worker.isRunning():
                    win.worker.requestInterruption()
                    win.worker.wait()
                win.close()
                app.processEvents()
            os.chdir(initial)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument("--pair-data", type=Path, default=PAIR_DATA)
    p.add_argument("--multi-data", type=Path, default=MULTI_DATA)
    args = p.parse_args()
    capture(args.output, pair_data=args.pair_data, multi_data=args.multi_data)
