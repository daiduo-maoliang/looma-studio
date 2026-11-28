"""Capture real V1.0 Qt widgets on a local CPU run; no model or network is invoked."""
from __future__ import annotations
from contextlib import chdir
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def capture(directory: Path, *, missing_only=False) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_SCALE_FACTOR", "1.5")
    from PySide6.QtWidgets import QApplication, QScrollArea
    from xiyuan_mvp.gui import MainWindow
    from xiyuan_mvp.image_io import read_image

    directory = directory.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    inputs = ROOT / "outputs/midterm-survey/rew-anap-intersection-88514d1e"
    app = QApplication.instance() or QApplication(["xiyuan-capture"])
    app.setStyle("Fusion")
    win = MainWindow()
    win.resize(1450, 1000)
    win.show()
    scroll = win.findChild(QScrollArea)

    def shot(name):
        app.processEvents()
        out = directory / f"gui_{name}.png"
        if missing_only and out.is_file():
            return
        if not win.grab().save(str(out), "PNG"):
            raise OSError(f"Could not capture {name}")

    try:
        with chdir(inputs):
            win.set_input("a", "input_a.png")
            win.set_input("b", "input_b.png")
            win.warp_mode.setCurrentIndex(win.warp_mode.findData("apap"))
            win.tabs.setCurrentWidget(win.source_a_view)
            shot("input")
            win._sync_config()
            result = win.pipeline.run(read_image("input_a.png"), read_image("input_b.png"))
        win._on_result(result)
        win._set_busy(False)
        win.comparison_toggle.setChecked(True)
        win.initial_view.set_split_ratio(.48)
        shot("overview")
        win.tabs.setCurrentWidget(win.mask_view)
        scroll.ensureWidgetVisible(win.reset_mask_button)
        shot("mask")
        win.repair_engine.setCurrentIndex(win.repair_engine.findData("sdxl_inpaint"))
        scroll.ensureWidgetVisible(win.sdxl_model_path)
        shot("sdxl_settings")
        win.repair_engine.setCurrentIndex(win.repair_engine.findData("cloud"))
        scroll.ensureWidgetVisible(win.engine_hint)
        shot("cloud_settings")
        win.tabs.setCurrentWidget(win.initial_view)
        win.repair_engine.setCurrentIndex(win.repair_engine.findData("sdxl_inpaint"))
        scroll.ensureWidgetVisible(win.job_button)
        # Only the save-file picker is supplied; invoke the real export button and verify the PNG.
        with TemporaryDirectory() as tmp, chdir(tmp), patch(
            "xiyuan_mvp.gui.QFileDialog.getSaveFileName", return_value=("intersection-panorama.png", "PNG (*.png)")
        ):
            win.save_button.click()
            if not (read_image("intersection-panorama.png") == result.final_image).all():
                raise ValueError("Export differs from the selected original-resolution view")
            shot("export")
    finally:
        win.close()
        app.processEvents()

if __name__ == "__main__":
    capture(ROOT / "outputs/order6-delivery")
