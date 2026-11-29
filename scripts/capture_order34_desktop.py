"""Optional: recapture the manual's four desktop illustrations from the real GUI.

The ordinary kit build uses these reviewed JPEGs. This script needs no user
photos, account, model or network. It captures only the relevant widgets, not
the application's banner, operating-system chrome, log or user profile path.
"""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "scripts/order34_assets"


def main() -> None:
    import cv2
    from PySide6.QtCore import QRect
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import MainWindow
    from xiyuan_mvp.image_io import write_image
    from xiyuan_mvp.web_demos import demo_sweep

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    cv2.setNumThreads(2)
    app = QApplication([])
    app.setStyle("Fusion")
    ASSETS.mkdir(exist_ok=True)
    scratch = ROOT / ".work/order34"
    scratch.mkdir(exist_ok=True, parents=True)
    initial = Path.cwd()
    with TemporaryDirectory(dir=scratch) as tmp:
        os.chdir(tmp)
        try:
            clip = demo_sweep()
            views = [clip.frames[i] for i in (16, 46, 0, 31)]
            paths = []
            for name, indices in [("双图", (2, 0)), ("宽幅", (0, 1, 2, 3))]:
                group = []
                for i in indices:
                    path = Path("示例素材") / name / f"镜头_{i + 1}.png"
                    write_image(path, views[i])
                    group.append(str(path))
                paths.append(group)
            h, w = clip.frames[0].shape[:2]
            video = "sample.avi"
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), clip.fps, (w, h))
            assert writer.isOpened(), "MJPEG encoder unavailable"
            for frame in clip.frames:
                writer.write(frame)
            writer.release()
            win = MainWindow(output_root="成片")
            win.resize(1380, 920)
            win.show()

            def wait(widget):
                deadline = time.monotonic() + 120
                while widget.worker is not None and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(.05)  # Release the GIL for the native worker's Python steps.
                if widget.worker is not None:
                    raise TimeoutError("Desktop task did not finish")
                QTest.qWait(300)

            def shot(widget, name, height=None):
                rect = QRect(0, 0, widget.width(), height or widget.height())
                ok = widget.grab(rect).save(str(ASSETS / (name + ".jpg")), "JPEG", 94)
                if not ok:
                    raise OSError(name)
                print(f"Captured {name}", flush=True)

            for slot, path in zip(("a", "b"), paths[0]):
                win.set_input(slot, path)
            win.auto_pro.click()
            wait(win)
            assert win.result is not None, win.log.toPlainText()
            win.tabs.setCurrentWidget(win.initial_view)
            shot(win.workspace, "desktop_pair")

            win._pick_mode("multi")
            win.set_sequence(paths[1])
            win.run_button.click()
            wait(win)
            assert win.result and win.result.metrics["sequence_count"] == 4
            win.tabs.setCurrentWidget(win.initial_view)
            shot(win.workspace, "desktop_multi")

            win._pick_mode("batch")
            win.batch_input.setText("示例素材")
            win.batch_output.setText("队列交付")
            win.batch_start.click()
            wait(win)
            assert win.batch_summary and win.batch_table.rowCount() == 2
            shot(win.batch_page, "desktop_batch", win.batch_table.y() + 135)

            dialog = win.open_video_panorama(path=video)
            dialog.resize(1120, 630)
            dialog.start_button.click()
            wait(dialog)
            assert dialog.result and dialog.frame_count >= 2
            shot(dialog, "desktop_video", dialog.panorama_view.geometry().bottom() + 1)
            dialog.close()
            win.close()
            app.processEvents()
        finally:
            os.chdir(initial)


if __name__ == "__main__":
    main()
