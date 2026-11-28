"""Optional offscreen Chromium exercise of the real Studio UI (PySide6 QtWebEngine)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/order18-interactive-web-studio-20261128/browser_smoke.json"


def run():
    # Use an unnamed (off-the-record) browser profile, no global browser, no
    # existing cookies, and a fresh worktree-local scratch/download directory.
    scratch = ROOT / ".work"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        tmp = Path(directory)
        os.environ.update(QT_QPA_PLATFORM="offscreen", QTWEBENGINE_CHROMIUM_FLAGS=(
            "--disable-gpu --disable-background-networking --disable-component-update "
            "--disable-breakpad --disk-cache-dir=\"" + str(tmp / "cache") + "\""),
                          TEMP=directory, TMP=directory)
        from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer, QUrl
        from PySide6.QtTest import QTest
        from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6.QtWidgets import QApplication
        from xiyuan_mvp.project_io import load_xiyuan_project
        from xiyuan_mvp.web_server import create_server

        app = QApplication.instance() or QApplication([])
        profile = QWebEngineProfile(app)
        profile.setPersistentStoragePath(str(tmp / "storage"))
        profile.setCachePath(str(tmp / "cache"))
        profile.setDownloadPath(directory)

        class Page(QWebEnginePage):
            def chooseFiles(self, mode, old_files, accepted_types):
                return [str(tmp / "saved.xiyuan")]

        page = Page(profile, app)
        view = QWebEngineView()
        view.resize(1360, 840)
        view.setPage(page)
        view.show()
        downloaded = set()

        def download(item):
            name = "saved.xiyuan" if item.suggestedFileName().endswith(".xiyuan") else "saved.png"
            item.setDownloadDirectory(directory)
            item.setDownloadFileName(name)
            item.isFinishedChanged.connect(lambda: downloaded.add(name) if item.isFinished() else None)
            item.accept()

        profile.downloadRequested.connect(download)
        trace = {}

        def js(script):
            loop = QEventLoop()
            out = []
            def done(value):
                out.append(value)
                loop.quit()
            page.runJavaScript(script, 0, done)
            QTimer.singleShot(5000, loop, loop.quit)
            if not out:
                loop.exec()
            if not out:
                raise RuntimeError("Timed out executing a browser observation")
            return out[0]

        def until(test, message, seconds=30):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if test():
                    return
                QTest.qWait(40)
            raise AssertionError(message)

        def point(script):
            x, y = json.loads(js("JSON.stringify(" + script + ")"))
            return QPoint(round(x), round(y))

        def click(elem):
            pos = point("(()=>{const b=document.querySelector(" + json.dumps(elem) +
                        ").getBoundingClientRect();return [b.x+b.width/2,b.y+b.height/2]})()")
            QTest.mouseClick(view.focusProxy(), Qt.MouseButton.LeftButton, pos=pos)
            QTest.qWait(80)

        def ready():
            return js("typeof state!=='undefined' && !!state && !busy")

        def hash_image():
            return hashlib.sha256(base64.b64decode(js("state.png"))).hexdigest()

        with create_server(port=0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                page.setUrl(QUrl(f"http://127.0.0.1:{server.server_port}/"))
                until(lambda: js("document.querySelector('#lamp')?.classList.contains('on')"), "Health unavailable")
                click("#demo")
                until(ready, "Built-in synthetic pair did not stitch")
                trace["demo_stitched"] = True
                original_id = js("state.id")
                # Choose a real baseline boundary sample near the middle row.
                pos = point("""(()=>{const c=state.oldLine,w=c.width,h=c.height,y=h>>1;
                    const p=c.getContext('2d').getImageData(0,y,w,1).data;
                    let x=0;while(x<w&&!p[4*x+3])x++;if(x===w)throw Error('Missing boundary');
                    const b=document.querySelector('#screen').getBoundingClientRect();
                    return [b.x+(x+.5)*b.width/w,b.y+(y+.5)*b.height/h]})()""")
                click("[data-tool=avoid_seam]")
                QTest.mouseClick(view.focusProxy(), Qt.MouseButton.LeftButton, pos=pos)
                until(lambda: js("dirty"), "Native brush click did not paint")
                click("#recut")
                until(lambda: ready() and not js("dirty"), "Recut failed")
                trace["avoid_compliance_display"] = js("document.querySelector('#qAvoid').textContent")
                changed = js("state.oldLine.toDataURL()!==state.newLine.toDataURL()")
                assert changed and trace["avoid_compliance_display"] == "100.0%"
                trace["recut_changed_seam"] = changed
                click("#split")
                trace["comparison_percent"] = int(js("document.querySelector('#splitValue').textContent.slice(0,-1)"))
                assert 0 < trace["comparison_percent"] < 100
                click("#lines")
                trace["seam_overlay_hidden"] = not js("document.querySelector('#lines').checked")
                assert trace["seam_overlay_hidden"]
                snap = hash_image()
                click("#save")
                until(lambda: "saved.xiyuan" in downloaded, "Project download failed")
                project = load_xiyuan_project(tmp / "saved.xiyuan")
                trace["saved_avoid_pixels"] = int((project.constraints.avoid_seam_mask != 0).sum())
                assert trace["saved_avoid_pixels"] > 0
                click("#export")
                until(lambda: "saved.png" in downloaded, "PNG export failed")
                assert hashlib.sha256((tmp / "saved.png").read_bytes()).hexdigest() == snap
                trace["exported_png_sha256"] = snap
                # A single eraser dab covers the original dab; slightly enlarge
                # it to clear all antialiased edge samples after mask binarizing.
                click("[data-tool=erase]")
                js("document.querySelector('#size').value=40")
                QTest.mouseClick(view.focusProxy(), Qt.MouseButton.LeftButton, pos=pos)
                until(lambda: js("dirty"), "Eraser did not mark the canvas dirty")
                click("#recut")
                until(lambda: ready() and not js("dirty"), "Erase recut failed")
                trace["erased_boundary_restored"] = js("state.oldLine.toDataURL()===state.newLine.toDataURL()")
                assert trace["erased_boundary_restored"]
                click("#open")
                until(lambda: ready() and js("state.id") != original_id, "Project file chooser restore failed")
                trace["loaded_png_sha256"] = hash_image()
                assert trace["loaded_png_sha256"] == snap
                return {"browser": "QtWebEngine / offscreen", "input": "built-in synthetic terrain demo", **trace}
            finally:
                server.shutdown()
                thread.join()
                view.close()
                # Delete page before its profile; both are short-lived and private.
                import shiboken6
                shiboken6.delete(view)
                shiboken6.delete(page)
                shiboken6.delete(profile)
                app.processEvents()


if __name__ == "__main__":
    report = run()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(OUT.relative_to(ROOT))
