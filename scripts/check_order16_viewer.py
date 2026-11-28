"""Optional offline browser smoke test (PySide6 QtWebEngine; not needed for export).

Run from the worktree root with PYTHONPATH=. and QT_QPA_PLATFORM=offscreen.
Exercises the actual exported file:// document twice, once with WebGL disabled.
Colors are decoded from each renderer's framebuffer, not inferred from markup.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from time import monotonic

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Avoid offscreen compositor/Canvas2D sharing a GPU surface while the test
# reads its pixels. WebGL stays enabled for the first page.
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS",
                      "--disable-accelerated-2d-canvas --disable-gpu-rasterization "
                      "--disable-gpu-compositing --enable-unsafe-swiftshader")

import numpy as np
from PySide6.QtCore import QUrl
from PySide6.QtTest import QTest
from PySide6.QtWebEngineCore import (QWebEnginePage, QWebEngineProfile, QWebEngineSettings,
                                     QWebEngineUrlRequestInfo, QWebEngineUrlRequestInterceptor,
                                     qWebEngineChromiumVersion)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication

from xiyuan_mvp.pano_viewer_export import export_spherical_viewer_html
from xiyuan_mvp.run_io import write_json


class FileOnly(QWebEngineUrlRequestInterceptor):
    """Record and block any request other than the file under test or embedded data."""
    def __init__(self, page_url: QUrl) -> None:
        super().__init__()
        self.url = page_url
        self.blocked_schemes: list[str] = []

    def interceptRequest(self, info: QWebEngineUrlRequestInfo) -> None:  # noqa: N802
        url = info.requestUrl()
        if url != self.url and url.scheme() != "data":
            self.blocked_schemes.append(url.scheme())
            info.block(True)


def evaluate(page: QWebEnginePage, script: str) -> object:
    """Process Qt events until the browser returns the JS expression's result."""
    result: list = []
    page.runJavaScript(script, 0, result.append)
    deadline = monotonic() + 10
    while not result and monotonic() < deadline:
        QTest.qWait(20)
    if not result:
        raise RuntimeError("Timed out waiting for Chromium")
    return result[0]


def read_when(page: QWebEnginePage, expression: str) -> dict:
    deadline = monotonic() + 30
    while monotonic() < deadline:
        value = evaluate(page, expression)
        if value:
            return json.loads(value)
        QTest.qWait(60)
    raise RuntimeError("Timed out waiting for a rendered browser frame")


_READ_PIXEL = """
window.sample = null;
dispatchEvent(new Event('resize')); // schedule viewer draw, then sample that frame
requestAnimationFrame(() => {
  const canvas = document.querySelector('canvas.stage:not([hidden])');
  const x = Math.floor(canvas.width/2), y = Math.floor(canvas.height/2);
  let rgba;
  if(canvas.id === 'gpu'){
    const gl = canvas.getContext('webgl'); rgba=new Uint8Array(4);
    gl.readPixels(x,y,1,1,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
  }else{rgba=canvas.getContext('2d').getImageData(x,y,1,1).data;}
  window.sample = {rgba: Array.from(rgba), hud: document.getElementById('hud').textContent,
    mode: Number(document.querySelector('[data-mode][aria-pressed="true"]').dataset.mode),
    info: !document.getElementById('info').hidden,
    cruise: document.getElementById('cruise').getAttribute('aria-pressed')==='true'};
});
"""


def capture(page: QWebEnginePage, action: str) -> dict:
    evaluate(page, action + ";\n" + _READ_PIXEL)
    return read_when(page, "window.sample && JSON.stringify(window.sample)")


def exercise(url: QUrl, *, webgl: bool, profile_root: Path) -> dict:
    profile = QWebEngineProfile()  # no named profile, no disk persistence
    profile.setCachePath(str(profile_root / "cache"))
    profile.setPersistentStoragePath(str(profile_root / "storage"))
    gate = FileOnly(url)
    profile.setUrlRequestInterceptor(gate)
    view = QWebEngineView()
    page = QWebEnginePage(profile, view)
    page.settings().setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, webgl)
    view.setPage(page)
    view.resize(641, 401)
    view.show()
    view.load(url)
    try:
        read_when(page, """(() => {
          const s=document.getElementById('hud')?.textContent;
          return s && s.includes('FOV') ? JSON.stringify(s) : '';
        })()""")
        normal = capture(page, "")
        # The left/right texel centers straddle ±π. At the cut itself the
        # sampler should read their bilinear mean, not clamp to one end.
        meridian = capture(page, """
          for(let i=0;i<36;i++) document.querySelector('canvas.stage:not([hidden])')
            .dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));
        """)
        evaluate(page, "document.getElementById('reset').click()")
        planet = capture(page, "document.querySelector('[data-mode=\"1\"]').click()")
        flat = capture(page, "document.querySelector('[data-mode=\"2\"]').click()")
        changed = capture(page, """
          const cv=document.querySelector('canvas.stage:not([hidden])');
          cv.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));
          cv.dispatchEvent(new WheelEvent('wheel',{deltaY:-180}));
          document.getElementById('meta').click(); document.getElementById('cruise').click();
        """)
        reset = capture(page, "document.getElementById('reset').click()")
        samples = dict(perspective=normal, meridian=meridian, planet=planet,
                       flat=flat, changed=changed, reset=reset)
        expected_renderer = "WebGL" if webgl else "Canvas 2D"
        assert normal["hud"].startswith(expected_renderer), normal["hud"]
        for frame, expected in ((normal, [210, 70, 45]), (planet, [35, 195, 85]),
                                (flat, [210, 70, 45]), (reset, [210, 70, 45])):
            assert max(abs(a-b) for a, b in zip(frame["rgba"][:3], expected)) <= 4, frame
        assert max(abs(a-b) for a, b in zip(meridian["rgba"][:3], [40, 60, 180])) <= 9, meridian
        assert [normal["mode"], planet["mode"], flat["mode"]] == [0, 1, 2]
        assert changed["info"] and changed["cruise"] and "FOV 70°" not in changed["hud"]
        assert reset["mode"] == 0 and not reset["cruise"] and reset["hud"] == normal["hud"]
        assert not gate.blocked_schemes, gate.blocked_schemes
        return {"renderer": expected_renderer, "samples": samples,
                "external_request_count": len(gate.blocked_schemes)}
    finally:
        # Destroy the view (and its child page) before the profile.
        view.close()
        view.deleteLater()
        QTest.qWait(100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(
        "outputs/order16-spherical-360-20261128/viewer_check.json"))
    args = parser.parse_args()
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp).resolve()
        texture = np.full((240, 480, 3), [45, 70, 210], np.uint8)
        texture[:, :32], texture[:, -32:] = [200, 80, 40], [160, 40, 40]
        texture[-30:] = [85, 195, 35]
        path = export_spherical_viewer_html(texture, root / "probe.html", metadata={"probe": True})
        url = QUrl.fromLocalFile(str(path))
        checks = [exercise(url, webgl=g, profile_root=root / str(g)) for g in (True, False)]
    write_json(args.output, {"chromium": qWebEngineChromiumVersion(), "checks": checks,
                             "texture": "procedural center/nadir/meridian chart, not benchmark imagery"})
    print(f"Verified WebGL and Canvas 2D. Evidence: {args.output}")


if __name__ == "__main__":
    main()
