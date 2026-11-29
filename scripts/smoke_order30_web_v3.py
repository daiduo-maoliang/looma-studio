"""Exercise all four workspaces with native Qt Chromium input and a real HTTP server.

Run at the worktree root with PYTHONPATH=. and the project's Python. No public
hosts, installed browsers, browser driver, devtools port, or user profile needed.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from multiprocessing import get_context
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "order33-looma-rebrand-20261129"
PANELS = (
    ("tab1_pair_brush.png", "PAIR REFINEMENT", "01", "Seam brush   /   Color grading"),
    ("tab2_multi_360.png", "SPHERICAL STITCH", "02", "Loop closure   /   Live WebGL"),
    ("tab3_video_pano.png", "VIDEO PANORAMA", "03", "Motion filtering   /   Keyframe strip"),
    ("tab4_mosaic_audit.png", "MOSAIC & QUALITY", "04", "Grid discovery   /   Six-axis audit"),
)


def showcase(out):
    """Place unaltered screenshots on an editorial contact sheet."""
    def font(size, bold=False):
        for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else
                     ("segoeui.ttf", "DejaVuSans.ttf")):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    with Image.open(out / PANELS[0][0]) as first:
        width, height = first.size
    margin, gap, head, label, foot = 48, 36, 176, 84, 52
    canvas = Image.new("RGB", (width*2+gap+2*margin, head+(height+label)*2+gap+foot), "#111a1b")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 25), "LOOMA STUDIO  /  IMAGING SYSTEMS", fill="#99cfbb", font=font(24, True))
    draw.text((margin, 64), "Web Studio   /   Four workspaces", fill="#f4f4eb", font=font(58, True))
    draw.text((canvas.width-margin, 95), "PRODUCT ATLAS      •      V3.0", anchor="rm",
              fill="#aebeba", font=font(28))
    for i, (name, title, number, subtitle) in enumerate(PANELS):
        x, y = margin + i%2*(width+gap), head+i//2*(height+label+gap)
        draw.line((x, y, x+width, y), fill="#526563", width=2)
        draw.text((x, y+23), number, font=font(30, True), fill="#a2dbba")
        draw.text((x+70, y+23), title, font=font(30, True), fill="#eeefe8")
        draw.text((x+width, y+46), subtitle, font=font(23), anchor="rs", fill="#b0bdb6")
        with Image.open(out / name) as im:
            assert im.size == (width, height)
            canvas.paste(im, (x, y+label))
    canvas.save(out / "web_studio_v3_4tabs_showcase.png", optimize=True)


def _serve_recording(pipe):
    """Child process: only the server loads/executes native image pipelines."""
    import cv2
    from xiyuan_mvp.web_server import create_server

    # Bound native CPU fan-out in a smoke test (production is unchanged).
    cv2.setNumThreads(2)
    try:
        with create_server(port=0) as srv:
            lock = threading.Lock()
            class ObservedHandler(srv.RequestHandlerClass):
                # Time actual request handling, including body read + serialisation.
                def handle_one_request(self):
                    self.started = time.perf_counter()
                    super().handle_one_request()

                def _reply(self, status, body, *args, **kwargs):
                    super()._reply(status, body, *args, **kwargs)
                    if self.path.startswith("/api/"):
                        # Do not publish even short-lived capability identifiers.
                        route = re.sub(r"[0-9a-f]{32}", "<id>", self.path)
                        with lock:
                            pipe.send(dict(method=self.command, path=route, status=status,
                                               elapsed_ms=round((time.perf_counter()-self.started)*1000, 2)))


            srv.RequestHandlerClass = ObservedHandler
            thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": .04})
            thread.start()
            try:
                pipe.send(srv.server_port)
                assert pipe.recv() == "stop"
            finally:
                srv.shutdown()
                thread.join()
        pipe.send("closed")
    finally:
        pipe.close()


@contextmanager
def observed_server():
    # A real browser and service do not share an interpreter or OpenCV/Qt DLL
    # shutdown state. An anonymous pipe carries only receipts, never images.
    ctx = get_context("spawn")
    receiver, child = ctx.Pipe()
    worker = ctx.Process(target=_serve_recording, args=(child,))
    worker.start()
    child.close()
    events, lock = [], threading.Lock()
    closed = threading.Event()

    def receive():
        try:
            while True:
                item = receiver.recv()
                if item == "closed":
                    closed.set()
                    return
                with lock:
                    events.append(item)
        except EOFError:
            pass

    try:
        if not receiver.poll(45):
            raise TimeoutError("HTTP server failed to start")
        port = receiver.recv()
        listener = threading.Thread(target=receive)
        listener.start()
        try:
            yield port, events, lock
        finally:
            receiver.send("stop")
            listener.join(15)
    finally:
        worker.join(5)
        # Windows native codec libraries can linger in process-level DLL unload
        # even after server_close(), all sockets, and the serving thread are gone.
        # Only reap our own isolated child. Never treat a missing close receipt
        # or a premature crash as success.
        late_unload = worker.is_alive()
        if late_unload:
            worker.terminate()
            worker.join(5)
        receiver.close()
        if not closed.is_set() or worker.is_alive() or (not late_unload and worker.exitcode):
            raise RuntimeError("HTTP server failed to close cleanly")


def _check_integrated_pair(click, until, js, download_bytes, called):
    """Use the product's own download buttons; compare semantic ZIP payloads,
    excluding creation time and ZIP entry timestamps."""
    import base64
    import io
    import zipfile

    def members():
        with zipfile.ZipFile(io.BytesIO(download_bytes("#save"))) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        meta = json.loads(files.pop("manifest.json"))
        meta.pop("created_at")
        assert meta["parameters"]["local_flow_align"] is True
        assert meta["brushes"]["avoid_seam"]["pixels"] > 0
        return meta, files

    original = members()
    js("void(window.preAutoPair=state)")
    click("#auto_pro")
    until(lambda: called("/api/auto-pro") and js("""!busy && $('auto-delivery').open &&
          $('auto-preview').complete && $('auto-preview').naturalWidth > 0 &&
          $('auto-summary').textContent.trim().length > 0"""), "Smart Auto-Pro did not deliver")
    assert js("window.preAutoPair === state && !dirty")
    png = download_bytes("#auto-download")
    assert png == base64.b64decode(js("$('auto-preview').src.split(',')[1]"), validate=True)
    with Image.open(io.BytesIO(png)) as decoded:
        assert decoded.format == "PNG"
        decoded.load()
        size = list(decoded.size)
    assert members() == original, "Smart finish modified editable project contents"
    return dict(local_flow_parameter_saved=True, brush_rerouted=True,
                avoid_brush_pixels=original[0]["brushes"]["avoid_seam"]["pixels"],
                same_pair_session=True, project_contents_identical=True,
                preview_matches_download=True, png_size=size, png_bytes=len(png))


def run(out=OUT, *, integrated_pair=False):
    out.mkdir(parents=True, exist_ok=True)
    scratch = ROOT / ".work"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        tmp = Path(directory)
        os.environ.update(QT_QPA_PLATFORM="offscreen", QTWEBENGINE_CHROMIUM_FLAGS=(
            "--disable-background-networking --disable-component-update --disable-breakpad "
            "--disable-accelerated-2d-canvas --disable-gpu-rasterization "
            "--disable-gpu-compositing --enable-unsafe-swiftshader"),
            TEMP=directory, TMP=directory)
        tempfile.tempdir = directory
        from PySide6.QtCore import QPoint, Qt, QUrl
        from PySide6.QtTest import QTest
        from PySide6.QtWebEngineCore import (QWebEnginePage, QWebEngineProfile,
                                             QWebEngineUrlRequestInterceptor, qWebEngineChromiumVersion)
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6.QtWidgets import QApplication
        import shiboken6
        from xiyuan_mvp.pano_postprocess import read_gpano_xmp_jpeg

        own_app = QApplication.instance() is None
        app = QApplication([]) if own_app else QApplication.instance()
        app.setQuitOnLastWindowClosed(False)
        with observed_server() as (port, events, lock):
            errors, external, evidence = [], [], {}

            class Gate(QWebEngineUrlRequestInterceptor):
                def interceptRequest(self, info):
                    url = info.requestUrl()
                    if url.scheme() in ("http", "https", "ws", "wss"):
                        if (url.scheme(), url.host(), url.port()) != ("http", "127.0.0.1", port):
                            with lock:
                                external.append(url.scheme())
                            info.block(True)
                    elif url.scheme() not in ("data", "blob", "about"):
                        with lock:
                            external.append(url.scheme())
                        info.block(True)

            class Page(QWebEnginePage):
                def javaScriptConsoleMessage(self, level, message, line, source):
                    if level == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
                        errors.append({"line": line, "message": message[:220]})

            profile = QWebEngineProfile()
            profile.setPersistentStoragePath(str(tmp / "storage"))
            profile.setCachePath(str(tmp / "cache"))
            profile.setDownloadPath(directory)
            gate = Gate()
            profile.setUrlRequestInterceptor(gate)
            downloads = []

            def download(item):
                item.setDownloadDirectory(directory)
                item.setDownloadFileName(f"export-{len(downloads)}.bin")
                downloads.append(item)
                item.accept()

            profile.downloadRequested.connect(download)
            view = QWebEngineView()
            page = Page(profile, view)
            view.resize(1600, 1000)
            view.setPage(page)
            view.show()

            def pause(ms):
                # Avoid starving the request interceptor and telemetry receiver while
                # waiting for asynchronous browser rendering and actual network IO.
                end = time.monotonic() + ms/1000
                while time.monotonic() < end:
                    app.processEvents()
                    time.sleep(.012)
                app.processEvents()

            def js(script):
                got = []
                page.runJavaScript(script, 0, got.append)
                deadline = time.monotonic()+8
                while not got and time.monotonic() < deadline:
                    pause(15)
                if not got:
                    raise TimeoutError("Chromium did not answer")
                return got[0]

            def until(check, what, seconds=120):
                deadline = time.monotonic()+seconds
                while time.monotonic() < deadline:
                    if errors:
                        raise AssertionError(errors)
                    if check():
                        return
                    pause(40)
                status = js("document.querySelector('#status')?.textContent")
                raise AssertionError(f"{what}; status={status!r}; last HTTP requests={events[-4:]}")

            def point(expr):
                coords = js("JSON.stringify(" + expr + ")")
                assert coords, "Missing clickable geometry"
                x, y = json.loads(coords)
                assert 0 <= x < view.width() and 0 <= y < view.height(), (x, y)
                return QPoint(round(x), round(y))

            def center(selector):
                arg = json.dumps(selector)
                js(f"document.querySelector({arg}).scrollIntoView({{block:'nearest',behavior:'instant'}})")
                pause(60)
                return point(f"""(()=>{{
                    const el=document.querySelector({arg}),r=el.getBoundingClientRect();
                    const x=r.x+r.width/2,y=r.y+r.height/2;
                    if(!el.contains(document.elementFromPoint(x,y)) || el.disabled)return null;
                    return [x,y]}})()""")

            def click(selector):
                print(f"Click {selector}", flush=True)
                pos = center(selector)
                QTest.mouseClick(view.focusProxy(), Qt.MouseButton.LeftButton, pos=pos)
                pause(90)

            def image_size(selector):
                return js(f"""(()=>{{const im=document.querySelector({json.dumps(selector)});
                            return im?.complete && im.naturalWidth ? JSON.stringify(
                              [im.naturalWidth,im.naturalHeight]) : ''}})()""")

            def shot(i):
                js("window.scrollTo({top:0,behavior:'instant'})")
                pause(300)
                brand = js("document.querySelector('.brand-name').innerText.trim()")
                assert brand == "Looma Studio", brand
                assert not js("document.documentElement.scrollWidth>innerWidth+2")
                name = PANELS[i][0]
                assert view.grab().save(str(out / name))
                with Image.open(out / name) as im:
                    assert min(im.size) >= 900
                    extrema = im.convert("RGB").getextrema()
                    assert all(mx-mn > 100 for mn, mx in extrema), "Blank screenshot"
                print(f"Captured {name}", flush=True)

            def called(route):
                with lock:
                    return any(r["path"] == route and r["status"] == 200 for r in events)

            def download_bytes(selector):
                prior = len(downloads)
                click(selector)
                until(lambda: len(downloads)>prior and downloads[-1].isFinished(),
                      f"Download {selector} did not complete")
                file = tmp / downloads[-1].downloadFileName()
                assert file.is_file() and file.stat().st_size > 256
                return file.read_bytes()

            def cross_audit(selector, record):
                def count():
                    with lock:
                        return sum(r["path"] == "/api/audit" for r in events)
                old_count = count()
                js("void(window.previousCard=document.querySelector('#audit-card').getAttribute('src'))")
                click(selector)
                until(lambda: count()>old_count and bool(image_size("#audit-card"))
                      and js("!document.querySelector('#panel-quality').hidden")
                      and js("document.querySelector('#audit-card').getAttribute('src')!==window.previousCard"),
                      f"No new audit for {selector}")
                record["audit_grade"] = js("document.querySelector('#grade').textContent")
                assert record["audit_grade"] in ("S", "A", "B", "C", "D", "E", "F")

            try:
                page.setUrl(QUrl(f"http://127.0.0.1:{port}/"))
                until(lambda: called("/api/health") and js("!!document.querySelector('#tab-pair')"),
                      "Studio health/tab navigation unavailable")
                click("#tab-pair")
                if integrated_pair:
                    click("#local_flow_align")
                click("#demo")
                until(lambda: js("typeof state !== 'undefined' && !!state?.id && !busy"), "Pair did not stitch")
                click("[data-tool=avoid_seam]")
                # Use the actual detected path, never a magic screen position.
                center("#screen")
                pos = point("""(()=>{const c=state.oldLine,y=c.height>>1;
                    const p=c.getContext('2d').getImageData(0,y,c.width,1).data;
                    let x=0;while(x<c.width&&!p[4*x+3])x++;if(x===c.width)return null;
                    const b=document.querySelector('#screen').getBoundingClientRect();
                    return [b.x+(x+.5)*b.width/c.width,b.y+(y+.5)*b.height/c.height]})()""")
                QTest.mouseClick(view.focusProxy(), Qt.MouseButton.LeftButton, pos=pos)
                pause(100)
                if js("dirty && !busy"):
                    click("#recut")
                until(lambda: called("/api/seam-brush") and js("!busy && !dirty && state.oldLine.toDataURL()!==state.newLine.toDataURL()"),
                      "Brush did not reroute the original boundary")
                if integrated_pair:
                    evidence = _check_integrated_pair(click, until, js, download_bytes, called)
                    assert all(r["status"] == 200 for r in events), events
                    assert not external and not errors, (external, errors)
                    evidence.update(chromium=qWebEngineChromiumVersion(), platform="offscreen",
                                    external_requests=len(external), console_errors=len(errors),
                                    api_responses=events)
                    (out / "web-pair-check.json").write_text(json.dumps(evidence, indent=2)+"\n", "utf-8")
                    return evidence
                click("#split")
                split = int(js("document.getElementById('split').value"))
                assert 0 < split < 100
                # Select a non-identity look via the browser's keyboard handling.
                js("document.querySelector('#preset').focus()")
                QTest.keyClick(view.focusProxy(), Qt.Key.Key_Home)
                QTest.keyClick(view.focusProxy(), Qt.Key.Key_Down)
                pause(120)
                preset = js("document.querySelector('#preset').value")
                assert preset != "natural"
                click("#apply-post")
                until(lambda: called("/api/postprocess") and js("!busy && document.getElementById('mode').value==='finish'"),
                      "Color grading result missing")
                evidence["pair"] = dict(recut_changed_seam=True, before_after_split=split, preset=preset,
                         avoid_compliance=js("document.querySelector('#qAvoid').textContent"),
                         postprocess=js("document.getElementById('post-metrics').textContent.trim()"))
                evidence["pair"]["recut_latency"] = js("document.querySelector('#latency').textContent.trim()")
                # Keep the completed grade in the inspector, but photograph the editable
                # canvas and its actual before/after seam rather than disabling the brush.
                js("document.querySelector('#mode').focus()")
                QTest.keyClick(view.focusProxy(), Qt.Key.Key_Home)
                until(lambda: js("document.querySelector('#mode').value!=='finish'"), "Editable view missing")
                shot(0)
                gp = read_gpano_xmp_jpeg(download_bytes("#gpano"))
                assert gp["ProjectionType"] == "equirectangular"
                evidence["pair"]["gpano_crop_size"] = [gp["CroppedAreaImageWidthPixels"], gp["CroppedAreaImageHeightPixels"]]
                cross_audit("#pair-audit", evidence["pair"])

                click("#tab-multi")
                click("#multi-demo")
                until(lambda: image_size("#multi-image"), "Open panorama did not render")
                open_size = json.loads(image_size("#multi-image"))
                click("#sphere-mode")
                click("#multi-demo")
                hud_js = "document.querySelector('#viewer')?.contentDocument?.querySelector('#hud')?.textContent || ''"
                until(lambda: called("/api/viewer/<id>") and "FOV" in str(js(hud_js)) and image_size("#planet-image"),
                      "Sphere viewer/planet failed to load")
                hud1 = js(hud_js)
                assert hud1.startswith("WebGL"), f"Expected live WebGL, observed: {hud1}"
                pos = center("#viewer")
                # A native drag inside the iframe changes actual yaw/pitch and pixels.
                rect = view.rect()
                rect.setSize(rect.size()/5)
                rect.moveCenter(pos)
                def crop():
                    pix = view.grab(rect).toImage()
                    return bytes(pix.constBits())
                initial = crop()
                QTest.mousePress(view.focusProxy(), Qt.MouseButton.LeftButton, pos=pos)
                for dx in range(12, 110, 12):
                    QTest.mouseMove(view.focusProxy(), pos+QPoint(dx, 9), delay=18)
                QTest.mouseRelease(view.focusProxy(), Qt.MouseButton.LeftButton, pos=pos+QPoint(108, 9))
                until(lambda: js(hud_js) != hud1, "Native 3D drag never changed heading")
                pause(180)
                assert crop() != initial, "Viewer framebuffer did not change"
                evidence["multi"] = dict(panorama_size=open_size, initial_hud=hud1,
                    dragged_hud=js(hud_js), framebuffer_changed=True,
                    planet_size=json.loads(image_size("#planet-image")))
                shot(1)
                standalone = download_bytes("#viewer-download")
                assert b"data:image/jpeg;base64," in standalone
                evidence["multi"]["standalone_viewer_bytes"] = len(standalone)
                cross_audit("#multi-audit", evidence["multi"])

                click("#tab-video")
                click("#video-demo")
                until(lambda: image_size("#video-image") and js(
                    "document.querySelectorAll('#frames img').length>=2 && "
                    "[...document.querySelectorAll('#frames img')].every(im=>im.complete&&im.naturalWidth>0)"),
                    "Video output/filmstrip missing")
                evidence["video"] = dict(size=json.loads(image_size("#video-image")),
                                         keyframes=js("document.querySelectorAll('#frames img').length"))
                evidence["video"].update(total_frames=int(js("document.querySelector('#video-total').textContent")),
                    blur_rejections=int(js("document.querySelector('#video-blur').textContent")))
                assert 0 < evidence["video"]["blur_rejections"] < evidence["video"]["total_frames"]
                shot(2)
                video_png = download_bytes("#video-download")
                assert video_png.startswith(b"\x89PNG")
                evidence["video"]["panorama_png_bytes"] = len(video_png)
                cross_audit("#video-audit", evidence["video"])

                click("#tab-quality")
                click("#mosaic-demo")
                until(lambda: image_size("#mosaic-image"), "Mosaic demo did not render")
                evidence["quality"] = {}
                cross_audit("#mosaic-audit", evidence["quality"])
                click("#hotspot-view")
                until(lambda: image_size("#hotspot-image") and
                      js("document.querySelector('#hotspot-image').getBoundingClientRect().height>0"),
                      "Defect overlay missing")
                click("#card-view")
                assert js("document.querySelectorAll('#advice li').length") >= 1
                cert = download_bytes("#audit-cert")
                assert b"data:image/" in cert and len(cert) > 4096
                evidence["quality"].update(mosaic_size=json.loads(image_size("#mosaic-image")),
                     edges=int(js("document.querySelector('#mosaic-edges').textContent")),
                     cycles=int(js("document.querySelector('#mosaic-cycles').textContent")),
                     junction_error=js("document.querySelector('#mosaic-error').textContent"),
                     radar_card_size=json.loads(image_size("#audit-card")), certificate_bytes=len(cert))
                shot(3)

                expected = {"health", "stitch", "seam-brush", "postprocess", "multi-stitch",
                            "viewer/<id>", "video-pano", "mosaic-2d", "audit", "audit-cert/<id>"}
                assert {"/api/" + p for p in expected} <= {r["path"] for r in events}, events
                assert all(r["status"] == 200 for r in events), events
                assert not external and not errors, (external, errors)
                report = dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    browser="Qt WebEngine / Chromium " + qWebEngineChromiumVersion(),
                    platform="offscreen", viewport=[view.width(), view.height()],
                    server="stdlib ThreadingHTTPServer / loopback / ephemeral port",
                    console_error_count=len(errors), external_request_count=len(external),
                    api_responses=events, observations=evidence, screenshots=[p[0] for p in PANELS],
                    brand=js("document.querySelector('.brand-name').innerText.trim()"))
                (out / "web_studio_v3_report.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
                return report
            finally:
                profile.setUrlRequestInterceptor(None)
                profile.downloadRequested.disconnect(download)
                downloads.clear()
                view.close()
                shiboken6.delete(view)  # owns page; release before profile
                shiboken6.delete(profile)
                app.processEvents()
                if own_app:
                    # Explicitly shut down Chromium while Python/Qt objects and
                    # the off-the-record profile directory are still in scope.
                    app.quit()
                    shiboken6.delete(app)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrated-pair", action="store_true", help="exercise Order 31 pair delivery only")
    parser.add_argument("--full-size-atlas", action="store_true", help="also keep a full-resolution contact sheet")
    args = parser.parse_args()
    if args.integrated_pair and args.full_size_atlas:
        parser.error("--full-size-atlas requires all four workspaces")
    folder = OUT
    run(folder, integrated_pair=args.integrated_pair)
    if args.full_size_atlas:
        showcase(folder)
    print(folder.relative_to(ROOT))
