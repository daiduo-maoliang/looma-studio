"""Locally owned resources for the desktop's two one-click entry points."""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from threading import Event, Thread

from PySide6.QtCore import QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices

from .image_io import read_image, write_image


def make_demo_pair(folder: Path) -> tuple[Path, Path]:
    """Materialize only the two inputs; the ordinary pair solver makes the panorama.

    PyInstaller's onedir layout preserves package-relative data paths. Never
    depend on the working directory or try to write into the installed package.
    """
    photo = read_image(Path(__file__).with_name("web_demo") / "courtyard.jpg")
    paths = Path(folder) / "庭院 · 左图.png", Path(folder) / "庭院 · 右图.png"
    for path, x in zip(paths, (78, 510)):
        write_image(path, photo[96:672, x:x + 688])
    return paths


def _serve_until_closed(ready: Future, stop: Event) -> None:
    # Import and initialize the full Web Studio off the GUI thread. The OS
    # selects and binds the port atomically, with no probe/bind race.
    try:
        from .web_server import create_server

        if stop.is_set():
            return
        with create_server("127.0.0.1", 0) as server:
            server.timeout = 0.1
            ready.set_result(f"http://127.0.0.1:{server.server_port}/")
            while not stop.is_set():
                server.handle_request()
    except Exception as exc:
        if not ready.done():
            ready.set_exception(exc)


class WebStudioLauncher(QObject):
    """One lazily bound loopback service per window; open the browser on Qt's thread."""

    opened = Signal(str)
    failed = Signal(str)

    def __init__(self, parent: QObject):
        super().__init__(parent)
        self.url = ""
        self._stop = Event()
        self._ready: Future | None = None
        self._thread: Thread | None = None
        self._poll = QTimer(self, interval=35)
        self._poll.timeout.connect(self._check_ready)
        # The worker holds only plain Python objects and never touches a stale
        # QObject if the window is destroyed while engine imports are underway.
        stop = self._stop
        self.destroyed.connect(lambda *_: stop.set())

    @Slot()
    def open(self):
        if self._stop.is_set():
            return
        if self._thread is not None and self._thread.is_alive():
            if self.url:
                self._open_browser()
            return  # launch still in flight: coalesce repeated clicks
        self.url = ""
        self._ready = Future()
        self._thread = Thread(target=_serve_until_closed, args=(self._ready, self._stop),
                              daemon=True, name="LoomaWebStudio")
        self._thread.start()
        self._poll.start()

    @Slot()
    def _check_ready(self):
        if self._ready is None or not self._ready.done():
            return
        self._poll.stop()
        try:
            self.url = self._ready.result()
        except Exception as exc:
            self.failed.emit(f"网页工作台未能启动：{exc}")
        else:
            self._open_browser()
        finally:
            self._ready = None

    def _open_browser(self):
        if QDesktopServices.openUrl(QUrl(self.url)):
            self.opened.emit(self.url)
        else:
            self.failed.emit(f"未能打开默认浏览器。请在浏览器地址栏输入：{self.url}")

    @Slot()
    def close(self):
        self._poll.stop()
        self._stop.set()
        self.url = ""
        self._ready = None
