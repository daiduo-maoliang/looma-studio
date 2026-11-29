"""First-run acceptance: exercise the controls that a new desktop user actually sees."""
from __future__ import annotations

import json
import os
from pathlib import Path
from socket import create_connection
from time import monotonic, sleep
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from xiyuan_mvp.gui import MainWindow
from xiyuan_mvp.image_io import read_image, write_image


def until(app, predicate, timeout=60):
    deadline = monotonic() + timeout
    while not predicate() and monotonic() < deadline:
        app.processEvents()
        sleep(.01)
    assert predicate(), "Desktop did not reach the expected state"


@pytest.fixture
def desk(tmp_path, monkeypatch):
    # No repository-relative sample files, user-selected photos or browser profile.
    monkeypatch.chdir(tmp_path)
    app = QApplication.instance() or QApplication([])
    w = MainWindow(output_root=tmp_path / "导出")
    w.resize(1280, 768)
    w.show()
    app.processEvents()
    try:
        yield w, app
    finally:
        if w.worker is not None:
            w.worker.requestInterruption()
            until(app, lambda: w.worker is None)
        if w.video_dialog is not None:
            w.video_dialog.close()
        w.close()
        app.processEvents()


@pytest.fixture
def three_photos(tmp_path):
    world = np.random.default_rng(37).integers(0, 255, (160, 520, 3), dtype=np.uint8)
    paths = [tmp_path / f"旅途 {i + 1}.png" for i in range(3)]
    for i, path in enumerate(paths):
        write_image(path, world[:, i * 100:i * 100 + 320].copy())
    return paths


def fully_in_view(widget):
    # isVisible alone is true even for children clipped off the bottom of a scroll area.
    assert widget.isVisible()
    assert widget.visibleRegion().boundingRect() == widget.rect(), widget


def test_welcome_actions_and_advanced_drawer_at_laptop_size(desk):
    w, app = desk
    assert w.size() == QSize(1280, 768)
    assert w.welcome_page.isVisible() and w.acceptDrops()
    for button in (w.demo_button, w.choose_pair_button, w.web_button, w.auto_pro,
                   w.quick_export_button, w.comparison_toggle, w.advanced_toggle):
        fully_in_view(button)
    assert not w.advanced_panel.isVisible()
    assert not w.warp_mode.isVisible() and not w.run_button.isVisible()
    QTest.mouseClick(w.advanced_toggle, Qt.LeftButton)
    app.processEvents()
    assert w.advanced_panel.isVisible() and w.warp_mode.isVisible() and w.run_button.isVisible()
    viewport = w.side_scroll.viewport()
    assert w.settings_group.mapTo(viewport, w.settings_group.rect().topRight()).x() < viewport.width()
    QTest.mouseClick(w.advanced_toggle, Qt.LeftButton)
    app.processEvents()
    assert not w.advanced_panel.isVisible() and not w.warp_mode.isVisible()


def test_one_demo_click_stitches_compares_and_saves_offline(desk, tmp_path, monkeypatch):
    w, app = desk
    QTest.mouseClick(w.demo_button, Qt.LeftButton)
    until(app, lambda: w.worker is None and w.result is not None)
    assert not w.welcome_page.isVisible()
    photos = [read_image(p) for p in (w.image_a_path, w.image_b_path)]
    panorama = w.result.final_image
    assert panorama.shape[1] > max(photo.shape[1] for photo in photos)
    assert panorama.std() > 10
    assert w.result.metrics["auto_pro"]["status"] == "success"
    assert w.comparison_toggle.isChecked() and w.quick_export_button.isEnabled()
    view = w.tabs.currentWidget()
    assert view.isVisible() and view._left is not None
    fully_in_view(w.quick_export_button)
    output = tmp_path / "我的第一张全景.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(output), "PNG (*.png)"))
    QTest.mouseClick(w.quick_export_button, Qt.LeftButton)
    np.testing.assert_array_equal(read_image(output), panorama)


def test_one_file_picker_installs_both_photos(desk, three_photos, monkeypatch):
    w, _ = desk
    calls = []

    def select(*args, **kwargs):
        calls.append(True)
        return [str(p) for p in three_photos[:2]], ""

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", select)
    QTest.mouseClick(w.choose_pair_button, Qt.LeftButton)
    assert calls == [True]
    assert [Path(w.image_a_path), Path(w.image_b_path)] == three_photos[:2]
    assert not w.welcome_page.isVisible() and w.auto_pro.isEnabled()


def drop_on_window(w, paths):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    center = QPoint(w.width() * 3 // 4, w.height() // 2)
    # Real drops hit the welcome art or graphics viewport before their main window.
    target = w.childAt(center)
    assert target is not None
    point = target.mapFrom(w, center)
    actions = Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier
    enter = QDragEnterEvent(point, *actions)
    QApplication.sendEvent(target, enter)
    assert enter.isAccepted()
    drop = QDropEvent(QPointF(point), *actions)
    QApplication.sendEvent(target, drop)
    assert drop.isAccepted()


def test_window_drop_routes_pair_set_and_video(desk, three_photos, tmp_path, monkeypatch):
    w, _ = desk
    # Exercise mode changes, including a pair dropped onto the multi-photo page.
    drop_on_window(w, three_photos)
    assert w.work_mode.currentData() == "multi" and not w.welcome_page.isVisible()
    assert [Path(w.sequence_list.item(i).data(Qt.UserRole))
            for i in range(w.sequence_list.count())] == three_photos
    drop_on_window(w, three_photos[:2])
    assert w.work_mode.currentData() == "pair"
    assert [Path(w.image_a_path), Path(w.image_b_path)] == three_photos[:2]

    # Routing should prefill a video path, not open a second native file picker
    # or decode/start the video without the user's "生成全景" action.
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: pytest.fail("unexpected picker"))
    video = tmp_path / "扫拍.mp4"
    video.touch()
    drop_on_window(w, [video])
    assert w.work_mode.currentData() == "video" and w.video_dialog.isVisible()
    assert Path(w.video_dialog.video_path) == video and w.video_dialog.worker is None


def test_web_button_opens_live_local_four_tab_studio(desk, monkeypatch):
    w, app = desk
    urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: urls.append(url.toString()) or True)
    QTest.mouseClick(w.web_button, Qt.LeftButton)
    until(app, lambda: bool(urls), 15)
    url = urlsplit(urls[0])
    assert url.scheme == "http" and url.hostname == "127.0.0.1" and url.port > 0
    local = build_opener(ProxyHandler({}))
    with local.open(urls[0], timeout=5) as response:
        page = response.read().decode("utf-8")
    assert all(f'id="tab-{kind}"' in page for kind in ("pair", "multi", "video", "quality"))
    with local.open(f"http://{url.netloc}/api/health", timeout=5) as response:
        assert json.load(response)["brand"] == "Looma Studio"
    QTest.mouseClick(w.web_button, Qt.LeftButton)
    until(app, lambda: len(urls) == 2, 5)
    assert urls[1] == urls[0]  # Reopen the same session, don't strand another local server.
    w.close()

    def port_closed():
        try:
            with create_connection((url.hostname, url.port), timeout=.25):
                return False
        except ConnectionRefusedError:
            return True
        except TimeoutError:
            # Windows may time out (rather than refuse) while closing a loopback socket.
            return True

    until(app, port_closed, 5)
