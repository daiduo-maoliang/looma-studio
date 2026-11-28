"""Order 11: actual offline stitching, editor transactions, and Qt worker handoffs."""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QDesktopServices, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel

from xiyuan_mvp import __version__
from xiyuan_mvp.batch_queue import run_batch_queue
from xiyuan_mvp.gui import MainWindow
from xiyuan_mvp.history_stack import HistoryStack
from xiyuan_mvp.image_io import read_image, write_image


@pytest.fixture
def scenes(tmp_path):
    inputs = tmp_path / "输入场景"
    pair = inputs / "01 春 & 秋"
    broken = inputs / "02 不完整"
    multi = inputs / "旅途" / "03 广场"
    for directory in (pair, broken, multi):
        directory.mkdir(parents=True)
    world = np.random.default_rng(2026).integers(28, 221, (239, 804, 3), dtype=np.uint8)
    for x in range(25, 780, 43):
        cv2.circle(world, (x, 35+x%150), 11, (40, 214, 155), 2, cv2.LINE_AA)
    frames = [world[y:y+196, x:x+360].copy() for x, y in [(0, 4), (150, 16), (300, 28)]]
    for i, frame in enumerate(frames[:2]):
        write_image(pair / f"{i}.png", frame)
    for i, index in enumerate([2, 0, 1]):
        write_image(multi / f"{i}.png", frames[index])
    (broken / "0.png").write_bytes(b"not a PNG")
    write_image(broken / "1.png", frames[1])
    return inputs, pair, multi


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src"):
                self.urls.append(value)


def test_real_mixed_batch_isolated_and_portable(scenes, tmp_path):
    inputs, pair, multi = scenes
    output = tmp_path / "发布"
    events = []
    result = run_batch_queue(inputs, output, auto_route=True, fast_outpaint=True, progress=events.append)
    by_scene = {r.scene: r for r in result.rows}
    assert {k: (r.count, r.status) for k, r in by_scene.items()} == {
        pair.name: (2, "ok"), "02 不完整": (2, "failed"), multi.relative_to(inputs).as_posix(): (3, "ok")}
    ok = [r for r in result.rows if r.status == "ok"]
    assert {r.engine for r in ok} == {"pair_apap", "multi_stitch"}
    assert by_scene["02 不完整"].message
    for row in ok:
        assert row.fusion == "optimal_multiband"
        assert row.outpaint == "fast_local" and row.route in ("SKIP_KEEP_SEAM", "LOCAL_SDXL")
        pano = read_image(output / row.output)
        assert pano.shape[1] >= (498 if row.count == 2 else 635)
        assert pano.std() > 9
    assert result.csv_path == output / "batch_summary.csv"
    assert result.report_path == output / "batch_report.html"
    with result.csv_path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    assert {(r["scene"], r["status"]) for r in records} == {(r.scene, r.status) for r in result.rows}
    html = result.report_path.read_text(encoding="utf-8")
    assert "春 &amp; 秋" in html and "02 不完整" in html
    links = _Links()
    links.feed(html)
    assert all(not urlsplit(url).scheme and not url.startswith(("/", "\\")) for url in links.urls)
    linked = {unquote(urlsplit(url).path) for url in links.urls}
    assert {r.output for r in ok} <= linked
    assert all((output / path).is_file() for path in linked if path)
    assert events and events[-1].overall_percent == 100
    assert [e.overall_percent for e in events] == sorted(e.overall_percent for e in events)
    for row in result.rows:
        stream = [e for e in events if e.scene == row.scene]
        assert stream[0].status == "queued" and stream[-1].status == row.status
        assert any(e.status == "running" for e in stream)
    # A malformed scene between the two good cases didn't short-circuit the worker.
    assert by_scene[multi.relative_to(inputs).as_posix()].status == "ok"


def test_shallow_scan_excludes_nested_groups_and_own_output(scenes):
    inputs, pair, _ = scenes
    output = inputs / "导出"
    output.mkdir()
    # The output folder must not become a scene when it contains old exports.
    for i in range(2):
        write_image(output / f"old{i}.png", np.full((24, 24, 3), 81, np.uint8))
    result = run_batch_queue(inputs, output, recursive=False)
    assert {r.scene for r in result.rows} == {pair.name, "02 不完整"}


def test_snapshot_isolation_bounded_redo_and_branching():
    h = HistoryStack(max_steps=2)
    assert h.undo() is h.redo() is h.current is None
    mask = np.zeros((8, 20), np.uint8)
    for i in range(4):
        mask.fill(i)
        h.push({"mask": mask, "mode": [str(i)]})
    mask.fill(127)
    assert (h.current["mask"] == 3).all()
    old = h.undo()
    old["mode"].append("edited outside history")
    old["mask"].fill(9)
    assert h.current["mode"] == ["2"] and (h.current["mask"] == 2).all()
    assert h.undo()["mode"] == ["1"] and not h.can_undo
    assert h.redo()["mode"] == ["2"]
    h.push({"mode": ["branch"], "mask": mask})
    assert h.redo() is None and h.can_undo
    h.reset({"mode": ["new"]})
    assert h.current["mode"] == ["new"] and not (h.can_undo or h.can_redo)
    h.clear()
    assert h.current is None


def test_zero_step_history_and_invalid_capacity():
    with pytest.raises(ValueError):
        HistoryStack(-1)
    h = HistoryStack(0)
    h.push(1)
    h.push(2)
    assert h.current == 2 and not h.can_undo


def test_cancelled_batch_still_writes_the_complete_ledger(scenes, tmp_path):
    inputs, pair, _ = scenes
    completed = []
    def observe(e):
        if e.status == "ok":
            completed.append(e.scene)
    r = run_batch_queue(inputs, tmp_path / "cancel", progress=observe, cancelled=lambda: bool(completed))
    assert completed == [pair.name] and [x.status for x in r.rows] == ["ok", "cancelled", "cancelled"]
    assert r.csv_path.is_file() and r.report_path.is_file()
    assert all(not x.output for x in r.rows[1:])


def test_release_audit_rejects_disguised_and_nested_secrets(tmp_path):
    from scripts.build_v2_release import audit_zip, check_bytes, check_name
    for path in ("model.ckpt", "private.doc", ".ENV", "kaggle.json", "../escape.exe"):
        with pytest.raises(ValueError):
            check_name("XiyuanStudio/_internal/" + path, outer=True)
    # Synthetic markers only; do not read a provider profile or ambient secrets.
    fake = "sk-" + "X" * 32
    for encoding in ("utf-8", "utf-16le"):
        with pytest.raises(ValueError) as exc:
            check_bytes("settings.dat", fake.encode(encoding))
        assert fake not in str(exc.value)
    inner = io.BytesIO()
    with ZipFile(inner, "w") as z:
        z.writestr(".env", "fake")
    outer = tmp_path / "archive.zip"
    with ZipFile(outer, "w") as z:
        z.writestr("XiyuanStudio/_internal/base_library.zip", inner.getvalue())
    with pytest.raises(ValueError, match="(?i)credential"):
        audit_zip(outer)


def test_portable_sdxl_requires_explicit_runtime_before_model_loading(monkeypatch):
    from xiyuan_mvp.errors import InpaintingUnavailableError
    from xiyuan_mvp.outpaint_borders import outpaint_borders
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delenv("XIYUAN_SDXL_PYTHON", raising=False)
    base = np.full((40, 50, 3), 132, np.uint8)
    mask = np.full(base.shape[:2], 255, np.uint8)
    mask[:8] = 0
    with pytest.raises(InpaintingUnavailableError, match="XIYUAN_SDXL_PYTHON"):
        outpaint_borders(base, mask, "local_sdxl")


def test_local_gpu_job_protocol_roundtrip_without_weights(tmp_path):
    # A fully observed photo must survive the real sub-process protocol without
    # loading a model. Never install CUDA or reach a remote inference service.
    photo = np.full((36, 48, 3), 123, np.uint8)
    np.save(tmp_path / "base.npy", photo)
    np.save(tmp_path / "mask.npy", np.full(photo.shape[:2], 255, np.uint8))
    (tmp_path / "job.json").write_text(json.dumps(dict(version=__version__, operation="outpaint", options={})))
    subprocess.run([sys.executable, "-m", "xiyuan_mvp.local_gpu_runtime", str(tmp_path)],
                   cwd=Path(__file__).resolve().parents[1], check=True, timeout=30)
    assert json.loads((tmp_path / "metrics.json").read_text())["outpainted_area_pct"] == 0
    np.testing.assert_array_equal(np.load(tmp_path / "result.npy", allow_pickle=False), photo)


def select(combo, data):
    index = combo.findData(data)
    assert index >= 0, data
    combo.setCurrentIndex(index)


def finish(w, app):
    worker = w.worker
    assert worker is not None, w.log.toPlainText()
    assert worker.wait(60000), "Qt worker did not finish"
    app.processEvents()
    assert not w._is_busy()


@pytest.fixture
def desk(tmp_path):
    app = QApplication.instance() or QApplication([])
    w = MainWindow(output_root=tmp_path / "runs")
    w.resize(1440, 920)
    w.show()
    w.activateWindow()
    app.processEvents()
    try:
        yield w, app
    finally:
        if w.worker is not None:
            w.worker.wait(60000)
            app.processEvents()
        w.close()
        app.processEvents()


def open_pair(w, app, folder):
    a, b = sorted(folder.glob("*.png"))
    w.set_input("a", str(a))
    w.set_input("b", str(b))
    select(w.warp_mode, "apap")
    w.run_button.click()
    finish(w, app)
    assert w.result is not None, w.log.toPlainText()
    return w.result


def test_modes_and_actual_qthread_queue(desk, scenes, tmp_path, monkeypatch):
    w, app = desk
    inputs, _, multi = scenes
    assert __version__ == "2.2.0" and f"v{__version__}" in [t.text() for t in w.findChildren(QLabel)]
    assert [w.work_mode.itemData(i) for i in range(w.work_mode.count())] == ["pair", "multi", "batch", "video"]
    select(w.work_mode, "multi")
    assert w.sequence_list.isVisible()
    w.set_sequence([str(p) for p in sorted(multi.glob("*.png"))])
    w.run_button.click()
    finish(w, app)
    assert w.result.metrics["sequence_count"] == 3
    panorama = w.result.final_image.copy()
    select(w.work_mode, "batch")
    assert w.batch_table.isVisible() and not w.tabs.isVisible()
    out = tmp_path / "结果"
    w.batch_input.setText(str(inputs))
    w.batch_output.setText(str(out))
    w.batch_recursive.setChecked(True)
    w.batch_fast_outpaint.setChecked(True)
    w.batch_start.click()
    finish(w, app)
    assert w.batch_table.rowCount() == 3 and w.batch_report_button.isEnabled()
    assert (out / "batch_report.html").is_file()
    assert [w.batch_table.item(i, 3).data(Qt.UserRole) for i in range(3)] == ["ok", "failed", "ok"]
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(Path(url.toLocalFile())) or True)
    w.batch_report_button.click()
    assert opened == [out / "batch_report.html"]
    select(w.work_mode, "pair")
    assert not w.batch_table.isVisible() and not w.sequence_list.isVisible()
    select(w.work_mode, "multi")
    np.testing.assert_array_equal(w.result.final_image, panorama)


def test_slider_quad_and_read_only_inspection(desk, scenes, tmp_path, monkeypatch):
    w, app = desk
    base = open_pair(w, app, scenes[1])
    exported = base.final_image.copy()
    w.comparison_toggle.setChecked(True)
    assert w.initial_view._left is not None
    w.quad_toggle.click()
    app.processEvents()
    views = w.quad_view.views
    assert w.quad_view.isVisible() and len(views) == 4
    expected = (base.traditional_image, base.poisson_image, base.repair_base_image)
    for pane, source in zip(views, expected):
        np.testing.assert_array_equal(pane._image, source)
    # Zoom one pane with an actual wheel event. All populated panes must track it.
    point = QPointF(views[0].viewport().rect().center())
    wheel = QWheelEvent(point, QPointF(views[0].viewport().mapToGlobal(point.toPoint())),
                        QPoint(), QPoint(0, 120), Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False)
    scales = [v.transform().m11() for v in views[:3]]
    app.sendEvent(views[0].viewport(), wheel)
    assert all(v.transform().m11() > scale for v, scale in zip(views[:3], scales))
    w.quad_toggle.click()
    w.seam_preview.setChecked(True)
    app.processEvents()
    assert w.seam_preview.isChecked() and base.seam_mask.any()
    assert w.tabs.currentWidget() is w.defect_view
    assert np.any(w.defect_view._image[base.seam_mask > 0] != base.repair_base_image[base.seam_mask > 0])
    w.defect_preview.setChecked(True)
    if w.worker is not None:
        finish(w, app)
    w.seam_preview.setChecked(False)
    assert w.defect_preview.isChecked() and w.tabs.currentWidget() is w.defect_view
    assert w.defect_view._image.shape == exported.shape
    np.testing.assert_array_equal(w.defect_view._image, w._derived_cache["heat"])
    # Activating quad while both overlay signals are active is a single user action.
    w.seam_preview.setChecked(True)
    w.quad_toggle.click()
    assert w.quad_view.isVisible() and not w.seam_preview.isChecked() and not w.defect_preview.isChecked()
    dest = tmp_path / "不含叠加的高清图.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(dest), "PNG"))
    w.quick_export_button.click()
    np.testing.assert_array_equal(read_image(dest), exported)


def test_mask_stroke_fusion_and_outpaint_are_editor_transactions(desk, scenes):
    w, app = desk
    base = open_pair(w, app, scenes[1])
    original = base.final_image.copy()
    w.tabs.setCurrentWidget(w.mask_view)
    app.processEvents()
    view = w.mask_view
    before = view.mask
    y, x = np.argwhere(before != 0)[np.count_nonzero(before) // 2]
    w.erase_button.click()
    start = view.mapFromScene(QPointF(float(x), float(y)))
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), start + QPoint(6, 0))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=start + QPoint(12, 2))
    painted = view.mask
    assert np.any(painted != before) and w.undo_button.isEnabled()
    QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)
    np.testing.assert_array_equal(view.mask, before)
    QTest.keyClick(w, Qt.Key_Y, Qt.ControlModifier)
    np.testing.assert_array_equal(view.mask, painted)
    select(w.fusion_mode, "poisson")
    assert w.result is None
    w.undo_button.click()
    assert w.fusion_mode.currentData() == "optimal_multiband"
    np.testing.assert_array_equal(w.mask_view.mask, painted)
    assert [w.outpaint_mode.itemData(i) for i in range(4)] == ["off", "fast_local", "local_sdxl", "cloud_gpt26"]
    select(w.outpaint_mode, "fast_local")
    w.outpaint_button.click()
    finish(w, app)
    audit = w.result.metrics["outpainting"]
    assert audit["core_valid_changed_pixels"] == 0 and audit["outpainted_area_pct"] > 0
    final = w.result.final_image.copy()
    assert np.any(original != final)
    w.undo_button.click()
    np.testing.assert_array_equal(w.result.final_image, original)
    np.testing.assert_array_equal(w.mask_view.mask, painted)
    w.redo_button.click()
    np.testing.assert_array_equal(w.result.final_image, final)


def test_repair_undo_redo_does_not_rerun_inference(desk, scenes, monkeypatch):
    from xiyuan_mvp.sdxl_inpainting import SquareDiffusionInpainter
    w, app = desk
    base = open_pair(w, app, scenes[1]).final_image.copy()
    select(w.repair_engine, "sdxl_inpaint")
    calls = []
    def inference(_, image, mask, *args):
        calls.append(1)
        candidate = image.copy()
        candidate[mask != 0] = (55, 110, 150)
        return candidate, {}
    monkeypatch.setattr(SquareDiffusionInpainter, "load", lambda _: None)
    monkeypatch.setattr(SquareDiffusionInpainter, "_generate", inference)
    w.ai_button.click()
    finish(w, app)
    edited = w.result.final_image.copy()
    assert calls == [1] and np.any(edited != base)
    w.undo_button.click()
    np.testing.assert_array_equal(w.result.final_image, base)
    w.redo_button.click()
    np.testing.assert_array_equal(w.result.final_image, edited)
    assert calls == [1]
