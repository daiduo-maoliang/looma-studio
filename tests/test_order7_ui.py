"""Native-grid Order 7 entry points. Only the paid transport / SDXL inference are doubled."""
import os
import struct
import zlib

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from xiyuan_mvp.cli import main
from xiyuan_mvp.gui import MainWindow
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.run_io import load_run
from xiyuan_mvp.errors import CancelledError, StitchError
from xiyuan_mvp.multi_input import read_sources, validate_sources


@pytest.fixture
def photos(tmp_path):
    rng = np.random.default_rng(1983)
    scene = rng.integers(32, 192, size=(200, 840, 3), dtype=np.uint8)
    for i in range(10):
        cv2.putText(scene, str(i), (30 + i * 80, 110), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (30, 30, 220), 3, cv2.LINE_AA)
    paths = []
    for i in (2, 0, 3, 1):
        path = tmp_path / f"照片_{i}.png"
        photo = cv2.convertScaleAbs(scene[:, 160*i:160*i+360], alpha=(.85, 1., 1.18, .95)[i])
        write_image(path, photo)
        paths.append(str(path))
    return paths


def test_cli_sequence_persists_native_comparison_and_all_seams(tmp_path, photos):
    out = tmp_path / "拼接结果"
    assert main([*photos[:2], "--projection", "planar", *photos[2:], "--output-dir", str(out)]) == 0
    pano, report = load_run(out)
    assert report["extra"]["sequence_inputs"] == photos
    assert report["config"]["multi_stitch"]["projection"] == "planar"
    assert pano.metrics["sequence_count"] == 4 and len(pano.source_images) == 4
    assert pano.final_image.shape == pano.traditional_image.shape
    assert pano.final_image.shape[1] > 790
    assert not np.array_equal(pano.final_image, pano.traditional_image)
    line = read_image(out / "combined_seam_mask.png")[..., 0]
    np.testing.assert_array_equal(line, pano.seam_mask)
    assert np.any(line > 0)


def wait_for_result(window, app):
    # Process GUI events after the worker has atomically finished saving its run.
    assert window.worker is not None, window.log.toPlainText()
    assert window.worker.wait(60000)
    app.processEvents()
    assert window.result is not None, window.log.toPlainText()
    assert not window._is_busy()
    assert (window.last_output / "run.json").is_file(), window.log.toPlainText()
    return window.result


def _declared_png(path, width, height):
    """Valid PNG header only; if a decoder reaches IDAT this test should fail."""
    write_image(path, np.zeros((16, 16, 3), np.uint8))
    data = bytearray(path.read_bytes())
    data[16:24] = struct.pack(">II", width, height)
    data[29:33] = struct.pack(">I", zlib.crc32(data[12:29]))
    path.write_bytes(data)


@pytest.mark.parametrize("width,height,n", [(10000, 8100, 1), (9000, 7000, 4), (32761, 16, 1)])
def test_headers_bound_single_and_aggregate_before_any_decode(tmp_path, photos, monkeypatch, width, height, n):
    large = tmp_path / "大图.png"
    _declared_png(large, width, height)
    paths = photos[:2] + [str(large)] * n
    monkeypatch.setattr("xiyuan_mvp.multi_input.read_image", lambda *a: pytest.fail("decoded before preflight"))
    with pytest.raises(StitchError, match="预算"):
        read_sources(paths)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path / "gui")
    try:
        window.set_sequence(photos)
        monkeypatch.setattr("xiyuan_mvp.gui.sequence_preview", lambda *a: pytest.fail("preview before preflight"))
        window.set_sequence(paths)
        assert "预算" in window.log.toPlainText()
        assert window.sequence_list.count() == 4 and window.image_b_path == photos[-1]
    finally:
        window.close()


def test_virtual_arrays_and_cancel_between_source_reads(photos, monkeypatch):
    tiny = np.zeros((16, 16, 3), np.uint8)
    huge = np.broadcast_to(tiny[0, 0], (32760, 32760, 3))
    with pytest.raises(StitchError, match="预算"):
        validate_sources([tiny, huge, tiny])
    with pytest.raises(StitchError, match="8 位"):
        validate_sources([tiny, tiny.astype(np.int32), tiny])
    calls = []

    def decode_one(path):
        calls.append(path)
        return read_image(path)

    monkeypatch.setattr("xiyuan_mvp.multi_input.read_image", decode_one)
    with pytest.raises(CancelledError):
        read_sources(photos, cancelled=lambda: bool(calls))
    assert calls == photos[:1]


@pytest.mark.parametrize("engine", ["sdxl_inpaint", "cloud"])
def test_workbench_panorama_reopen_brush_repair_and_hd_export(tmp_path, photos, monkeypatch, engine):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path / "运行记录")
    window.show()
    try:
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a: (photos, ""))
        window._choose_sequence()
        assert window.sequence_list.count() == 4 and window.result is None
        window._start(False)
        prepared = wait_for_result(window, app)
        record = window.last_output / "run.json"
        assert window.comparison_toggle.isChecked() and window.initial_view._left is not None
        assert window.mask_view.mask.any() and "基准" in window.path_label.text()
        assert (record.parent / "combined_seam_mask.png").is_file()

        # Opening the self-contained record must restore the sequence and *all* editable seams.
        window.set_input("a", photos[0])
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(record), "JSON"))
        window._open_run()
        assert window.sequence_list.count() == 4
        np.testing.assert_array_equal(window.mask_view.mask, prepared.mask.binary_mask)
        window.tabs.setCurrentWidget(window.mask_view)
        app.processEvents()
        window.mask_view.clear_mask()
        window.brush_size.setValue(20)
        yy, xx = np.where(prepared.seam_mask != 0)
        i = len(xx) // 2
        view = window.mask_view
        pt = view.mapFromScene(QPointF(float(xx[i]), float(yy[i])))
        QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=pt)
        painted = view.mask
        assert 10 < np.count_nonzero(painted) < np.count_nonzero(prepared.mask.binary_mask)
        window.repair_engine.setCurrentIndex(window.repair_engine.findData(engine))
        calls = []

        def square_edit(image, editable):
            calls.append(image.shape)
            assert editable.shape == (1024, 1024) and np.any(editable) and np.any(editable == 0)
            out = image.copy()
            out[editable != 0] = (90, 100, 100)
            return out

        if engine == "cloud":
            # Exercise the *real* crop, coordinate mapping, compositing, and pixel lock; no network.
            monkeypatch.setattr("xiyuan_mvp.gui.cloud_available", lambda: True)
            monkeypatch.setattr("xiyuan_mvp.cloud_seam_repair.project_edit",
                                lambda image, alpha, prompt: square_edit(image, 255-alpha))
            monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.No)
            previous = window.last_output
            window._start(True)
            assert not calls and window.last_output == previous
            monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
        else:
            from xiyuan_mvp.sdxl_inpainting import SquareDiffusionInpainter
            monkeypatch.setattr(SquareDiffusionInpainter, "load", lambda self: None)
            monkeypatch.setattr(SquareDiffusionInpainter, "_generate",
                                lambda self, image, mask, *a: (square_edit(image, mask), {}))
        # The full panorama must not be re-registered for a 20px brush stroke.
        monkeypatch.setattr(window.pipeline, "run_many", lambda *a, **kw: pytest.fail("recomputed geometry"))
        window._start(True)
        repaired = wait_for_result(window, app)
        assert repaired.metrics["reused_registration"] and repaired.metrics["repair_engine"] == engine
        np.testing.assert_array_equal(repaired.seam_mask, prepared.seam_mask)
        np.testing.assert_array_equal(repaired.mask.binary_mask, painted & prepared.repair_region)
        assert calls == [(1024, 1024, 3)]
        outside = repaired.mask.binary_mask == 0
        np.testing.assert_array_equal(repaired.final_image[outside], prepared.final_image[outside])
        # Quick export is the actual result even when viewing a different source tab.
        window.tabs.setCurrentWidget(window.source_a_view)
        exported = tmp_path / "高清全景.png"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(exported), "PNG"))
        window.quick_export_button.click()
        np.testing.assert_array_equal(read_image(exported), repaired.final_image)
    finally:
        if window.worker is not None:
            window.worker.wait(60000)
        window.close()
