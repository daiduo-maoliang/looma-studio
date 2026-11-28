"""Image finishing is opt-in per export, never a mutation of the editor document."""
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from xiyuan_mvp.gui import MainWindow, _SPHERE_FILTER
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.pano_postprocess import apply_color_preset


@pytest.fixture
def editor(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path)
    try:
        yield window
    finally:
        window.close()
        app.processEvents()


def test_external_mosaic_finishing_keeps_diagnostics_and_history(editor, tmp_path, monkeypatch):
    raw = np.random.default_rng(23).integers(0, 256, (50, 128, 3), np.uint8)
    src, finished, diagnostic = (tmp_path / f"{n}.png" for n in ("拼图", "成片", "诊断"))
    write_image(src, raw)
    editor.color_preset.setCurrentIndex(editor.color_preset.findData("monochrome_fine"))
    marker = editor.history.current
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(src), ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(finished), "PNG (*.png)"))
    editor.external_export_button.click()
    np.testing.assert_array_equal(read_image(src), raw)
    np.testing.assert_array_equal(read_image(finished), apply_color_preset(raw, "monochrome_fine"))
    assert editor.history.current is marker and editor.result is None
    editor.source_a_view.set_image(raw)
    editor.tabs.setCurrentWidget(editor.source_a_view)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(diagnostic), "PNG (*.png)"))
    editor._save()
    np.testing.assert_array_equal(read_image(diagnostic), raw)


def test_finished_sphere_refuses_planar_upright_without_clobber(editor, tmp_path, monkeypatch):
    editor.upright_mode.setCurrentIndex(editor.upright_mode.findData("level_only"))
    output = tmp_path / "keep.jpg"
    output.write_bytes(b"previous")
    errors = []
    monkeypatch.setattr(editor, "_on_error", errors.append)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(output), _SPHERE_FILTER))
    editor._export_finished(np.full((32, 64, 3), 134, np.uint8))
    assert len(errors) == 1 and "扶正" in errors[0]
    assert output.read_bytes() == b"previous"


def test_worker_lock_covers_new_controls(editor):
    widgets = (editor.auto_lens_undistort, editor.extreme_matching, editor.upright_mode,
               editor.color_preset, editor.external_export_button)
    editor._set_busy(True)
    assert not any(w.isEnabled() for w in widgets)
    editor._set_busy(False)
    assert all(w.isEnabled() for w in widgets)
