"""User-visible post-edits, not a second registration. No cloud HTTP or weights."""
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from tests.test_order1_pipeline import rig
from xiyuan_mvp import engine_settings as settings
from xiyuan_mvp.gui import MainWindow


@pytest.fixture
def studio(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    state = {**settings.DEFAULTS, "configured": True, "base_url": "https://images.example.invalid/v1"}
    monkeypatch.setattr(settings, "snapshot", lambda: dict(state))
    w = MainWindow(output_root=tmp_path / "photos")
    w.resize(1280, 768)
    w.show()
    reg, pipeline = rig(monkeypatch)
    src = pipeline.run(reg.image_a, reg.image_b)
    w._on_result(src)
    app.processEvents()
    try:
        yield app, w, src, state
    finally:
        if w.worker:
            w.worker.wait(10000)
            app.processEvents()
        w.close()


def finish(app, w):
    timeout = monotonic() + 10
    while w._is_busy() and monotonic() < timeout:
        app.processEvents()
        sleep(.002)
    assert not w._is_busy()


@pytest.mark.parametrize("action", ["seam", "border"])
def test_quick_cloud_consent_and_pixel_lock(studio, monkeypatch, action):
    app, w, source, prefs = studio
    base = source.final_image.copy()
    calls, prompts = [], []
    if action == "seam":
        button = w.quick_seam
        allowed = (source.mask.binary_mask != 0) & (source.registration.overlap_mask != 0)
        def edit(photo, mask):
            calls.append("seam")
            photo[:] = 51  # Simulate a provider ignoring the mask entirely.
            return photo, {}
        monkeypatch.setattr("xiyuan_mvp.cloud_seam_repair.repair_seam", edit)
    else:
        button = w.quick_border
        source.valid_mask = np.full(base.shape[:2], 255, np.uint8)
        source.valid_mask[:10, :] = 0
        allowed = source.valid_mask == 0
        def fill(photo, mask, mode, **kwargs):
            assert mode == "cloud_gpt26"
            calls.append("border")
            photo[:] = 51
            return photo, {"outpainted_area_pct": 6.25}
        monkeypatch.setattr("xiyuan_mvp.outpaint_borders.outpaint_borders", fill)
    for btn in (w.quick_border, w.quick_seam, w.ai_settings_link, w.settings_button):
        assert btn.isVisible() and btn.visibleRegion().boundingRect() == btn.rect()
        assert btn.fontMetrics().horizontalAdvance(btn.text()) < btn.width()
    decision = QMessageBox.No
    def confirm(parent, title, message, buttons, default):
        assert default == QMessageBox.No and prefs["base_url"] in message and prefs["model"] in message
        prompts.append(message)
        return decision
    monkeypatch.setattr(QMessageBox, "question", confirm)
    button.click()
    assert not w._is_busy() and not calls and w.result is source
    decision = QMessageBox.Yes
    button.click()
    finish(app, w)
    assert len(prompts) == 2 and calls == [action]
    assert np.any(allowed) and np.all(w.result.final_image[allowed] == 51)
    np.testing.assert_array_equal(w.result.final_image[~allowed], base[~allowed])
    np.testing.assert_array_equal(source.final_image, base)


def test_local_selection_never_falls_back_to_cloud_and_export_defaults(studio, monkeypatch, tmp_path):
    app, w, src, state = studio
    state.update(python_path="mock-python", output_dir=str(tmp_path), export_format="JPG")
    w._refresh_preferences()
    w.quick_engine.setCurrentIndex(w.quick_engine.findData("local"))
    def no_cloud(*args):
        pytest.fail("Local selection must not ask for or use cloud")
    monkeypatch.setattr(QMessageBox, "question", no_cloud)
    monkeypatch.setattr("xiyuan_mvp.cloud_seam_repair.repair_seam", no_cloud)
    monkeypatch.setattr("xiyuan_mvp.sdxl_inpainting.SquareDiffusionInpainter.repair",
                        lambda self, base, mask, **kw: (base.copy(), {}))
    monkeypatch.setattr("xiyuan_mvp.sdxl_inpainting.SquareDiffusionInpainter.close", lambda self: None)
    w.quick_seam.click()
    finish(app, w)
    assert w.result.metrics["repair_engine"] == "sdxl_inpaint"
    selected = []
    def picker(parent, caption, path, kinds):
        selected.append((Path(path).parent, kinds.split(";;")[0]))
        return "", ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", picker)
    w.quick_export_button.click()
    assert selected == [(tmp_path, "JPEG (*.jpg)")]


def test_confirmation_pins_endpoint_and_model_before_accessing_key(tmp_path, monkeypatch):
    from xiyuan_mvp.studio_widgets import confirmed_call
    original = {**settings.DEFAULTS, "base_url": "https://one.example.invalid/v1"}
    grant = original["base_url"], original["model"]
    for modified in (dict(base_url="https://two.example.invalid/v1"), dict(model="new-model")):
        monkeypatch.setattr(settings, "_state", lambda: {**original, **modified, "sealed": "mock-sealed"})
        monkeypatch.setattr(settings, "_key", lambda *_: pytest.fail("Must reject mismatched consent first"))
        with pytest.raises(RuntimeError, match="云端操作未完成"):
            confirmed_call(grant, settings.provider_for_edit)
