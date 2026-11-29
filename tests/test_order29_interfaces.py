"""Auto-Pro is a distinct pair-only route, not a preset that changes old jobs."""
from __future__ import annotations

import json
import os
from time import monotonic, sleep

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from xiyuan_mvp.cli import main
from xiyuan_mvp.image_io import read_image, write_image


@pytest.fixture
def images(tmp_path):
    # Names are deliberately unrelated to the actual, well-lit planar scene.
    im = np.random.default_rng(911).integers(40, 231, (180, 460, 3), dtype=np.uint8)
    a, b = tmp_path / "private-night.png", tmp_path / "private-fog.png"
    write_image(a, im[:, :300])
    write_image(b, im[:, 160:])
    return a, b


def test_auto_pro_cli_writes_delivery_and_private_bill(tmp_path, images):
    out = tmp_path / "delivery"
    assert main([str(images[0]), "--auto-pro", str(images[1]), "--output-dir", str(out)]) == 0
    raw = (out / "auto_pro_report.json").read_text("utf-8")
    report = json.loads(raw)
    assert all(p.name not in raw for p in images) and str(tmp_path) not in raw
    assert report["status"] == "success" and report["plan"]["warp_mode"] == "homography"
    assert "extreme_matching" not in report["plan"]["enabled_modules"]
    assert read_image(out / "panorama.png").shape[1] >= 456
    assert any(d["module"] == "audit_panorama" and d["enabled"] for d in report["decision_trace"])
    assert main([str(images[0]), str(images[1]), "--auto-pro", "--output-dir", str(out)]) == 2
    assert (out / "auto_pro_report.json").read_text("utf-8") == raw


@pytest.mark.parametrize("conflict", [["third.png"], ["--auto-router"], ["--no-tiled-multiband"],
                                       ["--spherical-360"], ["--config", "ignored.yaml"]])
def test_auto_pro_rejects_conflicting_modes_before_io(tmp_path, conflict):
    out = tmp_path / "should_not_exist"
    assert main(["a.png", "b.png", "--auto-pro", "--output-dir", str(out), *conflict]) == 2
    assert not out.exists()


@pytest.mark.parametrize("cloud", [False, True])
def test_auto_pro_cli_consent_is_per_invocation(monkeypatch, tmp_path, cloud):
    from xiyuan_mvp import smart_auto_pro
    from xiyuan_mvp.errors import RegistrationError

    seen = []

    def fail(*args, allow_cloud_ai, **kwargs):
        seen.append(allow_cloud_ai)
        raise RegistrationError("private-provider-url-or-source-name")

    monkeypatch.setattr(smart_auto_pro, "diagnose_and_stitch_auto_pro", fail)
    out = tmp_path / "failure"
    options = ["--allow-cloud"] if cloud else []
    assert main(["a.png", "b.png", "--auto-pro", "--output-dir", str(out), *options]) == 2
    assert seen == [cloud]
    raw = (out / "auto_pro_report.json").read_text("utf-8")
    assert "private-provider" not in raw and json.loads(raw)["status"] == "failed"
    assert not (out / "panorama.png").exists()


def test_studio_drop_and_one_click_offline_round_trip(tmp_path, images):
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import MainWindow
    from xiyuan_mvp.run_io import load_run
    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path / "runs")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in images])

    class Drop:
        accepted = False
        def mimeData(self):
            return mime
        def acceptProposedAction(self):
            self.accepted = True

    try:
        window.show()
        assert not window.auto_pro.isChecked() and window.auto_pro.isVisible()
        window._pick_mode("multi")
        assert not window.auto_pro.isVisible() and not window._dropped_pair(mime)
        window._pick_mode("pair")
        drop = Drop()
        window.dropEvent(drop)
        assert drop.accepted and window.auto_pro.isEnabled()
        # A leftover manual cloud selection must never request consent or hit a provider in Pro.
        window.repair_engine.setCurrentIndex(window.repair_engine.findData("cloud"))
        window.auto_pro.click()
        assert window._is_busy() and not window.auto_pro.isEnabled()
        deadline = monotonic() + 30
        while window._is_busy() and monotonic() < deadline:
            app.processEvents()
            sleep(.01)
        assert not window._is_busy() and window.result is not None, window.log.toPlainText()
        report = json.loads((window.last_output / "auto_pro_report.json").read_text("utf-8"))
        assert report == window.result.metrics["auto_pro"]
        cloud = next(d for d in report["decision_trace"] if d["module"] == "cloud_seam_repair")
        assert cloud["evidence"]["authorized"] is False
        assert "Pro 自动启用" in window.status_label.text() and "六维体检" in window.log.toPlainText()
        assert not any(w.isEnabled() for w in (window.ai_button, window.job_button, window.mask_group))
        reopened, record = load_run(window.last_output)
        assert record["extra"]["mode"] == "smart_auto_pro"
        assert np.array_equal(reopened.final_image, window.result.final_image)
        window._travel()
        assert window.result is None
        window._travel(redo=True)
        assert window.result is not None and window.result.metrics["auto_pro"] == report
        window.auto_pro.click()
        assert not window._is_busy() and not window.auto_pro.isChecked()
        assert not window.ai_button.isEnabled()  # changing a switch does not change the base
        window._start(True)
        assert not window._is_busy() and "重新配准" in window.log.toPlainText()
        assert window.quick_export_button.isEnabled()
    finally:
        if window.worker is not None:
            window.worker.requestInterruption()
            window.worker.wait()
            app.processEvents()
        window.close()


def test_post_edits_preserve_but_do_not_claim_original_six_axis_audit(tmp_path):
    from xiyuan_mvp.config import load_config
    from xiyuan_mvp.errors import StitchError
    from xiyuan_mvp.pipeline import StitchPipeline
    from xiyuan_mvp.run_io import load_run
    from xiyuan_mvp.smart_auto_pro import diagnose_and_stitch_auto_pro
    from xiyuan_mvp.studio_widgets import finish_borders

    im = np.random.default_rng(29).integers(20, 230, (198, 460, 3), dtype=np.uint8)
    original = diagnose_and_stitch_auto_pro(im[:180, :300], im[18:, 160:]).stitch_result
    report = original.metrics["auto_pro"]
    engine = StitchPipeline(load_config())
    with pytest.raises(StitchError, match="手动配准"):
        engine.run(im, im, prepared=original)
    mask = np.zeros(original.final_image.shape[:2], np.uint8)
    mask[50:59, 54:60] = 255
    cleaned = engine.erase_clone(original, mask)
    assert np.any(cleaned.final_image != original.final_image)
    engine.config["outpainting"]["mode"] = "fast_local"
    finished = finish_borders(engine, original, engine.config, tmp_path/"borders", lambda _: None, lambda: False)
    assert np.any(finished.final_image != original.final_image)
    restored, _ = load_run(tmp_path/"borders")
    for edit in (cleaned, finished, restored):
        assert edit.has_auto_pro_geometry and "auto_pro" not in edit.metrics
        assert edit.metrics["source_auto_pro"] == report
        with pytest.raises(StitchError, match="手动配准"):
            engine.run(im, im, prepared=edit)
    assert original.metrics["auto_pro"] == report and "source_auto_pro" not in original.metrics
