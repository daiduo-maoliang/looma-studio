"""Order 10: native footprint, crop oracle, lossless editing, and entry points.

Only the expensive inference/transport is replaced. Do not read live fixtures,
load diffusion weights, or contact a provider from this module.
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from xiyuan_mvp.config import load_config
from xiyuan_mvp.outpaint_borders import largest_inscribed_rectangle, outpaint_borders


def _oracle(mask):
    # Exhaustively intersect all row intervals and measure the longest true run.
    area = 0
    for y in range(len(mask)):
        ok = np.ones(mask.shape[1], bool)
        for z in range(y, len(mask)):
            ok &= mask[z] != 0
            ends = np.flatnonzero(np.diff(np.r_[False, ok, False]))
            for start, stop in zip(ends[::2], ends[1::2]):
                area = max(area, (stop-start)*(z-y+1))
    return area


def test_exact_crop_matches_independent_oracle_with_holes_and_thin_slivers():
    rng = np.random.default_rng(67)
    for shape in [(5, 9), (10, 6), (1, 11), (8, 1)]:
        for _ in range(18):
            mask = rng.integers(0, 4, shape, dtype=np.uint8)
            mask[0, 0] = 5
            x, y, w, h = largest_inscribed_rectangle(mask)
            assert 0 <= x < x+w <= shape[1] and 0 <= y < y+h <= shape[0]
            assert mask[y:y+h, x:x+w].all()
            assert w*h == _oracle(mask)


def patterned():
    h, w = 139, 395
    y, x = np.indices((h, w))
    truth = np.stack([62+x//9, 101+y//12, 90+(x+y)//10], axis=-1).astype(np.uint8)
    support = ((y >= 8+(np.abs(x-160)//7)) & (y <= h-1-np.abs(x-270)//8)).astype(np.uint8)*17
    support[51:56, 28:37] = 0
    base = truth.copy()
    base[78:85, 52:62] = 0  # Black subject is real camera content.
    base[support == 0] = 0
    return base, support


def verify(base, support, out, audit):
    assert out.shape == base.shape and out.dtype == np.uint8
    core = cv2.erode(np.uint8(support != 0), np.ones((17, 17), np.uint8)) != 0
    changed = np.any(out != base, axis=-1)
    assert np.count_nonzero(changed & core) == audit["core_valid_changed_pixels"] == 0
    holes = support == 0
    assert np.count_nonzero(holes & np.all(out == 0, axis=-1)) == audit["remaining_black_pixels"] == 0
    valid = np.count_nonzero(support)
    x, y, w, h = largest_inscribed_rectangle(support)
    assert audit["traditional_crop_loss_pct"] == pytest.approx(100*(valid-w*h)/valid, abs=1e-4)
    assert audit["outpainted_area_pct"] == pytest.approx(holes.mean()*100, abs=1e-4)
    assert audit["elapsed_seconds"] >= 0 and np.isfinite(audit["boundary_jump"])


def test_fast_local_audit_and_input_immutability():
    base, mask = patterned()
    original, original_mask = base.copy(), mask.copy()
    result, audit = outpaint_borders(base, mask, mode="fast_local")
    verify(original, original_mask, result, audit)
    np.testing.assert_array_equal(base, original)
    np.testing.assert_array_equal(mask, original_mask)


@pytest.mark.parametrize("mode", ["cloud_gpt26", "local_sdxl", "fast_local"])
def test_no_holes_is_lossless_even_with_real_black(mode):
    base, _ = patterned()
    mask = np.full(base.shape[:2], 42, np.uint8)
    result, audit = outpaint_borders(base, mask, mode=mode, editor=lambda *_: pytest.fail("unnecessary edit"))
    verify(base, mask, result, audit)
    np.testing.assert_array_equal(result, base)


def test_no_observed_context_fails_before_inference():
    base, mask = patterned()
    with pytest.raises(ValueError):
        outpaint_borders(base, mask*0, mode="cloud_gpt26", editor=lambda *_: pytest.fail("empty context"))


@pytest.mark.parametrize("mode", ["cloud_gpt26", "local_sdxl"])
def test_window_reassembly_mask_polarity_and_exact_seams(mode, monkeypatch):
    # A uniform scene is an exact reference for pyramid reconstruction, even on
    # a panorama that cannot be divided into an integer number of square tiles.
    base, support = patterned()
    color = np.array([71, 117, 161], np.uint8)
    base[:] = np.where(support[..., None] != 0, color, 0)
    n = []
    def edit(image, editable):
        assert image.shape == (1024, 1024, 3)
        assert editable.dtype == np.uint8 and set(np.unique(editable)) == {0, 255}
        trusted = image[editable == 0]
        assert np.mean(np.max(np.abs(trusted.astype(float)-color), axis=1) <= 2) > .95
        n.append(1)
        return np.broadcast_to(color, image.shape).copy()

    # Route SDXL through its real adapter to check fp16/offload, mask conversion
    # and lazy load, not just the generic editor injection point.
    opts = {}
    if mode == "cloud_gpt26":
        opts["editor"] = lambda im, alpha, prompt: edit(im, 255-alpha)
    else:
        from xiyuan_mvp.sdxl_inpainting import SquareDiffusionInpainter
        def load(self):
            assert self.config["variant"] == "fp16" and self.config["cpu_offload"]
            assert self.config["local_files_only"]
        monkeypatch.setattr(SquareDiffusionInpainter, "load", load)
        monkeypatch.setattr(SquareDiffusionInpainter, "_generate",
                            lambda self, im, mask, *args: (edit(im, mask), {}))
    out, audit = outpaint_borders(base, support, mode, tile_size=128, overlap=32, **opts)
    assert len(n) >= 3
    verify(base, support, out, audit)
    np.testing.assert_allclose(out.astype(float), np.broadcast_to(color, out.shape), atol=2)


def test_hostile_editor_cannot_repaint_architecture_or_black_subject():
    base, support = patterned()
    result, audit = outpaint_borders(base, support, "cloud_gpt26",
                                     editor=lambda im, *a: np.full_like(im, (214, 74, 19)))
    verify(base, support, result, audit)
    np.testing.assert_array_equal(result[78:85, 52:62], base[78:85, 52:62])


def test_wave_correction_preserves_every_sample_while_flattening_arch():
    from xiyuan_mvp.multi_geometry import straighten_panorama
    w, h = 480, 154
    x = np.linspace(-1, 1, w)
    top = np.rint(18 + 18*x + 17*x*x).astype(int)
    yy = np.arange(h)[:, None]
    support = np.uint8((yy >= top) & (yy < top + 92))*255
    before = np.random.default_rng(2).integers(0, 256, (h, w, 3), dtype=np.uint8)
    before[support == 0] = 0
    after, mask = straighten_panorama(before, support)
    assert (mask!=0).sum() == (support!=0).sum()
    assert np.ptp(np.argmax(mask!=0, axis=0)) < np.ptp(top)*.5
    assert (mask == 0).sum() < (support == 0).sum()
    for col in range(w):
        np.testing.assert_array_equal(after[mask[:, col]!=0, col], before[support[:, col]!=0, col])


def test_desktop_settings_round_trip_without_network(tmp_path):
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path)
    try:
        assert not window.straighten.isChecked()
        assert window.outpaint_mode.currentData() == "off"
        for mode in ("fast_local", "local_sdxl", "cloud_gpt26", "off"):
            window.outpaint_mode.setCurrentIndex(window.outpaint_mode.findData(mode))
            window.straighten.setChecked(mode != "off")
            window._sync_config()
            assert window.config["outpainting"]["mode"] == mode
            assert window.config["multi_stitch"]["straighten"] is (mode != "off")
            window._load_controls()
            assert window.outpaint_mode.currentData() == mode
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("override", [{"outpainting":{"mode":"silent_cloud"}},
                                      {"multi_stitch":{"straighten":"yes"}}])
def test_invalid_config_rejected(override):
    with pytest.raises(ValueError):
        load_config(overrides=override)


def test_cli_keeps_full_multiframe_support_and_writes_real_audit(tmp_path):
    from xiyuan_mvp.cli import main
    from xiyuan_mvp.image_io import write_image
    from xiyuan_mvp.run_io import load_run
    rng = np.random.default_rng(318)
    world = rng.integers(32, 228, (218, 654, 3), dtype=np.uint8)
    paths = []
    for i, y in enumerate([0, 11, 29]):
        img = world[y:y+186, i*148:i*148+344].copy()
        path = tmp_path / f"{i}.png"
        write_image(path, img)
        paths.append(str(path))
    folder = tmp_path/"full"
    assert main([*paths, "--projection", "planar", "--outpaint", "fast_local", "--output-dir", str(folder)]) == 0
    result, record = load_run(folder)
    valid = result.valid_mask
    assert valid.shape == result.final_image.shape[:2]
    assert np.mean(valid == 0) > .02   # Do not feed the legacy pre-cropped rectangle to the editor.
    metrics = result.metrics["outpainting"]
    verify(result.repair_base_image, valid, result.final_image, metrics)
    assert record["config"]["outpainting"]["mode"] == "fast_local"
    assert metrics["traditional_crop_loss_pct"] > 1


def test_overlapping_model_tiles_reproduce_coordinates_not_cpu_prefill():
    # Build a synthetic scanner target. The green stripe exists ONLY in the
    # generated area, so replacing the backend with CPU reflection must fail.
    h, w = 148, 424
    y, x = np.indices((h, w))
    ref = np.stack([50+x%83, 85+x//6, 150+x//9], axis=2).astype(np.uint8)
    mask = np.uint8(y >= 77)*255
    base = ref.copy()
    base[mask == 0] = 0
    truth = ref.copy()
    truth[:40, :, 1] += 50
    def editor(im, alpha, _prompt):
        # The grid covers the whole native height. Borrow B/R from a valid
        # scanline; generate a new stripe in the upper quarter.
        out = np.repeat(im[-10:-9], len(im), axis=0)
        out[:round(40*len(im)/h), :, 1] += 50
        assert (alpha[-10] == 255).all()
        return out
    out, audit = outpaint_borders(base, mask, "cloud_gpt26", editor=editor, tile_size=h, overlap=41)
    assert len(audit["tiles"]) >= 3
    # Same native object crosses every overlap; check the worst column, not
    # just the average across the canvas (would hide a narrow vertical seam).
    err = cv2.absdiff(out[10:30], truth[10:30]).mean(axis=(0, 2))
    assert np.percentile(err, 95) < 1.5 and err.max() < 6
    verify(base, mask, out, audit)


def test_paid_border_mode_needs_consent_even_without_seam_repair(tmp_path, monkeypatch, capsys):
    from xiyuan_mvp.cli import main
    from PySide6.QtWidgets import QApplication, QMessageBox
    from xiyuan_mvp.gui import MainWindow
    from xiyuan_mvp.image_io import write_image
    # Deny before registration, decoding, or cloud inference.
    from xiyuan_mvp import pipeline
    monkeypatch.setattr(pipeline, "register_images", lambda *a, **k: pytest.fail("registered before consent"))
    assert main(["a.png", "b.png", "--outpaint", "cloud_gpt26", "--output-dir", str(tmp_path/"refused")]) == 2
    assert "--allow-cloud" in capsys.readouterr().err
    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path/"gui")
    try:
        im, _ = patterned()
        for slot in ("a", "b"):
            path = tmp_path/f"{slot}.png"
            write_image(path, im)
            window.set_input(slot, str(path))
        window.outpaint_mode.setCurrentIndex(window.outpaint_mode.findData("cloud_gpt26"))
        monkeypatch.setattr("xiyuan_mvp.gui.cloud_available", lambda: True)
        questions = []
        def refuse(*args):
            questions.append(args[2])
            return QMessageBox.No
        monkeypatch.setattr(QMessageBox, "question", refuse)
        window._start(False)
        assert len(questions) == 1 and "分块" in questions[0]
        assert window.worker is None and not window._is_busy()
    finally:
        window.close()
        app.processEvents()
