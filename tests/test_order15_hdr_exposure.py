"""Order 15: native registered pixels, no learned models or external test assets."""
import os

import cv2
import numpy as np
import pytest

from xiyuan_mvp.config import load_config
from xiyuan_mvp.hdr_exposure_fusion import (
    align_white_balance_lab,
    apply_local_tone_harmony,
    fuse_exposure_mertens_overlap,
)
from xiyuan_mvp.pipeline import StitchPipeline
from xiyuan_mvp.types import RegistrationResult


def _bgr(y):
    return cv2.cvtColor(np.uint8(np.rint(y)), cv2.COLOR_GRAY2BGR)


def _lab(image):
    # Float OpenCV conversion gives CIE L* in [0,100] (not byte-encoded Lab).
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)


def test_balance_estimates_from_paired_unclipped_overlap_only():
    rng = np.random.default_rng(151)
    neutral = rng.integers(68, 188, size=(118, 239, 3))
    gain_a, gain_b = [1.18, 1., .84], [.84, .96, 1.17]
    a, b = (np.uint8(np.rint(neutral * gain)) for gain in (gain_a, gain_b))
    overlap = np.zeros(a.shape[:2], bool)
    overlap[5:110, 90:170] = True
    # A majority of the canvas outside the overlap has the *opposite* cast.
    a[~overlap], b[~overlap] = b[~overlap], a[~overlap]
    # Most overlap samples have channel clipping (some in B only); a strong
    # apparent cast here must not dominate the small, correctly exposed region.
    a[5:36, 90:170], b[5:36, 90:170] = (5, 120, 180), (124, 115, 92)
    a[36:66, 90:170], b[36:66, 90:170] = (45, 92, 177), (252, 125, 90)
    # Unclipped mismatches (e.g. moving subjects) test the robust estimator.
    b[66:70, 90:170] = (165, 79, 63)
    before_a, before_b = a.copy(), b.copy()
    aligned_a, aligned_b = align_white_balance_lab(a, b, overlap)
    np.testing.assert_array_equal(a, before_a)
    np.testing.assert_array_equal(b, before_b)
    good = np.s_[70:110, 90:170]
    original = np.linalg.norm(_lab(a)[good] - _lab(b)[good], axis=-1).mean()
    corrected = np.linalg.norm(_lab(aligned_a)[good] - _lab(aligned_b)[good], axis=-1).mean()
    assert original > 24 and corrected < .40 * original
    # Desaturating/blurring both images would also drive Delta E down.
    reference = _lab(neutral.astype(np.uint8))[good]
    for aligned in (aligned_a, aligned_b):
        assert aligned.shape == a.shape and aligned.dtype == np.uint8
        assert np.linalg.norm(_lab(aligned)[good] - reference, axis=-1).mean() < .55 * original


@pytest.mark.parametrize("has_overlap", [False, True])
def test_balance_without_trustworthy_samples_is_identity(has_overlap):
    rng = np.random.default_rng(12)
    a, b = (rng.integers(40, 211, size=(64, 89, 3), dtype=np.uint8) for _ in range(2))
    overlap = np.zeros(a.shape[:2], np.uint8)
    if has_overlap:
        overlap[10:60, 20:75] = 255
        a[10:34, 20:75] = 249
        b[34:60, 20:75] = 7
    original = a.copy(), b.copy()
    for out, expected in zip(align_white_balance_lab(a, b, overlap), original):
        np.testing.assert_array_equal(out, expected)


def _bracket():
    # Different texture in each independently generated, *pre-clipping* region:
    # cloud bands and a dark facade with a repeating window grid.
    y, x = np.indices((135, 257))
    left = x < 128
    clouds = 176 + 24 * np.sin(x / 5 + np.cos(y / 9)) + 11 * np.sin(y / 4)
    facade = 75 + 33 * ((x % 14 < 3) | (y % 17 < 3)) + 8 * np.cos(y / 4 + x / 6)
    truth = _bgr(np.where(left, clouds, facade))
    a, b = truth.copy(), truth.copy()
    a[left] = 255
    b[~left] = 0
    return a, b, truth, left


def _entropy(gray):
    p = np.bincount(gray.ravel(), minlength=256)
    p = p[p > 0] / gray.size
    return -(p * np.log2(p)).sum()


@pytest.mark.parametrize("with_raw", [False, True], ids=["raw", "after-white-balance"])
def test_fusion_recovers_both_true_textures_not_just_headroom(with_raw):
    a, b, truth, owner = _bracket()
    mask = np.full(a.shape[:2], 255, np.uint8)
    # Preserve the *measurement* of clipping even when color management has
    # moved a clipped white below 248 and a clipped black above 8.
    aa, bb = a.copy(), b.copy()
    if with_raw:
        aa[owner] = 218
        bb[~owner] = 32
    args = {"exposure_sources": (a, b)} if with_raw else {}
    out = fuse_exposure_mertens_overlap(aa, bb, mask, mask, owner, **args)
    assert out.dtype == np.uint8 and out.shape == truth.shape
    baseline = np.where(owner, a[..., 0], b[..., 0])
    baseline_rate = np.mean((baseline < 8) | (baseline > 248))
    assert np.mean((out[..., 0] < 8) | (out[..., 0] > 248)) < baseline_rate * .1
    assert _entropy(out[..., 0]) > _entropy(baseline) + 2
    for patch in (np.s_[12:-12, 12:110], np.s_[12:-12, 146:-12]):
        recovered, reference = out[..., 0][patch], truth[..., 0][patch]
        assert np.corrcoef(recovered.ravel(), reference.ravel())[0, 1] > .95
        assert recovered.std() > .60 * reference.std()


def test_fusion_ignores_invalid_rgb_and_preserves_single_camera_support():
    a, b, _, owner = _bracket()
    y, x = np.indices(owner.shape)
    ma = (x < 210) & (y > 5)
    mb = (x > 43) & (y > 8)
    ma[40:58, 80:103] = False
    mb[40:49, 91:110] = False
    # Legitimate pitch-black data must not be treated as missing support.
    a[45:50, 25:40] = 0
    result = fuse_exposure_mertens_overlap(a, b, ma, mb, owner)
    np.testing.assert_array_equal(result[ma & ~mb], a[ma & ~mb])
    np.testing.assert_array_equal(result[mb & ~ma], b[mb & ~ma])
    assert not result[~(ma | mb)].any()
    a[~ma], b[~mb] = (11, 212, 75), (238, 31, 72)
    repeat = fuse_exposure_mertens_overlap(a, b, ma, mb, owner.astype(np.uint8) * 255)
    np.testing.assert_array_equal(repeat, result)


def test_competing_edge_anchors_on_thin_overlap_cannot_create_ringing():
    y, x = np.indices((285, 319))
    # Two nearby support edges both influence the same base band. The overlap
    # tapers between 16 and 24 columns; neither camera is the canonical first.
    left = 144 + np.rint(6 * np.sin(y / 22)).astype(int)
    width = 20 + np.rint(4 * np.cos(y / 41)).astype(int)
    ma, mb = x < left + width, x >= left
    overlap = ma & mb
    owner = x < left + width // 2
    rng = np.random.default_rng(1504)
    a, b = (rng.integers(8, 248, size=(*x.shape, 3), dtype=np.uint8) for _ in range(2))
    # Some channels are exactly equal although their neighbours differ by
    # many stops. Their permissible envelope is a *single* source code.
    b[::4, :, 1] = a[::4, :, 1]
    first = fuse_exposure_mertens_overlap(a, b, ma, mb, owner)
    reverse = fuse_exposure_mertens_overlap(b, a, mb, ma, ~owner)
    lo, hi = np.minimum(a, b)[overlap], np.maximum(a, b)[overlap]
    for out in (first, reverse):
        assert np.all(out[overlap] >= lo) and np.all(out[overlap] <= hi)
    # Hard labels remove 50/50 ownership ties. One rounding level is allowed.
    np.testing.assert_allclose(first, reverse, atol=1, rtol=0)


def test_exposure_transfer_does_not_duplicate_a_displaced_subject():
    a = np.full((150, 290, 3), 100, np.uint8)
    b = a.copy()
    a[40:85, 23:44] = 176
    b[40:85, 65:86] = 176  # subject moved; B must not supply a second contour
    # Activate the HDR branch with actual clipping elsewhere.
    a[95:145, 15:110] = 255
    b[95:145, 15:110] = 145
    owner = np.indices(a.shape[:2])[1] < 145
    valid = np.ones(owner.shape, bool)
    out = fuse_exposure_mertens_overlap(a, b, valid, valid, owner)
    line = out[60, :, 0].astype(float)
    background = np.median(line[47:60])
    assert line[28:39].mean() - background > 50
    assert np.abs(line[66:85] - background).max() < 5


@pytest.mark.parametrize("background", [0, 255], ids=["crushed-shadow", "blown-sky"])
def test_clipped_background_does_not_clone_moving_subject(background):
    a = np.full((165, 290, 3), background, np.uint8)
    b = a.copy()
    # Same subject captured at two positions, in an area the geometric cut
    # assigns entirely to A. Local well-exposedness favors *both* silhouettes.
    a[25:69, 23:44] = 120
    b[25:69, 65:86] = 120
    y, x = np.indices(a.shape[:2])
    patch = (y >= 95) & (x < 117)
    b[patch] = _bgr(140 + 22 * np.cos(x / 5 + y / 8))[patch]
    owner = x < 145
    valid = np.ones(owner.shape, bool)
    out = fuse_exposure_mertens_overlap(a, b, valid, valid, owner)
    assert abs(float(np.median(out[33:61, 26:41])) - 120) < 5
    assert abs(float(np.median(out[33:61, 68:83])) - background) < 5
    # Motion here must not turn off recovery for real texture farther below.
    central = np.s_[110:150, 18:98, 1]
    assert np.corrcoef(out[central].ravel(), b[central].ravel())[0, 1] > .95


def test_local_tone_has_no_step_ringing_or_canvas_edge_bleed():
    y, x = np.indices((127, 257))
    valid = (y > 6) & (y < 117) & (x > 8) & (x < 247)
    image = _bgr(np.where(x < 128, 44, 219))
    image[~valid] = (22, 246, 80)  # hostile padding, *not* a black sentinel
    clean = image.copy()
    clean[~valid] = 0
    off = apply_local_tone_harmony(image, valid, strength=0)
    np.testing.assert_array_equal(off, clean)
    out = apply_local_tone_harmony(image, valid)
    assert not out[~valid].any()
    np.testing.assert_array_equal(out, apply_local_tone_harmony(clean, valid))
    # A dark ring/light fringe next to a step can be far from the plateau
    # even when the output never clips to 0 or 255. Compare to the same side.
    profile = out[60, :, 1].astype(float)
    for interior, edge in ((slice(60, 85), slice(114, 128)),
                           (slice(170, 195), slice(128, 142))):
        assert np.max(np.abs(profile[edge] - np.median(profile[interior]))) <= 5


def test_local_tone_lifts_resolvable_low_contrast_detail():
    y, x = np.indices((129, 251))
    # A low-contrast printed pattern superimposed on a slow lighting gradient.
    micro = 4 * np.sin(x * np.pi / 4) + 3 * np.cos(y * np.pi / 5)
    original = _bgr(60 + .37 * x + micro)
    out = apply_local_tone_harmony(original, np.ones(x.shape, bool), strength=.65)
    def highpass(im):
        g = im[..., 1].astype(np.float32)
        return (g - cv2.GaussianBlur(g, (0, 0), 3))[10:-10, 10:-10]
    old, new = highpass(original), highpass(out)
    # Exposure offsets alone cannot pass: measure the actual AC component.
    assert np.corrcoef(old.ravel(), new.ravel())[0, 1] > .97
    assert 1.02 < new.std() / old.std() < 1.9


def test_config_rejects_truthy_strings():
    assert load_config()["hdr_color_harmony"] is False
    with pytest.raises(ValueError, match="hdr_color_harmony"):
        load_config(overrides={"hdr_color_harmony": "false"})


def test_pipeline_rebuilds_when_toggling_hdr_without_changing_geometry(monkeypatch):
    a, b, truth, _ = _bracket()
    x = np.indices(truth.shape[:2])[1]
    ma, mb = ((v * 255).astype(np.uint8) for v in (x < 216, x > 40))
    ma[:3] = mb[:3] = 0
    a[ma == 0] = b[mb == 0] = 0
    reg = RegistrationResult(a, b, a, b, ma, mb, ma & mb, np.eye(3), np.eye(3), a)
    monkeypatch.setattr("xiyuan_mvp.pipeline.register_images", lambda *args, **kwargs: reg)
    cfg = load_config(overrides={"clear_fusion": {"mode": "optimal_multiband"}})
    pipe = StitchPipeline(cfg)
    original = pipe.run(a, b)
    cfg["hdr_color_harmony"] = True
    enhanced = pipe.run(a, b, prepared=original)
    assert enhanced.metrics["hdr_color_harmony"] is True
    assert enhanced.metrics["clear_fusion_method"] == "hdr_exposure_fusion"
    np.testing.assert_array_equal(enhanced.traditional_image, original.traditional_image)
    assert enhanced.seam_mask.any() and not enhanced.seam_mask[(ma & mb) == 0].any()
    assert not enhanced.final_image[(ma | mb) == 0].any()
    overlap = (ma & mb) != 0
    def error(im):
        return np.abs(im.astype(float) - truth)[overlap].mean()
    assert error(enhanced.final_image) < .65 * error(original.final_image)
    cfg["hdr_color_harmony"] = False
    restored = pipe.run(a, b, prepared=enhanced)
    np.testing.assert_array_equal(restored.final_image, original.final_image)


def test_offscreen_checkbox_round_trips_config(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path)
    try:
        window.hdr_color_harmony.setChecked(True)
        window._sync_config()
        assert window.config["hdr_color_harmony"] is True
        window.config["hdr_color_harmony"] = False
        window._load_controls()
        app.processEvents()
        assert not window.hdr_color_harmony.isChecked()
    finally:
        window.close()
