"""Reference-free hard-seam micro-registration: invariants and observability."""
import cv2
import numpy as np
import pytest

from xiyuan_mvp.hard_seam_snap import align_hard_seam_halves, snap_seam_corridor
from xiyuan_mvp.multiband import multiband_blend


def texture():
    raw = np.random.default_rng(42).integers(0, 255, (240, 360, 3), np.uint8)
    return cv2.GaussianBlur(raw, (3, 3), .7)


@pytest.mark.parametrize("overlap", [0, 40], ids=["flattened-duplicate", "original-pair"])
def test_observed_translation_keeps_originals_and_both_outer_flanks(overlap):
    photo = texture()
    shifted = np.roll(photo, (11, 13), axis=(0, 1))
    left, right = photo[:, :180+overlap//2], shifted[:, 180-overlap//2:]
    before = left.copy(), right.copy()
    r = align_hard_seam_halves(left, right, 180, overlap_px=overlap, symmetric=True)
    d = r.diagnostics
    assert d["accepted"] and d["min_detJ"] >= .25 and d["folded_pixels"] == 0
    assert (d["dx_px"], d["dy_px"]) == pytest.approx((13, 11), abs=.7)
    assert d["proposed_held_out_error_px"] < .3*d["held_out_error_before_px"]
    assert d["measured_ncc_after"] > d["measured_ncc_before"]+.45
    np.testing.assert_array_equal(left, before[0])
    np.testing.assert_array_equal(right, before[1])
    np.testing.assert_array_equal(r.image_bgr[:, :84], photo[:, :84])
    np.testing.assert_array_equal(r.image_bgr[:, 276:], shifted[:, 276:])
    np.testing.assert_allclose(r.flow_a, -r.flow_b, atol=1e-6)


@pytest.mark.parametrize("seam", [160, 200])
def test_flat_overlap_edges_fall_back_to_actual_multiband(seam):
    # Flat but differently exposed. With no geometric evidence, the right
    # fallback is the original multiband, NOT a newly created hard cut.
    a = np.full((80, 200, 3), 90, np.uint8)
    b = np.full_like(a, 115)
    r = align_hard_seam_halves(a, b, seam, overlap_px=40)
    va, vb, owner = [np.zeros((80, 360), bool) for _ in range(3)]
    va[:, :200] = vb[:, 160:] = owner[:, :seam] = True
    expected = multiband_blend(np.full((80, 360, 3), 90, np.uint8),
                               np.full((80, 360, 3), 115, np.uint8),
                               va, vb, owner, levels=4)
    assert not r.diagnostics["accepted"]
    np.testing.assert_array_equal(r.image_bgr, expected)
    assert not r.flow_a.any() and not r.flow_b.any()


def test_continuation_without_shared_pixels_observes_only_vertical_shift():
    rng = np.random.default_rng(1234)
    # Continuous horizontal surfaces, varying heights/tones, no shared x
    # signal: tangent offset is observable but horizontal geometry is not.
    line = cv2.GaussianBlur(rng.integers(0, 255, (260, 1), np.uint8),
                            (1, 9), sigmaX=0, sigmaY=1.3)
    a = np.broadcast_to(line[:, :, None], (260, 300, 3)).copy()
    a[:, 150:] = np.roll(a[:, 150:], 12, axis=0)
    r = snap_seam_corridor(a, 150)
    assert r.diagnostics["accepted"]
    assert r.diagnostics["estimator"].startswith("mutual boundary trace")
    assert r.diagnostics["dy_px"] == pytest.approx(12, abs=.4)
    assert not r.flow_b[..., 0].any() and not r.flow_a.any()
    np.testing.assert_array_equal(r.image_bgr[:, :150], a[:, :150])


def test_unrelated_flattened_views_do_not_invent_correspondences():
    a = texture()
    a[:, 180:] = a[::-1, :180].copy()
    r = snap_seam_corridor(a, 180, symmetric=True)
    assert not r.diagnostics["accepted"]
    np.testing.assert_array_equal(r.image_bgr, a)


def test_overlapping_inputs_reject_unplaced_seam():
    p = texture()
    with pytest.raises(ValueError, match="touch both"):
        align_hard_seam_halves(p[:, :200], p[:, 160:], 201, overlap_px=40)
