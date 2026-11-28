"""Order 10 generated-grid alignment: test with a known small renderer drift, no AI."""
import cv2
import numpy as np
import pytest

from xiyuan_mvp.outpaint_alignment import align_generated_tile


@pytest.fixture(scope="module")
def photo():
    rng = np.random.default_rng(393)
    coarse = rng.integers(20, 235, (96, 128, 3), np.uint8)
    truth = cv2.resize(coarse, (1024,1024), interpolation=cv2.INTER_CUBIC)
    # Jagged top and right corners; preserve a large canvas of detailed real observations.
    y, x = np.ogrid[:1024,:1024]
    alpha = np.uint8((y>170+.15*x) & (x<940-.12*y))*255
    real = np.where(alpha[...,None]!=0,truth,0).astype(np.uint8)
    return truth, real, alpha


def test_generated_grid_corrects_drift_without_modifying_the_reference(photo):
    truth, real, alpha = photo
    raw = cv2.warpAffine(truth, np.float32([[1,0,7],[0,1,-5]]), (1024,1024),
                         borderMode=cv2.BORDER_REFLECT_101)
    before, prev = real.copy(), raw.copy()
    out, audit = align_generated_tile(real, alpha, raw)
    assert audit["applied"] and audit["matches"] > 40
    assert audit["ring_candidate"] < audit["ring_before"]*.3
    # Ground truth is available in the synthetic void; it was not available to registration.
    near = (alpha==0) & (cv2.distanceTransform(np.uint8(alpha==0), cv2.DIST_L2, 3)<40)
    assert cv2.absdiff(out,truth)[near].mean() < .2*cv2.absdiff(raw,truth)[near].mean()
    np.testing.assert_array_equal(before,real)
    np.testing.assert_array_equal(prev,raw)


@pytest.mark.parametrize("flat", [False, True])
def test_no_warp_for_already_aligned_or_unobservable_tile(photo, flat):
    truth, real, alpha = photo
    if flat:
        truth = np.full_like(truth,128)
        real = np.where(alpha[...,None]!=0,truth,0).astype(np.uint8)
    out, audit = align_generated_tile(real,alpha,truth)
    assert not audit["applied"]
    assert out is truth
