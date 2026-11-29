"""One bad correspondence cluster must not throttle remote reliable motion."""
import numpy as np
import pytest

from xiyuan_mvp.local_flow_align import build_fold_free_elastic_warp


@pytest.mark.parametrize("split", [False, True])
def test_singular_patch_does_not_damp_far_translation(split):
    mask = np.ones((200, 460), np.uint8)
    u = np.zeros((*mask.shape, 2), np.float32)
    u[..., 0] = 12
    # A confident but wrong patch: the left interface would locally invert
    # by 36 px in one step. The remote right-hand region has no such defect.
    u[85:106, 110:135, 0] = -24
    warp = build_fold_free_elastic_warp(u, mask, mask, symmetric=split, smooth_sigma=0.)
    nominal = 6 if split else 12
    far = warp.warp_b[68:132, 280:380, 0] / nominal
    assert warp.local_guard_passes > 0
    assert far.min() > .95, f"minimum retained far-field translation = {far.min():.5f}"
    assert warp.min_detJ >= .25 and warp.folded_pixels == 0
    # Independent determinant, since the vertical displacement is zero;
    # catches false reporting on either map and new folds in the feather.
    for field in [warp.warp_a, warp.warp_b]:
        assert np.min(1 + np.diff(field[..., 0], axis=1)) >= .25 - 1.e-6
        assert not field[[0, -1]].any() and not field[:, [0, -1]].any()
