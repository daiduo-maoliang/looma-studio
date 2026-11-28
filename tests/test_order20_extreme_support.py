"""Geometric safety and evidence contracts of the opt-in matcher adapter."""
from __future__ import annotations

import cv2
import numpy as np

from xiyuan_mvp._extreme_features import Features, prepare, reciprocal, unique_matches
from xiyuan_mvp.extreme_matching import _Limits, _fit, match_extreme_pair
from xiyuan_mvp.registration import estimate_registration


def test_tied_nearest_descriptors_give_no_votes_even_at_ratio_one():
    xy = np.float32([[14, 15], [43, 17], [25, 99]])
    repeated = Features(xy, np.ones((3, 128), np.float32))
    assert reciprocal(repeated, repeated, 1.).shape == (0, 5)


def test_duplicate_affine_views_do_not_vote_more_than_once_at_either_end():
    primary = np.float32([[10.1, 10, 35, 42, .1], [19, 27, 48, 52, .2]])
    # An orientation duplicate, a conflict at A, and a conflict at B. The
    # points straddle a dedup-grid boundary, so single-cell binning is wrong.
    lower_quality = np.float32([[9.9, 10, 34.9, 42, .3], [19.3, 27, 80, 95, .5],
                                [60, 80, 47.9, 51.9, .6]])
    np.testing.assert_array_equal(unique_matches([lower_quality, primary]), primary)


def test_horizon_inside_native_frame_rejected_despite_local_exact_fit():
    frame = prepare(np.zeros((240, 320), np.uint8), None, 320)
    pb = np.float32(np.stack(np.meshgrid(np.arange(20, 140, 15), np.arange(10, 100, 12)), -1)).reshape(-1, 2)
    h = np.array([[.65, .05, 5], [.01, .70, 4], [-1/230, 0, 1.]])
    pa = cv2.perspectiveTransform(pb[:, None], h)[:, 0]
    result = _fit([np.column_stack((pa, pb, np.ones(len(pa))))], (frame, frame),
                  _Limits(3., 12, 8, .25), 1, [len(pa), len(pb)], (None, None))
    assert not result.success
    assert result.homography_b_to_a is None
    assert result.diagnostics["reason"] == "invalid_homography"


def test_no_texture_returns_no_h_and_no_false_zero_rmse():
    blank = np.full((80, 110), 32, np.uint8)
    r = match_extreme_pair(blank, blank)
    assert not r.success and r.homography_b_to_a is None
    assert r.pts_b.shape == r.pts_a.shape == (0, 2)
    assert r.diagnostics["reprojection_rmse_px"] is None
    assert r.diagnostics["stages_run"] == 1


def test_apap_extreme_adapter_keeps_secondary_plane_without_corrupting_primary():
    rng = np.random.default_rng(819)
    a = cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), np.uint8), (3, 3), .8)
    b = np.roll(a, 20, axis=1)
    b[260:] = np.roll(a[260:], 40, axis=1)
    evidence = estimate_registration(a, b, dict(max_feature_size=384, warp_mode="apap",
                                                 extreme_matching=True))
    m = evidence.metrics
    assert m["feature_method"] == "RootSIFT" and m["secondary_plane_inliers"] >= 12
    assert len(evidence.pts_b) == m["inliers"] + m["secondary_plane_inliers"]
    probes = np.float32([[[150, 100]], [[500, 180]]])
    projected = cv2.perspectiveTransform(probes, evidence.homography_b_to_a)
    np.testing.assert_allclose(projected, probes - [[[20., 0.]]], atol=1.)
    near = evidence.pts_b[:, 1] > 285
    near_disparity = evidence.pts_b[near, 0] - evidence.pts_a[near, 0]
    assert (np.abs(near_disparity - 40) < 1.).sum() >= 12
