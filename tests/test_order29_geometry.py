"""The decision engine receives only camera pixels. Truth is used after it returns."""
import json

import cv2
import numpy as np
import pytest

from xiyuan_mvp import auto_pro_geometry as geometry
from xiyuan_mvp.errors import RegistrationError
from xiyuan_mvp.lens_geometry import distort_image_radial
from xiyuan_mvp.registration import register_images


@pytest.fixture(scope="module")
def cameras():
    # Unique, multi-scale stationary texture, with overlap but nonidentical FOV.
    rng = np.random.default_rng(291)
    h, w = 280, 490
    photo = np.full((h, w), 128.)
    for period, sigma in ((17, 32.), (6, 45.), (2, 20.)):
        photo += cv2.resize(rng.normal(0, sigma, (h//period, w//period)), (w, h),
                            interpolation=cv2.INTER_CUBIC)
    scene = cv2.cvtColor(np.clip(photo, 0, 255).astype("B"), cv2.COLOR_GRAY2BGR)
    return scene[:, :370].copy(), scene[:, 109:479].copy()


def diagnose(a, b):
    trace = {}

    def record(stage, module, enabled, reason, evidence):
        assert module not in trace and reason
        trace[module] = dict(stage=stage, on=enabled, evidence=evidence)

    reg = geometry.diagnose_geometry(a, b, {}, record)
    assert set(trace) == {"auto_lens_undistort", "extreme_matching", "global_homography",
                          "apap", "layered_parallax"}
    json.dumps(trace, allow_nan=False)
    return reg, trace


def test_clean_inputs_match_native_default_geometry_bit_exact(cameras):
    base = register_images(*cameras, {})
    auto, trace = diagnose(*cameras)
    for key in ("homography_b_to_a", "mask_a", "mask_b", "overlap_mask", "canvas_a", "canvas_b"):
        np.testing.assert_array_equal(getattr(auto, key), getattr(base, key))
    assert {k for k, row in trace.items() if row["on"]} == {"global_homography"}


@pytest.mark.parametrize("gain,offset", [(.072, 1.), (.058, 160.)])
def test_darkness_or_haze_rescue_recovers_native_projection(cameras, gain, offset):
    a, b = cameras
    reg, trace = diagnose(a, (b*gain+offset).astype("B"))
    assert trace["extreme_matching"]["on"] and trace["extreme_matching"]["evidence"]["stages_run"] >= 2
    assert not trace["auto_lens_undistort"]["on"]
    probes = np.float64([[5., 40.], [140., 90.], [229., 210.]])
    actual = cv2.perspectiveTransform(probes[:, None], reg.homography_b_to_a)[:, 0]
    np.testing.assert_allclose(actual, probes + (109., 0.), atol=.8)


def test_barrel_model_reduces_holdout_error_and_propagates_support(cameras):
    reg, trace = diagnose(*(distort_image_radial(im, -.23) for im in cameras))
    lens = reg.metrics["radial_distortion"]
    assert trace["auto_lens_undistort"]["on"] and lens["accepted"]
    assert lens["support"] >= 8 and lens["after_rmse"] < .5 * lens["before_rmse"]
    assert abs(lens["k1"]+.23) < .04
    x, y = reg.canvas_transform[:2, 2].astype(int)
    h, w = reg.image_a.shape[:2]
    valid = reg.mask_a[y:y+h, x:x+w]
    assert 0 < np.count_nonzero(valid) < valid.size
    assert not trace["apap"]["on"] and not trace["layered_parallax"]["on"]


def test_rejected_rectified_registration_cannot_replace_good_original_fit(cameras, monkeypatch):
    a, b = (distort_image_radial(im, -.22) for im in cameras)
    original = geometry._estimate
    corrected_calls = []

    def reject_corrected(a, b, cfg, extreme, masks=(None, None)):
        if masks[0] is not None:
            corrected_calls.append(True)
            raise RegistrationError("unusable rectified frame")
        return original(a, b, cfg, extreme, masks)

    monkeypatch.setattr(geometry, "_estimate", reject_corrected)
    reg, trace = diagnose(a, b)
    assert corrected_calls and not trace["auto_lens_undistort"]["on"]
    assert "radial_distortion" not in reg.metrics
    np.testing.assert_array_equal(reg.image_a, a)


def test_rectified_sparse_fit_cannot_commit_a_failed_raster(cameras, monkeypatch):
    a, b = (distort_image_radial(im, -.22) for im in cameras)
    warp = geometry.warp_registration
    calls = []

    def fail_on_rectified(a, b, ev, cfg, ma=None, mb=None):
        calls.append(ma is not None)
        if ma is not None:
            raise RegistrationError("insufficient valid raster overlap")
        return warp(a, b, ev, cfg, ma, mb)

    monkeypatch.setattr(geometry, "warp_registration", fail_on_rectified)
    reg, trace = diagnose(a, b)
    decision = trace["auto_lens_undistort"]
    assert calls[0] and not calls[-1]
    assert not decision["on"] and decision["evidence"]["raster_fallback"] == "rectified_warp_failed"
    assert "radial_distortion" not in reg.metrics
    np.testing.assert_array_equal(reg.image_a, a)
    np.testing.assert_array_equal(reg.image_b, b)


@pytest.mark.parametrize("kind,factor,span,why", [
    ("depth", 1, .70, "pinhole_depth_alternative"),
    ("strip", 3, .17, "localized_validation_gain"),
    ("broad", 2, 1., "distributed_camera_evidence"),
])
def test_scalar_camera_gain_alone_is_insufficient(kind, factor, span, why):
    from xiyuan_mvp._auto_pro_lens_guard import broad_lens_support
    from xiyuan_mvp.lens_geometry import distort_points_radial
    from xiyuan_mvp.lens_undistort import estimate_radial_distortion_pair

    rng = np.random.default_rng(8123)
    shape = 520*factor, 680*factor
    im = np.zeros(shape, np.uint8)  # dimensions only; exercise the sparse model
    xy = rng.uniform((10, 20), (499, 495), (1000, 2))
    xy[:, 1] = (xy[:, 1]-260)*span + 260
    k = .12 if kind == "depth" else -.24
    pa = distort_points_radial((xy + (155., 0.))*factor, shape, k)
    pb = distort_points_radial(xy*factor, shape, k)
    if kind == "depth":
        # Adversarial DEPTH field, not a lens: horizontal disparity mimics one
        # component of a lens fit. This is a pinhole stereo pair: same y and
        # positive disparity everywhere; Z=f*baseline/disparity realizes it.
        # No unobserved depth or epipolar matrix is passed to either estimator.
        pa[:, 1] = pb[:, 1]
        assert np.min(pa[:, 0]-pb[:, 0]) > 0
    pa += rng.normal(0., .08, pa.shape)
    fit = estimate_radial_distortion_pair(im, im, points_a=pa, points_b=pb)
    assert fit.accepted and fit.before_rmse-fit.after_rmse >= max(.45, .35*fit.before_rmse)
    accept, evidence = broad_lens_support(shape, shape, pa, pb, fit)
    assert accept == (kind == "broad") and evidence["reason"] == why
    json.dumps(evidence, allow_nan=False)  # includes native >1k-pixel cases


def test_pair_split_preserves_balanced_original_train_and_holdout_order():
    from xiyuan_mvp.lens_undistort import _pair_split, _sample

    rng = np.random.default_rng(112)
    p = rng.uniform((0, 0), (440, 280), (320, 2))
    p = np.vstack((p, p[::9], [-3., 0.]))
    q = p + [2., -1.]
    pa, pb, val, train = _pair_split(p, q, (280, 440), (280, 440))
    valid = ((p >= 0) & (p < (440, 280)) & (q >= 0) & (q < (440, 280))).all(axis=1)
    np.testing.assert_array_equal(pa, p[valid])
    np.testing.assert_array_equal(pb, q[valid])
    order = _sample(p[valid], q[valid], (280, 440))
    np.testing.assert_array_equal(val, order[::4])
    np.testing.assert_array_equal(train, np.delete(order, np.arange(0, len(order), 4)))
    assert not set(val) & set(train)


@pytest.mark.parametrize("kind", ["apap", "layered_parallax"])
def test_models_separate_smooth_depth_and_two_surfaces_on_independent_probes(cameras, kind):
    a, b = cameras
    h, w = b.shape[:2]
    y, x = np.mgrid[:h, :w].astype("f")

    def displacement(x, y):
        if kind == "apap":
            return 8*np.sin(y/31)*np.cos(x/61), 4*np.sin(x/61)
        return 21.*(y > .65*h), np.zeros_like(x)

    dx, dy = displacement(x, y)
    observed_b = cv2.remap(b, np.float32(x+dx), np.float32(y+dy), cv2.INTER_LINEAR)
    reg, trace = diagnose(a, observed_b)
    assert reg.metrics["warp_mode_applied"] == kind and trace[kind]["on"]
    assert reg.metrics["folded_cells"] == 0 and not trace["auto_lens_undistort"]["on"]
    # Regular probes independent of the estimated SIFT support; evaluate both
    # models on the identical domain, away from image and depth boundaries.
    px, py = np.meshgrid(np.arange(28, 218, 16.5), np.r_[40:142:13.5, 208:254:13.5])
    probes = np.column_stack([px.ravel(), py.ravel()])
    truth = probes + np.column_stack(displacement(*probes.T)) + (109., 0.)
    hxy = cv2.perspectiveTransform(probes[:, None], reg.homography_b_to_a)[:, 0]
    local = reg.apap_model.project_b_to_a(probes)
    assert np.linalg.norm(local-truth) < .85*np.linalg.norm(hxy-truth)


def test_small_moving_island_does_not_get_a_depth_mesh(cameras):
    a, orig = cameras
    b = orig.copy()
    b[115:151, 90:119] = orig[115:151, 110:139]
    _, trace = diagnose(a, b)
    assert trace["global_homography"]["on"]


def test_no_texture_fails_without_invented_transform():
    blank = np.full((96, 144, 3), 0, np.uint8)
    trace = []
    with pytest.raises(RegistrationError):
        geometry.diagnose_geometry(blank, blank, {}, lambda *row: trace.append(row))
    row, = trace
    assert row[1] == "extreme_matching" and row[4]["rescue_failure"]


@pytest.mark.parametrize("h", [np.diag([-1., 1., 1.]),
                               np.array([[1., 0., 0.], [0., 1., 0.], [-.02, 0., 1.]]),
                               np.diag([1000., 1000., 1.])])
def test_pole_reflection_or_unreasonable_canvas_rejected_before_allocation(cameras, h):
    with pytest.raises(RegistrationError):
        geometry._safe_chart(*cameras, h)
