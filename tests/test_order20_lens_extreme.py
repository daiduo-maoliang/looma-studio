"""Offline camera/registration tests. Truth is generated outside the optimizers."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from xiyuan_mvp.config import load_config
from xiyuan_mvp.errors import RegistrationError
from xiyuan_mvp.extreme_matching import match_extreme_pair, rootsift_descriptors
from xiyuan_mvp.lens_undistort import (
    distort_image_radial, distort_points_radial, estimate_radial_distortion_pair,
    estimate_radial_distortion_single, undistort_image_radial, undistort_points_radial,
)
from xiyuan_mvp.registration import estimate_registration, register_images, warp_registration


def project(points: np.ndarray, h: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, np.float64)[:, None], h)[:, 0]


def camera(points: np.ndarray, shape: tuple, k1: float, k2: float) -> np.ndarray:
    """Independent physical forward projection in the documented normalization."""
    half_size = (np.array(shape[:2][::-1])-1) / 2
    xy = points-half_size
    rr = np.sum(xy**2, axis=1) / np.sum((1.5*half_size)**2)
    return half_size + xy * (1+k1*rr+k2*rr**2)[:, None]


@pytest.fixture(scope="module")
def scene() -> np.ndarray:
    """Non-repeating, band-limited features across depths of the scale space."""
    rng = np.random.default_rng(202611)
    h, w = 384, 576
    gray = np.full((h, w), 60.)
    for step, weight in ((16, .36), (6, .53), (2, .24)):
        grid = rng.normal(0, 85, (h//step, w//step))
        gray += cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC) * weight
    return cv2.cvtColor(np.clip(gray+55, 0, 255).astype("B"), cv2.COLOR_GRAY2BGR)


def facades() -> np.ndarray:
    # Parallel edges with distinct orientations and no repeating point targets.
    photo = np.full((480, 660), 195, np.uint8)
    for y in (16, 65, 130, 205, 258, 326, 402, 451):
        cv2.line(photo, (3, y), (655, y+8), 36, 3, cv2.LINE_AA)
    for x in (25, 118, 204, 365, 512, 641):
        cv2.line(photo, (x, 3), (x-9, 475), 85, 3, cv2.LINE_AA)
    return photo


@pytest.mark.parametrize("k1,k2", [(-.28, .04), (.16, -.03), (0., 0.)])
def test_forward_inverse_geometry_matches_physical_model(k1, k2):
    shape = (303, 492)
    p = np.random.default_rng(10).uniform((0, 0), (491, 302), (80, 2))
    p = np.vstack([p, (0, 0), (491, 302), (245.5, 151)])
    q = distort_points_radial(p, shape, k1, k2)
    np.testing.assert_allclose(q, camera(p, shape, k1, k2), atol=1e-8)
    np.testing.assert_allclose(undistort_points_radial(q, shape, k1, k2), p, atol=2e-5)


@pytest.mark.parametrize("k", [-.28, .16])
def test_fov_fit_and_crop_preserve_true_support(k):
    support = np.full((181, 273), 255, np.uint8)
    full = undistort_image_radial(support, k, 0., True)
    crop = undistort_image_radial(support, k, 0., False)
    assert crop.shape == full.shape == support.shape
    assert crop.min() == 255 and full.min() == 0 and full[90, 136] == 255


def test_invalid_fold_and_nan_refused_and_identity_exact(scene):
    for k in (-3., np.nan):
        with pytest.raises(ValueError):
            undistort_image_radial(scene, k, 0.)
    assert np.array_equal(scene, undistort_image_radial(scene, 0., 0.))


@pytest.mark.parametrize("ka,kb,k2,shared", [
    (-.28, -.28, .015, True), (.16, .16, .015, True),
    (-.23, .13, .015, False), (-.22, -.22, .29, True),
])
def test_joint_fit_recovers_coefficients_in_presence_of_outliers(ka, kb, k2, shared):
    shape = (660, 920)
    img = np.empty(shape, np.uint8)  # points only; no analyzed pixel contains truth
    rng = np.random.default_rng(56)
    b = rng.uniform((4, 4), (shape[1]-5, shape[0]-5), (520, 2))
    h = np.array([[.98, .07, 152], [-.056, 1.02, 37], [.00006, -.00009, 1.]])
    a = project(b, h)
    keep = ((a >= 0) & (a < (shape[1], shape[0]))).all(axis=1)
    b, a = camera(b[keep], shape, kb, k2), camera(a[keep], shape, ka, k2)
    a += rng.normal(0, .075, a.shape)
    a[::15] = a[::15][::-1]
    estimate = estimate_radial_distortion_pair(img, img, points_a=a, points_b=b, shared=shared)
    assert estimate.accepted, estimate
    assert abs(estimate.k1-ka) < .04 and abs(estimate.k1_b-kb) < .04
    if k2 > .2:
        assert abs(estimate.k2-k2) < .04
    assert estimate.after_rmse < .35*estimate.before_rmse


def test_out_of_domain_camera_is_not_accepted_at_optimizer_bound():
    shape = (660, 920)
    img = np.zeros(shape, np.uint8)
    b = np.random.default_rng(452).uniform((4, 4), (915, 655), (820, 2))
    h = np.array([[.98, .07, 152], [-.056, 1.02, 37], [.00006, -.00009, 1.]])
    a = project(b, h)
    keep = ((a >= 0) & (a < (920, 660))).all(1)
    estimate = estimate_radial_distortion_pair(img, img, points_a=camera(a[keep], shape, .8, 0.),
                                              points_b=camera(b[keep], shape, .8, 0.))
    # A cheaper constrained fit is possible, but would extrapolate outside the model.
    assert estimate.after_rmse < estimate.before_rmse
    assert not estimate.accepted and estimate.reason == "parameter_at_search_bound"
    assert (estimate.k1, estimate.k2) == (0., 0.)


@pytest.mark.parametrize("k", [-.22, .16])
def test_plumb_line_fit_recovers_signed_distortion(k):
    img = distort_image_radial(facades(), k, 0.)
    fit = estimate_radial_distortion_single(img)
    assert fit.accepted and abs(fit.k1-k) < .04, fit
    assert fit.after_rmse < .6*fit.before_rmse


@pytest.mark.parametrize("k", [-.24, 0., .19])
def test_plumb_line_on_packaged_photographic_masonry(k):
    path = Path(__file__).resolve().parents[1] / "data/benchmark/sources/brick.png"
    photo = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    fit = estimate_radial_distortion_single(distort_image_radial(photo, k))
    assert fit.accepted == bool(k)
    if k:
        assert abs(fit.k1-k) < .04 and fit.after_rmse < fit.before_rmse
    else:
        assert (fit.k1, fit.k2) == (0., 0.)


def test_observable_clean_lines_and_unobservable_pairs_are_noops(scene):
    fit = estimate_radial_distortion_single(facades())
    assert (fit.k1, fit.k2, fit.accepted) == (0., 0., False)
    for a, b in ((scene, scene), (np.zeros_like(scene), scene),
                 (scene[:, :435], scene[:, 141:])):
        fit = estimate_radial_distortion_pair(a, b)
        assert not fit.accepted and (fit.k1, fit.k2, fit.k1_b, fit.k2_b) == (0.,)*4


def test_rootsift_is_hellinger_embedding_not_l2_normalized_sift():
    d = np.array([[0., 1., 3.], [0., 2., 6.], [0., 0., 0.]])
    result = rootsift_descriptors(d)
    np.testing.assert_allclose(result[:2], [[0, .5, np.sqrt(.75)]]*2, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), [1, 1, 0], atol=1.e-7)
    np.testing.assert_array_equal(d[1], [0, 2, 6])  # never mutate the donor matrix
    with pytest.raises(ValueError):
        rootsift_descriptors(-d)


@pytest.mark.parametrize("kind", ["easy", "night", "haze", "tilt"])
def test_matching_escalation_and_native_corner_accuracy(scene, kind):
    h, w = scene.shape[:2]
    h_ab = np.array([[.46 if kind == "tilt" else 1., .02, 12.5],
                     [.03, .96, 5.4], [.00008, -.00002, 1.]])
    b = cv2.warpPerspective(scene, h_ab, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    if kind == "night":
        b = np.clip(b*.085 + np.random.default_rng(81).normal(0., .7, b.shape), 0, 255).astype("B")
    elif kind == "haze":
        b = (b*.065+159).astype("B")
    result = match_extreme_pair(scene, b, max_feature_size=415)
    diag = result.diagnostics
    assert result.success and diag["inliers"] >= 16, diag
    if kind == "easy":
        assert diag["stage"] == diag["stages_run"] == 1
    elif kind in ("night", "haze"):
        assert diag["stage"] >= 2 and not diag["stages"][0]["success"]
    else:
        assert diag["stages"][-1]["stage"] == 3
    a = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    error = project(project(a, h_ab), result.homography_b_to_a) - a
    assert np.linalg.norm(error, axis=1).max() < 3.
    sel = result.inlier_mask
    diff = project(result.pts_b[sel], result.homography_b_to_a)-result.pts_a[sel]
    assert diag["reprojection_rmse_px"] == pytest.approx(np.sqrt(np.mean((diff**2).sum(1))), abs=2e-5)
    json.dumps(diag, allow_nan=False)


def test_masked_or_featureless_matches_cannot_succeed(scene):
    mask = np.zeros(scene.shape[:2], "B")
    fail = match_extreme_pair(scene, scene, valid_mask_a=mask)
    assert not fail.success and fail.homography_b_to_a is None and not fail.inlier_mask.any()
    cfg = dict(extreme_matching=True)
    with pytest.raises(RegistrationError):
        register_images(scene, scene, cfg, valid_mask_b=mask)


@pytest.mark.parametrize("name", ["extreme_matching", "auto_lens_undistort"])
def test_packaged_and_example_defaults_disabled_and_strict(name):
    assert load_config()["registration"][name] is False
    assert load_config("configs/default.yaml")["registration"][name] is False
    with pytest.raises(ValueError, match=name):
        load_config(overrides={"registration": {name: "false"}})


def test_disabled_switches_retain_original_geometry_and_pixels(scene):
    a, b = scene[:, :420], scene[:, 112:]
    legacy = register_images(a, b, {})
    off = register_images(a, b, dict(extreme_matching=False, auto_lens_undistort=False))
    np.testing.assert_array_equal(legacy.homography_b_to_a, off.homography_b_to_a)
    np.testing.assert_array_equal(legacy.canvas_b, off.canvas_b)
    assert "extreme_matching" not in off.metrics and "radial_distortion" not in off.metrics


def test_combined_estimate_replays_rectified_rasters_and_masks(scene):
    # Two frame-specific optical centres. No coefficients or inliers supplied.
    a = distort_image_radial(scene[:, :430], -.22)
    b = distort_image_radial(scene[:, 114:544], -.22)
    valid_a = np.full(a.shape[:2], 255, "B")
    valid_a[90:118, 170:201] = 0
    cfg = dict(extreme_matching=True, auto_lens_undistort=True)
    ev = estimate_registration(a, b, cfg, valid_mask_a=valid_a)
    model = ev.metrics["radial_distortion"]
    assert model["accepted"] and abs(model["k1"]+.22) < .04, model
    assert ev.metrics["feature_method"] == "RootSIFT"
    replay = warp_registration(a, b, ev, cfg, valid_mask_a=valid_a)
    direct = register_images(a, b, cfg, valid_mask_a=valid_a)
    for attr in ("image_a", "mask_a", "mask_b", "canvas_b"):
        np.testing.assert_array_equal(getattr(replay, attr), getattr(direct, attr))
    expected = undistort_image_radial(valid_a, model["k1"], model["k2"]) == 255
    x, y = replay.canvas_transform[:2, 2].astype(int)
    hh, ww = valid_a.shape
    assert not expected.all()
    np.testing.assert_array_equal(replay.mask_a[y:y+hh, x:x+ww] != 0, expected)


def test_cli_opt_ins_survive_archive_and_changed_mode_invalidates_mask(scene, tmp_path):
    from xiyuan_mvp.cli import main
    from xiyuan_mvp.errors import StitchError
    from xiyuan_mvp.image_io import write_image
    from xiyuan_mvp.pipeline import StitchPipeline
    from xiyuan_mvp.run_io import load_run
    a, b = scene[:, :450], scene[:, 100:]
    paths = [tmp_path/"a.png", tmp_path/"b.png"]
    for p, im in zip(paths, (a, b)):
        write_image(p, im)
    output = tmp_path/"run"
    assert main([*map(str, paths), "--extreme-matching", "--auto-lens-undistort",
                 "--output-dir", str(output)]) == 0
    saved, _ = load_run(output)
    assert not saved.metrics["radial_distortion"]["accepted"]
    assert saved.metrics["extreme_matching"]["stage"] == 1
    with pytest.raises(StitchError, match="重新配准"):
        StitchPipeline().run(a, b, prepared=saved)


def test_published_benchmark_corner_errors_success_and_denominators_recompute():
    """Verify the actual ledger, including missing fits; no downloads or re-training."""
    out = Path(__file__).resolve().parents[1] / "outputs/order20-lens-extreme-20261128"
    ledger = json.loads((out / "lens_extreme_report.json").read_text(encoding="utf-8"))
    with (out / "lens_extreme_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = {(r["scene"], r["method"]): r for r in csv.DictReader(stream)
                    if r["experiment"] == "extreme"}
    rows, summary = ledger["extreme"], ledger["summary"]["extreme"]
    assert len(rows) >= 6 and len(csv_rows) == 4 * len(rows)
    for name in ("standard", "cap1", "cap2", "extreme"):
        count = 0
        for row in rows:
            fit = row[name]
            assert int(csv_rows[row["scene"], name]["truth_inliers"]) == fit["truth_inliers"]
            if fit["H_b_to_a"] is None:
                assert fit["corner_rmse_px"] is None and not fit["success"]
                continue
            w, h = row["view_wh"]
            corners = np.float64([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1]])
            truth = project(corners, np.asarray(row["H_true_B_to_A"]))
            error = project(corners, np.asarray(fit["H_b_to_a"])) - truth
            rmse = np.sqrt(np.mean(np.sum(error**2, axis=1)))
            assert rmse == pytest.approx(fit["corner_rmse_px"])
            assert bool(rmse <= 5.) == fit["success"]
            count += fit["success"]
        assert count == summary[f"{name}_successes"]
    assert summary["rescued"] == sum(not r["standard"]["success"] and r["extreme"]["success"]
                                     for r in rows)
    assert summary["standard_failures"] == len(rows)-summary["standard_successes"]
    a, z = ledger["controlled_lens"], ledger["zero_controls"]
    assert len(a) == len(z) >= 4 and all(r["true_k1"] == 0 for r in z)
    lens = ledger["summary"]["controlled_lens"]
    assert lens["mean_abs_k1_error"] == pytest.approx(
        np.mean([abs(r["estimate"]["k1"] - r["true_k1"]) for r in a]))
    assert lens["zero_pair_trigger_rate"] == sum(r["estimate"]["accepted"] for r in z)/len(z)
