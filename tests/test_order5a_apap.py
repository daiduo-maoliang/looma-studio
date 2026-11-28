"""Order #5A: exercise the map that actually samples B, not just the vertex fits."""
from __future__ import annotations

import os
from time import perf_counter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from xiyuan_mvp.apap_registration import _guard_displacement, warp_apap
from xiyuan_mvp.config import load_config


def grid(xs, ys):
    return np.stack(np.meshgrid(xs, ys), axis=-1)


def project(H, xy):
    return cv2.perspectiveTransform(np.asarray(xy, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def rmse(a, b):
    return np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))


def fixture(width=600, height=400):
    # Two fronto-parallel planes. The global H fits the distant plane but
    # cannot also describe the horizontal disparity of the nearer plane.
    xs = np.linspace(.08, .86, 19) * width
    ys = np.r_[np.linspace(.12, .42, 9), np.linspace(.60, .90, 8)] * height
    b = grid(xs, ys).reshape(-1, 2)
    a = b.copy()
    a[b[:, 1] > height / 2, 0] += .045 * width
    return a, b


def test_planar_perspective_reduces_exactly_to_legacy_warp():
    rng = np.random.default_rng(714)
    img = rng.integers(0, 256, (330, 510, 3), np.uint8)
    H = np.array([[.96, .018, -16.4], [-.015, .97, 11.6], [.00009, -.00006, 1.]])
    T = np.eye(3); T[:2, 2] = (28, 4)
    size = (580, 398)
    b = grid(np.arange(50, 490, 21), np.arange(22, 310, 17)).reshape(-1, 2)
    a = project(H, b)
    valid = np.full(img.shape[:2], 255, np.uint8)
    valid[50:100, 100:150] = 0
    warped, mask, m, model = warp_apap(img, img, a, b, H, T, size,
                                       valid_mask_b=valid, return_model=True)
    np.testing.assert_array_equal(warped, cv2.warpPerspective(img, T @ H, size))
    np.testing.assert_array_equal(mask > 0, cv2.warpPerspective(valid, T @ H, size) > 127)
    assert m["warp_mode_applied"] == "homography" and m["folded_cells"] == 0
    assert m["global_rmse_px"] < 1e-6 and m["apap_rmse_px"] < 1e-6
    np.testing.assert_allclose(model.project_b_to_a(b), a, atol=1e-7)


@pytest.mark.parametrize("limited", ["count", "cluster", "line"])
def test_unsupported_matches_fall_back(limited):
    img = np.zeros((400, 600, 3), np.uint8)
    a, b = fixture()
    if limited == "count":
        a, b = a[:6], b[:6]
    elif limited == "cluster":
        a, b = 200 + .008 * a, 200 + .008 * b
    else:
        b = np.column_stack((np.linspace(6, 550, 200), np.full(200, 204.)))
        a = b + (9., 0.)
    _, mask, meta = warp_apap(img, img, a, b, np.eye(3), np.eye(3), (600, 400))
    assert mask.min() == 255
    assert meta["warp_mode_applied"] == "homography"
    assert meta["apap_rmse_px"] == pytest.approx(meta["global_rmse_px"])
    assert meta["folded_cells"] == 0


def test_two_plane_held_out_features_mask_and_actual_cubic_samples():
    h, w = 400, 600
    a, b = fixture()
    # Encode native source pixel coordinates, so interpolated pixels act as
    # independent probes of the final (canvas -> B) inverse resampling map.
    src = np.zeros((h, w, 3), np.float32)
    src[:, :, :2] = grid(np.arange(w), np.arange(h))
    src[:, :, 2] = 1.
    T = np.eye(3); T[:2, 2] = (33, 14)
    valid = np.full((h, w), 255, np.uint8)
    valid[100:125, 185:216] = 0
    warped, mask, m, model = warp_apap(src, src, a, b, np.eye(3), T, (w + 70, h + 40),
                                       valid_mask_b=valid, return_model=True)
    assert m["warp_mode_applied"] == "apap" and m["folded_cells"] == 0
    assert m["apap_rmse_px"] < .6 * m["global_rmse_px"]
    assert rmse(model.project_b_to_a(b), a) == pytest.approx(m["apap_rmse_px"], abs=.01)
    probes = grid([111, 218, 327, 432], [92, 138, 280, 311]).reshape(-1, 2)
    expected = probes.copy()
    expected[probes[:, 1] > h / 2, 0] += 27
    canvas = (expected + [33, 14]).astype(int)
    samples = warped[canvas[:, 1], canvas[:, 0], :2]
    assert rmse(model.project_b_to_a(probes), expected) < 4.0
    assert rmse(samples, probes) < 4.0
    for src_xy, target_value in [([200, 110], 0), ([244, 110], 255)]:
        x, y = np.rint(model.project_b_to_a([src_xy])[0] + [33, 14]).astype(int)
        assert mask[y, x] == target_value
    assert mask[0, 0] == 0 and set(np.unique(mask)) == {0, 255}


def test_fold_guard_rejects_bow_tie_and_caps_displacement():
    nodes = grid(np.arange(7) * 10., np.arange(6) * 10.)
    delta = np.zeros_like(nodes)
    delta[2, 3] = (39., -32.)
    delta[2, 4] = (-41., 28.)
    def corner_det(v):
        # Independently differentiate a bilinear cell at (0,0),(1,0),(0,1),(1,1).
        u = v[:, 1:] - v[:, :-1]
        v = v[1:] - v[:-1]
        return [du[..., 0]*dv[..., 1] - du[..., 1]*dv[..., 0]
                for du in (u[:-1], u[1:]) for dv in (v[:, :-1], v[:, 1:])]
    assert np.min(corner_det(nodes + delta)) < 0
    safe, _ = _guard_displacement(nodes, delta, 25.)
    assert np.max(np.linalg.norm(safe, axis=-1)) <= 25. + 1e-7
    assert np.min(corner_det(nodes + safe)) > 0


def test_no_rmse_gain_reports_candidate_and_uses_global_pixels():
    rng = np.random.default_rng(44)
    img = rng.integers(0, 255, (400, 600, 3), np.uint8)
    a, b = fixture()
    # Support covers the image but this tiny user-specified bandwidth
    # cannot gather enough observations at any single grid vertex.
    warped, mask, meta = warp_apap(img, img, a, b, np.eye(3), np.eye(3),
                                   (600, 400), {"sigma": .05})
    assert meta["apap_fallback_reason"] == "no_rmse_gain"
    assert meta["candidate_rmse_px"] == pytest.approx(meta["global_rmse_px"])
    assert meta["warp_mode_applied"] == "homography" and np.all(mask == 255)
    np.testing.assert_array_equal(warped, img)


def test_applied_field_with_insufficient_valid_overlap_retries_h_only():
    from xiyuan_mvp.registration import RegistrationEvidence, warp_registration
    img = np.full((400, 600, 3), 192, np.uint8)
    a, b = fixture()
    evidence = RegistrationEvidence(np.eye(3), a, b, img, {})
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[:, 280:296] = 255
    reg = warp_registration(img, img, evidence, {"warp_mode": "apap", "min_overlap_ratio": .98},
                            valid_mask_a=mask, valid_mask_b=mask)
    assert reg.metrics["warp_mode_applied"] == "homography"
    assert reg.metrics["apap_fallback_reason"] == "insufficient_valid_overlap"
    assert reg.metrics["candidate_overlap_ratio"] < .98 and reg.metrics["overlap_ratio"] == 1.
    np.testing.assert_array_equal(reg.overlap_mask, mask)
    np.testing.assert_array_equal(reg.apap_model.project_b_to_a(b), b)


def test_one_mesh_cannot_fit_two_incompatible_depths_at_the_same_location():
    img = np.full((400, 600, 3), 128, np.uint8)
    a = grid(np.linspace(180, 420, 17), np.linspace(30, 370, 17)).reshape(-1, 2)
    b = a.copy()
    b[::2, 0] += 140
    b[1::2, 0] -= 140
    warped, _, meta = warp_apap(img, img, a, b, np.eye(3), np.eye(3), (600, 400))
    assert meta["apap_fallback_reason"] == "incompatible_depth_layers"
    assert meta["warp_mode_applied"] == "homography"
    assert meta["apap_rmse_px"] == meta["global_rmse_px"] == 140.
    np.testing.assert_array_equal(warped, img)


@pytest.mark.parametrize("invalid_h", [
    np.diag([1., 0., 1.]),
    np.array([[1., 0, np.nan], [0, 1, 0], [0, 0, 1]]),
    np.array([[1., 0, 0], [0, 1, 0], [-.01, 0, 1]]),  # pole inside B at x=100
])
def test_invalid_global_geometry_is_not_a_successful_fallback(invalid_h):
    from xiyuan_mvp.errors import RegistrationError
    img = np.zeros((400, 600, 3), np.uint8)
    a, b = fixture()
    with pytest.raises(RegistrationError):
        warp_apap(img, img, a, b, invalid_h, np.eye(3), (600, 400))


def test_source_straight_edge_constrains_bow_without_folding():
    from xiyuan_mvp.apap_registration import APAPModel, _straighten
    img = np.full((256, 256, 3), 40, np.uint8)
    cv2.line(img, (128, 10), (128, 240), (237, 237, 237), 3)
    nodes = grid(np.linspace(0, 255, 17), np.linspace(0, 255, 17))
    d = np.zeros_like(nodes)
    d[..., 0] = 18 * np.exp(-((nodes[..., 0] - 128)/50)**2 - ((nodes[..., 1] - 128)/45)**2)
    d[[0, -1], :] = 0
    d[:, [0, -1]] = 0
    model = APAPModel(np.eye(3), np.eye(3), (256, 256), d)
    probes = np.column_stack((np.full(71, 128.), np.linspace(12, 238, 71)))
    def bow():
        p = model.project_b_to_a(probes)
        x, y = (p - p[0]).T
        return np.max(np.abs(x*y[-1] - y*x[-1])) / np.hypot(x[-1], y[-1])
    before = bow()
    stats = _straighten(img, model, probes, nodes, 60)
    assert before > 12. and bow() < .70 * before
    assert stats["folded_cells"] == 0 and stats["min_jacobian_ratio"] > 0.


def test_native_12mp_applied_warp_performance():
    # The ROI covers the whole 12 MP image: no timing of an early homography fallback.
    h, w = 3000, 4000
    img = np.full((h, w, 3), 127, np.uint8)
    a, b = fixture(w, h)
    timings = []
    for _ in range(2):  # One retry for cold library/page warm-up on shared runners.
        start = perf_counter()
        warped, mask, meta = warp_apap(img, img, a, b, np.eye(3), np.eye(3), (w, h))
        timings.append(perf_counter() - start)
        assert meta["warp_mode_applied"] == "apap" and meta["folded_cells"] == 0
        assert warped.shape == img.shape and mask[h // 2, w // 2] == 255
        assert warped[h // 2, w // 2].tolist() == [127, 127, 127]
        if timings[-1] <= 2.0:
            break
    assert min(timings) <= 2.0, timings


def test_offscreen_selector_roundtrip_and_prepared_result_invalidation(tmp_path):
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path)
    try:
        assert app is not None and load_config()["registration"]["warp_mode"] == "homography"
        box = window.warp_mode
        assert box.currentData() == "homography"
        window.result = object()  # a prepared canvas must not survive a geometry change
        for key in ("apap", "homography"):
            assert box.findData(key) >= 0
            box.setCurrentIndex(box.findData(key))
            window._sync_config()
            assert window.pipeline.config["registration"]["warp_mode"] == key
            assert window.result is None
        window.config["registration"]["warp_mode"] = "apap"
        window._load_controls()
        assert box.currentData() == "apap"
    finally:
        window.close()

def test_registration_pipeline_uses_secondary_consensus_and_native_canvas(monkeypatch, tmp_path):
    """Mock detection only. Fit both RANSACs, inverse warp, seam and multiband for real."""
    import xiyuan_mvp.registration as reg
    from xiyuan_mvp.pipeline import StitchPipeline
    h, w = 300, 460
    a, b = fixture(w, h)
    a[:, 0] -= 18  # Nontrivial A-to-canvas origin.
    rng = np.random.default_rng(58)
    noise_a = rng.uniform([20, 20], [400, 280], (40, 2))
    noise_b = rng.uniform([20, 20], [400, 280], (40, 2))
    a = np.concatenate([a, noise_a]); b = np.concatenate([b, noise_b])
    def detector(small_a, small_b, ratio_test, **kwargs):
        scale = small_a.shape[1] / w
        kps = lambda p: [cv2.KeyPoint(float(x)*scale, float(y)*scale, 1.) for x, y in p]
        return kps(a), kps(b), [cv2.DMatch(i, i, 0.) for i in range(len(a))], "SIFT"
    monkeypatch.setattr(reg, "_detect_matches", detector)
    img = rng.integers(0, 255, (h, w, 3), np.uint8)
    cfg = load_config(overrides={"registration": {"max_feature_size": 230, "warp_mode": "apap",
                                                  "ransac_threshold": 1.5},
                                 "clear_fusion": {"mode": "optimal_multiband"}})
    r = StitchPipeline(cfg).run(img, img)
    assert r.registration.apap_model is not None
    assert r.metrics["warp_mode_applied"] == "apap" and r.metrics["folded_cells"] == 0
    assert r.metrics["secondary_plane_inliers"] > 90
    assert len(a) - 49 <= r.metrics["warp_inliers"] <= len(a) - 29
    assert r.metrics["apap_rmse_px"] < .65 * r.metrics["global_rmse_px"]
    assert r.metrics["seam_method"] == "optimal_multiband" and r.seam_mask is not None
    from xiyuan_mvp.run_io import load_run, save_run
    save_run(tmp_path, r, cfg)
    restored, _ = load_run(tmp_path)
    probe = np.array([[227., 191.], [121., 84.]])
    np.testing.assert_allclose(restored.registration.apap_model.project_b_to_a(probe),
                               r.registration.apap_model.project_b_to_a(probe))


@pytest.mark.parametrize("bad", [{"warp_mode": "APPA"}, {"apap": {"sigma": -7}},
                                 {"apap": {"grid_cols": 4.5}}, {"apap": {"gamma": float("nan")}}])
def test_invalid_apap_config_rejected(bad):
    with pytest.raises(ValueError):
        load_config(overrides={"registration": bad})
