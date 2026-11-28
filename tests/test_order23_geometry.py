"""Known geometric oracles for rectilinear upright (no photos or network needed)."""
import cv2
import numpy as np
import pytest

from xiyuan_mvp.upright_geometry import (
    _largest_crop, _warp, analyze_vertical_tilt, auto_upright_perspective,
)


def _facade(roll, convergence):
    w, h = 640, 480
    photo = np.full((h, w, 3), 206, np.uint8)
    for x in range(45, w-25, 48):
        cv2.line(photo, (x, 16), (x, h-15), (55, 71, 60), 3, cv2.LINE_AA)
    for y in range(35, h-30, 56):
        cv2.line(photo, (16, y), (w-15, y), (60, 64, 70), 3, cv2.LINE_AA)
    centre = np.array([[1., 0., (w-1)/2], [0., 1., (h-1)/2], [0., 0., 1.]])
    rotation = np.eye(3)
    rotation[:2] = cv2.getRotationMatrix2D((0, 0), roll, 1.)
    keystone = np.eye(3)
    keystone[2, 1] = convergence
    H = centre @ rotation @ keystone @ np.linalg.inv(centre)
    return cv2.warpPerspective(photo, H, (w, h), borderValue=(206,)*3), H


def _map(H, pts):
    return cv2.perspectiveTransform(np.array(pts, np.float64)[None], H)[0]


@pytest.mark.parametrize("roll,k", [(4.5, .0007), (-7., -.00065), (0., .00088)])
@pytest.mark.parametrize("mode", ["vertical_only", "auto_full"])
def test_facade_upright_against_independent_ground_truth(roll, k, mode):
    image, known = _facade(roll, k)
    out, report = auto_upright_perspective(image, mode=mode)
    assert report["applied"] and report["before"]["vertical_reliable"]
    assert report["before"]["vertical_mean_deg"] > 3.
    assert report["after"]["vertical_mean_deg"] < 1.
    assert report["after"]["horizontal_mean_deg"] < 1.
    # Independent of re-detected LSD consensus: sample known verticals.
    H = np.asarray(report["homography"]) @ known
    for x in (80, 200, 420, 560):
        dx, dy = np.diff(_map(H, [(x, 80), (x, 370)]), axis=0)[0]
        assert abs(np.degrees(np.arctan(dx/dy))) < .5
    assert 0.5 < report["retained_fraction"] <= 1.
    assert out.min() >= 55  # no sampled outside black pixels
    assert out.shape == (report["crop_xywh"][3], report["crop_xywh"][2], 3)


def test_pure_roll_is_rotation_and_center_scale_is_one():
    image, _ = _facade(8., 0.)
    _, r = auto_upright_perspective(image, "level_only", auto_crop=False)
    assert r["roll_correction_deg"] == pytest.approx(-8., abs=.25)
    H = np.asarray(r["homography"])
    np.testing.assert_allclose(H[2], [0., 0., 1.], atol=1.e-10)
    np.testing.assert_allclose(H[:2,:2].T @ H[:2,:2], np.eye(2), atol=1.e-10)
    assert r["retained_fraction"] == 1.


def test_keystone_center_jacobian_and_stretch_guard():
    image, _ = _facade(-3., .0015)
    _, r = auto_upright_perspective(image)
    assert r["applied"] and r["stretch_limited"]
    H = np.asarray(r["homography"])
    c = np.array([319.5, 239.5])
    eps = 1.e-4
    xx, yy = (_map(H, [c+eps*d, c-eps*d]) for d in np.eye(2))
    J = np.column_stack(((xx[0]-xx[1])/(2*eps), (yy[0]-yy[1])/(2*eps)))
    np.testing.assert_allclose(J.T @ J, np.eye(2), atol=2.e-8)
    bounds = _map(H, [[0,0], [639,0], [639,479], [0,479]])
    assert np.all(np.isfinite(bounds))


def test_single_horizon_explicit_level_but_no_auto_keystone():
    im = np.zeros((360, 640, 3), np.uint8)
    cv2.fillPoly(im, [np.int32([[0, 130], [639, 215], [639, 359], [0, 359]])], (120, 180, 205))
    _, r = auto_upright_perspective(im, "level_only")
    assert r["applied"] and not r["before"]["vertical_reliable"]
    assert r["roll_correction_deg"] == pytest.approx(np.degrees(np.arctan(85/639)), abs=.18)
    same, guard = auto_upright_perspective(im)
    assert not guard["applied"]
    np.testing.assert_array_equal(same, im)


def test_structureless_noise_and_single_pole_abstain():
    rng = np.random.default_rng(712)
    noise = rng.integers(0, 256, (300, 410, 3), np.uint8)
    pole = np.full_like(noise, 220)
    cv2.line(pole, (201, 8), (244, 295), (30,)*3, 4)
    for im in (noise, pole):
        after, report = auto_upright_perspective(im)
        assert report["reason"] == "insufficient_line_evidence"
        assert report["retained_fraction"] == 1.
        np.testing.assert_array_equal(after, im)


def test_strength_zero_and_half():
    image, _ = _facade(-10., 0.)
    unchanged, identity = auto_upright_perspective(image, strength=0)
    np.testing.assert_array_equal(unchanged, image)
    assert not np.shares_memory(unchanged, image)
    assert not identity["applied"]
    _, half = auto_upright_perspective(image, "level_only", strength=.5)
    assert half["roll_correction_deg"] == pytest.approx(5., abs=.2)
    assert 4.5 < half["after"]["vertical_mean_deg"] < 5.5


@pytest.mark.parametrize("transpose", [False, True])
def test_largest_crop_exact_against_brute_force(transpose):
    mask = np.array([[0,0,1,1,0,0,0], [0,1,1,1,1,0,0], [1,1,1,1,1,1,1],
                     [0,1,1,1,1,1,0], [0,0,1,1,1,1,0]], dtype=bool)
    if transpose:
        mask = mask.T
    x, y, w, h = _largest_crop(mask)
    assert mask[y:y+h, x:x+w].all()
    rows, cols = mask.shape
    oracle = max((b-a)*(r-l) for a in range(rows) for b in range(a+1, rows+1)
                 for l in range(cols) for r in range(l+1, cols+1) if mask[a:b, l:r].all())
    assert w*h == oracle


@pytest.mark.parametrize("mode,strength", [("bad", 1.), ("auto_full", -1), ("auto_full", float("nan"))])
def test_arguments_rejected(mode, strength):
    with pytest.raises(ValueError):
        auto_upright_perspective(np.zeros((5, 8, 3), np.uint8), mode, strength)


def test_no_lines_metrics_not_fictitious_zeros():
    result = analyze_vertical_tilt(np.full((110, 160, 3), 114, np.uint8))
    assert result["vertical_mean_deg"] is None and result["horizontal_mean_deg"] is None
    assert result["vertical_vp_homogeneous"] is None


def test_uncropped_horizon_never_counts_synthetic_black_rim_as_a_vertical():
    im = np.full((360, 640, 3), 210, np.uint8)
    cv2.fillPoly(im, [np.int32([[0, 120], [639, 218], [639, 359], [0, 359]])], (33,)*3)
    out, r = auto_upright_perspective(im, "level_only", auto_crop=False)
    assert r["applied"] and np.any(out == 0)
    assert r["after"]["vertical_candidate_count"] == 0
    assert r["after"]["horizontal_mean_deg"] < .2


def test_level_only_does_not_rotate_level_pillars_to_level_oblique_balconies():
    im = np.full((410, 540, 3), 211, np.uint8)
    for x in range(40, 536, 55):
        cv2.line(im, (x, 6), (x, 398), (51,)*3, 3, cv2.LINE_AA)
    for y in range(6, 319, 52):
        cv2.line(im, (4, y), (532, y+89), (38,)*3, 3, cv2.LINE_AA)
    out, r = auto_upright_perspective(im, "level_only")
    assert r["reason"] == "conflicting_axis_directions"
    np.testing.assert_array_equal(out, im)


@pytest.mark.parametrize("transpose", [True, False])
def test_huge_warp_no_remap_coordinate_wrap_or_tile_seam(transpose):
    rng = np.random.default_rng(23)
    # Multiples of four ensure an integer oracle, regardless of the OpenCV
    # backend's tie-breaking rounding rule.
    photo = rng.integers(0, 64, (19, 33017, 3), np.uint8)*4
    if transpose:
        photo = np.ascontiguousarray(photo.transpose(1, 0, 2))
    h, w = photo.shape[:2]
    # A half-pixel translation has a simple independent bilinear oracle in
    # native coordinates, including the very end of the long source axis.
    H = np.array([[1., 0., 1.5], [0., 1., 1.5], [0., 0., 1.]])
    out = _warp(photo, H, (w+3, h+3))
    wide = photo.astype(np.uint16)
    expected = (wide[:-1, :-1] + wide[:-1, 1:] + wide[1:, :-1] + wide[1:, 1:] + 2)//4
    np.testing.assert_array_equal(out[2:h+1, 2:w+1], expected)
    assert not np.any(out[0]) and not np.any(out[:, 0])
