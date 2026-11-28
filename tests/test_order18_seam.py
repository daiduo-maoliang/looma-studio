"""Ownership and geometry checks independent of seams displayed by the UI."""
import cv2
import numpy as np
import pytest

from xiyuan_mvp.interactive_seam import (
    UserBrushConstraints, prepare_brush_cache, stitch_with_user_brushes
)


@pytest.fixture
def pair():
    # Flat but distinct pixels: no feature matcher or visual ambiguity about source.
    a = np.full((100, 140, 3), (10, 40, 60), np.uint8)
    b = np.full_like(a, (130, 160, 200))
    return a, b, dict(homography_b_to_a=[[1, 0, 50], [0, 1, 0], [0, 0, 1]],
                      canvas_transform=np.eye(3).tolist(), canvas_size=[190, 100])


@pytest.fixture
def cache(pair):
    a, b, reg = pair
    return prepare_brush_cache(a, b, registration=reg)


def paint(cache, x=94):
    mask = np.zeros_like(cache.mask_a)
    cv2.circle(mask, (x, 50), 12, 255, -1)
    return mask


def test_empty_cut_is_deterministic_in_overlap(cache):
    initial = stitch_with_user_brushes(cache)
    repeated = stitch_with_user_brushes(cache, UserBrushConstraints())
    assert np.array_equal(initial.old_path, repeated.new_path)
    assert np.array_equal(initial.stitched_bgr, repeated.stitched_bgr)
    assert np.all((initial.new_path[:, 0] >= 50) & (initial.new_path[:, 0] < 140))


@pytest.mark.parametrize("name,sign", [("keep_left", 1), ("keep_right", -1)])
def test_keep_changes_path_and_exact_pixels(cache, name, sign):
    mask = paint(cache)
    r = stitch_with_user_brushes(cache, UserBrushConstraints(**{name + "_mask": mask}))
    assert r.metrics[name + "_compliance"] == 1.
    pixels = r.stitched_bgr[mask > 0]
    source = cache.canvas_a if sign == 1 else cache.canvas_b
    assert np.array_equal(pixels, source[mask > 0])
    med = lambda p: np.median(p[p[:, 1] == 50, 0])
    assert sign * (med(r.new_path) - med(r.old_path)) >= 11.


def test_avoid_steers_actual_boundary_clear(cache):
    mask = paint(cache)
    r = stitch_with_user_brushes(cache, UserBrushConstraints(avoid_seam_mask=mask))
    intersects = lambda p: np.count_nonzero(mask[p[:, 1], p[:, 0]])
    assert intersects(r.old_path) and not intersects(r.new_path)
    assert r.metrics["avoid_rows_requested"] > 0
    assert r.metrics["avoid_seam_compliance"] == 1.


def test_combined_constraints_preserve_nonoverlap(cache):
    left, right = paint(cache, 90), paint(cache, 122)
    avoid = np.zeros_like(left)
    cv2.circle(avoid, (94, 15), 8, 255, -1)
    req = UserBrushConstraints(left, right, avoid)
    r = stitch_with_user_brushes(cache, req)
    for name in ("keep_left", "keep_right", "avoid_seam"):
        assert r.metrics[name + "_compliance"] == 1.
    a_only, b_only = cache.mask_a > cache.mask_b, cache.mask_b > cache.mask_a
    np.testing.assert_array_equal(r.stitched_bgr[a_only], cache.canvas_a[a_only])
    np.testing.assert_array_equal(r.stitched_bgr[b_only], cache.canvas_b[b_only])
    np.testing.assert_array_equal(r.stitched_bgr, stitch_with_user_brushes(cache, req).stitched_bgr)


def test_conflict_left_wins_and_unmet_right_reported(cache):
    mask = paint(cache)
    r = stitch_with_user_brushes(cache, UserBrushConstraints(mask, mask, mask))
    assert r.metrics["conflict_pixels"] == np.count_nonzero(mask)
    assert r.metrics["keep_left_compliance"] == 1.
    assert r.metrics["keep_right_compliance"] == 0.
    assert r.owns_left[mask != 0].all()


def test_impossible_avoid_reports_violation(cache):
    blocked = np.zeros_like(cache.mask_a)
    blocked[50:54, 50:140] = 255  # blocks the entire overlap
    r = stitch_with_user_brushes(cache, UserBrushConstraints(avoid_seam_mask=blocked))
    assert r.metrics["avoid_path_pixels"] > 0
    assert r.metrics["avoid_seam_compliance"] == 0.


def test_impossible_keep_outside_support_does_not_replace_valid_pixels(cache):
    wrong = np.uint8(cache.mask_b > cache.mask_a) * 255
    r = stitch_with_user_brushes(cache, UserBrushConstraints(keep_left_mask=wrong))
    assert r.metrics["outside_overlap_pixels"] == np.count_nonzero(wrong)
    assert r.metrics["keep_left_compliance"] == 0
    np.testing.assert_array_equal(cache.canvas_b[wrong > 0], r.stitched_bgr[wrong > 0])


@pytest.mark.parametrize("bad", ["shape", "dtype", "gray"])
def test_mask_contract(cache, bad):
    mask = np.zeros_like(cache.mask_a)
    mask = {"shape": mask.T, "dtype": mask.astype(bool), "gray": mask + 1}[bad]
    with pytest.raises(ValueError, match="brush"):
        stitch_with_user_brushes(cache, UserBrushConstraints(mask))


def test_vertical_reverse_pan_keeps_input_identity(pair):
    a, b, reg = pair
    reg.update(homography_b_to_a=[[1, 0, 0], [0, 1, -30], [0, 0, 1]],
               canvas_transform=[[1, 0, 0], [0, 1, 30], [0, 0, 1]], canvas_size=[140, 130])
    cache = prepare_brush_cache(a, b, registration=reg)
    m = np.zeros_like(cache.mask_a)
    m[56:76, 55:85] = 255
    r = stitch_with_user_brushes(cache, UserBrushConstraints(m))
    assert r.owns_left[100:, :].all()
    assert not r.owns_left[:30, :].any()
    assert r.new_path[r.new_path[:, 0] == 70, 1].max() <= 56


@pytest.mark.parametrize("key,value", [
    ("canvas_size", [2048, 2048]), ("canvas_size", [1, 65536]),
    ("homography_b_to_a", [[1, 0, 20], [0, 1, 0], [-.02, 0, 1]]),
    ("canvas_transform", [[1, 0, 0], [0, 0, 0], [0, 0, 1]])
])
def test_reject_bad_registration_before_warp(pair, key, value):
    a, b, reg = pair
    reg[key] = value
    with pytest.raises(ValueError):
        prepare_brush_cache(a, b, registration=reg)

def test_feather_is_local_and_never_softens_keep_or_avoid(pair):
    a, _, reg = pair
    b = a + 16
    cache = prepare_brush_cache(a, b, registration=reg)
    r = stitch_with_user_brushes(cache)
    x, y = r.new_path.T
    hard = np.where(r.owns_left[:, :, None], cache.canvas_a, cache.canvas_b)
    hard[(cache.mask_a | cache.mask_b) == 0] = 0
    changed = np.any(r.stitched_bgr != hard, axis=2)
    assert r.metrics["feathered_boundary_pixels"] == changed.sum() == len(x)
    assert changed[y, x].all()
    # Maximum jump falls from 16 to 8 across this flat, well-aligned join.
    assert np.max(abs(np.diff(r.stitched_bgr[50, 60:130, 0].astype(int)))) == 8
    mask = np.zeros_like(cache.mask_a)
    mask[y, x] = 255
    guided = stitch_with_user_brushes(cache, UserBrushConstraints(keep_left_mask=mask))
    np.testing.assert_array_equal(guided.stitched_bgr[y, x], cache.canvas_a[y, x])


def test_fractional_warp_has_no_black_halo(pair):
    a, b, reg = pair
    reg["homography_b_to_a"][0][2] += .25
    cache = prepare_brush_cache(a, b, registration=reg)
    # Every geometrically valid sample of a constant frame stays constant,
    # including the fractionally covered first valid column.
    assert np.all(cache.canvas_b[cache.mask_b != 0] == b[0, 0])
