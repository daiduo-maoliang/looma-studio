"""Native ownership and obstacle-avoidance regressions for the bounded cut."""
from time import perf_counter

import cv2
import numpy as np
import pytest

from xiyuan_mvp.optimal_seam import optimal_seam


def _masks(h, w):
    a = np.zeros((h, w), np.uint8)
    b = np.zeros_like(a)
    a[:, :3 * w // 4] = 255
    b[:, w // 4:] = 255
    return a, b


def _check_partition(oa, ob, seam, ma, mb):
    assert oa.dtype == ob.dtype == seam.dtype == bool
    assert not (oa & ob).any()
    np.testing.assert_array_equal(oa | ob, (ma != 0) | (mb != 0))
    assert not (oa & (ma == 0)).any()
    assert not (ob & (mb == 0)).any()
    assert not (seam & ((ma == 0) | (mb == 0))).any()


@pytest.mark.parametrize("rotate", [False, True])
def test_cut_detours_around_both_positions_of_a_moving_object(rotate):
    h, w = 142, 204
    a = np.full((h, w, 3), 80, np.uint8)
    b = a.copy()
    ma, mb = _masks(h, w)
    ma, mb = ma > 0, mb > 0
    if rotate:
        a, b, ma, mb = [np.rot90(x).copy() for x in (a, b, ma, mb)]
    before = optimal_seam(a, b, ma, mb)[2]
    def draw(im, left, right):
        crop = np.s_[48:94, left:right]
        if rotate:
            np.rot90(im, -1)[crop] = (40, 170, 230)
        else:
            im[crop] = (40, 170, 230)
    draw(a, 88, 111)
    draw(b, 100, 123)
    oa, ob, seam = optimal_seam(a, b, ma, mb)
    _check_partition(oa, ob, seam, ma, mb)
    if rotate:
        before, seam, oa = [np.rot90(x, -1) for x in (before, seam, oa)]
    assert before[48:94, 88:123].any(), "negative control must intersect the obstacle"
    assert not seam[48:94, 88:123].any()
    assert oa[48:94, 88:123].all() or not oa[48:94, 88:123].any()
    assert seam[0].any() and seam[-1].any()
    assert cv2.connectedComponents(seam.astype(np.uint8), connectivity=8)[0] == 2


def test_coarse_cut_projects_back_to_exact_irregular_support():
    h, w = 265, 403
    ma, mb = _masks(h, w)
    cv2.circle(ma, (170, 80), 29, 0, -1)
    cv2.circle(mb, (240, 65), 17, 0, -1)
    ma[105:117] = mb[105:117] = 0
    ma[193, 190:215] = 0  # sub-grid slits and islands
    mb[195, 190:215] = 0
    ma[110, 301] = 1
    mb[110, 220] = 1
    rng = np.random.default_rng(42)
    a, b = (rng.integers(0, 256, (h, w, 3), np.uint8) for _ in range(2))
    oa, ob, seam = optimal_seam(a, b, ma, mb, max_size=48)
    _check_partition(oa, ob, seam, ma, mb)
    assert seam[:105].any() and seam[117:].any()
    assert not seam[105:117].any()


@pytest.mark.parametrize("geometry", ["empty", "disjoint", "contained", "identical"])
def test_degenerate_masks_need_no_artificial_cut(geometry):
    h, w = 47, 71
    ma, mb = _masks(h, w)
    if geometry == "empty":
        ma[:] = mb[:] = 0
    elif geometry == "disjoint":
        mb[:, :55] = 0
    elif geometry == "contained":
        ma[:] = 255
    else:
        ma = mb.copy()
    a = np.zeros((h, w, 3), np.uint8)
    oa, ob, seam = optimal_seam(a, a, ma, mb)
    _check_partition(oa, ob, seam, ma, mb)
    assert not seam.any()
    if geometry in ("contained", "identical"):
        np.testing.assert_array_equal(oa, ma != 0)


def test_21_megapixel_cut_real_wall_time():
    h, w = 3500, 6000
    a = np.full((h, w, 3), 110, np.uint8)
    b = a.copy()
    ma, mb = _masks(h, w)
    b[1300:1900, 2775:3225] = 250
    start = perf_counter()
    oa, ob, seam = optimal_seam(a, b, ma, mb)
    assert perf_counter() - start < 3.0
    _check_partition(oa, ob, seam, ma, mb)
    assert seam[1300:1900].any() and not seam[1300:1900, 2775:3225].any()


def test_invalid_mask_shape_and_unbounded_resize_are_rejected():
    a = np.zeros((12, 24, 3), np.uint8)
    m = a[..., 0]
    with pytest.raises(ValueError, match="single-channel"):
        optimal_seam(a, a, a, m)
    with pytest.raises(ValueError, match="max_size"):
        optimal_seam(a, a, m, m, max_size=0)
@pytest.mark.parametrize("sharp_in_a", [True, False])
def test_consistent_resampling_blur_favors_the_sharper_frame(sharp_in_a):
    rng = np.random.default_rng(7)
    h, w = 420, 570
    gray = cv2.resize(rng.integers(0, 255, (h//4, w//4), np.uint8),
                      (w, h), interpolation=cv2.INTER_CUBIC)
    sharp = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    blurred = cv2.GaussianBlur(sharp, (0, 0), .85)
    ma, mb = _masks(h, w)
    overlap = (ma & mb) > 0
    a, b = (sharp, blurred) if sharp_in_a else (blurred, sharp)
    oa, ob, _ = optimal_seam(a, b, ma, mb)
    assert (oa if sharp_in_a else ob)[overlap].mean() > .93


def test_sharpness_is_a_soft_preference_and_can_detour_at_the_edge():
    rng = np.random.default_rng(7)
    h, w = 420, 570
    gray = cv2.resize(rng.integers(0, 255, (h//4, w//4), np.uint8),
                      (w, h), interpolation=cv2.INTER_CUBIC)
    a = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    b = cv2.GaussianBlur(a, (0, 0), .85)
    ma, mb = _masks(h, w)
    region = np.s_[150:230, 3*w//4-26:3*w//4+20]
    before = optimal_seam(a, b, ma, mb)[2]
    assert before[region].any()
    b[region] = (23, 22, 239)
    oa, ob, seam = optimal_seam(a, b, ma, mb)
    assert oa[(ma & mb) != 0].mean() > .9
    assert not seam[region].any()
    assert ob[region].all()
