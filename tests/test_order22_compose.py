"""Native-canvas support, radiometry and N-way pyramid regression tests."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

import xiyuan_mvp.mosaic_2d_compose as comp


def shift(x: float, y: float) -> np.ndarray:
    return np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])


def test_four_way_average_is_raw_arithmetic_mean() -> None:
    tiles = [np.full((40, 60, 3), v, np.uint8) for v in (0, 70, 130, 200)]
    xy = [(0, 0), (20, 3), (2, 22), (23, 20)]  # deliberately NOT regular
    transforms = [shift(x-30, y-40) for x, y in xy]
    image, valid, info = comp.compose_2d_mosaic(tiles, transforms, blend="average")
    assert info["canvas_offset"] == [30, 40]
    assert info["exposure_gains"] == [1]*4
    assert np.all(image[24:38, 24:57] == 100)
    assert image[0, 0, 0] == 0 and valid[0, 0] == 255  # true black
    assert image[-1, -1, 0] == 0 and valid[-1, -1] == 0  # outside union


def test_four_way_gains_permutation_and_radiometry() -> None:
    rng = np.random.default_rng(123)
    gt = rng.integers(30, 151, (104, 116, 3), dtype=np.uint8)
    xy = [(0, 0), (40, 2), (3, 34), (42, 34)]
    exposures = np.array([.8, 1.25, .9, 1/.9])
    tiles = [np.rint(gt[y:y+70, x:x+74]*v).astype(np.uint8)
             for (x, y), v in zip(xy, exposures)]
    ts = [shift(x, y) for x, y in xy]
    image, mask, info = comp.compose_2d_mosaic(tiles, ts)
    assert np.allclose(np.array(info["exposure_gains"])*exposures, 1., atol=.007)
    assert info["exposure_mae_after"] < 1. < info["exposure_mae_before"]
    assert info["exposure_overlap_pairs"] == 6
    assert np.abs(image.astype(float)-gt)[mask != 0].mean() < 1.
    assert np.abs(image[35:65, 44:70].astype(float)-gt[35:65, 44:70]).max() <= 3
    perm = [2, 0, 3, 1]
    other, mask2, info2 = comp.compose_2d_mosaic([tiles[i] for i in perm], [ts[i] for i in perm])
    np.testing.assert_array_equal(image, other)
    np.testing.assert_array_equal(mask, mask2)
    np.testing.assert_allclose(np.array(info["exposure_gains"])[perm], info2["exposure_gains"])


def test_only_geometric_support_controls_black_pixels() -> None:
    src = np.zeros((66, 80, 3), np.uint8)
    cv2.circle(src, (27, 34), 12, (15, 66, 210), -1)
    rot = np.vstack([cv2.getRotationMatrix2D((40, 33), 28, 1), [0, 0, 1]])
    image, support, info = comp.compose_2d_mosaic([src], [rot])
    expected = cv2.warpPerspective(np.full(src.shape[:2], 255, np.uint8),
                                   shift(*info["canvas_offset"]) @ rot, image.shape[1::-1],
                                   flags=cv2.INTER_NEAREST)
    np.testing.assert_array_equal(support, expected)
    black = ~image.any(axis=2)
    assert np.any(black & (support != 0)) and np.any(black & (support == 0))
    assert np.all(image[support == 0] == 0)
    assert info["exposure_mae_after"] is None


def test_pyramid_has_no_block_boundary_step(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(8)
    # Real disagreement on both sides of several block boundaries, including
    # a four-way junction. An insufficient halo/shifted sampling lattice fails.
    gt = rng.integers(25, 180, (220, 260, 3), dtype=np.uint8)
    xy = [(0, 0), (80, 0), (0, 80), (80, 80)]
    tiles = [np.roll(gt[y:y+140, x:x+180], i, axis=1) for i, (x, y) in enumerate(xy)]
    ts = [shift(*q) for q in xy]
    monkeypatch.setattr(comp, "_BLOCK", 512)
    whole, mask, _ = comp.compose_2d_mosaic(tiles, ts, levels=4)
    monkeypatch.setattr(comp, "_BLOCK", 64)
    chunked, mask2, _ = comp.compose_2d_mosaic(tiles, ts, levels=4)
    np.testing.assert_array_equal(mask, mask2)
    assert cv2.norm(whole, chunked, cv2.NORM_INF) <= 1


@pytest.mark.parametrize("bad", [np.zeros((3, 3)), np.full((3, 3), np.nan),
                                 np.array([[1, 0, 0], [0, 1, 0], [-.1, 0, 1]])])
def test_unsafe_transforms_fail_before_warp(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        comp.compose_2d_mosaic([np.zeros((31, 31, 3), np.uint8)], [bad])


def test_canvas_budget_checked_before_warp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "warpPerspective", lambda *a, **kw: pytest.fail("allocated before guard"))
    tile = np.zeros((40, 40, 3), np.uint8)
    with pytest.raises(ValueError, match="canvas"):
        comp.compose_2d_mosaic([tile, tile], [shift(0, 0), shift(10000, 0)],
                               max_canvas_pixels=4000)


def test_scaled_tile_support_not_cropped_at_pixel_centres() -> None:
    src = np.full((16, 12, 3), 52, np.uint8)
    H = np.diag([4., 4., 1.])
    image, support, info = comp.compose_2d_mosaic([src], [H])
    # Compare against a padded independent oracle, including the two columns
    # to the left of centre zero; neither tile centre bbox nor RGB!=0 suffices.
    oracle = cv2.warpPerspective(np.full(src.shape[:2], 255, np.uint8),
                                 shift(20, 20) @ H, (100, 100), flags=cv2.INTER_NEAREST)
    dx, dy = info["canvas_offset"]
    expected = np.zeros_like(oracle)
    y, x = 20-dy, 20-dx
    expected[y:y+image.shape[0], x:x+image.shape[1]] = support
    np.testing.assert_array_equal(expected, oracle)
