"""Projection conventions, wrap topology and support-mask invariants."""
from __future__ import annotations

import numpy as np
import pytest

from xiyuan_mvp.spherical_render import (
    boundary_metrics, circular_optimal_seam_multiband, equirectangular_to_tiny_planet,
    flat_linear_blend, render_equirectangular,
)


def test_ring_blend_roll_equivariance_and_exposure_step() -> None:
    h, w = 64, 160
    a = np.full((h, w, 3), 80, np.uint8)
    b = np.full_like(a, 143)
    x = np.tile(np.arange(w), (h, 1))
    masks = [x < 98, x > 63]
    layers = [a, b]
    planar = boundary_metrics(flat_linear_blend(layers, masks))
    pano = circular_optimal_seam_multiband(layers, masks, 4)
    circular = boundary_metrics(pano)
    for key in ["boundary_luma_jump", "boundary_gradient_jump"]:
        assert circular[key] < planar[key] * .15
    # The cut may be changed without changing imagery (octave-aligned shift).
    k = 32
    rolled = circular_optimal_seam_multiband(
        [np.roll(v, k, axis=1) for v in layers], [np.roll(m, k, axis=1) for m in masks], 4)
    np.testing.assert_array_equal(np.roll(pano, k, axis=1), rolled)


def test_masked_pyramid_recovers_single_source_exactly() -> None:
    rng = np.random.default_rng(26)
    img = rng.integers(0, 256, (51, 103, 3), dtype=np.uint8)
    mask = rng.random(img.shape[:2]) > .18
    img[21:24] = 0  # Black is not an invalid sample.
    pano = circular_optimal_seam_multiband([img], [mask], 4)
    np.testing.assert_array_equal(img[mask], pano[mask])
    assert not np.any(pano[~mask])


def test_cut_follows_low_cost_path_not_fixed_longitude() -> None:
    h, w = 64, 128
    yy, xx = np.indices((h, w))
    centre = 63 + np.rint(6 * np.sin(yy / 9))
    a = np.full((h, w, 3), 60, np.uint8)
    b = np.full_like(a, 230)
    b[np.abs(xx - centre) < 3] = 62
    result = circular_optimal_seam_multiband([a, b], [xx < 94, xx > 34], 0)
    # A seam away from the corridor would introduce a step of 170 luminance
    # levels there. Pixel values identify source B unambiguously.
    first_new = np.argmax(result[..., 0] != 60, axis=1)
    assert np.max(np.abs(first_new - centre[:, 0])) <= 3


def test_sphere_projection_uses_pixel_centres_and_leaves_holes() -> None:
    y, x = np.indices((21, 41), dtype=np.uint8)
    img = np.stack((x, y, x * 0 + 180), axis=2)
    pano, valid = render_equirectangular([img], [np.eye(3)], 20., width=361, height=181,
                                         return_mask=True)
    np.testing.assert_array_equal(pano[90, 180], img[10, 20])
    assert valid[90, 205] and not valid[90, 230]  # ±45° camera half-angle
    assert not valid[0].any() and not valid[-1].any()
    assert not valid[:, 0].any() and not pano[~valid].any()
    assert boundary_metrics(pano, valid)["boundary_luma_jump"] is None


def test_180_degree_yaw_projects_a_continuous_footprint_over_cut() -> None:
    img = np.full((41, 61, 3), [40, 50, 60], np.uint8)
    img[..., 0] = np.arange(61, dtype=np.uint8)
    r = np.diag([-1., 1., -1.])
    pano, mask = render_equirectangular([img], [r], 30., width=360, return_mask=True)
    assert mask[90, 0] and mask[90, -1] and not mask[90, 180]
    assert int(pano[90, 0, 0]) >= int(pano[90, -1, 0])
    assert boundary_metrics(pano, mask)["boundary_valid_rows"] > 0


def test_tiny_planet_samples_nadir_equator_and_yaw() -> None:
    h, w, size = 90, 180, 101
    y, x = np.indices((h, w), dtype=np.uint8)
    pano = np.stack((y, x, np.full_like(y, 193)), axis=2)
    args = {"size": size, "zoom": 32 / (.32 * size)}
    planet = equirectangular_to_tiny_planet(pano, **args)
    assert planet.shape == (size, size, 3) and planet.dtype == np.uint8
    assert np.isfinite(planet).all() and np.all(planet[..., 2] == 193)
    assert planet[50, 50, 0] == h - 1                   # nadir
    assert abs(int(planet[18, 50, 0]) - h // 2) <= 1   # equator
    yawed = equirectangular_to_tiny_planet(pano, yaw_deg=90, **args)
    assert abs(int(yawed[18, 50, 1]) - 3 * w // 4) <= 1
    tilted = equirectangular_to_tiny_planet(pano, pitch_deg=90, **args)
    np.testing.assert_allclose(tilted[50, 50], planet[18, 50], atol=1)


def test_reject_reflection_and_invalid_zoom() -> None:
    img = np.ones((6, 8, 3), np.uint8)
    with pytest.raises(ValueError, match="proper"):
        render_equirectangular([img], [-np.eye(3)], 5)
    with pytest.raises(ValueError, match="positive"):
        equirectangular_to_tiny_planet(img, zoom=0)


def test_gradient_jump_subtracts_natural_linear_ramp() -> None:
    img = np.zeros((4, 12, 3), np.uint8)
    img[:, [10, 11, 0, 1]] = np.array([80, 95, 110, 125], np.uint8)[None, :, None]
    mask = np.ones(img.shape[:2], bool)
    mask[0, 0] = False
    m = boundary_metrics(img, mask)
    assert m["boundary_valid_rows"] == 3
    assert m["boundary_luma_jump"] == pytest.approx(15, abs=.001)
    assert m["boundary_gradient_jump"] == pytest.approx(0, abs=.001)
