"""HDR donor voting and the optional bounded-pyramid backend must compose."""
import cv2
import numpy as np
import pytest

from xiyuan_mvp import hdr_exposure_fusion as hdr, perf_engine


@pytest.mark.parametrize("levels", [4, 5, 6])
def test_tiled_hdr_matches_whole_pyramid_across_tile_intersections(monkeypatch, levels):
    # Odd native dimensions, validity holes, external padding, a cut crossing
    # both tile axes, and fractional seam priors on either side of 0.5.
    y, x = np.ogrid[:541, :1063]
    a = np.random.default_rng(22).integers(35, 195, (y.size, x.size, 3), dtype=np.uint8)
    b = cv2.add(a, (27, 13, 8, 0))
    ma = (x < 966) & (y > 2)
    mb = (x > 50) & (y < 538)
    ma[495:530, 480:499] = False
    mb[501:519, 487:505] = False
    weight = np.where((x // 93 + y // 103) % 2, 0.49, 0.51).astype(np.float32)
    a[460:535, 506:550] = 255  # force a real donor override at the tile junction
    kwargs = dict(levels=levels, return_owner=True)
    monkeypatch.setattr(hdr, "multiband_blend", perf_engine.full_canvas_multiband_blend)
    expected, owner = hdr.fuse_exposure_mertens_overlap(a, b, ma, mb, weight, **kwargs)
    assert np.any((weight[480:530, 510:541] > 0.5) & ~owner[480:530, 510:541])

    real_tile = perf_engine._blend_tile
    tiles = []

    def record_tile(a, *args):
        tiles.append(a.shape[:2])
        return real_tile(a, *args)

    monkeypatch.setattr(perf_engine, "_blend_tile", record_tile)
    actual, tiled_owner = hdr.fuse_exposure_mertens_overlap(a, b, ma, mb, weight, tiled=True, **kwargs)
    # Test the working resolution of the *actual* pyramid, not just dispatch
    # or a noisy process-peak RSS figure. The output canvas is full resolution.
    bound = 512 + 2 * (4 << (levels - 1))
    assert len(tiles) >= 4 and max(max(shape) for shape in tiles) <= bound < x.size
    np.testing.assert_array_equal(tiled_owner, owner)
    diff = cv2.absdiff(actual, expected)
    assert diff.max() <= 1 and diff.mean() < 0.01
    np.testing.assert_array_equal(actual[ma & ~mb], a[ma & ~mb])
    np.testing.assert_array_equal(actual[mb & ~ma], b[mb & ~ma])
    assert not actual[~(ma | mb)].any()
