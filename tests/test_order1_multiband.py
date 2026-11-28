import numpy as np
import pytest

from xiyuan_mvp import multiband


def _scene(h, w):
    y, x = np.ogrid[:h, :w]
    a = (x + y > h // 3) & (x < w * .85)
    b = (x > w * .15) & (x + y < w + h * .6)
    a[h//3:h//2, w//3:w//2] = False
    b[h//2:2*h//3, w//2:2*w//3] = False
    return a, b, (x < w / 2 + 0.2 * y)


def test_bands_ignore_invalid_rgb_and_restore_exclusives():
    shape = (171, 309)
    va, vb, owner = _scene(*shape)
    rng = np.random.default_rng(23)
    a, b = [rng.integers(0, 256, shape + (3,), dtype=np.uint8) for _ in range(2)]
    a[va] = [68, 123, 241]
    b[vb] = [68, 123, 241]
    dst = multiband.multiband_blend(a, b, va, vb, owner)
    assert np.all(dst[va | vb] == [68, 123, 241])
    assert not dst[~(va | vb)].any()
    a[~va] = 0
    b[~vb] = 0
    np.testing.assert_array_equal(dst, multiband.multiband_blend(a, b, va, vb, owner))


def test_bands_keep_high_frequency_detail_and_smooth_exposure():
    h, w = 125, 247
    va = np.ones((h, w), np.uint8)
    x = np.indices((h, w))[1]
    detail = 30 * (2 * (x % 2) - 1)
    a = np.repeat((100 + detail)[..., None], 3, axis=2).astype(np.uint8)
    b = np.repeat((160 - detail)[..., None], 3, axis=2).astype(np.uint8)
    owner = x < w // 2
    dst = multiband.multiband_blend(a, b, va, va, owner)
    delta = dst[..., 0].astype(float) - np.where(owner, detail, -detail)
    assert np.abs(np.diff(delta, axis=1)).max() <= 4
    assert np.all(dst[:, :45] == a[:, :45])
    assert np.all(dst[:, -45:] == b[:, -45:])


def test_tiles_agree_with_full_pyramid_on_odd_canvas(monkeypatch):
    h, w = 259, 777
    va, vb, owner = _scene(h, w)
    rng = np.random.default_rng(134)
    a, b = [rng.integers(70, 231, (h, w, 3), dtype=np.uint8) for _ in range(2)]
    monkeypatch.setattr(multiband, "_TILE", 128)
    tiled = multiband.multiband_blend(a, b, va, vb, owner, levels=6)
    monkeypatch.setattr(multiband, "_TILE", 1024)
    expected = multiband.multiband_blend(a, b, va, vb, owner, levels=6)
    np.testing.assert_allclose(tiled, expected, atol=1)
    np.testing.assert_array_equal(tiled[va & ~vb], a[va & ~vb])
    np.testing.assert_array_equal(tiled[vb & ~va], b[vb & ~va])


@pytest.mark.parametrize("shape", [(1, 1), (4, 3), (121, 1)])
def test_tiny_no_overlap_and_invalid_levels(shape):
    a, b = np.zeros((*shape, 3), np.uint8), np.full((*shape, 3), 43, np.uint8)
    va = np.zeros(shape, np.uint8)
    vb = 255 - va
    result = multiband.multiband_blend(a, b, va, vb, vb)
    np.testing.assert_array_equal(result, b)
    with pytest.raises(ValueError, match="levels"):
        multiband.multiband_blend(a, b, va, vb, vb, levels=8)
@pytest.mark.parametrize("levels", [4, 5, 6])
def test_exposure_blend_never_darkens_at_holes_or_mask_tips(levels):
    va, vb, owner = _scene(171, 309)
    a = np.zeros((*va.shape, 3), np.uint8)
    b = np.zeros_like(a)
    a[va], b[vb] = [190, 98, 42], [126, 157, 217]
    out = multiband.multiband_blend(a, b, va, vb, owner, levels)
    overlap = out[va & vb]
    assert np.all(overlap >= [126, 98, 42])
    assert np.all(overlap <= [190, 157, 217])
