"""Mask geometry, image invariants and deterministic offline/cloud mock fixtures; no network."""
import cv2
import numpy as np
import pytest

from xiyuan_mvp import smart_eraser as er


@pytest.fixture(autouse=True)
def forbid_live(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("Order 23 unit tests must never contact the project provider")
    monkeypatch.setattr(er, "project_edit", no_network)


def fixture():
    y, x = np.indices((180, 250))
    lum = 100 + .15*x + .3*y + 7*np.sin(x/3)
    clean = np.dstack((lum+7, lum-10, lum)).clip(0, 255).astype(np.uint8)
    mask = np.zeros(clean.shape[:2], np.uint8)
    mask[71:113, 116:140] = 255
    dirty = clean.copy()
    dirty[mask != 0] = (15, 234, 24)
    return clean, dirty, mask


def test_offline_removes_an_object_without_drawing_its_colors_back_in():
    truth, dirty, mask = fixture()
    original = dirty.copy()
    out, stats = er.erase_object_in_panorama(dirty, mask)
    assert np.array_equal(dirty, original)
    inside = mask != 0
    err = lambda a: np.abs(a.astype(np.float32) - truth)[inside].mean()
    assert err(out) < 6 and err(out) < .1 * err(dirty)
    assert stats["boundary_after"] < stats["boundary_before"]
    assert np.array_equal(out[~inside], original[~inside])
    assert stats["outside_changed_pixels"] == 0
    assert stats["editable_changed_pixels"] == np.count_nonzero(np.any(out != dirty, axis=2))


def test_offline_writable_colors_do_not_leak_into_the_reconstruction():
    _, dirty, mask = fixture()
    a, _ = er.erase_object_in_panorama(dirty, mask)
    dirty[mask != 0] = (243, 1, 198)
    b, _ = er.erase_object_in_panorama(dirty, mask != 0)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("backend", ["offline", "cloud_gpt26"])
def test_corner_hole_does_not_sample_hidden_edge_pixels(backend):
    y, x = np.indices((40, 40))
    src = np.repeat((25+x+y)[..., None], 3, axis=-1).astype(np.uint8)
    mask = np.zeros(src.shape[:2], bool)
    mask[:13, :13] = True
    alt = src.copy()
    alt[mask] = (255, 230, 221)
    editor = lambda *_: np.full((1024,1024,3), 53, np.uint8)
    a, _ = er.erase_object_in_panorama(src, mask, backend, editor=editor)
    b, stats = er.erase_object_in_panorama(alt, mask, backend, editor=editor)
    np.testing.assert_array_equal(a, b)
    assert stats["outside_changed_pixels"] == 0


def test_wrong_model_receipt_not_labeled_as_gpt26(monkeypatch):
    _, dirty, mask = fixture()
    def wrong_model(im, alpha, prompt, *, response_info):
        response_info.update(http_status=200, response_model_matches=False)
        return im
    monkeypatch.setattr(er, "project_edit", wrong_model)
    with pytest.raises(ValueError, match="different model"):
        er.erase_object_in_panorama(dirty, mask, backend="cloud_gpt26")


def test_cloud_square_letterbox_edit_is_inverse_mapped_and_mask_locked():
    # Marker at border and a skinny panorama force y padding; a non-square
    # resize or different image/mask mapping changes the observed aspect ratio.
    src = np.full((80, 800, 3), 37, np.uint8)
    m = np.zeros(src.shape[:2], bool)
    m[:20, 768:798] = True
    src[m] = (221, 40, 195)
    calls = []

    def editor(image, alpha, prompt):
        assert image.shape == (1024,1024,3) and alpha.shape == (1024,1024)
        assert set(np.unique(alpha)) == {0, 255}
        x, y, w, h = cv2.boundingRect((alpha == 0).astype(np.uint8))
        assert w/h == pytest.approx(30/20, abs=.025)
        assert np.array_equal(image[y+h//2, x+w//2], (221,40,195))
        assert "Remove" in prompt and "red chair" in prompt
        calls.append(1)
        # Full-frame malicious drift plus an actual reconstruction inside the hole.
        ret = np.full_like(image, 130)
        ret[alpha == 0] = 134
        return ret

    out, info = er.erase_object_in_panorama(src, m, "cloud_gpt26", editor=editor, hint="red chair")
    assert calls == [1] and info["window"]["side"] < src.shape[1]
    assert any(info["window"]["pad_ltrb"]) and info["anchor"]["ring_pixels"] > 0
    assert info["editable_changed_pixels"] == int(m.sum())
    assert np.max(np.abs(out[m].astype(int) - 37)) < 18
    assert np.array_equal(out[~m], src[~m]) and info["outside_changed_pixels"] == 0


def test_replaying_last_stage_matches_cloud_default_byte_for_byte():
    _, src, m = fixture()
    def editor(im, alpha, prompt):
        result = cv2.add(im, (12,8,7,0))
        result[alpha == 0] = (61, 121, 91)
        return result
    unfeathered, _ = er.erase_object_in_panorama(src, m, "cloud_gpt26", editor=editor, cloud_feather_px=0)
    direct, stats = er.erase_object_in_panorama(src, m, "cloud_gpt26", editor=editor)
    assert np.array_equal(direct, er._cloud_feather(src, m, unfeathered, 3))
    assert stats["boundary_after"] < er.boundary_jump(unfeathered, m)
    interior = cv2.distanceTransform((m != 0).astype(np.uint8), cv2.DIST_L2, 5) > 4
    assert np.array_equal(direct[interior], unfeathered[interior])


def test_rejects_nonsquare_cloud_response_without_touching_input():
    _, dirty, mask = fixture()
    orig = dirty.copy()
    with pytest.raises(ValueError, match="1024"):
        er.erase_object_in_panorama(dirty, mask, "cloud_gpt26", editor=lambda *_: dirty)
    assert np.array_equal(dirty, orig)


def test_empty_mask_is_safe_even_when_cloud_requested():
    _, dirty, mask = fixture()
    mask[:] = 0
    out, info = er.erase_object_in_panorama(dirty, mask, "cloud_gpt26")
    assert np.array_equal(out, dirty) and not np.shares_memory(out, dirty)
    assert info["editable_changed_pixels"] == 0 and info["boundary_after"] is None


@pytest.mark.parametrize("case", ["full", "gray_mask", "shape_mismatch", "float_photo", "unknown_backend",
                                  "oversize_cloud_window"])
def test_invalid_inputs_fail_closed_before_network(case):
    _, im, mask = fixture()
    backend = "cloud_gpt26"
    if case == "full":
        mask[:] = 255
    elif case == "gray_mask":
        mask[0,0] = 127
    elif case == "shape_mismatch":
        mask = mask.T
    elif case == "float_photo":
        im = im.astype(np.float32)
    elif case == "unknown_backend":
        backend = "typo"
    else:
        im = np.zeros((25, 3000, 3), np.uint8)
        mask = np.zeros(im.shape[:2], np.uint8)
        mask[12,:] = 255
    with pytest.raises(ValueError):
        er.erase_object_in_panorama(im, mask, backend)
