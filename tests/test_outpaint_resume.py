"""Outpaint operational guarantees: no tests in this module use the network."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from xiyuan_mvp import outpaint_borders as engine
from xiyuan_mvp.errors import CancelledError


@pytest.fixture
def scene():
    base = np.full((80, 190, 3), (72, 99, 134), np.uint8)
    mask = np.full(base.shape[:2], 255, np.uint8)
    mask[:13] = 0
    # Each tile has a distinct request fingerprint.
    base[35, :, 0] = np.arange(190)
    base[mask == 0] = 0
    return base, mask


def test_checkpoint_survives_cancellation_and_corruption(scene, tmp_path):
    base, mask = scene
    calls = []
    def edit(im, alpha, prompt):
        calls.append(1)
        res = im.copy()
        res[alpha == 0] = (72, 99, 134)
        return res

    opts = dict(mode="cloud_gpt26", checkpoint_dir=tmp_path, tile_size=80, overlap=16, editor=edit)
    with pytest.raises(CancelledError):
        engine.outpaint_borders(base, mask, cancelled=lambda: len(calls) >= 1, **opts)
    saved, = tmp_path.glob("*.png")
    final, audit = engine.outpaint_borders(base, mask, **opts)
    assert audit["tiles"][0]["cached"] and len(calls) == len(audit["tiles"]) >= 3
    assert all(not t["cached"] for t in audit["tiles"][1:])
    saved.write_bytes(b"bad checkpoint")
    again, repeated = engine.outpaint_borders(base, mask, **opts)
    assert np.array_equal(final, again)
    assert len(calls) == len(audit["tiles"])+1
    assert not repeated["tiles"][0]["cached"] and all(t["cached"] for t in repeated["tiles"][1:])
    changed, records = engine.outpaint_borders(base, mask, hint="different request", **opts)
    assert np.array_equal(changed, final) and not any(t["cached"] for t in records["tiles"])


@pytest.mark.parametrize("status,limit", [("HTTP 401", 1), ("HTTP 503", 3), ("ReadTimeout", 3)])
def test_bounded_retries_and_permanent_failures(monkeypatch, status, limit):
    calls = []
    def fail(*args):
        calls.append(1)
        raise RuntimeError(status)
    monkeypatch.setattr(engine, "project_edit", fail)
    monkeypatch.setattr(engine, "sleep", lambda *args: None)
    with pytest.raises(RuntimeError, match=status):
        engine._cloud(None, None, "", None)
    assert len(calls) == limit


def test_retry_reenters_real_project_adapter_with_transparent_edit_mask(monkeypatch, scene):
    from gpt_fusion_mvp import core, local_provider, project_image_api

    base, mask = scene
    stub = SimpleNamespace(id=local_provider.PROFILE_ID, source=core.PROJECT_SOURCE)
    monkeypatch.setattr(core, "load_provider", lambda _: stub)
    monkeypatch.setattr(engine, "sleep", lambda _: None)
    calls = []
    def transport(provider, files, form, *, preflight):
        calls.append(1)
        assert provider is stub and preflight
        assert form["model"] == engine.MODEL and form["quality"] == "high" and form["size"] == "1024x1024"
        assert [item[0] for item in files] == ["image[]", "mask"]
        decoded = [cv2.imdecode(np.frombuffer(item[1][1], np.uint8), cv2.IMREAD_UNCHANGED) for item in files]
        photo, alpha = decoded[0], decoded[1][..., 3]
        assert set(np.unique(alpha)) == {0, 255}
        assert abs(photo[alpha != 0].mean()-100) < 10 and photo[alpha == 0].mean() < 100
        if len(calls) == 1:
            raise RuntimeError("HTTP 503")
        photo[alpha == 0] = (72, 99, 134)
        return cv2.imencode(".png", photo)[1].tobytes(), 200, {"untrusted": "DO_NOT_RECORD"}, {}

    monkeypatch.setattr(project_image_api, "post_edit", transport)
    out, audit = engine.outpaint_borders(base, mask, "cloud_gpt26")
    assert len(calls) == len(audit["tiles"]) + 1 and audit["remaining_black_pixels"] == 0
    assert "DO_NOT_RECORD" not in json.dumps(audit)
    assert np.array_equal(base[mask != 0], out[mask != 0])


def test_contextless_remote_tile_uses_bounded_projection(monkeypatch):
    # A naive algorithm would allocate a full 8192² temporary in order to
    # sample real context from the opposite end of this very short panorama.
    mask = np.zeros((41, 6200), np.uint8)
    mask[:, :83] = 1
    raw = np.zeros((*mask.shape, 3), np.uint8)
    raw[mask != 0] = 133
    original = cv2.copyMakeBorder
    def bounded(im, top, bottom, left, right, *args, **kwargs):
        assert (top+bottom+im.shape[0])*(left+right+im.shape[1]) <= 2048**2
        return original(im, top, bottom, left, right, *args, **kwargs)
    monkeypatch.setattr(cv2, "copyMakeBorder", bounded)
    image, alpha, region = engine._request_region(raw, mask != 0, 6000, 0, 450)
    assert region[2] > 2048
    assert np.any(alpha) and image.shape == (1024, 1024, 3)
    assert np.mean(image[alpha!=0]) >= 130

def test_local_boundary_tone_is_not_a_twenty_pixel_sky_ramp():
    h, w = 350, 120
    valid = np.zeros((h,w), bool)
    valid[240:] = True
    sky = np.full((h,w,3), (241,225,207), np.uint8)
    # Unequal BGR exposure near the boundary; true model colour should survive
    # in deep outpaint. A narrow multiband feather alone cannot satisfy both.
    generated = np.full_like(sky, (245,195,163))
    corrected = engine._match_border_tone(generated, sky, valid)
    err = np.abs(corrected.astype(int)-sky).mean(axis=(1,2))
    assert err[238] < 2 and err[214] < 4
    assert np.max(np.abs(np.diff(corrected[160:239,50].astype(int),axis=0))) <= 2
    np.testing.assert_array_equal(corrected[:24], generated[:24])


def test_independent_tile_textures_choose_ownership_instead_of_crossfade():
    # In the overlap the two model predictions disagree on fine texture phase.
    # A crossfade would leave a wide grey region unsupported by either donor.
    h, w, shift = 96, 160, 80
    y, x = np.indices((h,w))
    stripe = np.repeat(np.uint8((x%4<2)*210+20)[...,None],3,axis=2)
    rev = np.ascontiguousarray(250-stripe)
    canvas = np.zeros((h,w+shift,3),np.uint8)
    covered = np.zeros(canvas.shape[:2],np.uint8)
    engine._join_tile(canvas,covered,stripe,0,0)
    engine._join_tile(canvas,covered,rev,shift,0)
    overlap = canvas[:,shift:w,0]
    assert covered.all()
    assert np.mean((overlap>65) & (overlap<185)) < .03
    np.testing.assert_array_equal(canvas[:,:shift],stripe[:,:shift])
    np.testing.assert_array_equal(canvas[:,w:],rev[:,w-shift:])

def test_telea_residual_uses_actual_donor_and_keeps_photographed_black(monkeypatch):
    # Model a deep shadow in which Telea rounds its estimate back to RGB 0.
    valid = np.ones((24, 24), np.uint8)
    valid[12,12] = 0
    base = np.zeros((24, 24, 3), np.uint8)
    base[8,12] = (3,7,9)       # nearest nonzero vector, not a made-up 1 DN
    base[20,20] = (30,40,50)   # more distant candidate
    monkeypatch.setattr(cv2, "inpaint", lambda out, *_: out.copy())
    result, audit = engine.outpaint_borders(base, valid, "fast_local")
    np.testing.assert_array_equal(result[12,12], base[8,12])
    np.testing.assert_array_equal(result[valid!=0], base[valid!=0])
    assert audit["remaining_black_pixels"] == audit["core_valid_changed_pixels"] == 0

def test_unobserved_flat_sky_above_dark_facade_is_not_a_colour_sample_from_the_facade():
    h,w = 150, 200
    valid = np.zeros((h,w), bool)
    valid[40:] = True
    source = np.zeros((h,w,3), np.uint8)
    source[valid] = (36,32,30)
    # Above the cropped building the editor correctly infers bright blue sky.
    # A reflected preview creates a dark stripe over it during boundary matching.
    raw = np.full_like(source,(214,156,119))
    composite = raw.copy()
    composite[10:40,40:170] = (84,63,59)
    before = composite.copy()
    out = engine._protect_novel_contours(composite, raw, source, valid)
    assert np.abs(out[25,100].astype(int)-raw[25,100]).max() < 2
    # Retain at least 90% of the handoff in the first pixel (the weight map
    # is interpolated subpixel-wise from the bounded working resolution).
    boundary_move = np.abs(out[39,100].astype(int)-before[39,100]).max()
    full_move = np.abs(raw[39,100].astype(int)-before[39,100]).max()
    assert boundary_move <= .1*full_move
