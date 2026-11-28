"""Offline contract tests: no profile, API key, or network access is needed."""
from io import BytesIO
import json
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

from xiyuan_mvp import cloud_seam_repair as seam


def pattern(h=289, w=673):
    y, x = np.indices((h, w))
    return np.dstack((x%251, y%239, (x+y)%253)).astype(np.uint8)


@pytest.mark.parametrize("corner", ["tl", "br", "center"])
def test_square_valid_offsets_reflect_and_lossless_paste(corner):
    a = pattern()
    h, w = a.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    x, y = {"tl": (0, 0), "br": (w-36, h-20), "center": (w//2, h//2)}[corner]
    mask[y:y+20,x:x+36] = 1
    win = seam.square_window(mask)
    square = win.cut(a, reflect=True)
    assert square.shape == (win.side, win.side, 3)
    # Independent exact BORDER_REFLECT_101 mapping on the original canvas.
    def reflect(q, n):
        return (n-1)-np.abs(q % (2*(n-1)) - (n-1))
    yy, xx = np.indices(square.shape[:2])
    assert np.array_equal(square, a[reflect(yy+win.y,h),reflect(xx+win.x,w)])
    x0, y0, r, b = win.valid
    assert np.array_equal(win.interior(square), a[y0:b,x0:r])
    mcut = win.cut(mask)
    assert mcut.sum() == mask.sum()   # never duplicate editable pixels in reflected areas


def test_lab_anchor_removes_uniform_cast_using_only_real_ring():
    rng = np.random.default_rng(19)
    a = rng.integers(90, 157, (160, 160, 3), dtype=np.uint8)
    orig_lab = cv2.cvtColor(a.astype(np.float32)/255, cv2.COLOR_BGR2Lab)
    gen_lab = orig_lab + np.array([8, -6, 9], dtype=np.float32)
    edited = np.rint(255*cv2.cvtColor(gen_lab, cv2.COLOR_Lab2BGR)).astype(np.uint8)
    valid = np.ones(a.shape[:2], np.uint8)
    valid[:60] = 0
    edited[:60] = 0  # bogus padding, must not bias color statistics
    hard = np.zeros_like(valid)
    hard[60:100, 60:100] = 1
    corrected, stats = seam.lab_anchor(a, edited, hard, valid)
    inside = hard > 0
    def err(b):
        return np.abs(a[inside].astype(int)-b[inside]).mean()
    assert err(corrected) < 1 and err(corrected) < err(edited)/10
    assert stats["ring_pixels"] > 1000
    assert np.allclose(stats["mean_delta_lab"], [-8,6,-9], atol=.5)


def test_fake_editor_transparent_mask_and_final_lock():
    a = pattern()
    hard = np.zeros(a.shape[:2], np.uint8)
    hard[14:65, 21:79] = 255
    soft = hard.copy()
    soft[:30] = 0  # protected despite being transparent on the wire
    win = seam.square_window(hard)
    def fake(crop, alpha, prompt):
        assert "Only transparent" in prompt and "brick" in prompt
        assert crop.shape == (1024, 1024, 3)
        expect = cv2.resize(255-win.cut(hard), (1024, 1024), interpolation=cv2.INTER_NEAREST_EXACT)
        assert np.array_equal(alpha, expect)
        # Deliberately modify the entire crop, not just transparent pixels.
        return np.roll(255-crop, 25, axis=0)
    out, meta = seam.repair_seam(a, hard, soft, hint="brick", editor=fake)
    assert np.array_equal(out[soft==0], a[soft==0])
    assert np.any(out[soft>0] != a[soft>0])
    assert meta["protected_changed_pixels"] == 0
    assert meta["boundary_after"] == pytest.approx(seam.boundary_jump(out, hard))
    assert meta["boundary_before"] == pytest.approx(seam.boundary_jump(a, hard))
    assert np.isfinite(meta["boundary_after"])
    json.dumps(meta, allow_nan=False)


def test_project_editor_multipart_roundtrip(monkeypatch):
    from gpt_fusion_mvp import core, local_provider, project_image_api
    # Replace the transport before it can acquire a credential or open a socket.
    monkeypatch.setattr(core, "load_provider", lambda _: SimpleNamespace(source=core.PROJECT_SOURCE, id=local_provider.PROFILE_ID))
    a = pattern(1024, 1024)
    alpha = np.full((1024, 1024), 255, np.uint8)
    alpha[30:100, 40:120] = 0
    calls = []
    def transport(provider, files, form, *, preflight):
        assert preflight
        calls.append(1)
        assert [f[0] for f in files] == ["image[]", "mask"]
        with Image.open(BytesIO(files[1][1][1])) as im:
            assert im.mode == "RGBA" and np.array_equal(np.asarray(im.getchannel("A")), alpha)
        assert form == dict(model=seam.MODEL, n="1", size="1024x1024", response_format="b64_json",
                            quality="high", prompt=seam.PROMPT)
        return files[0][1][1], 200, {}, {}
    monkeypatch.setattr(project_image_api, "post_edit", transport)
    assert np.array_equal(seam.project_edit(a, alpha, seam.PROMPT), a)
    assert len(calls) == 1


@pytest.mark.parametrize("invalid", ["empty", "all", "soft_empty", "nonbinary"])
def test_invalid_native_inputs_do_not_call_editor(invalid):
    a = pattern(96, 96)
    hard = np.zeros(a.shape[:2], np.uint8)
    if invalid != "empty":
        hard[10:60] = 255
    if invalid == "all":
        hard[:] = 255
    if invalid == "nonbinary":
        hard[0, 0] = 2
    with pytest.raises(ValueError):
        seam.repair_seam(a, hard, (hard*0 if invalid == "soft_empty" else None),
                         editor=lambda *_: pytest.fail("unexpected API request"))

@pytest.mark.parametrize("paint", [(110, 242, 110), (232, 100, 116), (224, 224, 224)])
def test_edit_only_tint_on_uniform_context_is_rejected(paint):
    a = np.full((512,512,3), 135, np.uint8)
    mask = np.zeros(a.shape[:2], np.uint8)
    mask[190:320,220:284] = 255
    def repaint(p, alpha, _):
        res = p.copy()
        res[alpha==0] = paint
        return res
    res, info = seam.repair_seam(a, mask, editor=repaint)
    assert info["anchor"]["local_envelope_pixels"] > 7000
    assert np.abs(res[mask>0].astype(int)-135).mean() < 7
    assert np.abs(res[255,255].astype(int)-135).max() < 14
    assert np.array_equal(res[mask==0], a[mask==0])

def test_endpoint_flow_uses_only_protected_context_and_accepts_supported_shift():
    from xiyuan_mvp.seam_attachment import attach_endpoints
    rng = np.random.default_rng(998)
    a = rng.integers(0, 255, (288, 288, 3), dtype=np.uint8)
    a = cv2.GaussianBlur(a, (0, 0), 1.)
    h = np.zeros(a.shape[:2], np.uint8)
    h[70:220, 110:165] = 1
    v = np.ones_like(h)
    b = cv2.warpAffine(a, np.float32([[1,0,4],[0,1,-7]]), a.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    result, g = attach_endpoints(a, b, h, v)
    assert g["applied"] and g["jacobian_p01"] > .35
    assert g["gradient_after_proposed"] < .5*g["gradient_before"]
    hard = h != 0
    assert np.abs(result[hard].astype(int)-a[hard]).mean() < np.abs(b[hard].astype(int)-a[hard]).mean()/2
    damaged = a.copy()
    damaged[hard] = 230  # The defective seam must not be a fitting target.
    repeat, g2 = attach_endpoints(damaged, b, h, v)
    assert np.array_equal(repeat, result) and g2 == g


def test_blur_guard_requires_coherent_sharper_context():
    from xiyuan_mvp.seam_attachment import match_context_sharpness
    rng = np.random.default_rng(66)
    a = rng.integers(0, 256, (260,260,3), dtype=np.uint8)
    a = cv2.resize(a[:95,:95], (260,260), interpolation=cv2.INTER_NEAREST)
    soft = cv2.GaussianBlur(a, (0,0), 1.4)
    h = np.zeros((260,260), np.uint8)
    h[55:202,100:165] = 1
    valid = np.ones_like(h)
    out, info = match_context_sharpness(soft, a, h, valid)
    assert 1. <= info["sigma_px"] <= 1.7
    assert np.abs(out.astype(int)-soft).mean() < np.abs(a.astype(int)-soft).mean()*.3
    same, info = match_context_sharpness(a, a, h, valid)
    assert info["sigma_px"] == 0 and np.array_equal(same,a)

def test_plank_profile_tracks_normal_shift_without_matching_grain():
    from xiyuan_mvp.seam_attachment import _profile_anchors
    rng=np.random.default_rng(29)
    yy,xx=np.indices((220,220))
    # Weak horizontal courses, independent fine grain on the two sides.
    band=52-14*np.exp(-((yy-108)/2.8)**2)
    a=(band + rng.normal(0,3,band.shape)).astype(np.float32)
    b=(np.roll(band,9,axis=0) + rng.normal(0,4,band.shape)).astype(np.float32)
    ctx=(xx<105)|(xx>158)
    anchors=_profile_anchors(a,b,ctx,np.array([[104,101],[104,107],[159,111]]))
    assert len(anchors) >= 2
    assert all(dx == 0 and abs(dy-9) <= 1 for _,_,dx,dy,_ in anchors)


def test_flank_detail_match_tames_excess_without_copying_base():
    from xiyuan_mvp.seam_attachment import match_flank_detail
    rng=np.random.default_rng(688)
    a=rng.normal(100,2.5,(240,240,3)).astype(np.uint8)
    b=rng.normal(106,9,(240,240,3)).astype(np.uint8)
    mask=np.zeros(a.shape[:2],np.uint8);mask[30:200,90:148]=1
    out,diag=match_flank_detail(a,b,mask,np.ones_like(mask))
    assert 0 < diag["fine_median_gain"] < .55
    idx=mask!=0
    assert out[idx].std() < b[idx].std()*.65
    assert np.corrcoef(out[idx].ravel(),b[idx].ravel())[0,1] > .7
    assert out[idx].mean()-a[idx].mean()>4
