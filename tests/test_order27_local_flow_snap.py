"""Native-pixel geometry checks, independent of benchmark answers and providers."""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage.metrics import structural_similarity

from xiyuan_mvp.config import load_config
from xiyuan_mvp.errors import StitchError
from xiyuan_mvp.local_flow_align import (
    build_fold_free_elastic_warp, compute_reliable_overlap_flow, local_flow_align,
)
from xiyuan_mvp.pipeline import StitchPipeline


def brick():
    # Stagger the joints and add deterministic stone grain: no ambiguity of
    # an infinite, strictly periodic checkerboard displaced by a whole period.
    y, x = np.indices((168, 208))
    rng = np.random.default_rng(405)
    g = cv2.GaussianBlur(rng.integers(30, 220, x.shape, np.uint8), (5, 5), 1.)
    g[(y % 22 < 3) | ((x + (y//22 % 2)*23) % 46 < 3)] = 40
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def shifted(dx, dy):
    a = brick()
    b = cv2.warpAffine(a, np.float32([[1,0,dx],[0,1,dy]]), a.shape[1::-1],
                       borderMode=cv2.BORDER_REFLECT_101)
    return a, b, np.ones(a.shape[:2], np.uint8)


@pytest.mark.parametrize("dx,dy,backend", [(8,0,"dis"), (0,16,"dis"), (-11,5,"farneback")])
def test_known_translation_reduces_error_and_improves_ssim(dx, dy, backend):
    a, b, mask = shifted(dx, dy)
    r = local_flow_align(a, b, mask, backend=backend)
    sl = np.s_[29:-29, 29:-29]
    def mae(p):
        return np.mean(np.abs(p[sl].astype(float)-a[sl]))
    def ssim(p):
        return structural_similarity(p[sl], a[sl], data_range=255, channel_axis=-1)
    assert r.accepted and mae(r.image_b) < .35 * mae(b)
    assert ssim(r.image_b) > ssim(b) + .25
    assert np.array_equal(r.image_a, a) and not r.warp_a.any()
    assert np.allclose(np.median(r.warp_b[sl], axis=(0,1)), (dx, dy), atol=.8)


def test_identity_is_not_resampled():
    a, _, mask = shifted(0, 0)
    r = local_flow_align(a, a.copy(), mask)
    assert not r.accepted and not r.warp_b.any() and np.array_equal(a, r.image_b)


def test_checkerboard_with_resolvable_period():
    y,x = np.indices((157,243))
    g = np.uint8(40+(((y//31+x//33)%2)*180))
    a = cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
    b = np.roll(a, 12, axis=1)
    r = local_flow_align(a,b,np.ones_like(g))
    assert r.accepted
    sl = np.s_[30:-30,30:-30]
    assert np.mean(abs(r.image_b[sl].astype(float)-a[sl])) < .35*np.mean(abs(b[sl].astype(float)-a[sl]))
    assert (structural_similarity(r.image_b[sl],a[sl],data_range=255,channel_axis=-1) >
            structural_similarity(b[sl],a[sl],data_range=255,channel_axis=-1)+.20)


def test_two_way_correspondence_native_directions():
    a, b, mask = shifted(9, 1)
    e = compute_reliable_overlap_flow(a, b, mask)
    s = np.s_[36:-36,36:-36]
    assert e.confidence[s].mean() > .25
    for field, expected in [(e.a_to_b, (9, 1)), (e.b_to_a, (-9, -1))]:
        assert np.allclose(np.median(field[s], axis=(0,1)), expected, atol=.8)


def test_round_trip_rejects_inconsistent_reverse(monkeypatch):
    from importlib import import_module
    mod = import_module("xiyuan_mvp.local_flow_align")
    a, b, mask = shifted(9, 1)
    def fake(a, b, seed, backend):
        wrong = np.full((*a.shape,2), 6., dtype=np.float32)
        return wrong, wrong.copy(), "test"
    monkeypatch.setattr(mod, "_flows", fake)
    assert not compute_reliable_overlap_flow(a,b,mask).confidence.any()


def test_flat_exposure_change_has_no_texture_support():
    a = np.full((70,90,3), 70, np.uint8)
    e = compute_reliable_overlap_flow(a, a+27, a[:,:,0])
    assert not e.confidence.any()


def test_mask_hole_and_entire_rim_pinned_bytewise():
    a,b,mask = shifted(8,0)
    mask[:, :14] = mask[80:96, 66:90] = 0
    r = local_flow_align(a,b,mask)
    inner = cv2.erode(mask, np.ones((3,3),np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    assert r.accepted and not r.warp_b[inner == 0].any()
    assert np.array_equal(r.image_b[inner == 0], b[inner == 0])


def test_two_cameras_share_symmetric_correction():
    a,b,mask = shifted(0,12)
    r = local_flow_align(a,b,mask,symmetric=True)
    assert r.accepted and np.max(abs(r.warp_a)) > 4
    assert np.allclose(r.warp_a, -r.warp_b, atol=.02)
    assert r.diagnostics["folded_pixels"] == 0


def test_adversarial_fold_and_nonfinite_outliers():
    # Discontinuous contraction would reverse the x-axis without a guard.
    mask = np.ones((75,100), np.uint8)
    raw = np.zeros(mask.shape+(2,), np.float32)
    raw[:,:50,0], raw[:,50:,0] = 24, -24
    raw[5,5] = (np.nan,np.inf)
    w = build_fold_free_elastic_warp(raw,mask,mask,smooth_sigma=1.,max_shift_px=24.)
    assert (w.local_guard_passes > 0 or 0 < w.damping < 1) and np.isfinite(w.warp_b).all()
    # Independent discrete-cell horizontal stretch (uy is identically zero).
    assert np.min(1+np.diff(w.warp_b[...,0], axis=1)) >= .25-1e-6
    assert w.min_detJ >= .25 and w.folded_pixels == 0


@pytest.mark.parametrize("size", [0, 1, 3])
def test_empty_or_too_small_overlap_noop(size):
    a,b,mask = shifted(0,8)
    mask[:] = 0
    mask[:size,:size] = 1
    r = local_flow_align(a,b,mask)
    assert not r.accepted and not r.warp_b.any() and np.array_equal(b,r.image_b)


def test_reject_malformed_mask():
    a,b,mask = shifted(0,8)
    with pytest.raises(ValueError):
        local_flow_align(a,b,mask[:-1])


def test_defaults_agree_and_accept_only_booleans():
    config = Path(__file__).resolve().parents[1]/"configs/default.yaml"
    assert load_config()["local_flow_align"] is load_config(config)["local_flow_align"] is False
    with pytest.raises(ValueError,match="local_flow_align"):
        load_config(overrides={"local_flow_align":"false"})


def test_pipeline_opt_in_runs_before_cut_and_prepared_does_not_snap_again(monkeypatch):
    from xiyuan_mvp import clear_fusion
    from xiyuan_mvp.types import RegistrationResult
    a,b,mask = shifted(0,9)
    ma,mb = mask*255,mask*255
    ma[:,-4:], mb[:,:4] = 0,0
    reg = RegistrationResult(a,b,a,b,ma,mb,ma&mb,np.eye(3),np.eye(3),a)
    monkeypatch.setattr("xiyuan_mvp.pipeline.register_images",lambda *a, **kw: reg)
    original_cut = clear_fusion.fuse_optimal
    seen = []
    def cut(r,*args,**kwargs):
        seen.append(r.canvas_b.copy())
        assert r.metrics["local_flow_audit"]["accepted"]
        return original_cut(r,*args,**kwargs)
    monkeypatch.setattr(clear_fusion, "fuse_optimal", cut)
    pipe = StitchPipeline(load_config(overrides={"local_flow_align":True}))
    result = pipe.run(a,b)
    assert len(seen)==1 and not np.array_equal(seen[0], b)
    assert result.metrics["local_flow_enabled"] and result.seam_mask is not None
    reused = pipe.run(a,b,prepared=result)
    assert np.array_equal(reused.final_image,result.final_image) and len(seen)==1
    with pytest.raises(StitchError, match="局部光流"):
        StitchPipeline().run(a,b,prepared=result)
    with pytest.raises(StitchError, match="局部光流"):
        pipe.run(a,b,prepared=replace(result,metrics={"local_flow_enabled":False}))


def test_hard_corridor_flat_refuses_and_anchor_unchanged():
    from xiyuan_mvp.hard_seam_snap import snap_seam_corridor
    a = np.full((96,160,3),88,np.uint8)
    r = snap_seam_corridor(a,80)
    assert not r.diagnostics["accepted"] and np.array_equal(r.image_bgr, a)
