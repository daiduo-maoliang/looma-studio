"""Order 7: image-space regressions independent of the real evaluation scenes."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from xiyuan_mvp.config import load_config
from xiyuan_mvp.errors import CancelledError, RegistrationError, StitchError
from xiyuan_mvp.multi_geometry import build_geometry
from xiyuan_mvp.multi_stitch import _safe_crop, stitch_many


EXPOSURES = np.array([.75, 1., 1.25, .9])
STEP, WIDTH, HEIGHT = 202, 390, 208
SHUFFLE = [2,0,3,1]


def _sequence():
    rng = np.random.default_rng(14)
    w = 3*STEP+WIDTH
    fine = rng.integers(40,175,(HEIGHT,w),np.uint8)
    coarse = cv2.resize(rng.integers(35,196,(35,155),np.uint8),(w,HEIGHT),interpolation=cv2.INTER_CUBIC)
    world = cv2.cvtColor(cv2.addWeighted(fine,.37,coarse,.63,0),cv2.COLOR_GRAY2BGR)
    # A true black feature, not absent data.
    world[14:28,40:79] = 0
    images = []
    for i,f in enumerate(EXPOSURES):
        im = world[:,STEP*i:STEP*i+WIDTH].copy()
        for seam in range(3):
            if i not in (seam,seam+1):
                continue
            mid = STEP*(seam+1)+(WIDTH-STEP)//2
            x = mid-STEP*i+(-12 if i==seam else 12)
            cv2.rectangle(im,(x-21,66),(x+21,139),(40,40,184),-1)
        images.append(np.rint(im*f).astype(np.uint8))
    return images


@pytest.fixture(scope="module")
def runs():
    images = _sequence()
    return (stitch_many(images,measure_quality=True),
            stitch_many([images[i] for i in SHUFFLE],measure_quality=True))


def test_mst_center_and_shuffled_pixel_reproducibility(runs):
    normal,shuffled = runs
    a,b = normal.metrics,shuffled.metrics
    assert a["sequence_order"] == list(range(4))
    assert [SHUFFLE[k] for k in b["sequence_order"]] == list(range(4))
    tree = lambda edges, order: {tuple(sorted((order[i],order[j]))) for i,j,_ in edges}
    assert tree(a["sequence_tree_edges"],range(4)) == tree(b["sequence_tree_edges"],SHUFFLE) == {(0,1),(1,2),(2,3)}
    assert a["sequence_center"] in (1,2)
    assert SHUFFLE[b["sequence_center"]] == a["sequence_center"]
    assert a["sequence_projection"] == "planar"
    np.testing.assert_array_equal(normal.seam_mask,shuffled.seam_mask)
    np.testing.assert_allclose(normal.final_image,shuffled.final_image,atol=1)


def test_global_gains_and_uncompensated_baseline(runs):
    a = runs[0]
    gains = np.asarray(a.metrics["sequence_gains"])
    assert gains.shape==(4,3)
    corrected = gains*EXPOSURES[:,None]
    assert np.ptp(corrected,axis=0).max()<.025
    assert np.max(abs(gains.mean(0)-1))<.01
    assert a.metrics["exposure_overlap_pairs"]==3
    assert a.metrics["exposure_dn_before"]>10
    assert a.metrics["exposure_dn_after"]<1.5
    np.testing.assert_array_equal(a.traditional_image[:,:100],a.source_images[0][:,:100])
    assert a.traditional_image.shape == a.final_image.shape


def test_motion_edges_all_seams_and_valid_black_content(runs):
    a = runs[0]
    assert a.final_image.shape == (HEIGHT,3*STEP+WIDTH,3)
    assert np.all(a.final_image[17:24,43:75]==0)
    true_black = np.zeros(a.final_image.shape[:2],bool)
    true_black[14:28,40:79] = True
    assert a.final_image[~true_black].min()>12  # includes top/bottom/panorama ends
    assert np.all(a.seam_mask[a.repair_region==0]==0)
    assert set(np.unique(a.seam_mask))=={0,255}
    assert a.mask.binary_mask.sum()>a.seam_mask.sum()
    assert a.metrics["ghost_sample_count"]>500
    assert a.metrics["ghost_gradient_after"]<a.metrics["ghost_gradient_before"]
    for k in range(3):
        lo = STEP*(k+1)
        hi = lo+WIDTH-STEP
        assert np.any(a.seam_mask[:,lo:hi])
        # Exactly one solid moving block; feather leaves two translucent lobes.
        def lobe_counts(im):
            area = im[77:130,lo:hi].astype(float)
            r,g = area[...,2],area[...,1]
            chroma = (r-g)/np.maximum(r+g,1)
            return np.mean(((chroma>.09)&(chroma<.48)).sum(axis=1)), np.mean((chroma>.48).sum(axis=1))
        blur,opaque = lobe_counts(a.final_image)
        feather_blur,_ = lobe_counts(a.traditional_image)
        assert blur<feather_blur*.35 and 36<opaque<50


def test_global_all_pairs_channel_gains_not_just_adjacent():
    from xiyuan_mvp.multi_photometry import Patch, exposure_gains
    rng = np.random.default_rng(97)
    scene = rng.integers(30,165,(97,288,3),np.uint8)
    factors = np.array([[.75,.95,1.2],[1.2,.88,1.05],[1.,1.,1.],[1.3,1.1,.87]])
    patches = [Patch(i*25,0,np.rint(scene[:,i*25:i*25+200]*f).astype(np.uint8),
                     np.full((97,200),255,np.uint8)) for i,f in enumerate(factors)]
    gains, m = exposure_gains(patches)
    assert m["exposure_overlap_pairs"] == 6
    assert np.ptp(gains*factors,axis=0).max()<.012
    assert m["exposure_dn_after"]<.3


def test_safe_crop_never_ignores_one_pixel_void():
    support = np.full((997,1373),255,np.uint8)
    support[21,69] = 0
    support[-51:,:7] = 0
    l,t,r,b = _safe_crop(support)
    assert support[t:b,l:r].min()>0 and (b-t)*(r-l)>.95*support.size


def test_explicit_cylinder_and_canvas_budget():
    images = _sequence()
    g = build_geometry(images,projection="cylindrical",max_canvas_side=475,max_canvas_pixels=50_000)
    w,h = g.size
    assert g.projection == "cylindrical" and w*h<=50_000 and max(w,h)<=475
    for i,im in enumerate(images):
        x,y,photo,mask = g.warp(i,im)
        assert photo.shape[:2] == mask.shape and mask.any()
        assert 0<=x<x+photo.shape[1]<=w and 0<=y<y+photo.shape[0]<=h


def test_bad_series_fail_cleanly():
    blank = np.zeros((80,96,3),np.uint8)
    with pytest.raises(StitchError,match="3"):
        stitch_many([blank]*9)
    with pytest.raises(RegistrationError,match="不连通"):
        stitch_many([blank]*4)
    with pytest.raises(CancelledError):
        stitch_many([blank]*4,cancelled=lambda:True)
    with pytest.raises(StitchError,match="8 位"):
        stitch_many([blank.astype(float)]*4)


def test_eight_frame_cylinder_recovers_200_degree_sweep_across_planar_pole():
    # Sample a single textured cylinder through eight virtual pinhole cameras.
    # No pre-computed matches/H's: exercise the real matcher through raster warp.
    w, h, f = 400, 250, 340.
    world = np.random.default_rng(5).integers(0,256,(450,2600,3),dtype=np.uint8)
    x,y = np.meshgrid(np.arange(w,dtype='f')-(w-1)/2, np.arange(h,dtype='f')-(h-1)/2)
    v = world.shape[0]/2 + 390*y/np.hypot(x,f)
    images = []
    for yaw in np.linspace(-100.,100.,8):
        theta = np.deg2rad(yaw) + np.arctan2(x,f)
        u = ((theta+np.pi)*world.shape[1]/(2*np.pi)).astype('f')
        images.append(cv2.remap(world,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP))
    perm = np.random.default_rng(107).permutation(8)
    geo = build_geometry([images[i] for i in perm])
    assert list(perm[geo.order]) == list(range(8))
    assert geo.projection == 'cylindrical' and abs(geo.focal-f) < .08*f
    width,height = geo.size
    assert 1450 < width < 1700 and height < 290
    support = np.zeros((height,width), np.uint8)
    for i,frame in enumerate(perm):
        l,t,_,mask = geo.warp(i,images[frame])
        roi = support[t:t+mask.shape[0],l:l+mask.shape[1]]
        cv2.bitwise_or(roi,mask,dst=roi)
    l,t,r,b = _safe_crop(support)
    assert r-l > 1400 and b-t > .84*h and support[t:b,l:r].all()


def test_shared_highlight_shoulder_keeps_bright_cloud_gradation():
    from xiyuan_mvp.multi_photometry import Patch, exposure_gains
    rng = np.random.default_rng(44)
    scene = rng.integers(60,160,(96,440,3),np.uint8)
    patches = []
    for i,(x,f) in enumerate(((0,.63),(100,1.),(200,1.))):
        im = np.rint(scene[:,x:x+240]*f).astype(np.uint8)
        if i==0:  # Bright clouds exist in this camera's exclusive sky.
            im[:,:64] = np.arange(192,256,dtype=np.uint8)[None,:,None]
        patches.append(Patch(x,0,im,np.full((96,240),255,np.uint8)))
    gains,m,luts = exposure_gains(patches,return_luts=True)
    assert gains[0].min()>1.27 and m["sequence_highlight_peak"]>300
    # All of 210..250 previously clipped to exactly 255 under hard gain.
    values = luts[0][210:251,0,0].astype(int)
    assert np.all(np.diff(values)>=0) and np.unique(values).size>=12
    assert m["exposure_dn_after"]<1


def test_landscape_near_tie_crop_does_not_letterbox():
    support = np.zeros((200,400),np.uint8)
    support[:,:195] = 1
    support[105:,:] = 1
    a = _safe_crop(support,"area")
    b = _safe_crop(support,"wide")
    area = lambda rc:(rc[2]-rc[0])*(rc[3]-rc[1])
    assert a==(0,0,195,200) and b==(0,105,400,200)
    assert area(b) >= .9*area(a)
    assert _safe_crop(np.ones((160,190),np.uint8),"wide") == (0,0,190,160)


def test_invalid_panorama_budget_and_projection():
    for overrides in ({"projection":"unknown"}, {"crop":"stretch"}, {"max_canvas_side":30000},
                      {"max_canvas_pixels":float("inf")}):
        with pytest.raises(ValueError):
            load_config(overrides={"multi_stitch":overrides})
