"""Seam-constrained exposure fusion of registered, display-referred BGR views.

An 8-bit exposure stack cannot recover radiance clipped in *both* views. Its
useful signal is complementary detail. Estimate camera response from paired,
unclipped samples, but measure exposure quality on the original sensor codes.
No image intensity (including zero) is used as a validity mask.
"""
from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from .multiband import multiband_blend
from .optimal_seam import registered_ownership


def _image(im):
    if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3 or min(im.shape[:2]) < 1:
        raise ValueError("expected a nonempty uint8 BGR image")


def _pair(a, b, *masks):
    _image(a)
    _image(b)
    if a.shape != b.shape or any(m.shape != a.shape[:2] for m in masks):
        raise ValueError("images and single-channel masks must share a canvas")


def _tiles(h, w, halo):
    """Yield expanded patch, its interior, and the matching output slice."""
    for y in range(0, h, 512):
        for x in range(0, w, 512):
            t, l = max(0, y-halo), max(0, x-halo)
            d, r = min(h, y+512), min(w, x+512)
            yield (np.s_[t:min(h,d+halo), l:min(w,r+halo)],
                   np.s_[y-t:d-t, x-l:r-l], np.s_[y:d, x:r])


def _decode(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def _encode(x):
    return 255 * np.where(x <= .0031308, 12.92*x, 1.055 * x**(1/2.4) - .055)


def _response_lut(gain, pedestal):
    """Linear gain + bounded black-level compensation, with a soft shoulder."""
    code = np.arange(256, dtype=np.float64)[:, None]
    lin = _decode(code / 255)
    # Do not manufacture shadow detail by applying a fitted offset to dead
    # black. Keep a near-unit toe for a darkened view (avoid crushing it).
    lin = (lin+pedestal*_ramp(code/20)) * gain
    v = _encode(lin)
    toe = 1-_ramp((code-8)/30)
    v += toe*np.maximum(code-v, 0)
    for c in range(3):
        white = v[-1, c]
        if white > 255.01:
            knee = 216.
            z = np.maximum(v[:, c]-knee, 0)
            v[:, c] = np.minimum(v[:, c], knee) + z/(1+z*(1/(255-knee)-1/(white-knee)))
        # A darkened exposure may naturally map sensor white to mid-grey.
        # Pulling individual channels back to 255 here would amplify chroma
        # noise in clipped highlights. Donor decisions use the raw codes.
    # Quantized HDR toes can flatten, but must never reverse shadow ordering.
    v = np.maximum.accumulate(v, axis=0)
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)[:, None, :]


def _fit_cameras(u, v):
    """Robust diagonal gain and, only when supported, sensor black offsets."""
    lr = np.log(v/u)
    log_gain = np.median(lr, axis=0)
    pa, pb = np.zeros(3), np.zeros(3)
    for c in range(3):
        # Binned medians yield robust, symmetric radiometric knots, avoiding
        # least-squares bias from foliage/parallax and quantized dark codes.
        rank = np.argsort(np.log(u[:,c])+np.log(v[:,c]))
        if len(rank) < 96:
            continue
        buckets = np.array_split(rank, 9)
        x = np.array([np.median(u[g,c]) for g in buckets])
        y = np.array([np.median(v[g,c]) for g in buckets])
        if min(x[-2]-x[1], y[-2]-y[1]) < .012:
            continue
        slopes = [(y[j]-y[i])/(x[j]-x[i]) for i in range(7) for j in range(i+2,9)
                  if x[j]-x[i] > .004 and y[j] > y[i]]
        if not slopes:
            continue
        scale = np.median(slopes)
        offset = np.median(v[:,c]-scale*u[:,c])
        # k<0 is consistent with a pedestal subtracted in B; vice versa for
        # A. Accept only a small offset with a better relative-residual fit.
        oa, ob = max(offset/scale, 0), max(-offset, 0)
        if max(oa,ob) > .022:
            continue
        err1 = np.median(np.abs(lr[:,c]-log_gain[c]))
        err2 = np.median(np.abs(np.log((v[:,c]+ob)/(u[:,c]+oa))-np.log(scale)))
        if err2 < .70*err1:
            log_gain[c], pa[c], pb[c] = np.log(scale), oa, ob
    neutral = np.median(log_gain)
    shift = np.clip(neutral, -2.9, 2.9) + np.clip(log_gain-neutral, -1.25, 1.25)
    g = np.exp(np.clip(shift*.5, -1.66, 1.66))
    return _response_lut(g, pa), _response_lut(1/g, pb)


def _local_balance(a, b, ra, rb, ok, rect, step):
    """Fit only very low spatial frequencies of the residual illuminant.

    Use median DN residuals in coarse cells of reliable paired pixels, then
    smooth with sample-mass normalization. Extend the field to single-camera
    support by replicating its boundary, not by abruptly turning it off.
    """
    x, y, w, h = rect
    nx = min(ok.shape[1], 16, max(1, round(w/72)))
    ny = min(ok.shape[0], 16, max(1, round(h/72)))
    field = np.zeros((ny,nx,3),np.float32)
    mass = np.zeros((ny,nx),np.float32)
    sample_a = a[y:y+h:step,x:x+w:step]
    sample_b = b[y:y+h:step,x:x+w:step]
    residual = sample_b.astype(np.float32)-sample_a
    for j, yy in enumerate(np.array_split(np.arange(ok.shape[0]), ny)):
        for i, xx in enumerate(np.array_split(np.arange(ok.shape[1]), nx)):
            cell = np.s_[yy[0]:yy[-1]+1, xx[0]:xx[-1]+1]
            use = ok[cell]
            if use.sum() < max(16, .04*use.size):
                continue
            samples = residual[cell][use]
            d = np.median(samples,axis=0)
            spread = np.median(abs(samples-d),axis=0).mean()
            # Guard against registering an unrelated object as illumination.
            mass[j,i] = min(1., use.mean()/.35)/(1+(spread/12)**2)
            field[j,i] = mass[j,i]*d
    if not mass.any():
        return a,b
    for _ in range(2):
        mass = cv2.GaussianBlur(mass,(3,3),.7)
        field = cv2.GaussianBlur(field,(3,3),.7)
    field /= np.maximum(mass,.02)[...,None]
    field = np.clip(.5*field, -45,45)
    if abs(field).max() < 1:
        return a,b
    for _, _, sl in _tiles(*a.shape[:2], 0):
        iy, ix = sl
        yy, xx = np.mgrid[iy,ix].astype(np.float32)
        # Grid samples live at cell centres. Replication smoothly carries a
        # measured color correction into exclusive support.
        dx = cv2.remap(field,(xx-x+.5)*(nx/w)-.5,(yy-y+.5)*(ny/h)-.5,
                       cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        for im, raw, sign in ((a,ra,1), (b,rb,-1)):
            patch = im[sl]
            # Smoothly anchor black; never turn missing black canvas into color.
            k = _ramp(cv2.cvtColor(raw[sl],cv2.COLOR_BGR2GRAY).astype(np.float32)/28)
            patch[:] = np.clip(np.rint(patch + sign*k[...,None]*dx),0,255).astype(np.uint8)
    return a,b


def align_white_balance_lab(warped_a, warped_b, overlap_mask):
    """Return two uint8 views mapped symmetrically to a common white/exposure.

    Paired median regression in linear sRGB estimates camera responses; each
    moves halfway in log light, rather than simply inheriting one cast. All
    three channels of *both* pixels must lie in [8,248] to estimate either
    the global response or its smooth residual. No input is modified.
    """
    a, b = warped_a, warped_b
    _pair(a,b,overlap_mask)
    rect = cv2.boundingRect((overlap_mask > 0).view(np.uint8))
    x,y,w,h = rect
    if not w:
        return a.copy(), b.copy()
    step = max(1, int(np.ceil(np.sqrt(w*h/65536))))
    roi = np.s_[y:y+h:step, x:x+w:step]
    u,v = a[roi], b[roi]
    ok = (overlap_mask[roi]>0) & (u.min(2)>=8) & (v.min(2)>=8) & (u.max(2)<=248) & (v.max(2)<=248)
    if np.count_nonzero(ok) < 16:
        return a.copy(), b.copy()
    la,lb = _fit_cameras(_decode(u[ok].astype(float)/255), _decode(v[ok].astype(float)/255))
    return _local_balance(cv2.LUT(a,la), cv2.LUT(b,lb), a,b,ok,rect,step)

def _ramp(value):
    t = np.clip(value, 0, 1)
    return t*t*(3-2*t)


def _quality(im):
    """Mertens contrast × saturation × well-exposedness; soft clipping risk."""
    y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hi, lo = im.max(2).astype(np.float32), im.min(2).astype(np.float32)
    contrast = cv2.blur(np.abs(cv2.Laplacian(y, cv2.CV_32F)), (3,3))
    sat = (hi-lo)/255
    well = np.exp(-.5*((y-128)/60)**2)
    risk = np.maximum(_ramp((45-y)/37), _ramp((y-208)/40))
    # A single clipped channel can also destroy cloud or coloured facade
    # texture. Do not mistake purely saturated dark colours for dead whites.
    risk = np.maximum(risk, .91*_ramp((hi-234)/18)*_ramp((y-85)/100))
    quality = well*(1+.11*np.minimum(contrast, 48))**.4*(1+.5*sat)*(1-.985*risk)
    return y, risk, quality


def _motion_guard(a, b, shared):
    """Reject discordant *structured* patches, not brightness/contrast changes."""
    avg = lambda v: cv2.blur(v, (9,9))
    u, v = avg(a), avg(b)
    va = np.maximum(0, avg(a*a)-u*u)
    vb = np.maximum(0, avg(b*b)-v*v)
    cov = avg(a*b)-u*v
    discord = (va > 36) & (vb > 36) & (cov < .42*np.sqrt(va*vb))
    # Invalid padding cannot be a displaced edge. Both structure estimates
    # need a full window of real support before they veto a source switch.
    full = cv2.erode(shared.view(np.uint8), np.ones((9,9), np.uint8)) > 0
    return cv2.dilate((discord & full).view(np.uint8), np.ones((9,9), np.uint8)) > 0


def _translated_clips(a,b,shared):
    """Veto compact matching silhouettes displaced on a clipped background.

    Local NCC is undefined inside a blown sky or black wall. Look for the
    *same-kind* clipping residual in both directions, with similar component
    size, shape and donor brightness, within a small displacement. Opposite
    clipping (the normal bracketed case) cannot generate such a match.
    """
    h,w = shared.shape
    sc = min(1., 700/max(h,w))
    size = (max(1,round(w*sc)),max(1,round(h*sc)))
    def decimate(im):
        return cv2.resize(im,size,interpolation=cv2.INTER_NEAREST_EXACT)
    ya,yb = (cv2.cvtColor(decimate(im),cv2.COLOR_BGR2GRAY) for im in (a,b))
    valid = decimate(shared.view(np.uint8)) != 0
    veto = np.zeros(valid.shape,np.uint8)
    for ca,cb,da,db in ((ya>=245,yb>=245,ya<224,yb<224),(ya<=10,yb<=10,ya>32,yb>32)):
        views = []
        for binary,donor in ((ca & db & valid,yb),(cb & da & valid,ya)):
            _,labels,stats,_ = cv2.connectedComponentsWithStats(binary.view(np.uint8), connectivity=8)
            ids = np.flatnonzero((stats[:,4]>=7) & (stats[:,4]<=.16*valid.size) &
                                 (stats[:,2]>=2) & (stats[:,3]>=2))
            ids = ids[ids!=0]
            # Tiny disconnected specular points are not reliable silhouettes.
            ids = ids[np.argsort(stats[ids,4])[-256:]]
            means = np.bincount(labels.ravel(),weights=donor.ravel(),minlength=len(stats))/np.maximum(stats[:,4],1)
            views.append((stats[ids],means[ids]))
        (sa,ca_mean),(sb,cb_mean) = views
        for (x,y,ww,hh,area),code in zip(sa,ca_mean):
            if not len(sb):
                break
            candidates = ((sb[:,4]>=.70*area) & (sb[:,4]<=1.43*area) &
                          (abs(sb[:,2]-ww)<=max(2,.25*ww)) & (abs(sb[:,3]-hh)<=max(2,.25*hh)) &
                          (abs(cb_mean-code)<16) & (abs(sb[:,0]-x)<max(24, min(100,2.8*max(ww,hh)))) &
                          (abs(sb[:,1]-y)<max(20,min(85,2.5*max(ww,hh)))))
            for xx,yy,vw,vh,_ in sb[candidates]:
                cv2.rectangle(veto,(min(x,xx)-1,min(y,yy)-1),
                              (max(x+ww,xx+vw),max(y+hh,yy+vh)),1,-1)
    return cv2.resize(veto,(w,h),interpolation=cv2.INTER_NEAREST_EXACT).view(bool)


def _edge_radiometry(out, a, b, ma, mb):
    """Roll the recovered *base band* toward the surviving camera at its edge.

    Invalid samples never enter the Gaussian. Co-located fine texture remains
    single-owned throughout the transition, except in a two-pixel endpoint
    where the unavailable view must disappear completely.
    """
    shared = ma & mb
    if not np.any(shared):
        return
    width = float(np.clip(.07*min(ma.shape), 10, 66))
    anchors = []
    for exclusive, src in ((ma & ~mb,a),(mb & ~ma,b)):
        if exclusive.any():
            dist = cv2.distanceTransform((~exclusive).view(np.uint8),cv2.DIST_L2,3)
            anchors.append((dist,src))
    if not anchors:
        return
    # All tiles and both anchors read the same immutable reconstructed
    # pyramid. Otherwise a later tile would filter an already corrected halo.
    base = out.copy()
    for roi, inside, dest in _tiles(*ma.shape, 12):
        valid = shared[dest]
        active = [(dist[dest],src) for dist,src in anchors if np.any((dist[dest]<width) & valid)]
        if not active:
            continue
        mass = shared[roi].astype(np.float32)
        blur = lambda v: cv2.GaussianBlur(v, (23,23), 3.5)
        support = np.maximum(blur(mass)[...,None],1e-6)
        weights = [((1-_ramp(d/width))*valid)[...,None] for d,src in active]
        if len(active) == 2:
            # A narrow overlap can be close to *both* exclusive supports.
            # Make the nearer anchor dominate and keep their sum at most one.
            d1, d2 = (item[0] for item in active)
            weights[0] *= np.minimum(1,d2/np.maximum(d1,1e-6))[...,None]
            weights[1] *= np.minimum(1,d1/np.maximum(d2,1e-6))[...,None]
        denom = np.maximum(sum(weights),1)
        adjustment = np.zeros_like(base[dest],dtype=np.float32)
        for (d,src), k in zip(active,weights):
            delta = (src[roi].astype(np.float32)-base[roi])*mass[...,None]
            low = blur(delta)/support
            full = (1-_ramp(d/3.5))[...,None]
            adjustment += (k/denom)*(full*delta[inside]+(1-full)*low[inside])
        mixed = np.rint(base[dest]+adjustment)
        mixed = np.clip(mixed,np.minimum(a[dest],b[dest]),np.maximum(a[dest],b[dest]))
        cv2.copyTo(mixed.astype(np.uint8),valid.view(np.uint8),out[dest])

def _seam_vote(weight):
    if not np.issubdtype(weight.dtype, np.number) and weight.dtype != np.bool_:
        raise ValueError("expected numeric seam ownership")
    if not np.isfinite(weight).all() or weight.min() < 0:
        raise ValueError("expected finite nonnegative seam ownership")
    top = weight.max()
    if top <= 1:
        return weight >= .5
    if weight.dtype == np.uint8:
        return weight >= 128
    raise ValueError("expected seam weights in [0,1] or a uint8 mask")


def fuse_exposure_mertens_overlap(warped_a, warped_b, mask_a, mask_b, seam_weight_a,
                                  *, exposure_sources=None, levels=5, return_owner=False, protected_mask=None,
                                  tiled=False):
    """Exposure fusion with a geometric ownership prior and no fine-band mix.

    Supply aligned views as the first two arguments and their *unmodified*
    views as exposure_sources when chaining after white balance. Without the
    optional pair, quality and output are both taken from the given views.
    Only complementary shoulder/toe areas can override the geometric seam.
    The Mertens vote is hard at fine scale, softened across Laplacian bands;
    patches with competing structures retain the geometric owner's texture.
    Exclusive pixels are copied exactly; the exterior is always black.
    For an N-frame sequence, return_owner also returns the fine-detail vote
    for A in the shared support, so the next join can evaluate real raw codes.
    """
    a, b = warped_a, warped_b
    _pair(a, b, mask_a, mask_b, seam_weight_a)
    raw_a, raw_b = (a, b) if exposure_sources is None else exposure_sources
    _pair(raw_a, raw_b, mask_a)
    shared = (mask_a > 0) & (mask_b > 0)
    if protected_mask is not None and protected_mask.shape != shared.shape:
        raise ValueError("protected_mask must match the native canvas")
    owner = _seam_vote(seam_weight_a)
    clipped_motion = _translated_clips(raw_a,raw_b,shared) if shared.any() else shared
    # Confidence anchors the reconstruction when a neighbouring saturated
    # plateau would otherwise bleed through the coarsest pyramid bands.
    recovery = np.zeros(shared.shape, np.uint8)
    for roi, inside, dest in _tiles(*shared.shape, 10):
        if not shared[dest].any():
            continue
        ra, rb = raw_a[roi], raw_b[roi]
        valid = shared[roi]
        # Remove arbitrary canvas padding *before* spatial quality filters.
        ra = cv2.copyTo(ra, valid.view(np.uint8))
        rb = cv2.copyTo(rb, valid.view(np.uint8))
        ya, risk_a, qa = _quality(ra)
        yb, risk_b, qb = _quality(rb)
        preference = (qa-qb) / np.maximum(qa+qb, 1e-6)
        gap = np.maximum(np.abs(ya-yb), .7*np.max(cv2.absdiff(ra, rb), axis=2))
        certainty = np.maximum(np.where(preference >= 0, risk_b, risk_a)
                               - .45*np.where(preference >= 0, risk_a, risk_b), 0)
        shadow_gap = _ramp((15-np.minimum(ya,yb))/8)*_ramp((np.abs(ya-yb)-2)/9)
        certainty *= np.maximum(_ramp((gap-12)/38), shadow_gap)*_ramp(np.abs(preference)/.58)
        if not (certainty[inside] > .30).any():
            continue
        certainty[_motion_guard(ya, yb, valid) | clipped_motion[roi] | ~valid] = 0
        if protected_mask is not None:
            certainty[protected_mask[roi] != 0] = 0
        certainty = certainty[inside]
        prefer_a = preference[inside] > 0
        adopt = certainty > .30
        owner[dest] = np.where(adopt, prefer_a, owner[dest])
        recovery[dest] = np.rint(255 * _ramp((certainty-.30)/.63)).astype(np.uint8)

    blend = multiband_blend
    if tiled:
        from .perf_engine import tiled_multiband_blend as blend
    out = blend(a, b, mask_a, mask_b, owner, levels=levels)
    for _, _, dest in _tiles(*shared.shape, 0):
        valid = shared[dest]
        if not valid.any():
            continue
        u, v = a[dest], b[dest]
        result = out[dest]
        k = recovery[dest]
        if k.any():
            donor = np.where(owner[dest][..., None], u, v)
            k = (k.astype(np.float32)/255)[...,None]
            result[:] = np.rint(result*(1-k) + donor*k).astype(np.uint8)
        # A multiscale correction of very different exposures can ring
        # outside *both* observations. Never invent new extrema.
        bounded = np.clip(result, np.minimum(u,v), np.maximum(u,v))
        cv2.copyTo(bounded, valid.view(np.uint8), result)
    _edge_radiometry(out, a, b, mask_a > 0, mask_b > 0)
    return (out, owner) if return_owner else out


def _guided_luma(y, mass, radius, eps):
    kernel = (2*radius+1,)*2
    mean = lambda v: cv2.boxFilter(v, -1, kernel, normalize=True)
    support = np.maximum(mean(mass), 1e-6)
    mu = mean(y*mass)/support
    var = np.maximum(mean(y*y*mass)/support-mu*mu, 0)
    slope = var/(var+eps)
    return (mean(slope*mass)*y + mean(mu*(1-slope)*mass))/support


def apply_local_tone_harmony(pano_bgr, valid_mask, strength=.35):
    """Gently restore local luma detail at two edge-aware guided-filter scales.

    All moments are support-normalized, including the second guided pass.
    A 3x3 envelope and channel headroom bound the additive luma change: flat
    fields, hard steps and clipped constants are not turned into fake texture.
    """
    _image(pano_bgr)
    if valid_mask.shape != pano_bgr.shape[:2] or not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("expected matching validity mask and strength in [0,1]")
    valid = (valid_mask > 0).view(np.uint8)
    out = cv2.copyTo(pano_bgr, valid)
    if not strength:
        return out
    kernel = np.ones((3,3), np.uint8)
    for roi, inside, dest in _tiles(*valid.shape, 36):
        if not np.any(valid[dest]):
            continue
        src = pano_bgr[roi]
        mass = valid[roi].astype(np.float32)
        y = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
        detail = .6*(y-_guided_luma(y, mass, 5, 64)) + .4*(y-_guided_luma(y, mass, 18, 144))
        low = cv2.erode(np.where(mass > 0, y, 255), kernel)
        high = cv2.dilate(np.where(mass > 0, y, 0), kernel)
        detail *= np.where(detail < 0, _ramp((y-8)/28), _ramp((248-y)/28))
        delta = np.clip(strength*detail, np.maximum(low-y, -5), np.minimum(high-y, 5))
        # Same increment in B,G,R (no chromatic shift); reject channel clipping.
        delta = np.clip(delta, -src.min(2).astype(np.float32), 255.-src.max(2))
        dx = np.rint(delta[inside]).astype(np.int16)[...,None]
        enhanced = (pano_bgr[dest].astype(np.int16)+dx).astype(np.uint8)
        cv2.copyTo(enhanced, valid[dest], out[dest])
    return out


def fuse_hdr_pair(registration, config, *, motion_mask=None, perf=None):
    """Fuse after geometry, preserving the layered/moving-object ownership cut."""
    start = perf_counter()
    a, b = registration.canvas_a, registration.canvas_b
    ma, mb = registration.mask_a, registration.mask_b
    perf = perf or {}
    audit = {}
    owner, seam, protected = registered_ownership(registration, motion_mask=motion_mask,
        fast=perf.get("fast_hierarchical_seam", False), audit=audit if any(perf.values()) else None)
    cut_seconds = perf_counter()-start
    aa, bb = align_white_balance_lab(a, b, (ma > 0) & (mb > 0))
    levels = config.get("multiband_levels", 5)
    tiled = perf.get("tiled_multiband", False)
    image, photo_a = fuse_exposure_mertens_overlap(aa, bb, ma, mb, owner, exposure_sources=(a,b),
                          levels=levels, protected_mask=protected, tiled=tiled, return_owner=True)
    image = apply_local_tone_harmony(image, (ma > 0) | (mb > 0))
    if any(perf.values()):
        audit["blend_backend"] = "tiled_multiband" if tiled else "multiband"
    if perf.get("detail_enhance_warped"):
        from .seam_detail_enhancer import enhance_warped_overlap_detail
        # Exposure recovery can change the fine-band donor within overlap.
        # Lock the actual A-owned pixels, not the pre-HDR geometric vote.
        owner_a = (ma != 0) & ((mb == 0) | photo_a)
        image, audit["detail"] = enhance_warped_overlap_detail(
            image, owner_a, (mb != 0) & ~owner_a, (ma != 0) & (mb != 0), return_info=True)
    return image, 255*seam.view(np.uint8), {
        "fusion_method": "hdr_exposure_fusion", "algorithm_revision": "hdr-overlap-v1",
        "bands": levels, "seam_seconds": cut_seconds, "fusion_seconds": perf_counter()-start, **audit,
    }
