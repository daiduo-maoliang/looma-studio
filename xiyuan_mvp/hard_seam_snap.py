"""Micro-registration of vertical hard joins, without a reference image.

A flattened cut may actually contain duplicated scene content: a translating
surface can end on the left and start again on the right. Look for that evidence
with mutually checked 2-D patch matches and refine with optical flow. Without
duplicate content only *tangential* motion is observable, and then only if
both boundary traces support a unique continuation. Never invent a horizontal
correspondence in that case. Two original overlapping observations may instead
be supplied explicitly; they contain more information than a flattened image.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import cv2
import numpy as np

from ._flow_geometry import cell_jacobian
from .multiband import multiband_blend


@dataclass
class HardSeamResult:
    image_bgr: np.ndarray
    flow_a: np.ndarray  # output -> left sample, in common canvas coordinates
    flow_b: np.ndarray  # output -> right sample
    diagnostics: dict


def _gray(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (0, 0), 1.1)


def _find(source, target, x, y, target_origin, radius, hx, hy):
    """Bounded ZNCC; target_origin and (x,y) share the source coordinate frame."""
    h, w = target.shape
    tx = x - target_origin
    x0, x1 = max(0, tx-radius-hx), min(w, tx+radius+hx+1)
    y0, y1 = max(0, y-radius-hy), min(h, y+radius+hy+1)
    if x1-x0 < 2*hx+1 or y1-y0 < 2*hy+1:
        return None
    template = source[y-hy:y+hy+1, x-hx:x+hx+1]
    if template.std() < 2:
        return None
    score = cv2.matchTemplate(target[y0:y1, x0:x1], template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (i, j) = cv2.minMaxLoc(score)
    if best < .57:
        return None
    # A second equally strong match far from the first is not a unique feature.
    score[max(0, j-3):j+4, max(0, i-3):i+4] = -1
    if best - score.max() < .018:
        return None
    return x0+i+hx, y0+j+hy, best


def _patch_tracks(a, b, origin, seam, radius):
    h, aw = a.shape
    hx, hy = 6, min(15, (h-1)//6)
    if min(aw, b.shape[1]) <= 2*hx or hy < 3:
        return []
    # Five non-identical starting columns help distinguish a repeated plank
    # from the same plank; sampling outside the nominal overlap is intentional.
    lo = max(hx, origin-radius+hx, seam-radius)
    hi = min(aw-1-hx, seam+radius)
    if lo > hi:
        return []
    xs = np.unique(np.linspace(lo, hi, 6).round().astype(int))
    tracks = []
    for y in range(hy, h-hy, max(10, hy)):
        for x in xs:
            f = _find(a, b, x, y, origin, radius, hx, hy)
            if f is None:
                continue
            qx, qy, s = f
            dx, dy = qx+origin-x, qy-y
            if np.hypot(dx, dy) > radius+1:
                continue
            r = _find(b, a, qx, qy, -origin, radius, hx, hy)
            if r is None or np.hypot(r[0]-x, r[1]-y) > 2.5:
                continue
            tracks.append((x, y, qx+origin, qy, min(s, r[2])))
    if not tracks:
        return []
    # Subpixel Lucas-Kanade refinement (no coarse pyramid levels: ZNCC has
    # already captured the large motion). Keep the mutual integer observation
    # when LK fails or wants to leave its verified local basin.
    union_w = origin+b.shape[1]
    aa = cv2.copyMakeBorder(a, 0, 0, 0, union_w-aw, cv2.BORDER_REPLICATE)
    bb = cv2.copyMakeBorder(b, 0, 0, origin, 0, cv2.BORDER_REPLICATE)
    pairs = np.asarray(tracks, np.float32)
    p = np.ascontiguousarray(pairs[:, :2].reshape(-1, 1, 2))
    init = np.ascontiguousarray(pairs[:, 2:4].reshape(-1, 1, 2))
    q, ok, _ = cv2.calcOpticalFlowPyrLK(aa, bb, p, init.copy(),
                                         winSize=(13, 17), maxLevel=0,
                                         flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    good = ok.ravel().astype(bool) & (np.linalg.norm(q-init, axis=2).ravel() < 1.5)
    pairs[good, 2:4] = q[good, 0]
    return pairs


def _trace_tracks(a, b, seam, origin, radius):
    """Signed, locally detrended cross-boundary traces: vertical offset only."""
    x = seam-origin
    a = a[:, max(0, seam-3):seam].mean(axis=1, dtype=np.float32)[:, None]
    b = b[:, x:min(b.shape[1], x+3)].mean(axis=1, dtype=np.float32)[:, None]
    tracks = []
    hy = min(24, (len(a)-1)//6)
    if hy < 4:
        return tracks
    for y in range(hy, len(a)-hy, hy):
        f = _find(a, b, 0, y, 0, radius, 0, hy)
        if f is None or f[2] < .72:
            continue
        r = _find(b, a, 0, f[1], 0, radius, 0, hy)
        if r is not None and abs(y-r[1]) < 2:
            tracks.append((seam, y, seam, f[1], min(r[2], f[2])))
    return tracks


def _profile(tracks, h):
    if len(tracks) < 4:
        return None
    t = np.asarray(tracks)
    y = (t[:, 1]+t[:, 3])*.5
    d = t[:, 2:4]-t[:, :2]
    # Local median consensus rejects isolated optical-flow outliers including
    # periodic matches. Unsupported long runs decay to the identity.
    order = np.argsort(y)
    y, d, t = y[order], d[order], t[order]
    starts = np.searchsorted(y, y-56)
    stops = np.searchsorted(y, y+56)
    good = np.zeros(len(t), bool)
    for i, (start, stop) in enumerate(zip(starts, stops)):
        if stop-start >= 3:
            good[i] = np.linalg.norm(d[i]-np.median(d[start:stop], axis=0)) < 6
    if good.sum() < 4 or np.ptp(y[good]) < min(h*.3, 65):
        return None
    y, d, conf = y[good], d[good], t[good, 4]
    # Normalized 1-D convolution, O(height + tracks) storage.
    rows = np.clip(np.rint(y).astype(int), 0, h-1)
    sums = np.zeros((h, 3), np.float32)
    np.add.at(sums, rows, conf[:, None]**4*np.column_stack((d, np.ones(len(d)))))
    smooth = cv2.GaussianBlur(sums, (1, 0), 0, sigmaY=27, borderType=cv2.BORDER_CONSTANT)
    return smooth[:, :2]/np.maximum(smooth[:, 2:], np.float32(.12/(27*np.sqrt(2*np.pi)))), int(good.sum())


def _smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3-2*x)


def _ncc(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.sum(a*b) / denom, -1., 1.)) if denom > 1e-5 else 0.


def _split_fit(tracks, h):
    """Hold complete y stations out of both the fit and its consensus check."""
    tracks = np.asarray(tracks)
    if len(tracks) < 5:
        return None, None
    stations = np.unique(tracks[:, 1])
    held = np.isin(tracks[:, 1], stations[1::4])
    if held.sum() < 2:
        return None, None
    return _profile(tracks[~held], h), tracks[held]


def _structure(gray):
    # Fixed native derivative, not the gradient of the possibly interpolated or
    # blended image. Smoothing/derivatives are never taken across a missing half.
    return cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=.125)


def _initial_fusion(left, right, origin, seam):
    """Unwarped seam-guided multiband baseline; no-op guard restores these bytes."""
    base = np.concatenate((left[:, :seam], right[:, seam-origin:]), axis=1)
    if origin == left.shape[1]:
        return base
    # Native ownership only changes at seam. The pyramid radius (levels=4)
    # fits within the halo. Use an origin on the native 8-pixel pyramid lattice.
    l = max(0, (seam-64)//8*8)
    r = min(base.shape[1], seam+65)
    xx = np.arange(l, r)[None, :]
    va = np.broadcast_to(xx < left.shape[1], (base.shape[0], r-l))
    vb = np.broadcast_to(xx >= origin, va.shape)
    a = np.ascontiguousarray(left[:, np.minimum(xx[0], left.shape[1]-1)])
    b = np.ascontiguousarray(right[:, np.maximum(0, xx[0]-origin)])
    base[:, l:r] = multiband_blend(a, b, va, vb, np.broadcast_to(xx < seam, va.shape), levels=4)
    return base


def _check(image):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or min(image.shape[:2]) < 1 or image.dtype != np.uint8):
        raise ValueError("expected nonempty uint8 BGR image")


def align_hard_seam_halves(left_bgr, right_bgr, seam_x, *, overlap_px=0,
                           max_shift_px=24., corridor_px=None, symmetric=False,
                           anchor_locked=True):
    """Align abutting halves or placed original observations with real overlap.

    For cropped observations, right origin = left_width - overlap_px. seam_x
    is a common canvas x inside this overlap (left_width for an abutting cut).
    Alternatively, pass two whole, equal-size canvases with overlap_px=0;
    only the left/right halves split at seam_x are read. Default locks the
    left geometry. symmetric=True (or anchor_locked=False) shares the motion.
    Only this hard-seam operation permits changes in the specified corridor
    beyond the measured overlap. No pixels outside the corridor are changed.
    """
    _check(left_bgr)
    _check(right_bgr)
    if not isinstance(seam_x, Integral) or not isinstance(overlap_px, Integral):
        raise ValueError("seam_x and overlap_px must be integers")
    if left_bgr.shape[0] != right_bgr.shape[0]:
        raise ValueError("heights must match")
    if (overlap_px == 0 and left_bgr.shape == right_bgr.shape and
            0 < seam_x < left_bgr.shape[1]):
        left_bgr, right_bgr = left_bgr[:, :seam_x], right_bgr[:, seam_x:]
    h, aw = left_bgr.shape[:2]
    bw = right_bgr.shape[1]
    if not 0 <= overlap_px <= min(aw, bw):
        raise ValueError("invalid overlap_px")
    origin = aw-overlap_px
    w = origin+bw
    if not (origin <= seam_x <= aw and 0 < seam_x < w):
        raise ValueError("seam must touch both observations")
    if not np.isfinite(max_shift_px) or not 0 < max_shift_px <= 256:
        raise ValueError("max_shift_px must be finite and in (0,256]")
    if corridor_px is not None and (not isinstance(corridor_px, Integral) or corridor_px < 2):
        raise ValueError("corridor_px must be an integer >=2")
    corridor = int(corridor_px or max(32, np.ceil(4*max_shift_px)))
    half = symmetric or not anchor_locked
    diag = dict(accepted=False, reason="no reliable matches", symmetric=bool(half),
                min_detJ=1., folded_pixels=0, corridor_px=corridor,
                changed_outside_corridor=0, dx_px=0., dy_px=0.,
                overlap_px=int(overlap_px), measured_ncc_before=None,
                measured_ncc_after=None, accepted_tracks=0)
    base = _initial_fusion(left_bgr, right_bgr, origin, seam_x)
    fa = np.zeros((h, w, 2), np.float32)
    fb = np.zeros_like(fa)
    out = HardSeamResult(base.copy(), fa, fb, diag)
    if h < 32 or w < 8:
        diag["reason"] = "too small"
        return out

    radius = int(np.ceil(max_shift_px*(2 if half else 1)))
    # Only materialize sample strips: scratch scales with seam length.
    margin = max(corridor, radius)+radius+8
    l, r = max(0, seam_x-margin), min(w, seam_x+margin+1)
    left = left_bgr[:, l:min(r, aw)]
    right = right_bgr[:, max(0, l-origin):r-origin]
    sx, o = seam_x-l, max(0, origin-l)
    a, b = _gray(left), _gray(right)
    tracks = _patch_tracks(a, b, o, sx, radius)
    fitted, held = _split_fit(tracks, h)
    diag["estimator"] = "mutual patch ZNCC + LK"
    if fitted is None and overlap_px == 0:
        fitted, held = _split_fit(_trace_tracks(a, b, sx, o, radius), h)
        diag["estimator"] = "mutual boundary trace (vertical only)"
    # Native overlapping columns, or the two adjacent edge traces if there is
    # no overlap. Compare the same physical output stations before and after.
    if overlap_px:
        cols_a = np.arange(max(o, sx-corridor), min(left.shape[1], sx+corridor))
        cols_b = cols_a
    else:
        cols_a, cols_b = np.array([sx-1]), np.array([sx])
    grad_a, grad_b = _structure(a), _structure(b)
    old_a, old_b = grad_a[:, cols_a], grad_b[:, cols_b-o]
    before = _ncc(old_a, old_b)
    diag.update(measured_ncc_before=before, measured_ncc_after=before)
    if fitted is None:
        return out
    curve, count = fitted
    diag["accepted_tracks"] = count
    shift = np.linalg.norm(curve, axis=1)
    if np.median(shift) < .75:
        diag["reason"] = "subpixel or already aligned"
        return out
    curve *= np.minimum(1., max_shift_px*(2 if half else 1)/np.maximum(shift[:, None], 1e-8))
    # Raised-cubic outer shoulders lock both flanks. On the image top/bottom
    # avoid reflecting new content across the boundary.
    yy, xx = np.indices((h, r-l), dtype=np.float32)
    d = np.abs(xx[0]-sx)
    plateau = min(max_shift_px, corridor*.3)
    envx = _smoothstep((corridor-d)/(corridor-plateau))
    edge_y = np.minimum(yy[:, 0], h-1-yy[:, 0])
    envy = _smoothstep(edge_y/(2*max_shift_px))
    env = envy[:, None]*envx
    field = curve[:, None, :]*env[..., None]
    f1, f2 = (-.5*field, .5*field) if half else (np.zeros_like(field), field)
    while True:
        jac_a, jac_b = cell_jacobian(f1), cell_jacobian(f2)
        det = min(jac_a[0], jac_b[0])
        if det >= .25:
            break
        f1 *= .75
        f2 *= .75

    def sample(im, f, x0):
        x, y = xx+f[..., 0]-x0, yy+f[..., 1]
        valid = (x >= 0) & (x <= im.shape[1]-1) & (y >= 0) & (y <= h-1)
        return cv2.remap(im, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), valid

    aa, va = sample(left, f1, 0)
    bb, vb = sample(right, f2, o)
    if not (va|vb).all():
        diag["reason"] = "candidate would expose unobserved pixels"
        return out
    # Error on correspondences *not* used to fit the warp, in real pixels.
    p, q = held[:, :2], held[:, 2:4]
    dest = .5*(p+q) if half else p
    ix, iy = np.rint(dest).astype(int).T
    delta = (f2-f1)[iy, ix]
    e0 = float(np.median(np.linalg.norm(q-p, axis=1)))
    e1 = float(np.median(np.linalg.norm(q-p-delta, axis=1)))
    diag.update(held_out_tracks=int(len(held)), held_out_error_before_px=e0,
                proposed_held_out_error_px=e1)
    if e1 >= .8*e0:
        diag["reason"] = "held-out correspondences disagree"
        return out

    # Do not let clipping, changing sample support, extrapolated border
    # pixels, or exposure correction improve the before/after guard score.
    paired = va[:, cols_a] & vb[:, cols_b]
    if paired.mean() < .55 or paired.sum() < 20:
        diag["reason"] = "insufficient common evaluation support"
        return out
    wa = sample(grad_a, f1, 0)[0][:, cols_a]
    wb = sample(grad_b, f2, o)[0][:, cols_b]
    before = _ncc(old_a[paired], old_b[paired])
    after = _ncc(wa[paired], wb[paired])
    diag.update(proposed_ncc=after, measured_ncc_before=before,
                measured_ncc_after=before, paired_gradient_samples=int(paired.sum()))
    if after <= max(.18, before+.025):
        diag["reason"] = "no significant structural improvement"
        return out

    # Correct the slowly varying photometric step from *corresponding* samples,
    # not by blurring the image. Without duplicate content the additive exposure
    # ambiguity is not observable and this operation is skipped.
    common = va & vb & (d < max_shift_px)
    if common.sum() > 3*h:
        bias = np.zeros((h, 3), np.float32)
        counts = common.sum(axis=1).astype(np.float32)
        delta = aa.astype(np.float32)-bb
        for row in np.flatnonzero(counts):
            bias[row] = np.median(delta[row, common[row]], axis=0)
        ww = cv2.GaussianBlur(counts[:, None], (1, 0), 0, sigmaY=20)
        avg = cv2.GaussianBlur(bias*counts[:, None], (1, 0), 0, sigmaY=20)/np.maximum(ww, .01)
        correction = np.clip(avg, -60, 60)[:, None, :]*env[..., None]
        if half:
            aa = np.clip(np.rint(aa-.5*correction), 0, 255).astype(np.uint8)
        bb = np.clip(np.rint(bb+(.5 if half else 1)*correction), 0, 255).astype(np.uint8)
    blended = multiband_blend(aa, bb, va, vb, xx < sx, levels=4)
    inside = (d < corridor)
    out.image_bgr[:, l:r][:, inside] = blended[:, inside]
    fa[:, l:r], fb[:, l:r] = f1, f2
    outside = np.abs(np.arange(w)-seam_x) >= corridor
    diag.update(accepted=True, reason="structure gain", min_detJ=det,
                folded_pixels=jac_a[1]+jac_b[1],
                dx_px=float(np.median(curve[:, 0])), dy_px=float(np.median(curve[:, 1])),
                measured_ncc_after=after, measured_overlap_after=int((va & vb).sum()),
                changed_outside_corridor=int(np.any(base[:, outside] != out.image_bgr[:, outside],
                                                    axis=2).sum()))
    return out


def snap_seam_corridor(image_bgr, seam_x, **kwargs):
    """Operate on a flattened vertical cut; no reference or source layers."""
    _check(image_bgr)
    if not isinstance(seam_x, Integral) or not 0 < seam_x < image_bgr.shape[1]:
        raise ValueError("invalid seam_x")
    return align_hard_seam_halves(image_bgr[:, :seam_x], image_bgr[:, seam_x:],
                                  seam_x, **kwargs)
