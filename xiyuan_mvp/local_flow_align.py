"""CPU residual registration on an already registered pair of uint8 BGR canvases.

All fields are in native pixels. OpenCV's A-to-B correspondence at pixel p
is exactly the inverse sampling displacement needed to pull B into A:
aligned_b[p] = b[p + a_to_b[p]]. Never estimate this from a blended mosaic.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .hard_seam_snap import HardSeamResult, align_hard_seam_halves, snap_seam_corridor
from ._flow_geometry import cell_jacobian

__all__ = [
    "FlowEstimate", "WarpPair", "LocalFlowResult", "compute_reliable_overlap_flow",
    "build_fold_free_elastic_warp", "overlap_alignment_metrics", "local_flow_align",
    "HardSeamResult", "align_hard_seam_halves", "snap_seam_corridor",
]


@dataclass
class FlowEstimate:
    a_to_b: np.ndarray
    b_to_a: np.ndarray
    confidence: np.ndarray  # A-grid reliability of a_to_b, in [0, 1]
    backend: str


@dataclass
class WarpPair:
    warp_a: np.ndarray
    warp_b: np.ndarray
    min_detJ: float
    folded_pixels: int
    damping: float  # final uniform safety multiplier, after localized repair
    local_guard_passes: int = 0


@dataclass
class LocalFlowResult:
    image_a: np.ndarray
    image_b: np.ndarray
    warp_a: np.ndarray
    warp_b: np.ndarray
    accepted: bool
    diagnostics: dict


def _validate_pair(a, b, mask):
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) == 0:
        raise ValueError("expected matching, nonempty HxWx3 BGR canvases")
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("expected uint8 BGR inputs")
    if mask.shape != a.shape[:2] or mask.dtype.kind not in "uibf":
        raise ValueError("expected one HxW overlap mask on the shared canvas")
    if mask.dtype.kind == "f" and not np.isfinite(mask).all():
        raise ValueError("invalid overlap mask")
    return np.ascontiguousarray(mask != 0, dtype=np.uint8)


def _bounded(value, name, low, high):
    if not np.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")


def _flow_options(max_shift_px, fb_threshold_px, backend):
    _bounded(max_shift_px, "max_shift_px", 0, 1024)
    _bounded(fb_threshold_px, "fb_threshold_px", .01, 1024)
    if backend not in ("auto", "dis", "farneback"):
        raise ValueError("unknown flow backend")


def _region(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return np.s_[y:y+h, x:x+w]


def _erode(mask, radius=1):
    return cv2.erode(mask, np.ones((2*radius+1,)*2, np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _grid(shape):
    h, w = shape
    xy = np.empty((h, w, 2), np.float32)
    xy[..., 0] = np.arange(w, dtype=np.float32)
    xy[..., 1] = np.arange(h, dtype=np.float32)[:, None]
    return xy


def _sample(image, xy):
    return cv2.remap(image, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _phase_seed(a, b, mask, limit):
    # An optional translational initialization broadens DIS's capture range.
    # Zero mean + a Hann window avoid treating the overlap outline as texture.
    valid = mask != 0
    def plane(im):
        return np.where(valid, im.astype(np.float32) - im[valid].mean(dtype=np.float32),
                        np.float32(0))
    win = cv2.createHanningWindow((mask.shape[1], mask.shape[0]), cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(plane(a), plane(b), win)
    if np.isfinite(response) and response > .18 and np.hypot(*shift) <= limit:
        return np.asarray(shift, np.float32)
    return np.zeros(2, np.float32)


def _flows(a, b, shift, backend):
    def init(s):
        return np.broadcast_to(s, (*a.shape, 2)).copy()

    if backend != "farneback" and hasattr(cv2, "DISOpticalFlow_create"):
        try:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            return dis.calc(a, b, init(shift)), dis.calc(b, a, init(-shift)), "dis"
        except cv2.error:
            # Some builds expose the factory but cannot run DIS on small ROIs.
            pass
    def fb(p, q, s):
        return cv2.calcOpticalFlowFarneback(p, q, init(s), .5, 4, 21, 5, 7, 1.5,
                                            cv2.OPTFLOW_USE_INITIAL_FLOW)
    return fb(a, b, shift), fb(b, a, -shift), "farneback"


def _rms_gradient(g):
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
    return np.sqrt(cv2.blur(dx*dx + dy*dy, (5, 5)))


def compute_reliable_overlap_flow(a, b, overlap_mask, *, max_shift_px=24.,
                                  backend="auto", fb_threshold_px=1.5):
    """Estimate both correspondences, returning zero reliability outside support.

    Raw correspondences are returned only where bounded and finite. In addition,
    the A-grid confidence requires an in-mask B endpoint, local texture in
    *both* frames and a consistent round trip with the subpixel reverse field.
    """
    mask = _validate_pair(a, b, overlap_mask)
    _flow_options(max_shift_px, fb_threshold_px, backend)
    region = _region(mask)
    m = mask[region]
    if min(m.shape) < 8 or max(m.shape) >= 32767 or cv2.countNonZero(m) < 48:
        ab = np.zeros((*mask.shape, 2), np.float32)
        return FlowEstimate(ab, np.zeros_like(ab), np.zeros(mask.shape, np.float32), "none")

    ga, gb = _gray(a[region]), _gray(b[region])
    inside = m != 0
    for g in (ga, gb):
        g[~inside] = round(float(g[inside].mean()))
    seed = _phase_seed(ga, gb, m, max_shift_px)
    ab, ba, used = _flows(ga, gb, seed, backend)
    valid_ab = inside & (np.hypot(ab[..., 0], ab[..., 1]) <= max_shift_px)
    valid_ba = inside & (np.hypot(ba[..., 0], ba[..., 1]) <= max_shift_px)
    ab[~valid_ab] = 0.
    ba[~valid_ba] = 0.
    q = _grid(m.shape)
    q += ab
    rev = _sample(ba, q)
    fb = np.hypot(ab[..., 0] + rev[..., 0], ab[..., 1] + rev[..., 1])
    del rev
    inner = _erode(m, 3)
    endpoint = _sample((valid_ba * inner).astype(np.float32), q) >= .999
    texture = np.minimum(_rms_gradient(ga), _sample(_rms_gradient(gb), q))
    # Photometric check on the signed detail band tolerates an exposure offset
    # but vetoes occlusion boundaries with a coincidentally good reverse flow.
    detail_a = ga.astype(np.float32) - cv2.GaussianBlur(ga.astype(np.float32), (0, 0), 2.)
    detail_b = gb.astype(np.float32) - cv2.GaussianBlur(gb.astype(np.float32), (0, 0), 2.)
    mismatch = cv2.blur(abs(detail_a - _sample(detail_b, q)), (5, 5))
    w = np.clip((texture - 1.8) / 5., 0., 1.)
    w *= np.maximum(0., 1. - (fb / fb_threshold_px)**2)
    w *= np.clip(1. - mismatch / (6. + texture), 0., 1.)
    w[~(valid_ab & (inner != 0) & endpoint)] = 0.
    if m.shape == mask.shape:
        return FlowEstimate(ab, ba, w, used)
    ab_full = np.zeros((*mask.shape, 2), np.float32)
    ba_full = np.zeros_like(ab_full)
    conf = np.zeros(mask.shape, np.float32)
    ab_full[region], ba_full[region], conf[region] = ab, ba, w
    return FlowEstimate(ab_full, ba_full, conf, used)


def _damp_near_violations(field, unsafe, scale, radius):
    """Attenuate a finite neighborhood of the failing cells, in place.

    A plateau covers all four vertices, followed by a smoothstep ramp to 1.
    This operation cannot move a pinned vertex, extrapolate into a zero-support
    hole or alter flow at distant, unrelated structures. The ramp itself must
    also pass the *next* Jacobian test: a spatially varying scale is not a proof.
    """
    x, y, w, h = cv2.boundingRect(unsafe)
    pad = int(np.ceil(radius)) + 5
    roi = np.s_[max(0, y-pad):min(field.shape[0], y+h+pad),
                max(0, x-pad):min(field.shape[1], x+w+pad)]
    # cv2's bounded chamfer approximation suffices for feathering. Exact
    # geometry (not this distance surrogate) is certified after every repair.
    distance = cv2.distanceTransform(1-unsafe[roi], cv2.DIST_L2, 5)
    t = np.clip((distance-3.) / radius, 0., 1.)
    feather = t*t*(3.-2.*t)
    field[roi] *= (scale + (1.-scale)*feather)[..., None]


def build_fold_free_elastic_warp(flow, confidence, overlap_mask, *, max_shift_px=24.,
                                 smooth_sigma=4., min_det=.25, anchor_locked=True,
                                 symmetric=False):
    """Normalized confidence-weighted convolution with a pinned boundary.

    Returns two inverse sampling fields. Explicit symmetric mode (or unlocking
    A) splits the correction in half. The final line search checks the actual
    two fields used to sample the two images, not the raw DIS correspondences.
    """
    _bounded(max_shift_px, "max_shift_px", 0, 1024)
    _bounded(smooth_sigma, "smooth_sigma", 0, 64)
    _bounded(min_det, "min_det", 1e-5, 1.)
    if flow.ndim != 3 or flow.shape[2] != 2 or flow.shape[:2] != confidence.shape \
            or overlap_mask.shape != confidence.shape:
        raise ValueError("expected HxWx2 flow and matching confidence, overlap")
    mask = np.ascontiguousarray(overlap_mask != 0, dtype=np.uint8)
    warp_b = np.zeros((*mask.shape, 2), np.float32)
    warp_a = np.zeros_like(warp_b)
    roi = _region(mask)
    inner = _erode(mask[roi]) if mask.any() else mask[roi]
    if not inner.any():
        return WarpPair(warp_a, warp_b, 1., 0, 1.)
    # Own the clip buffer; never change a caller's correspondence arrays.
    # Limit intermediate magnitudes before converting to float32.
    r = np.clip(flow[roi], -1e30, 1e30).astype(np.float32, copy=False)
    finite = np.isfinite(flow[roi]).all(axis=-1)
    r[~finite] = 0.
    r *= np.minimum(1., max_shift_px / np.maximum(np.hypot(r[..., 0], r[..., 1]), 1e-9))[..., None]
    w = np.asarray(confidence[roi], np.float32)
    w = np.where(np.isfinite(w) & finite & (inner != 0), np.clip(w, 0., 1.), 0.)
    d = r
    d *= w[..., None]
    if smooth_sigma:
        # Mix fine and coarse normalized-convolution kernels. A single narrow
        # kernel runs out of samples abruptly near occlusions and can produce
        # a fold merely by turning a perfectly constant translation off there.
        def filter_pair(arr):
            fine = cv2.GaussianBlur(arr, (0, 0), smooth_sigma, borderType=cv2.BORDER_CONSTANT)
            sigma = max(smooth_sigma, min(64., .8 * max_shift_px))
            h, width = arr.shape[:2]
            size = (max(1, (width+3)//4), max(1, (h+3)//4))
            small = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
            coarse = cv2.GaussianBlur(small, (0, 0), max(.5, sigma / 4),
                                      borderType=cv2.BORDER_CONSTANT)
            return fine + .4 * cv2.resize(coarse, (width, h), interpolation=cv2.INTER_LINEAR)
        d, w = filter_pair(d), filter_pair(w)
    # Regularization attenuates vanishing support in large textureless holes.
    d *= (w / (w*w + 1e-4))[..., None]
    split = symmetric or not anchor_locked
    d *= .5 if split else 1.
    max_motion = float(np.hypot(d[..., 0], d[..., 1]).max())
    radius = max(6., 2.15 * max_motion)
    distance = cv2.distanceTransform(inner, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Euclidean distance is continuous but has ridges (e.g. a rectangular
    # corner's angle bisector). Mollify them *before* applying smoothstep;
    # the subtracted margin and explicit support keep every boundary pinned.
    distance = cv2.GaussianBlur(distance, (0, 0), 1.5, borderType=cv2.BORDER_CONSTANT)
    t = np.clip((distance - 2.) / radius, 0., 1.) * inner
    d *= (t*t*(3.-2.*t))[..., None]
    def certificate(scaled, unsafe=None):
        lo, folded = cell_jacobian(scaled, unsafe=unsafe, threshold=min_det)
        if split:
            other, count = cell_jacobian(-scaled, unsafe=unsafe, threshold=min_det)
            lo, folded = min(lo, other), folded + count
        return lo, folded

    # A single strongly contracting cell should not attenuate an entire
    # panorama. Repair local violations with a displacement-sized feather;
    # re-detect them because a multiplicative feather changes derivatives.
    # The bounded pass count prevents runaway work on pathological input.
    unsafe = np.zeros(d.shape[:2], np.uint8)
    for local_passes in range(4):
        unsafe.fill(0)
        lo, folded = certificate(d, unsafe if local_passes < 3 else None)
        if lo >= min_det or local_passes == 3:
            break
        core = float(np.clip(.78 * (1.-min_det) / max(1.-lo, 1e-6), .001, .85))
        _damp_near_violations(d, unsafe, core, max(10., 3.5 * max_motion))
    damping, scaled = 1., d
    for _ in range(32):
        if lo >= min_det:
            if damping < 1.:
                # Find the safe end of the last bracket instead of throwing
                # away up to a fifth of a nearly valid full-resolution shift.
                upper = damping / .8
                for _ in range(4):
                    mid = (damping + upper) * .5
                    trial = d * mid
                    det, n = certificate(trial)
                    if det >= min_det:
                        scaled, lo, folded, damping = trial, det, n, mid
                    else:
                        upper = mid
            break
        damping *= .8
        scaled = d * damping
        lo, folded = certificate(scaled)
    else:
        scaled = np.zeros_like(d)
        lo, folded, damping = 1., 0, 0.
    warp_b[roi] = scaled
    if split:
        warp_a[roi] = -scaled
    return WarpPair(warp_a, warp_b, lo, folded, damping, local_passes)


def overlap_alignment_metrics(a, b, overlap_mask):
    """Fixed-mask gradient residual (lower) and signed detail NCC (higher).

    Derivatives use native pixels and ignore a three-pixel mask boundary.
    Residual is mean gradient-vector difference / mean edge strength (floored
    at one gray level/px). NCC uses a compact 7x7 local-mean-subtracted band.
    """
    mask = _validate_pair(a, b, overlap_mask)
    region = _region(mask)
    inner = _erode(mask[region], 3) if mask.any() else mask[region]
    use = inner != 0
    n = int(use.sum())
    if not n:
        return {"gradient_residual": 0., "structure_ncc": 0., "evaluated_pixels": 0}
    def features(rgb):
        g = _gray(rgb).astype(np.float32)
        dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=.125)[use]
        dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=.125)[use]
        hp = (g - cv2.GaussianBlur(g, (7, 7), 1.5))[use]
        hp -= hp.mean()
        return dx, dy, hp
    ax, ay, p = features(a[region])
    bx, by, q = features(b[region])
    normalizer = .5 * (np.hypot(ax, ay).mean() + np.hypot(bx, by).mean())
    scale = float(np.linalg.norm(p)) * float(np.linalg.norm(q))
    corr = float(np.dot(p, q)) / scale if scale > 1e-8 else float(np.array_equal(p, q))
    return {"gradient_residual": float(np.hypot(ax-bx, ay-by).mean() / max(1., normalizer)),
            "structure_ncc": float(np.clip(corr, -1., 1.)), "evaluated_pixels": n}


def local_flow_align(a, b, overlap_mask, *, anchor_locked=True, symmetric=False,
                     max_shift_px=24., backend="auto", fb_threshold_px=1.5, smooth_sigma=4.):
    """Try a residual warp; on rejection return the *original bytes* and identity.

    The guard compares the same mask before/after (not just pixels selected by
    confidence). For rejected candidates diagnostics.after describes the actual
    output; diagnostics.candidate, when present, describes the rejected trial.
    """
    mask = _validate_pair(a, b, overlap_mask)
    _flow_options(max_shift_px, fb_threshold_px, backend)
    _bounded(smooth_sigma, "smooth_sigma", 0, 64)
    roi = _region(mask)
    before = overlap_alignment_metrics(a, b, mask)
    info = {"before": before, "after": before, "backend": "none",
            "min_detJ": 1., "folded_pixels": 0, "confidence_fraction": 0.}

    def refuse(reason):
        info.update(reason=reason, accepted=False)
        zero = np.zeros((*mask.shape, 2), np.float32)
        return LocalFlowResult(a, b, zero, zero, False, info)

    if before["evaluated_pixels"] < 48 or max(mask[roi].shape) >= 32767:
        return refuse("insufficient_usable_overlap")
    if before["gradient_residual"] < .035 and before["structure_ncc"] > .995:
        return refuse("already_aligned")

    # Keep the expensive solver and certificate inside the actual overlap box.
    ar, br, mr = a[roi], b[roi], mask[roi]
    estimate = compute_reliable_overlap_flow(ar, br, mr, backend=backend, max_shift_px=max_shift_px,
                                             fb_threshold_px=fb_threshold_px)
    info["backend"] = estimate.backend
    supported = int(np.count_nonzero(estimate.confidence > .05))
    info["confidence_fraction"] = supported / cv2.countNonZero(mr)
    if supported < max(24, .015 * before["evaluated_pixels"]):
        return refuse("insufficient_reliable_flow")
    fields = build_fold_free_elastic_warp(estimate.a_to_b, estimate.confidence, mr,
                max_shift_px=max_shift_px, smooth_sigma=smooth_sigma, anchor_locked=anchor_locked,
                symmetric=symmetric)
    grid = _grid(mr.shape)
    def pull(image, delta):
        if not delta.any():
            return image
        new = _sample(image, grid + delta)
        # Identity regions (including ragged borders and mask holes) are never
        # taken through the resampler, even if its rounding changes in future.
        moved = (delta != 0).any(axis=-1)
        return np.where(moved[..., None], new, image)
    trial_a = pull(ar, fields.warp_a)
    trial_b = pull(br, fields.warp_b)
    candidate = overlap_alignment_metrics(trial_a, trial_b, mr)
    info.update(candidate=candidate, candidate_damping=fields.damping,
                candidate_local_guard_passes=fields.local_guard_passes)
    gain = before["gradient_residual"] - candidate["gradient_residual"]
    if gain <= max(.005, .025 * before["gradient_residual"]) \
            or candidate["structure_ncc"] <= before["structure_ncc"] + .002:
        return refuse("no_significant_structural_gain")

    def insert(original, patch):
        if np.shares_memory(patch, original):
            return original
        out = original.copy()
        out[roi] = patch
        return out
    def embed(field):
        if field.shape[:2] == mask.shape:
            return field
        full = np.zeros((*mask.shape, 2), np.float32)
        full[roi] = field
        return full
    info.update(after=candidate, accepted=True, reason="improved", min_detJ=fields.min_detJ,
                folded_pixels=fields.folded_pixels)
    return LocalFlowResult(insert(a, trial_a), insert(b, trial_b), embed(fields.warp_a),
                           embed(fields.warp_b), True, info)
