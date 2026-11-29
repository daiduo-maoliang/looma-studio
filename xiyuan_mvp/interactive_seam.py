"""Cached two-frame homography warp and native-grid, brush-guided seam cutting.

The DP uses the same appearance/gradient mismatch as optimal_seam, but adds
per-scanline *ownership* costs (not just costs of crossing a painted pixel).
A Keep stroke therefore attracts the correct source even when it does not
touch the old cut. Protected pixels and nonoverlap are copied exactly. A
one-pixel shoulder softens low-contrast joins elsewhere on the boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import cv2
import numpy as np

from .optimal_seam import _cut_cost
from .registration import _build_canvas, estimate_registration

MAX_PIXELS = 4_000_000
MAX_SIDE = 8192


@dataclass
class UserBrushConstraints:
    keep_left_mask: np.ndarray | None = None
    keep_right_mask: np.ndarray | None = None
    avoid_seam_mask: np.ndarray | None = None


@dataclass
class BrushCache:
    canvas_a: np.ndarray
    canvas_b: np.ndarray
    mask_a: np.ndarray
    mask_b: np.ndarray
    registration: dict
    metrics: dict
    roi: tuple
    transpose: bool
    flip: bool
    cost: np.ndarray
    baseline: np.ndarray  # native bool labels, not a rendered preview
    old_path: np.ndarray


@dataclass
class GuidedSeamResult:
    stitched_bgr: np.ndarray
    old_path: np.ndarray
    new_path: np.ndarray
    owns_left: np.ndarray
    metrics: dict


def _size(w, h):
    if (type(w) is not int or type(h) is not int or min(w, h) < 1
            or max(w, h) > MAX_SIDE or w * h > MAX_PIXELS):
        raise ValueError("image or registered canvas exceeds Studio size limits")
    return w, h


def _matrix(value):
    m = np.asarray(value, np.float64)
    if (m.shape != (3, 3) or not np.isfinite(m).all() or np.max(np.abs(m)) > 1e8
            or np.linalg.matrix_rank(m) != 3):
        raise ValueError("invalid projective transform")
    return m


def _orient(array, transpose, flip):
    if transpose:
        array = array.swapaxes(0, 1)
    return array[:, ::-1] if flip else array


def _center(mask):
    m = cv2.moments(mask, binaryImage=True)
    return np.array([m["m10"], m["m01"]]) / max(1., m["m00"])


def _appearance(a, b, ma, mb, overlap):
    # Calculate the expensive colour/gradient term once on a bounded grid.
    # Border padding supplies an explicit outside to the distance transform.
    h, w = overlap.shape
    scale = min(1., 768 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = []
    for arr in (a, b, ma, mb):
        resized = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
        if arr.ndim == 2:
            resized = np.uint8(resized > 0) * 255
        small.append(cv2.copyMakeBorder(resized, 1, 1, 1, 1, cv2.BORDER_CONSTANT))
    if np.any(small[2] & small[3]):
        work = _cut_cost(*small)[1:-1, 1:-1]
        cost = cv2.resize(work, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        cost = np.zeros((h, w), np.float32)
    # Also centre ties when both camera supports fill the ROI.
    lo = overlap.argmax(axis=1)[:, None]
    hi = w - 1 - overlap[:, ::-1].argmax(axis=1)[:, None]
    x = np.arange(w)
    cost += 12 * abs(2 * x - hi - lo) / np.maximum(1, hi - lo)
    cost[~overlap] = 1e7
    return cost


def _solve(energy):
    """Three-neighbour dynamic program; tie order is straight, left, right."""
    h, w = energy.shape
    prev = energy[0].astype(np.float64)
    back = np.zeros((h, w), np.int8)
    choices = np.empty((3, w), np.float64)
    xs = np.arange(w)
    for y in range(1, h):
        choices[0] = prev
        choices[1, 0] = choices[2, -1] = np.inf
        choices[1, 1:] = prev[:-1] + 1.
        choices[2, :-1] = prev[1:] + 1.
        idx = choices.argmin(axis=0)
        back[y] = (idx == 2).astype(np.int8) - (idx == 1)
        prev = choices[idx, xs] + energy[y]
    split = np.empty(h, np.int32)
    split[-1] = prev.argmin()
    for y in range(h - 1, 0, -1):
        split[y - 1] = split[y] + back[y, split[y]]
    return split


def _owners(cache, energy):
    owns = cache.mask_a != 0
    roi = cache.roi
    view = _orient(owns[roi], cache.transpose, cache.flip)
    mb = _orient(cache.mask_b[roi], cache.transpose, cache.flip)
    view &= (mb == 0) | (np.arange(energy.shape[1]) <= _solve(energy)[:, None])
    return owns


def _boundary(cache, owns):
    # Exactly the two-sided, four-connected ownership interface from optimal_seam.
    b = (cache.mask_b != 0) & ~owns
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    seam = (owns & (cv2.dilate(b.view("u1"), cross) != 0)) | (
        b & (cv2.dilate(owns.view("u1"), cross) != 0))
    seam &= (cache.mask_a & cache.mask_b) != 0
    y, x = np.nonzero(seam)
    return np.column_stack((x, y)).astype(np.int32), seam


def prepare_brush_cache(left_bgr, right_bgr, *, registration=None, max_feature_size=1200,
                        apap=False, hdr=False, local_flow_align=False):
    """Register once or replay saved transforms without repeating feature matching."""
    for image in (left_bgr, right_bgr):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3):
            raise ValueError("expected uint8 BGR inputs")
        _size(*image.shape[1::-1])
    if type(max_feature_size) is not int or not 128 <= max_feature_size <= 1600:
        raise ValueError("max_feature_size must be an integer in [128,1600]")
    if any(type(flag) is not bool for flag in (apap, hdr, local_flow_align)):
        raise ValueError("Expected boolean alignment and exposure settings")
    metrics = {"warp_mode_applied": "homography", "hdr_color_harmony": hdr}
    pairs = None
    if registration is None:
        evidence = estimate_registration(left_bgr, right_bgr, {"max_feature_size": max_feature_size,
                                         "warp_mode": "apap" if apap else "homography"})
        h = _matrix(evidence.homography_b_to_a)
        t, size = _build_canvas(left_bgr, right_bgr, h)
        metrics.update(evidence.metrics)
        if apap:
            # Freeze the very observations used for rendering. Replays never
            # run SIFT again; a bounded sample fits even the legacy v1 archive.
            n = len(evidence.pts_a)
            indices = np.linspace(0, n-1, min(384, n), dtype=int)
            pairs = np.column_stack((evidence.pts_a[indices], evidence.pts_b[indices]))
    else:
        if not isinstance(registration, dict) or not {
                "homography_b_to_a", "canvas_transform", "canvas_size"} <= registration.keys():
            raise ValueError("incomplete registration")
        h = _matrix(registration["homography_b_to_a"])
        t = _matrix(registration["canvas_transform"])
        size = registration["canvas_size"]
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError("invalid canvas size")
        if apap:
            pairs = np.asarray(registration.get("apap_pairs"))
            if (pairs.ndim != 2 or pairs.shape[1] != 4 or not 1 <= len(pairs) <= 384
                    or pairs.dtype.kind not in "fiu" or not np.isfinite(pairs).all()
                    or np.max(np.abs(pairs)) > MAX_SIDE):
                raise ValueError("invalid APAP observations")
    size = _size(*size)

    def warp(image, m):
        w, h0 = image.shape[1::-1]
        # No projective pole may intersect an input rectangle.
        depths = np.array([0, w, w, 0])*m[2, 0] + np.array([0, 0, h0, h0])*m[2, 1] + m[2, 2]
        if not ((depths > 1e-8).all() or (depths < -1e-8).all()):
            raise ValueError("singular projection on image support")
        valid = np.full(image.shape[:2], 255, np.uint8)
        # The geometric support remains zero outside each photo. Replicate the
        # edge *for colour interpolation only*: a valid subpixel sample near
        # an image border must not average the photo with artificial black.
        return (cv2.warpPerspective(image, m, size, borderMode=cv2.BORDER_REPLICATE),
                np.uint8(cv2.warpPerspective(valid, m, size) > 127) * 255)

    a, ma = warp(left_bgr, t)
    b, mb = warp(right_bgr, t @ h)
    if apap:
        from .apap_registration import warp_apap
        local, support, report = warp_apap(left_bgr, right_bgr, pairs[:, :2], pairs[:, 2:],
                                           h, t, size)
        metrics.update(report)
        if report["warp_mode_applied"] == "apap":
            b, mb = local, support
    ov = cv2.bitwise_and(ma, mb)
    x, y, w, rows = cv2.boundingRect(ov)
    if w == 0:
        raise ValueError("registered inputs have no common support")
    if local_flow_align:
        from .local_flow_align import local_flow_align as align_overlap
        flow = align_overlap(a, b, ov)
        a, b = flow.image_a, flow.image_b
        metrics["local_flow_audit"] = flow.diagnostics
        del flow  # the brush cache needs corrected pixels, not displacement maps
    if hdr:
        # Harmonize the cached source exposures, *before* computing the seam
        # energy. Keep strokes still have exact ownership of corrected pixels.
        from .hdr_exposure_fusion import align_white_balance_lab
        a, b = align_white_balance_lab(a, b, ov)
    roi = np.s_[y:y + rows, x:x + w]
    delta = _center(mb) - _center(ma)
    transpose = bool(abs(delta[1]) > abs(delta[0]))
    flip = bool(delta[int(transpose)] < 0)
    oriented = [_orient(im[roi], transpose, flip) for im in (a, b, ma, mb, ov != 0)]
    metrics.update(canvas_width=size[0], canvas_height=size[1],
                   overlap_ratio=cv2.countNonZero(ov) / min(cv2.countNonZero(ma), cv2.countNonZero(mb)))
    cost = _appearance(*oriented)
    params = dict(homography_b_to_a=h.tolist(), canvas_transform=t.tolist(), canvas_size=list(size))
    if apap:
        params["apap_pairs"] = pairs.tolist()
    cache = BrushCache(a, b, ma, mb, params, metrics, roi, transpose, flip, cost,
                       np.empty(0, bool), np.empty((0, 2), np.int32))
    cache.baseline = _owners(cache, cost)
    cache.old_path, _ = _boundary(cache, cache.baseline)
    return cache


def _brushes(constraints, shape):
    if constraints is None:
        constraints = UserBrushConstraints()
    if not isinstance(constraints, UserBrushConstraints):
        raise ValueError("expected UserBrushConstraints")
    for value in (constraints.keep_left_mask, constraints.keep_right_mask, constraints.avoid_seam_mask):
        if value is None:
            yield np.zeros(shape, bool)
            continue
        if (not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.uint8
                or np.any((value != 0) & (value != 255))):
            raise ValueError("brush must be a canvas-sized uint8 0/255 mask")
        yield value != 0


def compute_guided_optimal_seam(cache: BrushCache, constraints: UserBrushConstraints | None = None):
    """Return native left ownership, actual boundary samples (x,y), diagnostics.

    Input support always wins. In overlap, left wins a left/right conflict;
    raw compliance counts the unmet right request. Keep ownership wins over
    seam avoidance when a stroke set cannot be separated by a single path.
    """
    left, right, avoid = _brushes(constraints, cache.mask_a.shape)
    roi = cache.roi
    overlap = (cache.mask_a & cache.mask_b) != 0
    conflicts = left & right & overlap
    if np.any((left | right | avoid) & overlap):
        l, r, block = [_orient((m & overlap)[roi], cache.transpose, cache.flip)
                       for m in (left, right & ~conflicts, avoid)]
        # For split x (A owns <= x), every A request to its right and B request
        # to its left incurs a unary penalty. Prefix sums score *all* splits.
        count_left = np.cumsum(l, axis=1, dtype=np.int32)
        missed = count_left[:, -1:] - count_left + np.cumsum(r, axis=1, dtype=np.int32)
        protected = cv2.dilate(block.view(np.uint8), np.ones((3, 3), np.uint8))
        energy = cache.cost + 1e5 * protected + 1e6 * missed
        owns = _owners(cache, energy)
        # Non-separable hard strokes (including islands) still get exact labels.
        owns[left & overlap] = True
        owns[right & ~left & overlap] = False
        path, seam = _boundary(cache, owns)
    else:
        owns = cache.baseline.copy()
        path = cache.old_path.copy()
        seam = np.zeros(owns.shape, bool)
        seam[path[:, 1], path[:, 0]] = True
    axis = 0 if cache.transpose else 1
    blocked = np.count_nonzero(np.any(avoid & overlap, axis=axis))
    crossed = np.count_nonzero(np.any(avoid & seam, axis=axis))

    def fraction(mask, met):
        count = np.count_nonzero(mask)
        return np.count_nonzero(mask & met) / count if count else 1.

    metrics = dict(keep_left_compliance=fraction(left, owns),
                   keep_right_compliance=fraction(right, (cache.mask_b != 0) & ~owns),
                   avoid_seam_compliance=1 - crossed / max(1, blocked),
                   conflict_pixels=int(conflicts.sum()),
                   outside_overlap_pixels=int(np.count_nonzero((left | right | avoid) & ~overlap)),
                   avoid_rows_crossed=int(crossed), avoid_rows_requested=int(blocked),
                   avoid_path_pixels=int(np.count_nonzero(avoid & seam)))
    return owns, path, metrics


def _soften_boundary(result, cache, path, owns, constraints):
    """Antialias the two boundary shoulders, never the interior or a brush.

    A quarter of the other source on each shoulder halves a small exposure
    step. Taper that transfer to zero between 16 and 48 levels of worst-channel
    disagreement: averaging strongly different contours would create ghosts.
    Use fixed-size batches so complex nonseparable brushes need no dense
    float-valued panorama buffers.
    """
    touched = 0
    for i in range(0, len(path), 32768):
        x, y = path[i:i + 32768].T
        if constraints is not None:
            clean = np.ones(len(x), bool)
            for m in (constraints.keep_left_mask, constraints.keep_right_mask, constraints.avoid_seam_mask):
                if m is not None:
                    clean &= m[y, x] == 0
            x, y = x[clean], y[clean]
        a = cache.canvas_a[y, x].astype(np.int32)
        b = cache.canvas_b[y, x].astype(np.int32)
        delta = a - b
        weight = np.clip(48 - abs(delta).max(axis=1), 0, 32)[:, None]
        alpha = np.where(owns[y, x, None], 128 - weight, weight)
        result[y, x] = ((128*b + alpha*delta + 64) // 128).astype(np.uint8)
        touched += int(np.count_nonzero(weight))
    return touched


def stitch_with_user_brushes(cache: BrushCache, constraints: UserBrushConstraints | None = None):
    """Interactive render. recut_ms includes validation, optimization and compositing."""
    start = perf_counter()
    owns, path, metrics = compute_guided_optimal_seam(cache, constraints)
    result = cv2.copyTo(cache.canvas_a, owns.view("u1"), cache.canvas_b.copy())
    result[(cache.mask_a | cache.mask_b) == 0] = 0
    metrics["feathered_boundary_pixels"] = _soften_boundary(result, cache, path, owns, constraints)
    metrics["recut_ms"] = (perf_counter() - start) * 1000
    return GuidedSeamResult(result, cache.old_path, path, owns, metrics)
