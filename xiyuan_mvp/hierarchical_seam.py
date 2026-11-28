"""Monotone minimum-cost cuts on registered canvases, full grid or narrow band.

Both solvers use the same colour/gradient mismatch and the same 8-connected
path constraint. DP operates on the *overlap*, not the allocation rectangle.
General overlap topology without a spanning monotone path uses the existing
bounded 2-D graph solver rather than drawing a cut across invalid pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

from .optimal_seam import optimal_seam


def _cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Use max colour disagreement (catches isoluminant edges) and gradient
    # mismatch. Spread high costs to prevent a path skimming a displaced edge.
    dif = cv2.absdiff(a, b)
    color = np.maximum(np.maximum(dif[..., 0], dif[..., 1]), dif[..., 2])
    ga, gb = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (a, b))
    grad = np.zeros(color.shape, np.float32)
    for dx, dy in ((1, 0), (0, 1)):
        sa, sb = (cv2.Sobel(g, cv2.CV_16S, dx, dy) for g in (ga, gb))
        grad += cv2.absdiff(sa, sb)
    mismatch = color + grad * .125
    return mismatch + .75 * cv2.dilate(mismatch, np.ones((7, 7), np.uint8))


def _path(cost: np.ndarray, origins: np.ndarray) -> np.ndarray | None:
    """Row-vector Bellman updates; store only a signed byte per predecessor.

    origins are absolute columns for local index zero in each cost row. Thus
    even in a moving band, predecessors must be adjacent in *native* pixels.
    """
    h, w = cost.shape
    step = np.empty((h, w), np.int8)
    pad = 1 + (int(np.abs(np.diff(origins)).max()) if h > 1 else 0)
    prev = np.full(w + 2 * pad, np.inf, np.float32)
    curr = prev.copy()
    prev[pad:pad+w] = cost[0]
    for y in range(1, h):
        s = pad + int(origins[y] - origins[y-1])
        lo, mid, hi = prev[s-1:s+w-1], prev[s:s+w], prev[s+1:s+w+1]
        best = np.minimum(mid, lo)
        # Ties prefer going straight, then going left.
        step[y] = -(lo < mid).astype(np.int8)
        step[y, hi < best] = 1
        curr[pad:pad+w] = cost[y] + np.minimum(best, hi)
        prev, curr = curr, prev
    x = int(np.argmin(prev[pad:pad+w])) + int(origins[-1])
    if not np.isfinite(prev[pad + x - origins[-1]]):
        return None
    path = np.empty(h, np.int32)
    for y in range(h-1, 0, -1):
        path[y] = x
        x += int(step[y, x - origins[y]])
    path[0] = x
    return path


def _centrality(w: int) -> np.ndarray:
    # Both grids prefer the centre. For an obstacle straddling it, equal-cost
    # left/right detours can flip orientation just from coarse-grid rounding.
    # Use a weak, scale-invariant lower-coordinate preference to break ties;
    # even at the outer edge the entire prior costs less than 6 colour DN.
    d = np.arange(w, dtype=np.float32) - (w-1)/2
    return np.abs(d) * (10/w) * (1 + .125*np.sign(d))


def _full(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None) -> np.ndarray | None:
    cost = _cost(a, b)
    cost += _centrality(cost.shape[1])
    if valid is not None:
        cost[valid == 0] = np.inf
    return _path(cost, np.zeros(len(cost), np.int32))


def _hierarchy(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None,
               band: int) -> np.ndarray | None:
    h, w = a.shape[:2]
    if w < 4*band or h*w < 128*1024:
        return _full(a, b, valid)
    factor = 4 if h*w >= 512*1024 else 2
    sw, sh = max(1, round(w/factor)), max(1, round(h/factor))
    # Area integration is the antialias filter; mask samples remain discrete.
    small_a, small_b = (cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA)
                        for im in (a, b))
    small_mask = (None if valid is None else
                  cv2.resize(valid, (sw, sh), interpolation=cv2.INTER_NEAREST_EXACT))
    coarse = _full(small_a, small_b, small_mask)
    if coarse is None:
        return None
    centers = np.interp((np.arange(h)+.5)*sh/h-.5, np.arange(sh),
                        (coarse+.5)*w/sw-.5).round().astype(np.int32)
    width = min(2*band+1, w)
    origins = np.clip(centers-band, 0, w-width)
    offsets = np.arange(width, dtype=np.int32)
    prior = _centrality(w)
    band_cost = np.empty((h, width), np.float32)
    # In each short row group the path can travel only a few dozen columns.
    # Rectangular patches allow contiguous SIMD filtering. Radius four =
    # Sobel (1) + dilation (3), so the gathered costs equal full-grid costs.
    for top in range(0, h, 64):
        bottom = min(top+64, h)
        start = origins[top:bottom]
        left = max(0, int(start.min())-4)
        right = min(w, int(start.max())+width+4)
        y0 = max(0, top-4)
        roi = np.s_[y0:min(h, bottom+4), left:right]
        xx = start[:, None] + offsets
        yy = np.arange(top, bottom)[:, None]
        patch = _cost(a[roi], b[roi])
        values = patch[yy-y0, xx-left] + prior[xx]
        if valid is not None:
            values[valid[yy, xx] == 0] = np.inf
        band_cost[top:bottom] = values
    return _path(band_cost, origins)


def _inline_rectangles(a: np.ndarray, b: np.ndarray, va: np.ndarray, vb: np.ndarray,
                       band: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Rasterize a simple side-by-side or stacked cut without canvas-wide dilations.

    This is a projection shortcut, not a heuristic for the seam: the bounds
    and mask masses must prove that both supports are solid rectangles. An
    8-connected path then touches exactly two columns per row (or vice versa).
    """
    ax, ay, aw, ah = cv2.boundingRect(va)
    bx, by, bw, bh = cv2.boundingRect(vb)
    if ay == by and ah == bh:
        vertical = True
        u, v, nu, nv, top, height = ax, bx, aw, bw, ay, ah
    elif ax == bx and aw == bw:
        vertical = False
        u, v, nu, nv, top, height = ay, by, ah, bh, ax, aw
    else:
        return None
    if (u-v) * (u+nu-v-nv) <= 0:
        return None
    start, stop = max(u, v), min(u+nu, v+nv)
    if (stop <= start or cv2.countNonZero(va) != aw*ah
            or cv2.countNonZero(vb) != bw*bh):
        return None
    if not vertical:
        a, b = a.swapaxes(0, 1), b.swapaxes(0, 1)
    roi = np.s_[top:top+height, start:stop]
    path = (_full(a[roi], b[roi], None) if band is None else
            _hierarchy(a[roi], b[roi], None, band))
    # All pixels are valid and the interpolated corridor is connected.
    if path is None:
        return None
    outputs = tuple(np.zeros(va.shape, bool) for _ in range(3))
    left, right, seam = outputs if vertical else tuple(im.T for im in outputs)
    if u > v:
        left, right = right, left
    rows = np.arange(top, top+height)
    cuts = path + start
    left_edge, right_edge = min(u, v), max(u+nu, v+nv)
    for row, cut in zip(rows, cuts):
        left[row, left_edge:cut+1] = True
        right[row, cut+1:right_edge] = True
    seam[rows, cuts] = True
    inside = cuts+1 < stop
    seam[rows[inside], cuts[inside]+1] = True
    return outputs


def _solve(a: np.ndarray, b: np.ndarray, ma: np.ndarray, mb: np.ndarray,
           band: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3 or
            a.dtype != np.uint8 or b.dtype != np.uint8 or 0 in a.shape):
        raise ValueError("expected equal nonempty uint8 BGR canvases")
    if ma.shape != a.shape[:2] or mb.shape != a.shape[:2]:
        raise ValueError("masks must be single-channel canvas-sized arrays")

    byte_masks = tuple(m.view(np.uint8) if m.dtype in (np.uint8, np.bool_) else
                       (m != 0).view(np.uint8) for m in (ma, mb))
    inline = _inline_rectangles(a, b, *byte_masks, band)
    if inline is not None:
        return inline
    owns_a = ma.astype(bool, copy=True)
    owns_b = mb.astype(bool, copy=True)
    va, vb = owns_a.view(np.uint8), owns_b.view(np.uint8)
    overlap = cv2.bitwise_and(va, vb)
    x, y, w, h = cv2.boundingRect(overlap)
    seam = np.zeros_like(owns_a)
    if w == 0:
        return owns_a, owns_b, seam
    ax, ay, aw, ah = cv2.boundingRect(va)
    bx, by, bw, bh = cv2.boundingRect(vb)
    # Do not cut new edges in a strictly contained frame. Bounding boxes are
    # a cheap necessary test; mask counts also check interior holes.
    if (x, y, w, h) in ((ax, ay, aw, ah), (bx, by, bw, bh)):
        shared = cv2.countNonZero(overlap)
        count_a, count_b = cv2.countNonZero(va), cv2.countNonZero(vb)
        if count_a == shared < count_b:
            owns_a.fill(False)
            return owns_a, owns_b, seam
        if count_b == shared < count_a:
            owns_b.fill(False)
            return owns_a, owns_b, seam
    dx, dy = 2*(bx-ax)+bw-aw, 2*(by-ay)+bh-ah
    horizontal = abs(dy) > abs(dx) or (dx == dy == 0 and w > h)
    a_first = (dy if horizontal else dx) >= 0
    roi = np.s_[y:y+h, x:x+w]
    aa, bb, valid = a[roi], b[roi], overlap[roi]
    if horizontal:
        aa, bb, valid = aa.swapaxes(0, 1), bb.swapaxes(0, 1), valid.T
    path = _full(aa, bb, valid) if band is None else _hierarchy(aa, bb, valid, band)
    if path is None and band is not None:
        # A narrow valid connection can vanish on the coarse lattice or lie
        # outside the corridor. Only fall back to graph cut if even exact DP
        # cannot span the support.
        path = _full(aa, bb, valid)
    if path is None:
        # Disconnected/arbitrarily shaped supports need not admit a DP path.
        return optimal_seam(a, b, ma, mb)

    selected = np.arange(valid.shape[1], dtype=np.int32) <= path[:, None]
    if not a_first:
        np.logical_not(selected, out=selected)
    if horizontal:
        selected = selected.T
    v = overlap[roi].view(bool)
    np.copyto(owns_a[roi], selected, where=v)
    np.copyto(owns_b[roi], ~selected, where=v)

    # Include neighbours just outside overlap (ownership touches a valid
    # support edge too); only seam pixels in overlap may be returned.
    sy, sx = max(0, y-1), max(0, x-1)
    outer = np.s_[sy:y+h+1, sx:x+w+1]
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    touch_a = cv2.bitwise_and(va[outer], cv2.dilate(vb[outer], cross))
    touch_b = cv2.bitwise_and(vb[outer], cv2.dilate(va[outer], cross))
    seam[outer] = (touch_a | touch_b) & overlap[outer]
    return owns_a, owns_b, seam


def full_resolution_optimal_seam(a: np.ndarray, b: np.ndarray, mask_a: np.ndarray,
                                 mask_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference: evaluate the native cost at every candidate, then exact DP."""
    return _solve(a, b, mask_a, mask_b, None)


def fast_hierarchical_optimal_seam(a: np.ndarray, b: np.ndarray, mask_a: np.ndarray,
                                   mask_b: np.ndarray, *, band: int = 24
                                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Globally optimize at coarse scale, then solve in the native ±band corridor.

    Returns (owner_a, owner_b, seam), native-resolution boolean masks. This
    is a corridor approximation, not a guarantee of the full-grid optimum.
    """
    if isinstance(band, bool) or not isinstance(band, (int, np.integer)) or band < 1:
        raise ValueError("band must be a positive integer")
    return _solve(a, b, mask_a, mask_b, int(band))
