"""Feather baseline and mask-normalised Laplacian blending on a cylinder.

Only longitude is periodic. Seam ownership is an incremental binary minimum
cut on a reduced lattice; edge costs penalise colour and gradient mismatches.
No pixel-column equality constraint is imposed (pixel centres are distinct).
"""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


def _inputs(layers: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> list[np.ndarray]:
    if len(layers) == 0 or len(layers) != len(masks):
        raise ValueError("Expected one validity mask per layer")
    shape = layers[0].shape
    if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 1:
        raise ValueError("Expected non-empty BGR layers")
    checked = []
    for layer, mask in zip(layers, masks):
        if layer.shape != shape or layer.dtype != np.uint8 or mask.shape != shape[:2]:
            raise ValueError("Layers must be equally sized uint8 BGR arrays with HxW masks")
        checked.append(np.asarray(mask, dtype=bool))
    return checked


def _distance(valid: np.ndarray, wrap: bool) -> np.ndarray:
    """Distance to the footprint edge; include vertical canvas limits."""
    h, w = valid.shape
    mask = valid.astype(np.uint8)
    if wrap:
        # Nearest zero is at most h/2 away, thanks to the exterior pole rows.
        pad = min(w, (h + 2) // 2 + 1)
        mask = cv2.copyMakeBorder(mask, 0, 0, pad, pad, cv2.BORDER_WRAP)
    mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)[1:-1, 1:-1]
    return dist[:, pad:pad + w] if wrap else dist


def flat_linear_blend(layers: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> np.ndarray:
    """Conventional planar feather: linear weights in distance to mask edge."""
    masks = _inputs(layers, masks)
    acc = np.zeros_like(layers[0], dtype=np.float32)
    weight = np.zeros(acc.shape[:2], np.float32)
    for layer, mask in zip(layers, masks):
        d = _distance(mask, False)
        acc += layer * d[..., None]
        weight += d
    return np.rint(acc / np.maximum(weight[..., None], 1e-8)).clip(0, 255).astype(np.uint8)


def _shift(a: np.ndarray, dy: int, dx: int, outside: int | bool = 0) -> np.ndarray:
    """Index the four neighbours with wrapped longitude, closed latitude."""
    if dx:
        p = np.pad(a, ((0, 0), (1, 1)), mode="wrap")
        return p[:, 1 + dx:1 + dx + a.shape[1]]
    p = np.pad(a, ((1, 1), (0, 0)), constant_values=outside)
    return p[1 + dy:1 + dy + a.shape[0]]


def _minimum_cut(old: np.ndarray, new: np.ndarray, old_mask: np.ndarray, new_mask: np.ndarray,
                 old_score: np.ndarray, new_score: np.ndarray) -> np.ndarray:
    """Solve the overlap exactly for this pair; True denotes new ownership."""
    overlap = old_mask & new_mask
    take = new_mask & ~old_mask
    n = int(overlap.sum())
    if not n:
        return take
    ids = np.full(overlap.shape, -1, np.int32)
    nodes = np.arange(n, dtype=np.int32)
    ids[overlap] = nodes
    diff = (old - new).mean(axis=2)
    gx = 0.5 * (_shift(diff, 0, 1) - _shift(diff, 0, -1))
    gy = 0.5 * (_shift(diff, 1, 0) - _shift(diff, -1, 0))
    cost = np.rint(8 + np.abs(old - new).mean(axis=2) + .3 * np.hypot(gx, gy)).astype(np.int32)

    # Source side = new image. The weak regional term favours points well
    # inside their physical camera footprint; hard validity is never relaxed.
    pref = (new_score - old_score)[overlap] / np.maximum((old_score + new_score)[overlap], 1)
    src = np.rint(5 * np.maximum(pref, 0)).astype(np.int32)
    dst = np.rint(5 * np.maximum(-pref, 0)).astype(np.int32)
    rows, cols, vals = [], [], []
    for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        a = _shift(old_mask, dy, dx)
        b = _shift(new_mask, dy, dx)
        src += ((b & ~a) * cost)[overlap]
        dst += ((a & ~b) * cost)[overlap]
        if dy > 0 or dx > 0:
            t = _shift(ids, dy, dx, -1)
            active = overlap & (t >= 0)
            u, v = ids[active], t[active]
            c = ((cost + _shift(cost, dy, dx)) // 2)[active]
            rows.extend([u, v])
            cols.extend([v, u])
            vals.extend([c, c])
    rows.extend([np.full(n, n), nodes])
    cols.extend([nodes, np.full(n, n + 1)])
    vals.extend([src, dst])
    g = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n + 2, n + 2), dtype=np.int32).tocsr()
    g.eliminate_zeros()
    # Reverse residual capacity is carried by the antisymmetric flow matrix.
    residual = g - maximum_flow(g, n, n + 1).flow
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, n, directed=True, return_predecessors=False)
    labels = np.zeros(n + 2, dtype=bool)
    labels[reachable] = True
    take[overlap] = labels[:n]
    return take


def _ownership(layers: Sequence[np.ndarray], masks: list[np.ndarray]) -> np.ndarray:
    h, w = masks[0].shape
    scale = min(1., 800. / w, 480. / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    label = np.full(size[::-1], -1, np.int32)
    composite = np.zeros((*label.shape, 3), np.float32)
    score = np.zeros(label.shape, np.float32)
    for i, (layer, mask) in enumerate(zip(layers, masks)):
        alpha = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        # Invalid pixels cannot affect the seam objective, including at the
        # boundary of a footprint on the reduced lattice.
        img = cv2.resize(np.where(mask[..., None], layer, 0), size,
                         interpolation=cv2.INTER_AREA).astype(np.float32)
        img /= np.maximum(alpha[..., None], 1e-6)
        valid = alpha >= .5
        interior = _distance(valid, True)
        take = _minimum_cut(composite, img, label >= 0, valid, score, interior)
        label[take], composite[take], score[take] = i, img[take], interior[take]
    owner = cv2.resize(label, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    for i, mask in enumerate(masks):
        owner[(owner == i) & ~mask] = -1
    for i, mask in enumerate(masks):
        owner[(owner < 0) & mask] = i
    return owner


def _down(a: np.ndarray) -> np.ndarray:
    """Gaussian reduction, periodic in x, reflected in y, including odd sizes."""
    p = cv2.copyMakeBorder(a, 0, 0, 2, 2, cv2.BORDER_WRAP)
    k = np.array([1, 4, 6, 4, 1], np.float32) / 16
    g = cv2.sepFilter2D(p, -1, k, k, borderType=cv2.BORDER_REFLECT_101)[:, 2:-2]
    h, w = a.shape[:2]
    return cv2.resize(g, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_LINEAR)


def _up(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Expand by centre-aligned interpolation, including across the meridian."""
    h, w = shape
    sy, sx = a.shape[0] / h, a.shape[1] / w
    p = cv2.copyMakeBorder(a, 0, 0, 1, 1, cv2.BORDER_WRAP)
    inv = np.array([[sx, 0, sx / 2 + .5], [0, sy, sy / 2 - .5]], np.float64)
    return cv2.warpAffine(p, inv, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def circular_optimal_seam_multiband(layers: Sequence[np.ndarray], masks: Sequence[np.ndarray],
                                     levels: int = 5) -> np.ndarray:
    """Periodic graph-cut ownership + normalised Laplacian pyramid blending.

    'levels' is the number of octave reductions; zero gives unblended ownership.
    Missing coverage stays black, including missing polar caps. Source colours
    are normalised by filtered support before forming each Laplacian band so
    that black *invalid* pixels cannot cause halos.
    """
    masks = _inputs(layers, masks)
    if not isinstance(levels, (int, np.integer)) or not 0 <= levels <= 12:
        raise ValueError("levels must be an integer in [0,12]")
    owner = _ownership(layers, masks)
    sums = [(owner >= 0).astype(np.float32)]
    for _ in range(levels):
        if min(sums[-1].shape) <= 2:
            break
        sums.append(_down(sums[-1]))
    bands = [np.zeros((*s.shape, 3), np.float32) for s in sums]
    for i, (img, mask) in enumerate(zip(layers, masks)):
        weight = (owner == i).astype(np.float32)
        if not weight.any():
            continue
        valid = mask.astype(np.float32)
        colour = img.astype(np.float32)
        for k in range(len(sums) - 1):
            next_valid = _down(valid)
            next_colour = _down(colour * valid[..., None]) / np.maximum(next_valid[..., None], 1e-8)
            bands[k] += (colour - _up(next_colour, weight.shape)) * weight[..., None]
            valid, colour, weight = next_valid, next_colour, _down(weight)
        bands[-1] += colour * weight[..., None]
    out = bands[-1] / np.maximum(sums[-1][..., None], 1e-8)
    for k in reversed(range(len(sums) - 1)):
        out = _up(out, sums[k].shape) + bands[k] / np.maximum(sums[k][..., None], 1e-8)
    out[owner < 0] = 0
    return out.round().clip(0, 255).astype(np.uint8)
