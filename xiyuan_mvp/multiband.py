"""Seam-guided Laplacian blending, with bounded scratch space.

Linearity lets us blend the pyramid of D=A-B instead of allocating *two*
RGB pyramids. With W the (binary at native resolution) ownership pyramid,
the reconstruction at finest scale is

    hard_composite + up(blended_D_1) - W_0 * up(D_1).

The native-resolution Laplacian is therefore taken from exactly one image.
Only coarser bands soften. D is estimated by normalized convolution of the
*overlap*, never by subtracting padded black canvas outside a photograph.
"""
from __future__ import annotations

from numbers import Integral

import cv2
import numpy as np


_TILE = 512


def _mask8(mask: np.ndarray) -> np.ndarray:
    """Canonical 0/1 uint8, without copying bool label maps."""
    return mask.view(np.uint8) if mask.dtype == np.bool_ else (mask != 0).view(np.uint8)


def _blend_tile(a, b, overlap, union, owner, depth):
    # Each level carries premultiplied differences and their sample mass.
    # Divide *after* reduction so even a 1-pixel sliver has the right color.
    numerator = cv2.subtract(a, b, dtype=cv2.CV_32F)
    numerator[overlap == 0] = 0
    mass = overlap.astype(np.float32)
    votes = owner.astype(np.float32)
    voters = union.astype(np.float32)
    colors, weights = [], []
    for _ in range(depth):
        numerator, mass = cv2.pyrDown(numerator), cv2.pyrDown(mass)
        votes, voters = cv2.pyrDown(votes), cv2.pyrDown(voters)
        colors.append(numerator / np.maximum(mass, 1e-12)[..., None])
        weights.append((votes / np.maximum(voters, 1e-12))[..., None])

    mixed = colors[-1] * weights[-1]
    for i in range(depth - 2, -1, -1):
        size = colors[i].shape[1::-1]
        lap = colors[i] - cv2.pyrUp(colors[i + 1], dstsize=size)
        mixed = cv2.pyrUp(mixed, dstsize=size) + weights[i] * lap

    # No full-size float image/Laplacian pyramid is retained after the tile.
    size = a.shape[1::-1]
    correction = cv2.pyrUp(mixed, dstsize=size)
    correction -= cv2.pyrUp(colors[0], dstsize=size) * owner[..., None]
    return correction


def multiband_blend(a: np.ndarray, b: np.ndarray, mask_a: np.ndarray,
                    mask_b: np.ndarray, label_a: np.ndarray, levels: int = 5) -> np.ndarray:
    """Blend uint8 BGR canvases using a hard ownership map and 4–6 bands.

    Nonzero masks denote valid pixels. Outside overlap the source value is
    copied byte-for-byte; pixels outside both masks remain zero. Inputs are
    never modified. Tiles are halo-padded on the global pyramid lattice so
    their reconstruction is independent of tile boundaries.
    """
    if a.ndim != 3 or a.shape[2] != 3 or a.shape != b.shape or 0 in a.shape:
        raise ValueError("expected two nonempty BGR images of equal size")
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("expected uint8 BGR images")
    if any(m.shape != a.shape[:2] for m in (mask_a, mask_b, label_a)):
        raise ValueError("mask and label dimensions must match the image")
    if isinstance(levels, bool) or not isinstance(levels, Integral) or not 4 <= levels <= 6:
        raise ValueError("levels must be an integer between 4 and 6")

    va, vb = _mask8(mask_a), _mask8(mask_b)
    overlap = cv2.bitwise_and(va, vb)
    union = cv2.bitwise_or(va, vb)
    owner = va & ((vb == 0) | _mask8(label_a))
    result = np.zeros_like(a)
    cv2.copyTo(b, vb, result)
    cv2.copyTo(a, owner, result)
    h, w = owner.shape
    depth = min(levels - 1, (min(h, w) - 1).bit_length())
    if not depth or not np.any(overlap):
        return result

    # Reduction/expansion have radius two per level. This conservatively
    # covers both footprints and is divisible by the coarsest sample stride.
    halo = 4 << depth
    for y in range(0, h, _TILE):
        for x in range(0, w, _TILE):
            bottom, right = min(y + _TILE, h), min(x + _TILE, w)
            cell = np.s_[y:bottom, x:right]
            if not np.any(overlap[cell]):
                continue
            top, left = max(0, y - halo), max(0, x - halo)
            roi = np.s_[top:min(h, bottom + halo), left:min(w, right + halo)]
            # Away from the cut the pyramid is a perfect reconstruction.
            # A scratch pyramid is necessary only where owners meet.
            if not np.any(owner[roi]) or cv2.countNonZero(union[roi]) == cv2.countNonZero(owner[roi]):
                continue
            delta = _blend_tile(a[roi], b[roi], overlap[roi], union[roi], owner[roi], depth)
            interior = delta[y-top:bottom-top, x-left:right-left]
            candidate = np.clip(np.rint(interior + result[cell]), 0, 255).astype(np.uint8)
            cv2.copyTo(candidate, overlap[cell], result[cell])
    return result
