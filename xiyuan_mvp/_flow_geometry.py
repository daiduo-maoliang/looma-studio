"""Discrete geometry certificate shared by overlapping and abutting seam warps."""
from __future__ import annotations

import numpy as np


def cell_jacobian(d: np.ndarray, *, unsafe: np.ndarray | None = None,
                  threshold: float = .25) -> tuple[float, int]:
    """Lower bound for det(I + Dd), and number of folded unit pixel cells.

    The determinant of a bilinearly interpolated displacement map is affine
    in cell coordinates, so testing all four corners certifies the *entire*
    cell. Centered finite differences alone could miss a flip. Stream strips
    so temporary storage does not grow with a multi-megapixel canvas height.
    Optionally OR violating cell upper-left corners into the caller's uint8
    HxW scratch mask. This mask is for local repair, not the final certificate.
    """
    h, w = d.shape[:2]
    lo, count = 1., 0  # boundary is fixed at identity
    for y in range(0, h-1, 128):
        if w < 2:
            break
        strip = d[y:min(h, y+129)]
        dx = strip[:, 1:] - strip[:, :-1]
        dy = strip[1:] - strip[:-1]
        folded = np.zeros((strip.shape[0]-1, w-1), bool)
        for ux in (dx[:-1], dx[1:]):
            for uy in (dy[:, :-1], dy[:, 1:]):
                det = (1. + ux[..., 0]) * (1. + uy[..., 1]) - ux[..., 1] * uy[..., 0]
                lo = min(lo, float(det.min()))
                folded |= det <= 0
                if unsafe is not None:
                    unsafe[y:y+len(det), :-1] |= det < threshold
        count += int(np.count_nonzero(folded))
    return lo, count
