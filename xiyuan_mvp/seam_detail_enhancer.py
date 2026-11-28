"""Non-generative compensation for bilinear warp blur on registered BGR canvases."""
from __future__ import annotations

import math
from typing import Any, Iterator

import cv2
import numpy as np

_KERNEL = np.ones((3, 3), np.uint8)


def _stripes(height: int, halo: int) -> Iterator[tuple[slice, slice, slice]]:
    for top in range(0, height, 128):
        bottom = min(top + 128, height)
        start = max(0, top - halo)
        yield slice(top, bottom), slice(start, min(height, bottom + halo)), slice(top - start, bottom - start)


def region_sharpness(image: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    """Native-resolution luminance Sobel energy and 4-neighbour Laplacian variance.

    Only pixels whose 3x3 stencil lies inside the mask are scored. Tile moments
    accumulate in double precision; zero-support statistics are never used for gain.
    """
    n, sobel_sum, lap_sum, lap_sq_sum = 0, 0., 0., 0.
    for _, ext, core in _stripes(image.shape[0], 1):
        valid = cv2.erode(np.uint8(mask[ext] != 0), _KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)[core]
        count = cv2.countNonZero(valid)
        if not count:
            continue
        gray = cv2.cvtColor(image[ext], cv2.COLOR_BGR2GRAY)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)[core]
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)[core]
        sobel_sum += count * cv2.mean(dx * dx + dy * dy, mask=valid)[0]
        lap = cv2.Laplacian(gray, cv2.CV_32F)[core]
        mu, sigma = cv2.meanStdDev(lap, mask=valid)
        lap_sum += count * mu.item()
        lap_sq_sum += count * (sigma.item() ** 2 + mu.item() ** 2)
        n += count
    return {"pixels": n, "tenengrad": sobel_sum / max(n, 1),
            "lap_var": max(0., lap_sq_sum / max(n, 1) - (lap_sum / max(n, 1)) ** 2)}


def _diagnose(anchor: dict, warped: dict, limit: float) -> float:
    # Geometric mean of RMS amplitude deficits. An 8% deadband avoids toggling
    # on differences attributable to slight crop/content variation.
    if min(anchor["pixels"], warped["pixels"]) < 64:
        return 0.
    if min(anchor["tenengrad"], warped["tenengrad"], anchor["lap_var"], warped["lap_var"]) < 1.:
        return 0.
    ratio_t = anchor["tenengrad"] / warped["tenengrad"]
    ratio_l = anchor["lap_var"] / warped["lap_var"]
    if min(ratio_t, ratio_l) <= 1.:
        return 0.
    return min(limit, max(0., ((ratio_t * ratio_l) ** .25 - 1.08) * 2.))


def enhance_warped_overlap_detail(stitched_bgr: np.ndarray, anchor_mask: np.ndarray,
                                  warped_only_mask: np.ndarray, overlap_mask: np.ndarray,
                                  *, max_gain: float = 1.25, feather_px: int = 16,
                                  return_info: bool = False) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Enhance warped or overlapping pixels, returning a new uint8 BGR canvas.

    For three disjoint ownership masks both overlap and warped-only are eligible.
    Even when supplied overlapping validity masks, the explicit hard lock
    anchor_mask & ~warped_only_mask always wins. No evidence/texture => no-op.
    Gain compares **different scene regions**, so it is a heuristic, not an MTF
    estimate. Only the residual of a bilateral luminance base is amplified.
    """
    img = stitched_bgr
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3 or min(img.shape[:2]) < 1:
        raise ValueError("stitched_bgr must be a nonempty uint8 HxWx3 BGR image")
    if any(m.shape != img.shape[:2] for m in (anchor_mask, warped_only_mask, overlap_mask)):
        raise ValueError("ownership masks must be HxW, aligned to the stitched canvas")
    if not math.isfinite(max_gain) or not 0 <= max_gain <= 4:
        raise ValueError("max_gain must be finite and in [0, 4]")
    if not isinstance(feather_px, (int, np.integer)) or not 1 <= feather_px <= 256:
        raise ValueError("feather_px must be an integer in [1, 256]")

    warped = warped_only_mask != 0
    locked = (anchor_mask != 0) & ~warped
    edit = (warped | (overlap_mask != 0)) & ~locked
    a = region_sharpness(img, locked)
    # Prefer the pure warped zone to avoid estimating blur on a blended seam.
    b = region_sharpness(img, warped & (overlap_mask == 0))
    if b["pixels"] < 64:
        b = region_sharpness(img, edit)
    gain = _diagnose(a, b, max_gain)
    diagnostics = {"gain": gain, "anchor": a, "warped": b}
    output = img.copy()
    if gain:
        for dest, ext, core in _stripes(img.shape[0], feather_px + 3):
            if not edit[dest].any():
                continue
            stripe = img[ext]
            gray = cv2.cvtColor(stripe, cv2.COLOR_BGR2GRAY).astype(np.float32)
            base = cv2.bilateralFilter(gray, 5, 24., 1.4)
            residual = (gray - base)[core]
            # Suppress sub-DN jitter and cap large edge responses; do not create
            # texture in originally constant regions. Equal BGR offsets preserve hue.
            delta = np.sign(residual) * np.clip(np.abs(residual) - .35, 0., 9.)
            distance = cv2.distanceTransform(edit[ext].astype(np.uint8), cv2.DIST_L2, 5)[core]
            weight = np.clip((distance - 1.) / feather_px, 0., 1.)
            weight = weight * weight * (3. - 2. * weight)
            proposed = np.rint(stripe[core] + (gain * weight * delta)[..., None])
            # No new local extrema in *any* channel (not just luminance).
            output[dest] = np.clip(proposed, cv2.erode(stripe, _KERNEL)[core],
                                   cv2.dilate(stripe, _KERNEL)[core]).astype(np.uint8)
    return (output, diagnostics) if return_info else output
