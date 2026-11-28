"""Optional native-resolution CPU engine; no process-global OpenCV settings.

For a fair parallel/serial comparison, callers should set OpenCV's inner
thread count once at application startup, never from worker threads.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from typing import Sequence

import cv2
import numpy as np

from .hierarchical_seam import fast_hierarchical_optimal_seam, full_resolution_optimal_seam
from .multiband import _blend_tile, _mask8
from .stage_profiler import StageProfiler

__all__ = ["fast_hierarchical_optimal_seam", "full_resolution_optimal_seam",
           "tiled_multiband_blend", "full_canvas_multiband_blend",
           "parallel_extract_features", "StageProfiler"]


def _validate(a: np.ndarray, b: np.ndarray, masks: Sequence[np.ndarray], levels: int) -> int:
    if (a.ndim != 3 or a.shape != b.shape or a.shape[2] != 3 or 0 in a.shape
            or a.dtype != np.uint8 or b.dtype != np.uint8):
        raise ValueError("expected two equally sized nonempty uint8 BGR images")
    if any(m.shape != a.shape[:2] for m in masks):
        raise ValueError("mask and label dimensions must match the image")
    if isinstance(levels, bool) or not isinstance(levels, Integral) or not 4 <= levels <= 6:
        raise ValueError("levels must be an integer between 4 and 6")
    return min(int(levels)-1, (min(a.shape[:2])-1).bit_length())


def _labels(ma: np.ndarray, mb: np.ndarray, la: np.ndarray) -> tuple[np.ndarray, ...]:
    va, vb, la = _mask8(ma), _mask8(mb), _mask8(la)
    return va & vb, va | vb, va & ((vb == 0) | la), vb


def _composite(a: np.ndarray, b: np.ndarray, vb: np.ndarray, owner: np.ndarray,
               out: np.ndarray) -> None:
    cv2.copyTo(b, vb, out)
    cv2.copyTo(a, owner, out)


def _correct(delta: np.ndarray, out: np.ndarray, overlap: np.ndarray) -> None:
    np.add(delta, out, out=delta)
    np.rint(delta, out=delta)
    np.clip(delta, 0, 255, out=delta)
    cv2.copyTo(delta.astype(np.uint8), overlap, out)


def full_canvas_multiband_blend(a: np.ndarray, b: np.ndarray, mask_a: np.ndarray,
                                mask_b: np.ndarray, label_a: np.ndarray,
                                levels: int = 5) -> np.ndarray:
    """Whole-canvas reference: one full pyramid; same bands and border rules."""
    depth = _validate(a, b, (mask_a, mask_b, label_a), levels)
    overlap, union, owner, vb = _labels(mask_a, mask_b, label_a)
    out = np.zeros_like(a)
    _composite(a, b, vb, owner, out)
    if depth and np.any(overlap):
        delta = _blend_tile(a, b, overlap, union, owner, depth)
        _correct(delta, out, overlap)
    return out


def tiled_multiband_blend(a: np.ndarray, b: np.ndarray, mask_a: np.ndarray,
                          mask_b: np.ndarray, label_a: np.ndarray, levels: int = 5,
                          *, tile_size: int = 512) -> np.ndarray:
    """Stream halo-padded pyramid tiles; only output is allocated canvas-wide.

    The band count includes the finest band, hence L-1 reductions. Reduction
    and expansion each have radius two; halo=4*2**(L-1)=2**(L+1) covers both
    support footprints. Tile origins snap to the global coarsest grid.
    """
    depth = _validate(a, b, (mask_a, mask_b, label_a), levels)
    if isinstance(tile_size, bool) or not isinstance(tile_size, Integral) or tile_size < 1:
        raise ValueError("tile_size must be a positive integer")
    lattice = 1 << depth
    side = ((int(tile_size) + lattice-1) // lattice) * lattice
    halo = 4*lattice
    out = np.zeros(a.shape, np.uint8)
    h, w = a.shape[:2]
    for y in range(0, h, side):
        for x in range(0, w, side):
            y1, x1 = min(h, y+side), min(w, x+side)
            cell = np.s_[y:y1, x:x1]
            y0, x0 = max(0, y-halo), max(0, x-halo)
            roi = np.s_[y0:min(h, y1+halo), x0:min(w, x1+halo)]
            crop = np.s_[y-y0:y1-y0, x-x0:x1-x0]
            overlap, union, owner, vb = _labels(mask_a[roi], mask_b[roi], label_a[roi])
            _composite(a[cell], b[cell], vb[crop], owner[crop], out[cell])
            if (not depth or not np.any(overlap[crop]) or not np.any(owner)
                    or cv2.countNonZero(union) == cv2.countNonZero(owner)):
                continue
            delta = _blend_tile(a[roi], b[roi], overlap, union, owner, depth)
            _correct(delta[crop], out[cell], overlap[crop])
            del delta
    return out


def parallel_extract_features(images: Sequence[np.ndarray], method: str = "SIFT", *,
                              max_workers: int | None = None, nfeatures: int = 2000
                              ) -> list[tuple[Sequence[cv2.KeyPoint], np.ndarray | None]]:
    """Ordered (keypoints, descriptors); each call owns its native detector.

    No shared RNG/detector state; max_workers=1 runs the same kernel inline.
    Default to at most four independent detectors to bound concurrent scratch.
    """
    method = method.upper()
    if method not in {"SIFT", "ORB"}:
        raise ValueError("method must be SIFT or ORB")
    if not isinstance(nfeatures, Integral) or isinstance(nfeatures, bool) or nfeatures < 1:
        raise ValueError("nfeatures must be a positive integer")
    if max_workers is not None and (not isinstance(max_workers, Integral) or
                                    isinstance(max_workers, bool) or max_workers < 1):
        raise ValueError("max_workers must be a positive integer")

    def extract(im: np.ndarray) -> tuple[Sequence[cv2.KeyPoint], np.ndarray | None]:
        if im.dtype != np.uint8 or im.size == 0:
            raise ValueError("expected nonempty uint8 images")
        if im.ndim == 3 and im.shape[2] == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        elif im.ndim != 2:
            raise ValueError("expected grayscale or BGR images")
        create = cv2.SIFT_create if method == "SIFT" else cv2.ORB_create
        return create(nfeatures=int(nfeatures)).detectAndCompute(im, None)

    workers = min(len(images), 4 if max_workers is None else int(max_workers))
    if workers <= 1:
        return [extract(im) for im in images]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(extract, images))
