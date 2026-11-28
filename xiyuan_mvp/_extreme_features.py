"""Private feature and coordinate primitives for the staged extreme matcher."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def rootsift_descriptors(descriptors: np.ndarray) -> np.ndarray:
    """L1-normalize each nonnegative SIFT histogram and take its square root.

    Nonempty, nonzero rows become unit-L2 vectors; empty and zero rows are
    valid. The input is never mutated.
    """
    hist = np.asarray(descriptors, dtype=np.float32)
    if hist.ndim != 2 or not np.isfinite(hist).all() or np.any(hist < 0):
        raise ValueError("expected a matrix of finite, nonnegative SIFT histograms")
    norms = hist.sum(axis=1, keepdims=True)
    return np.sqrt(np.divide(hist, norms, out=np.zeros_like(hist), where=norms > 0))


@dataclass
class Frame:
    gray: np.ndarray
    mask: np.ndarray | None
    # Maps native pixel centres to feature-image pixel centres.
    scale: np.ndarray
    levels: tuple[float, float, float]


def prepare(image: np.ndarray, mask: np.ndarray | None, limit: int) -> Frame:
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or not image.size:
        raise ValueError("expected a nonempty uint8 grayscale, BGR or BGRA image")
    h, w = image.shape[:2]
    if mask is not None:
        if mask.shape != (h, w):
            raise ValueError("validity mask must match the native image dimensions")
        mask = np.ascontiguousarray((mask != 0).astype(np.uint8) * 255)
    if image.ndim == 3:
        if image.shape[2] not in (3, 4):
            raise ValueError("expected three BGR or four BGRA channels")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = np.ascontiguousarray(image)
    shrink = min(1., limit / max(w, h))
    nw, nh = max(1, round(w * shrink)), max(1, round(h * shrink))
    if (nw, nh) != (w, h):
        gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
        if mask is not None:
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST_EXACT)
    sx, sy = nw / w, nh / h
    scale = np.array([[sx, 0, .5 * (sx - 1)], [0, sy, .5 * (sy - 1)], [0, 0, 1.]])
    pixels = gray[::3, ::3]
    if mask is not None:
        pixels = pixels[mask[::3, ::3] != 0]
    levels = np.percentile(pixels, (1, 50, 99)) if pixels.size else (0., 0., 0.)
    return Frame(gray, mask, scale, tuple(map(float, levels)))


def abnormal(frame: Frame) -> bool:
    low, med, high = frame.levels
    return med < 40 or med > 222 or high - low < 75


def enhanced(frame: Frame) -> np.ndarray:
    """Normalize exposure without treating quantization/read noise as texture."""
    gray = frame.gray
    lo, mid, hi = frame.levels
    if hi <= lo + 1:
        return gray
    if hi - lo < 75 or mid < 40:
        # Soft denoising before the large gain on night/veiling-glare images.
        gray = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), .75)
    stretched = np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0., 1.)
    base = np.rint(np.power(stretched, .9) * 255).astype(np.uint8)
    fine = cv2.createCLAHE(1.8, (12, 12)).apply(base)
    coarse = cv2.createCLAHE(2.0, (4, 4)).apply(base)
    # A log-domain centre-surround term handles slowly changing illumination.
    light = cv2.GaussianBlur(base.astype(np.float32), (0, 0), 12.)
    detail = np.log(base.astype(np.float32) + 16.) - np.log(light + 16.)
    return np.clip(.40 * base + .35 * coarse + .25 * fine + 18. * detail,
                   0, 255).astype(np.uint8)


@dataclass
class Features:
    xy: np.ndarray
    desc: np.ndarray

    def __len__(self) -> int:
        return len(self.xy)


def _rotation_view(gray: np.ndarray, mask: np.ndarray | None, tilt: float,
                   rotation: float, zoom: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate, anti-alias along the compressed axis, then tilt/zoom.

    Return a valid-pixel mask and the *actual* projective map including the
    pixel-centre offsets of resize. Blank corners never generate features.
    """
    h, w = gray.shape
    rot = cv2.getRotationMatrix2D((0., 0.), rotation, 1.)
    corners = np.float64([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1]])
    xy = corners @ rot[:, :2].T
    lo, hi = np.floor(xy.min(axis=0)), np.ceil(xy.max(axis=0))
    rw, rh = (hi - lo + 1).astype(int)
    rot[:, 2] = -lo
    image = cv2.warpAffine(gray, rot, (rw, rh), borderMode=cv2.BORDER_REPLICATE)
    valid = np.full((h, w), 255, np.uint8) if mask is None else mask
    valid = cv2.warpAffine(valid, rot, (rw, rh), flags=cv2.INTER_NEAREST)
    if tilt > 1.01:
        sy = .8 * np.sqrt(tilt * tilt - 1)
        kernel = cv2.getGaussianKernel(2 * int(np.ceil(3 * sy)) + 1, sy)
        image = cv2.sepFilter2D(image, -1, np.ones(1), kernel)
    nw, nh = max(1, round(rw * zoom)), max(1, round(rh * zoom / tilt))
    sx, sy = nw / rw, nh / rh
    resize = np.array([[sx, 0, .5*(sx-1)], [0, sy, .5*(sy-1)], [0, 0, 1.]])
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    valid = cv2.resize(valid, (nw, nh), interpolation=cv2.INTER_NEAREST_EXACT)
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return image, valid, resize @ np.vstack((rot, [0., 0., 1.]))


def detect(gray: np.ndarray, mask: np.ndarray | None, cap: int, contrast: float, *,
           tilt: float = 1., rotation: float = 0., zoom: float = 1.) -> Features:
    transform = None
    if tilt != 1. or zoom != 1.:
        gray, mask, transform = _rotation_view(gray, mask, tilt, rotation, zoom)
    if min(gray.shape) >= 12:
        detector = cv2.SIFT_create(nfeatures=cap, contrastThreshold=contrast)
        keypoints, desc = detector.detectAndCompute(gray, mask)
        if desc is not None:
            xy = np.float32([p.pt for p in keypoints])
            if transform is not None:
                xy = cv2.perspectiveTransform(xy[:, None], np.linalg.inv(transform))[:, 0]
            return Features(xy, rootsift_descriptors(desc))
    return Features(np.empty((0, 2), np.float32), np.empty((0, 128), np.float32))


def reciprocal(a: Features, b: Features, ratio: float) -> np.ndarray:
    """Nx5 rows (xA,yA,xB,yB,worst Lowe ratio); mutual unique NN in both directions."""
    if min(len(a), len(b)) < 2:
        return np.empty((0, 5), np.float32)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    # Symmetric ratio test also rejects the exact 0/0 tie in repetitive texture.
    def passing(q: Features, t: Features) -> dict[int, tuple[int, float]]:
        return {m.queryIdx: (m.trainIdx, m.distance / n.distance)
                for m, n in bf.knnMatch(q.desc, t.desc, k=2)
                if m.distance < ratio * n.distance}

    ab, ba = passing(a, b), passing(b, a)
    rows = [(*a.xy[i], *b.xy[j], max(score, ba[j][1]))
            for i, (j, score) in ab.items() if j in ba and ba[j][0] == i]
    return np.array(rows, dtype=np.float32).reshape(-1, 5)


def unique_matches(batches: list[np.ndarray], radius: float = 2.) -> np.ndarray:
    """Deduplicate orientations and repeated affine views at either end.

    Greedy by ratio distinctiveness with an exact radius test over neighbouring
    grid cells. Thus raw descriptor multiplicity cannot vote up a homography.
    """
    raw = np.concatenate(batches)
    grids: list[dict[tuple[int, int], list[tuple[float, float]]]] = [{}, {}]
    keep = []
    for idx in np.argsort(raw[:, 4], kind="stable"):
        a, b, c, d = map(float, raw[idx, :4])
        entries = [(grid, x, y, int(np.floor(x/radius)), int(np.floor(y/radius)))
                   for grid, (x, y) in zip(grids, ((a, b), (c, d)))]
        if any((px-x)**2 + (py-y)**2 < radius**2
               for grid, x, y, gx, gy in entries
               for ix in (gx-1, gx, gx+1) for iy in (gy-1, gy, gy+1)
               for px, py in grid.get((ix, iy), ())):
            continue
        keep.append(idx)
        for grid, x, y, gx, gy in entries:
            grid.setdefault((gx, gy), []).append((x, y))
    return raw[keep]
