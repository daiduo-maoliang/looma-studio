"""Image observations for board-free calibration; no geometry truth is consumed."""
from __future__ import annotations

import cv2
import numpy as np


def _small_gray(img: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    if img.dtype != np.uint8 or img.ndim not in (2, 3):
        raise ValueError("calibration expects uint8 gray, BGR or BGRA")
    if img.ndim == 2:
        gray = img
    elif img.shape[2] == 1:
        gray = img[:, :, 0]
    elif img.shape[2] in (3, 4):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("calibration expects uint8 gray, BGR or BGRA")
    h, w = gray.shape
    ratio = min(1., limit/max(w, h))
    dims = (max(2, round(ratio*w)), max(2, round(ratio*h)))
    small = cv2.resize(gray, dims, interpolation=cv2.INTER_AREA) if dims != (w, h) else gray
    return small, np.array([w/dims[0], h/dims[1]])


def _sift(image: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    gray, scale = _small_gray(image, 1500)
    small_mask = None
    if mask is not None:
        if mask.shape != image.shape[:2]:
            raise ValueError("calibration mask must match the image")
        small_mask = cv2.resize((mask != 0).astype("B"), gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
    kp, d = cv2.SIFT_create(nfeatures=4200).detectAndCompute(gray, small_mask)
    pts = np.array([k.pt for k in kp], dtype=float).reshape(-1, 2)
    return (pts+.5)*scale-.5, d


def pair_observations(img_a: np.ndarray, img_b: np.ndarray, mask_a: np.ndarray | None,
                      mask_b: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    a, da = _sift(img_a, mask_a)
    b, db = _sift(img_b, mask_b)
    if da is None or db is None or min(len(da), len(db)) < 2:
        return a[:0], b[:0]
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(db, da, k=2)
    rev = matcher.match(da, db)
    back = {m.queryIdx:m.trainIdx for m in rev}
    good = sorted((m for m, n in knn if m.distance < .78*n.distance and
                   back[m.trainIdx] == m.queryIdx), key=lambda m:m.distance)
    return a[[m.trainIdx for m in good]], b[[m.queryIdx for m in good]]


def _walk(edge: np.ndarray, gx: np.ndarray, gy: np.ndarray, start: np.ndarray,
          slope: float, step: int, polarity: int) -> list[tuple[int, int]]:
    """Continue a short LSD tangent over curved Canny pixels and small junction gaps.

    Here t is always the dominant axis. Predict the next normal coordinate
    with a smoothed local slope; require a compatible gradient on every hit.
    """
    hits: list[tuple[int, int]] = []
    t0, z0 = start
    last_t, last_z = t0, z0
    for t in range(int(t0), edge.shape[1] if step > 0 else -1, step):
        pred = last_z + slope*(t-last_t)
        gap = abs(t-last_t)
        if gap > 13:
            break
        mid = round(pred)
        band = 2 if gap < 5 else 3
        lo, hi = max(1, mid-band), min(edge.shape[0]-1, mid+band+1)
        if lo >= hi:
            break
        ys = np.flatnonzero(edge[lo:hi, t])+lo
        if not ys.size:
            continue
        # Tangent (1,slope) approximately orthogonal to the local gradient.
        dot = gy[ys, t]-slope*gx[ys, t]
        cross = gx[ys, t]+slope*gy[ys, t]
        ys = ys[(polarity*dot > 0) & (np.abs(cross) < .7*np.abs(dot))]
        if not ys.size:
            continue
        z = int(ys[np.argmin(np.abs(ys-pred))])
        hits.append((t, z))
        if len(hits) > 4:
            t1, z1 = hits[max(0, len(hits)-7)]
            slope = .65*slope + .35*(z-z1)/(t-t1)
        last_t, last_z = t, z
    return hits


def edge_chains(img: np.ndarray) -> list[np.ndarray]:
    """Long, distinct, approximately linear edge chains in native pixel coordinates."""
    gray, scale = _small_gray(img, 1000)
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), .65)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1)
    high = max(20., float(np.percentile(np.hypot(gx, gy), 80)))
    edge = cv2.Canny(blur, .4*high, high, L2gradient=True)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(blur)[0]
    if lsd is None:
        return []
    segments = lsd.reshape(-1, 2, 2)
    lengths = np.linalg.norm(segments[:, 1]-segments[:, 0], axis=1)
    used = np.zeros_like(edge)
    result = []
    for ix in np.argsort(-lengths)[:360]:
        seg = segments[ix]
        dx, dy = seg[1]-seg[0]
        if lengths[ix] < max(9., .018*min(h, w)):
            break
        flip = abs(dx) < abs(dy)
        seg = seg[:, ::-1] if flip else seg
        d = seg[1]-seg[0]
        slope = d[1]/d[0]
        e, x, y, busy = (edge.T, gy.T, gx.T, used.T) if flip else (edge, gx, gy, used)
        t, z = np.rint(seg.mean(axis=0)).astype(int)
        lo, hi = max(1, z-3), min(e.shape[0]-1, z+4)
        if lo >= hi or not 0 <= t < e.shape[1]:
            continue
        ys = np.flatnonzero(e[lo:hi, t])+lo
        if not len(ys):
            continue
        z = int(ys[np.argmin(abs(ys-z))])
        if busy[z, t]:
            continue
        polarity = int(np.sign(y[z, t]-slope*x[z, t]))
        start = np.array([t, z])
        left = _walk(e, x, y, start, slope, -3, polarity)
        right = _walk(e, x, y, start, slope, 3, polarity)
        points = np.array(left[::-1] + right[1:], dtype=float)
        if len(points) < 12 or np.linalg.norm(points[-1]-points[0]) < .17*min(h, w):
            continue
        p = points[:, ::-1] if flip else points
        if np.mean(used[p[:, 1].astype(int), p[:, 0].astype(int)] != 0) > .45:
            continue
        # Reject tracks that bent around a corner or drifted into unrelated detail.
        _, sv, _ = np.linalg.svd(p-p.mean(axis=0), full_matrices=False)
        if sv[1] > .095*sv[0]:
            continue
        cv2.polylines(used, [p.astype("i")], False, 255, 4)
        idx = np.linspace(0, len(p)-1, 48)
        sampled = np.column_stack([np.interp(idx, np.arange(len(p)), v) for v in p.T])
        result.append((sampled+.5)*scale-.5)
        if len(result) >= 64:
            break
    return result
