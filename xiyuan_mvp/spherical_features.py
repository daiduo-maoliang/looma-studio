"""Feature graph construction and shared-FoV initialization for SO(3) BA."""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from .errors import RegistrationError
from .spherical_pose import MatchEdge, _centers, _focals, relative_rotation, unit_rays


def _extract(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """SIFT on bounded rasters, restoring the exact pixel-centre resize map."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected uint8 BGR input frames")
    h, w = image.shape[:2]
    if min(h, w) < 16:
        raise ValueError("Frames are too small for SIFT")
    scale = min(1., 1200 / max(h, w))
    size = round(w*scale), round(h*scale)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1.:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    keypoints, desc = cv2.SIFT_create(nfeatures=3200, contrastThreshold=.025).detectAndCompute(gray, None)
    points = np.float32([p.pt for p in keypoints]).reshape(-1, 2)
    return points, desc, np.array([w/size[0], h/size[1]])


def _match(i: int, j: int, features: list[tuple], shapes: Sequence[Sequence[int]]) -> MatchEdge | None:
    a, da, sa = features[i]
    b, db, sb = features[j]
    if da is None or db is None or min(len(da), len(db)) < 12:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    candidates = sorted((p for p, q in pairs if p.distance < .77*q.distance),
                        key=lambda m: m.distance)
    # SIFT can emit multiple orientations at exactly the same physical point.
    aa, bb, seen_a, seen_b = [], [], set(), set()
    for m in candidates:
        x, y = a[m.queryIdx], b[m.trainIdx]
        ka, kb = tuple(x.round().astype(int)), tuple(y.round().astype(int))
        if ka not in seen_a and kb not in seen_b:
            aa.append(x)
            bb.append(y)
            seen_a.add(ka)
            seen_b.add(kb)
    if len(aa) < 12:
        return None
    src, dst = np.asarray(aa), np.asarray(bb)
    H, keep = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3., maxIters=3000, confidence=.999)
    if H is None or keep is None or not np.isfinite(H).all():
        return None
    ok = keep.ravel() != 0
    if ok.sum() < max(12, .18*len(src)):
        return None
    src, dst = src[ok], dst[ok]
    z = H[2] @ np.r_[src.mean(0), 1.]
    if abs(z) < 1.e-8 or np.linalg.det(H)/z**3 <= 0:
        return None
    for pts, s, k in ((src, sa, i), (dst, sb, j)):
        area = cv2.contourArea(cv2.convexHull(pts)) * np.prod(s)
        if area < .0015 * shapes[k][0]*shapes[k][1]:
            return None
    # Keep a deterministic sample across the ranked inliers, not just
    # the best descriptor distances (which can cluster in a single corner).
    sample = np.linspace(0, len(src)-1, min(240, len(src)), dtype=int)
    return MatchEdge(i, j, (src[sample]+.5)*sa-.5, (dst[sample]+.5)*sb-.5)


def _transfer_errors(xi: np.ndarray, xj: np.ndarray, fi: float, fj: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Independent bidirectional native-pixel errors after a Wahba fit."""
    a, b = unit_rays(xi, fi), unit_rays(xj, fj)
    R = relative_rotation(a, b)
    aa, bb = b @ R.T, a @ R
    di = aa[:, :2] * (fi/np.maximum(aa[:, 2:], 1.e-6)) - xi
    dj = bb[:, :2] * (fj/np.maximum(bb[:, 2:], 1.e-6)) - xj
    return np.sqrt((np.sum(di*di, axis=1) + np.sum(dj*dj, axis=1))*.5), R


def _auto_focal(edges: Sequence[MatchEdge], centers: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Profile the shared log(f/width), eliminating each relative R by SVD.

    This evaluates *pixel* transfer, not raw angular error (which spuriously
    shrinks at very large f). Small or no rotations cannot calibrate a lens;
    for a flat cost landscape only, start at a conventional 60-degree FoV.
    """
    data = [(e.points_i-centers[e.i], e.points_j-centers[e.j], widths[e.i], widths[e.j])
            for e in edges]

    def profile(log_scale: float) -> float:
        k = float(np.exp(log_scale))
        costs = []
        for x, y, w1, w2 in data:
            err, _ = _transfer_errors(x, y, k*w1, k*w2)
            # Robust against both residual feature outliers and a bad graph
            # edge. Normalize unequal original resolutions for this fit.
            costs.append(np.median(err) / np.sqrt(w1*w2))
        return float(np.median(costs))

    grid = np.linspace(np.log(.23), np.log(3.5), 19)
    scores = np.array([profile(v) for v in grid])
    if np.ptp(scores) < 1.e-8:
        return widths * np.sqrt(3.) / 2.
    k = int(np.argmin(scores))
    bounds = (grid[max(0, k-1)], grid[min(len(grid)-1, k+1)])
    opt = minimize_scalar(profile, bounds=bounds, method='bounded', options={'xatol': 2.e-5})
    return widths * np.exp(opt.x)


def build_graph(images: Sequence[np.ndarray], focal_px: float | Sequence[float] | None,
                fov_deg: float | Sequence[float] | None, adjacent_only: bool = False
                ) -> tuple[list[MatchEdge], np.ndarray, np.ndarray]:
    n = len(images)
    if n < 2:
        raise ValueError("A spherical panorama needs at least two frames")
    shapes = [im.shape for im in images]
    centers = _centers(shapes)
    widths = 2*centers[:, 0] + 1.
    f = None
    if focal_px is not None:
        if fov_deg is not None:
            raise ValueError("Specify either focal_px or fov_deg, not both")
        f = _focals(focal_px, n)
    elif fov_deg is not None:
        deg = np.broadcast_to(np.asarray(fov_deg, float), (n,))
        if np.any((deg <= 0.) | (deg >= 180.)) or not np.isfinite(deg).all():
            raise ValueError("Horizontal FoV must be strictly between 0 and 180 degrees")
        f = .5*widths / np.tan(np.deg2rad(deg)*.5)
    features = [_extract(im) for im in images]
    pairs = ((i, i+1) for i in range(n-1)) if adjacent_only else combinations(range(n), 2)
    candidates = [e for i, j in pairs if (e := _match(i, j, features, shapes)) is not None]
    if not candidates:
        raise RegistrationError("No geometrically supported spherical overlaps")
    if f is None:
        f = _auto_focal(candidates, centers, widths)
    supported = []
    for e in candidates:
        err, _ = _transfer_errors(e.points_i - centers[e.i], e.points_j - centers[e.j],
                                  f[e.i], f[e.j])
        # The homography check above includes general planar scenes. Require
        # the retained observations also support *pure camera rotation*.
        threshold = max(3., .009 * np.sqrt(widths[e.i]*widths[e.j]))
        ok = err < threshold
        if ok.sum() < max(10, .40*len(err)):
            continue
        edge = MatchEdge(e.i, e.j, e.points_i[ok], e.points_j[ok])
        a = unit_rays(edge.points_i - centers[e.i], f[e.i])
        b = unit_rays(edge.points_j - centers[e.j], f[e.j])
        supported.append((edge, relative_rotation(a, b)))

    # Prefer adjacent edges for a faithful sequential initializer. If an
    # adjacent overlap is absent, connect it by the nearest supported chord.
    r = np.tile(np.eye(3), (n, 1, 1))
    reached, tree = {0}, set()
    choices = sorted(supported, key=lambda t: (t[0].j-t[0].i, -len(t[0].points_i)))
    while len(reached) < n:
        for e, R in choices:
            if (e.i in reached) != (e.j in reached):
                if e.i in reached:
                    r[e.j] = r[e.i] @ R
                else:
                    r[e.i] = r[e.j] @ R.T
                reached.update((e.i, e.j))
                tree.add((e.i, e.j))
                break
        else:
            raise RegistrationError("Disconnected spherical overlap graph; add textured intermediate views")
    edges = []
    for e, R in supported:
        delta = Rotation.from_matrix(R.T @ r[e.i].T @ r[e.j]).magnitude()
        # Reject a repeated facade matching the wrong azimuth. Tolerance
        # permits accumulated drift proportional to chain length.
        if (e.i, e.j) in tree or np.rad2deg(delta) < min(65., 15.+2*(e.j-e.i)):
            edges.append(e)
    return edges, r, f
