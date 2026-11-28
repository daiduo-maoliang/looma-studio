"""Unordered planar overlap graph and robust, anchored 2-D pose adjustment.

Transforms and match coordinates use native pixel centers (x,y); H_ij maps
tile i to j. Graph order is content-based, node identifiers are input indices.
No camera grid, filenames, capture order or known tile dimensions are inferred
from metadata. Diagonally touching tiles are edges if they *actually* overlap.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import blake2b
from itertools import combinations
from typing import Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

_MODELS = ("similarity", "affine", "homography")


@dataclass
class OverlapEdge:
    """Verified pixel correspondences, relative pose and positive MST weight."""
    i: int
    j: int
    H_ij: np.ndarray
    points_i: np.ndarray
    points_j: np.ndarray
    inliers: int
    confidence: float


@dataclass
class TileGraph:
    shapes: list[tuple[int, int]]
    edges: list[OverlapEdge]
    model: str
    keys: list[bytes]  # stable content keys for tie breaking
    cycle_rejections: int = 0


@dataclass
class GeometryResult:
    """All poses map a native tile to the same unshifted anchor pixel frame."""
    mst_transforms: list[np.ndarray]
    transforms: list[np.ndarray]
    anchor: int
    tree_edges: list[tuple[int, int]]
    metrics: dict[str, float | int | str | None]


def _xy(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    z = p @ H[2, :2] + H[2, 2]
    # Finite residuals even for a rejected trial step across a projective pole.
    z = np.where(np.abs(z) < 1e-10, np.copysign(1e-10, z), z)
    return (p @ H[:2, :2].T + H[:2, 2]) / z[:, None]


def _corners(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return np.array([[0., 0.], [w-1., 0.], [w-1., h-1.], [0., h-1.]])


def _safe(H: np.ndarray, shape: tuple[int, int]) -> bool:
    if H is None or not np.isfinite(H).all():
        return False
    p = _corners(shape)
    z = p @ H[2, :2] + H[2, 2]
    if z.min() * z.max() <= 0 or np.abs(z).min() < .25*np.abs(z).max():
        return False
    q = _xy(H, p)
    # Edge lengths alone miss a nearly collinear pair of long shear axes.
    jac = (H[:2, :2] - q[:, :, None]*H[2, :2]) / z[:, None, None]
    scales = np.linalg.svd(jac, compute_uv=False)
    return np.linalg.det(H) / z[0]**3 > 0 and scales.min() > .18 and scales.max() < 5.


@dataclass
class _Features:
    gray: np.ndarray
    xy: np.ndarray
    desc: np.ndarray | None
    key: bytes
    scale: np.ndarray  # native -> feature pixel centers


def _features(im: np.ndarray, limit: int) -> _Features:
    h, w = im.shape[:2]
    s = min(1., 1440/max(h, w))
    size = (max(1, round(w*s)), max(1, round(h*s)))
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if s < 1:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    key = blake2b(gray, digest_size=16).digest()
    kp, desc = cv2.SIFT_create(nfeatures=limit, contrastThreshold=.018).detectAndCompute(gray, None)
    xy = np.array([k.pt for k in kp], dtype=np.float64).reshape(-1, 2)
    sx, sy = size[0]/w, size[1]/h
    scale = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    return _Features(gray, _xy(np.linalg.inv(scale), xy), desc, key, scale)


def _fit(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray | None:
    """Unweighted refit after consensus. Similarities cannot reflect."""
    if mode == "homography":
        return cv2.findHomography(a, b, 0)[0]
    if mode == "affine":
        m, _, rank, _ = np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)
        return np.vstack([m.T, [0., 0., 1.]]) if rank == 3 else None
    u, v = a-a.mean(axis=0), b-b.mean(axis=0)
    d = max(1e-12, (u*u).sum())
    c, s = (u*v).sum()/d, (u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]).sum()/d
    A = np.array([[c, -s], [s, c]])
    return np.vstack((np.c_[A, b.mean(axis=0)-A@a.mean(axis=0)], [0., 0., 1.]))


def _choose(a: np.ndarray, b: np.ndarray, shape: tuple[int, int], threshold: float) -> str:
    """Require a material held-out error reduction before adding DOFs."""
    if len(a) < 16:
        return "similarity"
    valid = np.arange(len(a)) % 4 == 0
    best, error = "similarity", np.inf
    for mode in _MODELS:
        H = _fit(a[~valid], b[~valid], mode)
        if not _safe(H, shape):
            continue
        e = np.percentile(np.linalg.norm(_xy(H, a[valid])-b[valid], axis=1), 75)
        if e + .045*threshold < .85*error:
            best, error = mode, e
    return best


def _photometric(a: _Features, b: _Features, H: np.ndarray) -> float:
    """Reject local false consensuses unsupported by the larger common field."""
    h, w = a.gray.shape
    sh, sw = b.gray.shape
    spacing = max(1, max(h, w)//128)
    yy, xx = np.mgrid[1:h-1:spacing, 1:w-1:spacing]
    p = np.c_[xx.ravel(), yy.ravel()]
    q = _xy(b.scale @ H @ np.linalg.inv(a.scale), p)
    keep = np.all(q >= 1, axis=1) & np.all(q < [sw-2, sh-2], axis=1)
    if keep.sum() < 20:
        return -1.
    # Bilinear interpolation lets the photometric test see subpixel alignment.
    x = a.gray[p[keep, 1], p[keep, 0]].astype(float)
    qx, qy = q[keep].T
    u, v = qx.astype(int), qy.astype(int)
    fx, fy = qx-u, qy-v
    y = ((1-fx)*(1-fy)*b.gray[v, u] + fx*(1-fy)*b.gray[v, u+1]
         + (1-fx)*fy*b.gray[v+1, u] + fx*fy*b.gray[v+1, u+1])
    x -= x.mean()
    y -= y.mean()
    return float((x*y).sum()/max(1e-12, np.linalg.norm(x)*np.linalg.norm(y)))


def _match(i: int, j: int, feats: list[_Features], shapes: list[tuple[int, int]],
           mode: str) -> tuple[OverlapEdge, str] | None:
    a, b = feats[i], feats[j]
    if any(d is None or len(d) < 8 for d in (a.desc, b.desc)):
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def ratio(d1: np.ndarray, d2: np.ndarray) -> dict[int, int]:
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(d1, d2, k=2)
                if m.distance < .79*n.distance}
    fwd, rev = ratio(a.desc, b.desc), ratio(b.desc, a.desc)
    pairs = [(s, t) for s, t in fwd.items() if rev.get(t) == s]
    if len(pairs) < 8:
        return None
    s, t = np.array(pairs).T
    # SIFT returns multiple orientations for some keypoints: one geometric vote.
    _, k = np.unique(a.xy[s].round(2), axis=0, return_index=True)
    p, q = a.xy[s[k]], b.xy[t[k]]
    if len(p) < 8:
        return None
    tol = 2.5/min(b.scale[0, 0], b.scale[1, 1])
    H, mask = cv2.findHomography(p, q, cv2.USAC_MAGSAC, tol, maxIters=2500, confidence=.999)
    if H is None or mask is None:
        return None
    good = mask.ravel().astype(bool)
    if good.sum() < max(8, .25*len(p)):
        return None
    ii, jj = p[good], q[good]
    for pts, shape in ((ii, shapes[i]), (jj, shapes[j])):
        if cv2.contourArea(cv2.convexHull(pts.astype(np.float32))) < .0015*np.prod(shape):
            return None
    selected = _choose(ii, jj, shapes[i], tol) if mode == "auto" else mode
    # A small corner overlap may be sound without supporting projective extrapolation.
    for m in reversed(_MODELS[:_MODELS.index(selected)+1]):
        H = _fit(ii, jj, m)
        if _safe(H, shapes[i]) and _safe(np.linalg.inv(H), shapes[j]):
            break
    else:
        return None
    # A similarity requested for a projective capture must not inherit every
    # homography inlier blindly. Verify the actual reported pose both ways.
    good_model = ((np.linalg.norm(_xy(H, ii) - jj, axis=1) <= tol)
                  & (np.linalg.norm(_xy(np.linalg.inv(H), jj) - ii, axis=1)
                     <= 2.5/min(a.scale[0, 0], a.scale[1, 1])))
    ii, jj = ii[good_model], jj[good_model]
    if len(ii) < max(8, .25*len(p)):
        return None
    if not good_model.all():
        H = _fit(ii, jj, m)
        if not _safe(H, shapes[i]) or not _safe(np.linalg.inv(H), shapes[j]):
            return None
    photo = _photometric(a, b, H)
    if photo < .38:
        return None
    confidence = float(len(ii) * np.sqrt(len(ii)/len(p)) * min(1., photo))
    return OverlapEdge(i, j, H/H[2, 2], ii, jj, len(ii), confidence), m


def _tree(graph: TileGraph) -> tuple[list[OverlapEdge], int, list[tuple[int, int, OverlapEdge]]]:
    n = len(graph.shapes)
    parents = list(range(n))
    def root(i: int) -> int:
        while parents[i] != i:
            i = parents[i]
        return i
    tree = []
    adj: list[list[tuple[int, OverlapEdge]]] = [[] for _ in range(n)]
    for e in sorted(graph.edges, key=lambda e: (-e.confidence, graph.keys[e.i], graph.keys[e.j])):
        i, j = root(e.i), root(e.j)
        if i != j:
            parents[i] = j
            tree.append(e)
            adj[e.i].append((e.j, e))
            adj[e.j].append((e.i, e))
    if len(tree) != n-1:
        raise ValueError("Disconnected 2D overlap graph: add overlapping, textured tiles")
    def walk(i: int):
        queue = deque([(i, -1, 0)])
        steps, depths = [], []
        while queue:
            j, parent, d = queue.popleft()
            depths.append(d)
            for k, edge in adj[j]:
                if k != parent:
                    steps.append((k, j, edge))
                    queue.append((k, j, d+1))
        return (max(depths), sum(depths), graph.keys[i]), steps
    anchor = min(range(n), key=lambda i: walk(i)[0])
    return tree, anchor, walk(anchor)[1]


def _initialize(graph: TileGraph) -> tuple[list[OverlapEdge], int, list[np.ndarray]]:
    tree, anchor, steps = _tree(graph)
    mst = [np.eye(3) for _ in graph.shapes]
    for i, parent, e in steps:
        H = mst[parent] @ (e.H_ij if i == e.i else np.linalg.inv(e.H_ij))
        if not _safe(H, graph.shapes[i]):
            raise ValueError("Unstable MST footprint; try the similarity model")
        mst[i] = H/H[2, 2]
    return tree, anchor, mst


def _verify_cycles(graph: TileGraph) -> TileGraph:
    """Veto repeated-texture aliases, not the small drifts we want to adjust.

    A chord can be vetoed only if *every* link along its independent tree path
    has >=2.5x the evidence. Require 80% of its inliers to grossly disagree in
    native pixels, with tolerance increasing with tile size and path length.
    The spanning tree, credible long-range closures, and uncertain ties survive.
    """
    tree, _, poses = _initialize(graph)
    on_tree = {(e.i, e.j) for e in tree}
    adj = [[] for _ in poses]
    for e in tree:
        adj[e.i].append((e.j, e.confidence))
        adj[e.j].append((e.i, e.confidence))
    paths: dict[int, dict[int, tuple[int, float]]] = {}
    inv = np.linalg.inv(poses)
    kept = []
    for e in graph.edges:
        if (e.i, e.j) not in on_tree:
            if e.i not in paths:
                estimates = {e.i: (0, np.inf)}
                queue = [e.i]
                for node in queue:
                    hops, weight = estimates[node]
                    for nxt, w in adj[node]:
                        if nxt not in estimates:
                            estimates[nxt] = hops+1, min(w, weight)
                            queue.append(nxt)
                paths[e.i] = estimates
            hops, bottleneck = paths[e.i][e.j]
            if bottleneck >= 2.5*e.confidence:
                ij = _xy(inv[e.j] @ poses[e.i], e.points_i) - e.points_j
                ji = _xy(inv[e.i] @ poses[e.j], e.points_j) - e.points_i
                dist = np.sqrt(.5*((ij*ij).sum(axis=1) + (ji*ji).sum(axis=1)))
                size = max(*graph.shapes[e.i], *graph.shapes[e.j])
                if np.quantile(dist, .20) > max(8., .04*size)*np.sqrt(hops):
                    continue
        kept.append(e)
    return TileGraph(graph.shapes, kept, graph.model, graph.keys, len(graph.edges)-len(kept))


def discover_2d_overlap_graph(images: Sequence[np.ndarray], *, model: str = "auto",
                              max_features: int = 3500) -> TileGraph:
    """Match every pair; raise ValueError rather than silently drop isolated tiles.

    Auto selects the simplest global family supported by per-edge held-out
    residuals. A valid simpler pose on a weak edge is also a member of the more
    flexible family, so no unsafe per-edge extrapolation is required.
    """
    if model not in (*_MODELS, "auto"):
        raise ValueError("model must be auto, similarity, affine or homography")
    if len(images) < 2 or max_features < 8:
        raise ValueError("Expected at least two tiles and eight features")
    if any(not isinstance(im, np.ndarray) or im.ndim != 3 or im.shape[2] != 3
           or im.dtype != np.uint8 or min(im.shape[:2]) < 8 for im in images):
        raise ValueError("Expected non-empty uint8 BGR tiles, at least 8x8")
    shapes = [im.shape[:2] for im in images]
    feats = [_features(im, max_features) for im in images]
    keys = [f.key for f in feats]
    edges, models = [], []
    for i, j in combinations(sorted(range(len(images)), key=keys.__getitem__), 2):
        match = _match(i, j, feats, shapes, model)
        if match is not None:
            edge, m = match
            edges.append(edge)
            models.append(m)
    selected = max(models, key=_MODELS.index, default="similarity") if model == "auto" else model
    graph = TileGraph(shapes, edges, selected, keys)
    _tree(graph)  # do not misinterpret lack of connectivity as a model failure
    if model == "auto":
        # Even safe local projective fits can put a pole inside a remote tile
        # after composition. Try a less flexible family before allocating a canvas.
        while True:
            try:
                _initialize(graph)
                break
            except ValueError:
                if graph.model == "similarity":
                    raise
            lower = _MODELS[_MODELS.index(graph.model)-1]
            replacements = []
            for edge in edges:
                a, b = edge.points_i, edge.points_j
                H = _fit(a, b, lower)
                if not _safe(H, shapes[edge.i]) or not _safe(np.linalg.inv(H), shapes[edge.j]):
                    continue
                photo = _photometric(feats[edge.i], feats[edge.j], H)
                if photo >= .38:
                    replacements.append(OverlapEdge(edge.i, edge.j, H, a, b, len(a),
                                                    edge.confidence * photo))
            graph = TileGraph(shapes, replacements, lower, keys)
    graph = _verify_cycles(graph)
    if model == "auto" and graph.model == selected:
        # A vetoed alias must not alone promote the global model to projective.
        families = {(e.i, e.j): m for e, m in zip(edges, models)}
        graph.model = max((families[e.i, e.j] for e in graph.edges), key=_MODELS.index)
    return graph


def _pack(H: np.ndarray, model: str) -> np.ndarray:
    H = H/H[2, 2]
    if model == "similarity":
        return H[[0, 1, 0, 1], [0, 0, 2, 2]]
    return H.ravel()[:6 if model == "affine" else 8]


def _unpack(p: np.ndarray, model: str) -> np.ndarray:
    if model == "similarity":
        a, b, x, y = p
        return np.array([[a, -b, x], [b, a, y], [0., 0., 1.]])
    return np.r_[p, [0., 0., 1.] if model == "affine" else 1.].reshape(3, 3)


def _adjust(graph: TileGraph, mst: list[np.ndarray], anchor: int) -> tuple[list[np.ndarray], int]:
    # Pixel-centered coordinates divided by a *common* scale condition projective
    # coefficients without changing the family for rectangular/mixed-size tiles.
    s = max(max(shape) for shape in graph.shapes)
    norm = [np.array([[1, 0, -(w-1)/2], [0, 1, -(h-1)/2], [0, 0, s]])/s
            for h, w in graph.shapes]
    denorm = np.linalg.inv(norm)
    order = [i for i in sorted(range(len(mst)), key=graph.keys.__getitem__) if i != anchor]
    params = np.array([_pack(norm[anchor] @ mst[i] @ denorm[i], graph.model) for i in order])
    d = params.shape[1]
    points = []
    for e in graph.edges:
        # Deterministic stratification along source x; cap optimizer work only.
        # Reported metrics always evaluate *all* geometrically verified inliers.
        ids = np.argsort(e.points_i[:, 0], kind="stable")
        k = ids[np.linspace(0, len(ids)-1, min(320, len(ids))).astype(int)]
        points.append((_xy(norm[e.i], e.points_i[k]), _xy(norm[e.j], e.points_j[k])))
    sparsity = lil_matrix((sum(4*len(p) for p, _ in points), params.size), dtype=bool)
    row = 0
    for e, (p, _) in zip(graph.edges, points):
        for i in (e.i, e.j):
            if i != anchor:
                col = order.index(i)*d
                sparsity[row:row+4*len(p), col:col+d] = True
        row += 4*len(p)

    def matrices(x: np.ndarray) -> list[np.ndarray]:
        poses = [np.eye(3)]*len(mst)
        for i, p in zip(order, x.reshape(-1, d)):
            poses[i] = _unpack(p, graph.model)
        return poses

    def residual(x: np.ndarray) -> np.ndarray:
        H = matrices(x)
        try:
            inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return np.full(row, 1e10)
        # Forward and reverse reprojection via a shared anchor gauge, in pixels
        # of the receiving tile. A (wrong) shrinking mosaic cannot lower cost.
        parts = []
        for e, (p, q) in zip(graph.edges, points):
            parts.extend([_xy(inv[e.j] @ H[e.i], p)-q, _xy(inv[e.i] @ H[e.j], q)-p])
        return np.concatenate(parts).ravel()*s

    sol = least_squares(residual, params.ravel(), jac_sparsity=sparsity.tocsr(),
                        loss="soft_l1", f_scale=.75, x_scale="jac", max_nfev=60,
                        ftol=1e-8, xtol=1e-8)
    poses = [denorm[anchor] @ m @ frame for m, frame in zip(matrices(sol.x), norm)]
    if not all(_safe(H, sh) for H, sh in zip(poses, graph.shapes)):
        raise ValueError("Unstable adjusted 2D footprint; try the similarity model")
    poses[anchor] = np.eye(3)
    return [H/H[2, 2] for H in poses], int(sol.nfev)


def _metric_pair(graph: TileGraph, mst: list[np.ndarray], refined: list[np.ndarray],
                 tree: set[tuple[int, int]]) -> dict[str, int | float | None]:
    loop = [[], []]
    junction = [[], []]
    inv_mst, inv_refined = np.linalg.inv(mst), np.linalg.inv(refined)
    # Skip coverage tests against far-away footprints in a large grid.
    bounds = [(_xy(H, _corners(sh)).min(axis=0), _xy(H, _corners(sh)).max(axis=0))
              for H, sh in zip(mst, graph.shapes)]
    for e in graph.edges:
        diffs = []
        for k, (poses, inverse) in enumerate(((mst, inv_mst), (refined, inv_refined))):
            qi, qj = _xy(poses[e.i], e.points_i), _xy(poses[e.j], e.points_j)
            if not diffs:
                xy = (qi+qj)/2
                count = np.zeros(len(xy), dtype=int)
                lo, hi = xy.min(axis=0), xy.max(axis=0)
                for V, (h, w), (a, b) in zip(inv_mst, graph.shapes, bounds):
                    if np.any(lo > b) or np.any(hi < a):
                        continue
                    u, v = _xy(V, xy).T
                    count += (u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)
                four_way = count >= 4
            diffs.append(np.sum((qi-qj)**2, axis=1))
            if (e.i, e.j) not in tree:
                dj = _xy(inverse[e.j] @ poses[e.i], e.points_i) - e.points_j
                di = _xy(inverse[e.i] @ poses[e.j], e.points_j) - e.points_i
                loop[k].append(.5*((di*di).sum(axis=1) + (dj*dj).sum(axis=1)))
        for k, d2 in enumerate(diffs):
            # Fixed match population in both comparisons, all in anchor pixels.
            junction[k].append(d2[four_way])
    metrics = {}
    for label, collection in (("loop", loop), ("junction", junction)):
        for tag, errors in zip(("mst", "global"), collection):
            count = sum(map(len, errors))
            metrics[label+"_match_count"] = count
            metrics[tag+"_"+label+"_rmse_px"] = (
                float(np.sqrt(sum(float(x.sum()) for x in errors)/count)) if count else None)
    return metrics


def optimize_2d_global_transforms(graph: TileGraph, *, refine: bool = True) -> GeometryResult:
    """Initialize at the central node of a maximum-confidence spanning tree.

    Joint Soft-L1 bundle adjustment optimizes symmetric transfer errors on all
    verified edges, not just cycles. Loop RMSE pools forward and reverse transfer
    errors in tile pixels. Junction RMSE measures anchor-canvas discrepancies of
    points in four or more MST footprints (membership held fixed in both runs).
    None means no such observations.
    """
    tree, anchor, mst = _initialize(graph)
    transforms, nfev = _adjust(graph, mst, anchor) if refine else (mst, 0)
    tree_edges = [(e.i, e.j) for e in tree]
    metrics = _metric_pair(graph, mst, transforms, set(tree_edges))
    metrics.update(model=graph.model, optimizer_nfev=nfev, loop_edge_count=len(graph.edges)-len(tree),
                   rejected_cycle_aliases=graph.cycle_rejections)
    return GeometryResult(mst, transforms, anchor, tree_edges, metrics)
