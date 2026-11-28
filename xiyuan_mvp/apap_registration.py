"""APAP in the globally rectified coordinate system, with a certified inverse mesh.

A vertex at canvas position x estimates a local x -> G(b) projectivity by
weighted normalized DLT, where G = canvas_transform @ H_global. The global
prior in this chart is exactly identity. Only the *residual displacement* is
interpolated; G^{-1} is evaluated exactly per pixel, not approximated by cells.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .errors import RegistrationError


def _project(h, p):
    p = np.asarray(p, np.float64).reshape(-1, 2)
    q = p @ h[:2, :2].T + h[:2, 2]
    z = p @ h[2, :2] + h[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return q / z[:, None]


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _edges(v):
    top = v[:-1, 1:] - v[:-1, :-1]
    bottom = v[1:, 1:] - v[1:, :-1]
    left = v[1:, :-1] - v[:-1, :-1]
    right = v[1:, 1:] - v[:-1, 1:]
    return ((top, left), (top, right), (bottom, right), (bottom, left))


def _corner_determinants(vertices):
    """Four signed corner determinants per bilinear cell (twice triangle area)."""
    return np.stack([_cross(u, v) for u, v in _edges(vertices)], axis=-1)


def _gradient_norms(displacement, cell_size):
    """A bound on ||grad d||_2 per cell (convex norm, bilinear derivatives)."""
    sx, sy = cell_size
    norms = []
    for u, v in _edges(displacement):
        x, y = u / sx, v / sy
        f = np.sum(x*x + y*y, axis=-1)
        det = _cross(x, y)
        norms.append(np.sqrt(.5 * (f + np.sqrt(np.maximum(0., f*f - 4*det*det)))))
    return np.maximum.reduce(norms)


def _guard_displacement(vertices, delta, max_displacement):
    """Guard an axis-aligned regular inverse mesh, returning field and diagnostics.

    Corner signs alone do not rule out distant cells crossing. Enforce a global
    Lipschitz constant < 1 on d: |(x+d(x))-(y+d(y))| >= (1-L)|x-y|.
    This proves injectivity throughout the (convex) canvas, including between
    vertices. Mild local diffusion avoids sacrificing all parallax for one bad
    vertex. The last uniform line search provides the hard certificate.
    """
    base = np.asarray(vertices, np.float64)
    d = np.asarray(delta, np.float64).copy()
    size = (base[0, 1, 0] - base[0, 0, 0], base[1, 0, 1] - base[0, 0, 1])
    d[~np.isfinite(d).all(axis=2)] = 0.
    raw_folded = int(np.sum(_corner_determinants(base+d).min(axis=-1) <= 0))
    magnitude = np.linalg.norm(d, axis=-1, keepdims=True)
    d *= np.minimum(1., max_displacement / np.maximum(magnitude, 1.e-12))
    limit = .82
    for _ in range(5):
        bad = _gradient_norms(d, size) > limit
        if not bad.any():
            break
        nodes = np.zeros(d.shape[:2], dtype=bool)
        for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)):
            nodes[i:i+bad.shape[0], j:j+bad.shape[1]] |= bad
        # Preserve pinned outer edges; any residual violation is handled below.
        nodes[[0, -1], :] = False
        nodes[:, [0, -1]] = False
        smooth = cv2.GaussianBlur(d, (3, 3), .8, borderType=cv2.BORDER_REPLICATE)
        d[nodes] = smooth[nodes]
    largest = float(_gradient_norms(d, size).max())
    attenuation = min(1., limit / max(largest, 1.e-12))
    d *= attenuation
    ratios = _corner_determinants(base + d) / (size[0] * size[1])
    return d, {
        "proposed_folded_cells": raw_folded, "folded_cells": int((ratios.min(-1) <= 0).sum()),
        "min_jacobian_ratio": float(ratios.min()), "mesh_lipschitz": largest * attenuation,
        "displacement_limit_px": float(max_displacement),
        "max_displacement_px": float(np.linalg.norm(d, axis=2).max()),
    }


def _sample(d, xy, size):
    """Sample precisely the bilinear field used by the renderer and its Jacobian."""
    rows, cols = np.array(d.shape[:2]) - 1
    step = (np.array(size) - 1) / np.array([cols, rows])
    uv = np.clip(xy / step, [0, 0], [cols, rows])
    ix, iy = np.minimum(uv.astype(np.intp), [cols-1, rows-1]).T
    s, t = (uv - np.column_stack((ix, iy))).T[:, :, None]
    a, b, c, e = d[iy, ix], d[iy, ix+1], d[iy+1, ix], d[iy+1, ix+1]
    uv_term = a + e - b - c
    value = a + s*(b-a) + t*(c-a) + s*t*uv_term
    return value, (b-a + t*uv_term) / step[0], (c-a + s*uv_term) / step[1]


@dataclass
class APAPModel:
    """Small reproducible geometry; never retains either raster or full-size maps."""
    H_global: np.ndarray
    canvas_transform: np.ndarray
    canvas_size: tuple[int, int]
    displacement: np.ndarray | None = None

    def project_b_to_a(self, pts_b):
        """Forward reprojection in native A pixels by inverting the rendered field."""
        dst = _project(self.H_global, pts_b)
        if self.displacement is None or not len(dst):
            return dst
        target = _project(self.canvas_transform, dst)
        xy = target.copy()
        for _ in range(10):
            val, dx, dy = _sample(self.displacement, xy, self.canvas_size)
            err = xy + val - target
            if np.max(np.abs(err)) < 1.e-6:
                break
            dx[:, 0] += 1
            dy[:, 1] += 1
            det = _cross(dx, dy)
            xy -= np.column_stack((_cross(err, dy), _cross(dx, err))) / det[:, None]
        else:
            # Globally convergent even if Newton crossed cells near a corner.
            for _ in range(100):
                val, _, _ = _sample(self.displacement, xy, self.canvas_size)
                err = xy + val - target
                xy -= err
                if np.max(np.abs(err)) < 1.e-6:
                    break
        return _project(np.linalg.inv(self.canvas_transform), xy)


def _clean_support(x, residual):
    """An isolated correspondence needs two nearby peers supporting its motion."""
    # SIFT may report the same location with several feature orientations.
    _, idx = np.unique(np.rint(x * 4).astype(np.int64), axis=0, return_index=True)
    x, residual = x[idx], residual[idx]
    if len(x) < 12:
        return x, residual
    features = np.ascontiguousarray(x, dtype=np.float32)
    distances, near = cv2.batchDistance(features, features, cv2.CV_32F,
                                         normType=cv2.NORM_L2SQR, K=min(12, len(x)))
    distances, near = distances[:, 1:], near[:, 1:]  # first = self
    discrepancies = np.linalg.norm(residual[:, None] - residual[near], axis=2)
    keep = (discrepancies <= 3.5 + .3 * np.sqrt(distances)).sum(axis=1) >= 2
    return x[keep], residual[keep]


def _moving_dlt(vertices, x, residual, sigma, gamma, extend=False):
    out = np.zeros_like(vertices)
    # Fit in a local coordinate chart centered at the evaluation vertex in
    # units of sigma. The identity prior is regularized more strongly in its
    # projective coefficients than in its two translations.
    prior = np.diag([1., 1., .1, 1., 1., .1, 3., 3.])
    for i in range(1, len(vertices)-1):
        for j in range(1, vertices.shape[1]-1):
            center = vertices[i, j]
            offsets = x - center
            dist_sq = np.einsum("ij,ij->i", offsets, offsets)
            near = np.flatnonzero(dist_sq < ((5. if extend else 3.2)*sigma)**2)
            if len(near) < 6:
                continue
            if len(near) > 160:
                near = near[np.argpartition(dist_sq[near], 159)[:160]]
            a = offsets[near] / sigma
            b = a + residual[near] / sigma
            weights = np.exp(-.5 * dist_sq[near] / sigma**2)
            # A weak, isolated feature cluster must not drive extrapolation.
            # In particular the floor in conventional APAP is applied here
            # as a global-H prior rather than pulling in distant wrong planes.
            support = weights.max()
            if support < (.0001 if extend else .035):
                continue
            n = len(a)
            design = np.zeros((n, 2, 8))
            design[:, 0, :2] = a
            design[:, 0, 2] = 1.
            design[:, 1, 3:5] = a
            design[:, 1, 5] = 1.
            design[:, :, 6:] = -b[:, :, None] * a[:, None, :]
            design = design.reshape(-1, 8)
            rhs = (b-a).ravel()
            # One robust reweighting pass suppresses moderately inconsistent
            # measurements still present after local consensus screening.
            for step in range(2):
                atw = design.T * np.repeat(weights, 2)
                normal = atw @ design + max(.00001 if extend else .003, gamma * weights.sum()) * prior
                h = np.linalg.solve(normal, atw @ rhs)
                if step == 0:
                    err = np.linalg.norm((design @ h - rhs).reshape(-1, 2), axis=1) * sigma
                    huber = max(1.5, 1.6 * np.median(err))
                    weights = weights * np.minimum(1., huber / np.maximum(1.e-9, err))
            out[i, j] = sigma * h[[2, 5]] * support**(.1 if extend else 1.)
    return out


def _straighten(img, model, anchors, vertices, cap):
    """Protect long physical edges (including interrupted lattice/truss edges).

    Hough segments are measured in B, never on the fused panorama. Along each
    a smooth inverse mesh must carry collinear samples to collinear samples.
    Correct excessive bows in a small bilinear least-squares problem, with
    the Moving-DLT solution as its positional prior. Reliable inlier support
    carries more weight when choosing which way to extend a line into sky.
    """
    scale = min(1., 900 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    edges = cv2.Canny(gray, 45, 115)
    if not edges.any():
        return {}
    short = min(gray.shape)
    raw = cv2.HoughLinesP(edges, 1, np.pi/360, 24, minLineLength=max(22, .047*short),
                          maxLineGap=max(5, .020*short))
    if raw is None:
        return {}
    # Pool observations by position and orientation; repeated votes for one
    # long railing must not swamp evidence from a single thin crane jib.
    lines = raw.reshape(-1, 2, 2)
    vec = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(vec, axis=1)
    pos = np.floor(lines.mean(axis=1) / max(12., short/17.)).astype(int)
    angle = np.rint(np.arctan2(vec[:, 1], vec[:, 0]) * (12/np.pi)).astype(int) % 12
    order = np.argsort(-lengths)
    _, keep = np.unique(np.column_stack((pos, angle))[order], axis=0, return_index=True)
    seeds = lines[order[keep]].astype(float)
    # A foreground post interrupted by alternating bands, or a lattice jib,
    # is often returned as separate fragments. Join only nearly collinear
    # fragments in a narrow tube around an actual observed line.
    merged = []
    seg_lengths = np.linalg.norm(seeds[:, 1]-seeds[:, 0], axis=1)
    for seg in seeds:
        length = np.linalg.norm(seg[1] - seg[0])
        tangent = (seg[1] - seg[0]) / length
        offsets = seeds - seg[0]
        lateral = np.max(np.abs(_cross(tangent, offsets)), axis=1)
        parallel = np.abs(_cross(tangent, seeds[:, 1]-seeds[:, 0]))
        close = (lateral < 2.6) & (parallel < .05*seg_lengths)
        span = offsets[close] @ tangent
        if len(span) > 1:
            lo, hi = 0., length
            for _ in range(3):
                nearby = (span.min(1) < hi + .10*short) & (span.max(1) > lo - .10*short)
                lo, hi = min(lo, span[nearby].min()), max(hi, span[nearby].max())
            seg = seg[:1] + np.array([[lo], [hi]]) * tangent
        merged.append(seg)
    lines = np.array(merged) / scale
    u = np.linspace(0, 1, 13)[None, :, None]
    bpts = lines[:, :1] * (1-u) + lines[:, 1:] * u
    g = _project(model.canvas_transform @ model.H_global, bpts).reshape(-1, 13, 2)
    base = model.displacement.copy()
    rows, cols = np.array(base.shape[:2]) - 1
    step = (np.array(model.canvas_size)-1) / [cols, rows]
    report = {}
    priority = np.zeros(len(lines))
    for iteration in range(3):
        p = _project(model.canvas_transform, model.project_b_to_a(bpts)).reshape(-1, 13, 2)
        vec = p[:, -1] - p[:, 0]
        length = np.maximum(1., np.linalg.norm(vec, axis=1))
        bow = np.max(np.abs(_cross(vec[:, None], p - p[:, :1])), axis=1) / length
        severity = bow / (.9 + .015 * length)
        if iteration == 0:
            report["source_line_bow_ratio_before"] = float((bow/length).max())
        report["source_line_bow_ratio_after"] = float((bow/length).max())
        if iteration == 2 or not np.any(severity > 1.):
            break
        priority = np.maximum(priority, severity * np.clip(length / (.18*min(img.shape[:2])), .3, 3.))
        ix = np.argsort(-priority)[:200]
        ix = ix[priority[ix] > .65]
        pts = p[ix]
        q = g[ix]
        dist, _ = cv2.batchDistance(np.ascontiguousarray(pts.reshape(-1, 2), np.float32),
                                    np.ascontiguousarray(anchors, np.float32), cv2.CV_32F,
                                    normType=cv2.NORM_L2SQR, K=1)
        wt = .035 + np.exp(-.5 * dist.reshape(pts.shape[:2]) / (max(step)*.65)**2)
        wt = wt[:, :, None]
        # Parameterize by distance along the straight globally projected line.
        v = q[:, -1] - q[:, 0]
        L = np.maximum(1., np.linalg.norm(v, axis=1))
        axis = ((q-q[:, :1])*v[:, None]).sum(-1, keepdims=True) / L[:, None, None]
        center = (wt*axis).sum(1, keepdims=True) / wt.sum(1, keepdims=True)
        t = axis-center
        shift = q-pts
        mean = (wt*shift).sum(1, keepdims=True) / wt.sum(1, keepdims=True)
        slope = (wt*t*(shift-mean)).sum(1, keepdims=True) / np.maximum(1., (wt*t*t).sum(1, keepdims=True))
        slope *= np.minimum(1., .16 / np.maximum(1.e-9, np.linalg.norm(slope, axis=2, keepdims=True)))
        want = q - mean - slope*t
        xy = want.reshape(-1, 2)
        uv = np.clip(xy / step, [0, 0], [cols, rows])
        x, y = np.minimum(uv.astype(np.intp), [cols-1, rows-1]).T
        s, t = (uv-np.column_stack((x, y))).T
        ids = (y*(cols+1) + x)[:, None] + np.array([0, 1, cols+1, cols+2])
        basis = np.column_stack(((1-s)*(1-t), s*(1-t), (1-s)*t, s*t))
        # Solve for offsets from the APAP prior, with pinned boundaries.
        desired = (q-want).reshape(-1, 2) - _sample(base, xy, model.canvas_size)[0]
        free = np.ones((rows+1, cols+1)); free[[0, -1], :] = 0; free[:, [0, -1]] = 0
        basis *= free.ravel()[ids]
        n = free.size

        def transpose(v):
            return np.column_stack([np.bincount(ids.ravel(), weights=(basis*v[:, k, None]).ravel(),
                                                minlength=n) for k in (0, 1)])

        def normal(v):
            return transpose(np.sum(basis[:, :, None]*v[ids], axis=1)) + .12*v

        rhs = transpose(desired)
        d = np.zeros_like(rhs)
        residual = rhs.copy()
        direction = rhs.copy()
        for _ in range(25):
            nr = (residual*residual).sum(0)
            if nr.max() < 1.e-8:
                break
            nd = normal(direction)
            alpha = nr / np.maximum(1.e-15, (direction*nd).sum(0))
            d += alpha*direction
            residual -= alpha*nd
            beta = (residual*residual).sum(0) / np.maximum(nr, 1.e-15)
            direction = residual + beta*direction
        model.displacement, stats = _guard_displacement(vertices, base+d.reshape(base.shape), cap)
        report.update(stats)
    # A pair of almost parallel boundaries can be approximately straight
    # individually yet bulge where two depth planes meet. If a high-strain
    # mesh *still* visibly bends long observed lines after the constrained
    # fit, damp cell-scale curvature. Keep the smoothed field only when its
    # measured line geometry improves; recertify all cells after pinning.
    if (report["source_line_bow_ratio_after"] > .06
            and _gradient_norms(model.displacement, step).max() > .50):
        old = model.displacement
        soft = cv2.GaussianBlur(old, (0, 0), 1.15, borderType=cv2.BORDER_CONSTANT)
        soft[[0, -1], :] = 0.; soft[:, [0, -1]] = 0.
        model.displacement, stats = _guard_displacement(vertices, soft, cap)
        p = _project(model.canvas_transform, model.project_b_to_a(bpts)).reshape(-1, 13, 2)
        v = p[:, -1] - p[:, 0]
        relative = np.max(np.abs(_cross(v[:, None], p-p[:, :1])), axis=1) / np.maximum(1., (v*v).sum(1))
        if relative.max() < report["source_line_bow_ratio_after"]:
            report.update(stats, source_line_bow_ratio_after=float(relative.max()),
                          curvature_regularized=True)
        else:
            model.displacement = old
    return report

def _render(img, mask, model):
    """Tile the exact float maps (~one strip of working memory, not four full rasters)."""
    w, h = model.canvas_size
    d = model.displacement.astype(np.float32)
    rows, cols = np.array(d.shape[:2]) - 1
    xs = np.arange(w, dtype=np.float32)
    gx = xs * (cols / (w-1))
    ix = np.minimum(gx.astype(np.intp), cols-1)
    s = (gx - ix).astype(np.float32)[None, :, None]
    lines = d[:, ix] * (1-s) + d[:, ix+1] * s
    inv_g = np.linalg.inv(model.canvas_transform @ model.H_global)
    warped = np.zeros((h, w, *img.shape[2:]), dtype=img.dtype)
    valid = np.empty((h, w), np.uint8)
    strip = max(16, min(256, 1_000_000 // w))
    for y in range(0, h, strip):
        ys = np.arange(y, min(h, y+strip), dtype=np.float32)
        gy = ys * (rows / (h-1))
        iy = np.minimum(gy.astype(np.intp), rows-1)
        t = (gy - iy).astype(np.float32)[:, None, None]
        xy = lines[iy] * (1-t) + lines[iy+1] * t
        xy[:, :, 0] += xs[None]
        xy[:, :, 1] += ys[:, None]
        xy = cv2.perspectiveTransform(xy, inv_g)
        band = slice(y, y+len(ys))
        cv2.remap(mask, xy, None, cv2.INTER_NEAREST, dst=valid[band],
                  borderMode=cv2.BORDER_CONSTANT)
        tile = cv2.remap(img, xy, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv2.copyTo(tile, valid[band], warped[band])
    return warped, valid


def warp_apap(img_a, img_b, pts_a, pts_b, H_global, canvas_transform, canvas_size,
              config=None, valid_mask_b=None, *, return_model=False):
    """Warp B to the specified canvas using native RANSAC correspondences.

    The result is (warped_b, binary_mask_b, metadata[, model]). RMSEs refer to
    the same finite in-image input correspondences, in native A pixels; on a
    fallback apap_rmse_px is the actually applied warp's score. sigma=0 selects
    automatic bandwidth; grid_rows/cols specify *cells*, not vertices.
    """
    started = perf_counter()
    cfg = {} if config is None else config
    rows, cols = (int(cfg.get(k, 20)) for k in ("grid_rows", "grid_cols"))
    sigma, gamma = float(cfg.get("sigma", 0)), float(cfg.get("gamma", .005))
    if (not 2 <= rows <= 64 or not 2 <= cols <= 64 or not np.isfinite(sigma)
            or sigma < 0 or not 0 < gamma <= 1):
        raise ValueError("APAP requires 2..64 cells, finite sigma >= 0 and 0 < gamma <= 1")
    w, h = map(int, canvas_size)
    H = np.asarray(H_global, np.float64)
    T = np.asarray(canvas_transform, np.float64)
    if min(w, h) <= 0:
        raise ValueError("Canvas dimensions must be positive")
    for matrix in (H, T):
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or np.linalg.matrix_rank(matrix) != 3):
            raise RegistrationError("无有效全局单应矩阵，不能安全回退。")
    G = T @ H
    bh, bw = img_b.shape[:2]
    corners = np.array([[0, 0, 1], [bw-1, 0, 1], [0, bh-1, 1], [bw-1, bh-1, 1]])
    for matrix in (H, G):
        zs = (corners @ matrix[2]) / np.abs(matrix).max()
        if zs.min() <= 1.e-12 and zs.max() >= -1.e-12:
            raise RegistrationError("全局单应性在源图内部存在极点，不能安全回退。")
    model = APAPModel(H, T, (w, h))
    a = np.asarray(pts_a, np.float64).reshape(-1, 2)
    b = np.asarray(pts_b, np.float64).reshape(-1, 2)
    if a.shape != b.shape:
        raise ValueError("Expected paired native A and B correspondences")
    # Native coordinates within half a pixel of the boundary are legitimate.
    keep = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    for p, img in ((a, img_a), (b, img_b)):
        keep &= ((p >= -.5) & (p < np.array(img.shape[1::-1]) - .5)).all(1)
    a, b = a[keep], b[keep]
    pred = _project(H, b)
    finite = np.isfinite(pred).all(1)
    a, b, pred = a[finite], b[finite], pred[finite]

    def rmse(points):
        return float(np.sqrt(np.mean(np.sum((points-a)**2, axis=1)))) if len(a) else None

    global_score = rmse(pred)
    meta = dict(warp_mode_applied="homography", global_rmse_px=global_score,
                apap_rmse_px=global_score, folded_cells=0, rmse_point_count=len(a),
                apap_grid_rows=rows, apap_grid_cols=cols)
    if valid_mask_b is not None and valid_mask_b.shape != img_b.shape[:2]:
        raise ValueError("valid_mask_b must match img_b")
    mask = (np.full(img_b.shape[:2], 255, np.uint8) if valid_mask_b is None else
            np.asarray(valid_mask_b, np.uint8))

    def finish(reason=None):
        if reason:
            model.displacement = None
            meta["apap_fallback_reason"] = reason
            # Exactly match the existing global path, including binary threshold.
            warped = cv2.warpPerspective(img_b, G, (w, h))
            m = cv2.compare(cv2.warpPerspective(mask, G, (w, h)), 127, cv2.CMP_GT)
            meta.update(warp_mode_applied="homography", apap_rmse_px=global_score, folded_cells=0,
                        min_jacobian_ratio=1., mesh_lipschitz=0., max_displacement_px=0.)
        else:
            warped, m = _render(img_b, cv2.compare(mask, 127, cv2.CMP_GT), model)
        meta["elapsed_s"] = perf_counter() - started
        result = (warped, m, meta)
        return (*result, model) if return_model else result

    min_pts = int(cfg.get("min_points", 12))
    if len(a) < max(6, min_pts):
        return finish("too_few_inliers")
    if min(h, w) < 3 or max(w, h, *img_b.shape[:2]) >= 32767:
        return finish("unsupported_remap_size")
    if global_score < .025:
        return finish("already_planar")
    try:
        Gi = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        return finish("singular_global_map")
    q = np.array([[0, 0, 1], [w-1, 0, 1], [0, h-1, 1], [w-1, h-1, 1]], np.float64)
    z = q @ Gi[2]
    # A nonvanishing homogeneous denominator and a positive base Jacobian
    # ensure composition with our orientation-preserving field cannot fold.
    if (not np.isfinite(z).all() or z.min() <= 0 <= z.max()
            or np.linalg.det(Gi) / z[0]**3 <= 0):
        return finish("unsafe_global_chart")

    x = _project(T, a)
    residual = _project(G, b) - x
    x, residual = _clean_support(x, residual)
    meta["apap_support_points"] = len(x)
    if len(x) < max(6, min_pts):
        return finish("too_few_supported_inliers")
    area = cv2.contourArea(cv2.convexHull(x.astype(np.float32)))
    frame = _project(T, [[0, 0], [img_a.shape[1], 0], [img_a.shape[1], img_a.shape[0]],
                          [0, img_a.shape[0]]])
    coverage = area / max(1., cv2.contourArea(frame.astype(np.float32)))
    meta["apap_coverage_ratio"] = float(coverage)
    if coverage < float(cfg.get("min_coverage", .015)):
        return finish("insufficient_coverage")
    xx, yy = np.meshgrid(np.linspace(0, w-1, cols+1), np.linspace(0, h-1, rows+1))
    vertices = np.stack((xx, yy), axis=-1)
    short = min(img_a.shape[:2])
    cell_sides = ((w-1)/cols, (h-1)/rows)
    motion = np.linalg.norm(residual, axis=1)
    motion95 = np.percentile(motion, 95)
    # A large coherent offset cannot safely decay back to the prior inside
    # one tiny neighborhood: it makes a steep displacement ramp, which the
    # no-fold guard would then have to suppress. Broaden support for these
    # planes, leaving the fine bandwidth intact on nearly planar overlaps.
    sigma = sigma or max(4., short * .045, .65 * min(cell_sides), .45 * motion95,
                         min(.75 * max(cell_sides), 1.7 * motion95))
    meta["apap_sigma_px"] = sigma
    try:
        d = _moving_dlt(vertices, x, residual, sigma, gamma)
    except np.linalg.LinAlgError:
        return finish("ill_conditioned_local_dlt")
    cap = float(cfg.get("max_displacement", .30 * short))
    cap = min(cap, max(3., 1.35 * np.percentile(motion, 99.5)))
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("APAP max_displacement must be positive and finite")
    model.displacement, stats = _guard_displacement(vertices, d, cap)
    meta.update(stats)
    if stats["folded_cells"]:
        return finish("folded_mesh")
    score = rmse(model.project_b_to_a(b))
    # When two depths occupy the same ray, fitting either can visibly shear
    # the other. Keep the global image if a large, heavily guarded correction
    # still leaves most of that extreme disparity unexplained.
    if motion95 > .24*short and score > .75*global_score:
        meta["candidate_rmse_px"] = score
        return finish("incompatible_depth_layers")
    if stats["mesh_lipschitz"] > .30:
        # An abrupt decay in an unsupported sky can bend a crane at the edge
        # of the overlap. Try a wider *extrapolation annulus*, not a different
        # fit bandwidth. Keep it only if it also explains the native inliers.
        compact = model.displacement
        extended, es = _guard_displacement(vertices, _moving_dlt(vertices, x, residual, sigma,
                                                                 gamma, extend=True), cap)
        model.displacement = extended
        extended_score = rmse(model.project_b_to_a(b))
        if extended_score < score:
            meta.update(es)
            meta["extended_support"] = True
            score = extended_score
        else:
            meta["extended_support"] = False
            model.displacement = compact
        before_lines = model.displacement.copy()
        before_score = score
        line_meta = _straighten(img_b, model, x, vertices, cap)
        after_score = rmse(model.project_b_to_a(b))
        if after_score > before_score * 1.10 and not meta["extended_support"]:
            # Do not shift a well-supported planar face for an ambiguous
            # segment made of several unrelated, accidentally collinear edges.
            model.displacement = before_lines
            meta["line_fit_rejected"] = True
        else:
            meta.update(line_meta)
        score = rmse(model.project_b_to_a(b))
    meta["candidate_rmse_px"] = score
    if not np.isfinite(score) or global_score - score <= max(.002, .002 * global_score):
        return finish("no_rmse_gain")
    meta.update(warp_mode_applied="apap", apap_rmse_px=score)
    return finish()
