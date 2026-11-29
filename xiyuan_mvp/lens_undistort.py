"""Board-free radial calibration from planar overlaps or long plumb lines.

Both estimators fail closed: a rejected estimate has exactly zero coefficients
for both frames. No EXIF or focal length prior is required. See lens_geometry
for normalization and the distinction between native and FOV-fitted grids.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import least_squares

from .lens_evidence import edge_chains, pair_observations
from .lens_geometry import (
    distort_image_radial, distort_points_radial, forward, frame, inverse, physical,
    undistort_image_radial, undistort_points_radial,
)

__all__ = [
    "RadialEstimate", "estimate_radial_distortion_pair", "estimate_radial_distortion_single",
    "distort_image_radial", "undistort_image_radial", "distort_points_radial",
    "undistort_points_radial",
]

_COEFF_BOUND = .65   # finite trust region for this centered two-term model


def _at_search_bound(coefficients: tuple | np.ndarray) -> bool:
    """A constrained optimum at the artificial box is not a calibrated lens."""
    return bool(np.any(np.isclose(np.abs(coefficients), _COEFF_BOUND, rtol=0., atol=1e-6)))


@dataclass(frozen=True)
class RadialEstimate:
    """Validation RMSEs in native pixels on identical held-out support.

    On rejection, after_rmse describes the candidate, not an applied warp.
    For a pair k1/k2 apply to A, k1_b/k2_b to B. For a single image they
    are identical. Support counts validated matches or independent chains.
    """
    k1: float = 0.
    k2: float = 0.
    k1_b: float = 0.
    k2_b: float = 0.
    accepted: bool = False
    reason: str = "insufficient_evidence"
    support: int = 0
    before_rmse: float | None = None
    after_rmse: float | None = None


def _rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x*x)))


def _expand(d: np.ndarray, shared: bool, quadratic: bool) -> tuple[float, float, float, float]:
    if not quadratic:
        d = np.stack((d, np.zeros_like(d)), axis=1).ravel()
    if shared:
        d = np.tile(d, 2)
    return tuple(map(float, d))


def _project(p: np.ndarray, h: np.ndarray) -> np.ndarray:
    num = p@h[:2, :2].T + h[:2, 2]
    den = p@h[2, :2] + h[2, 2]
    den = np.where(abs(den) < 1e-7, np.copysign(1e-7, den), den)
    return num/den[:, None]


def _h_matrix(params: np.ndarray) -> np.ndarray:
    return np.append(params[:8], 1.).reshape(3, 3)


def _pair_residual(x: np.ndarray, a: np.ndarray, b: np.ndarray, sa: float,
                   shared: bool, quadratic: bool) -> np.ndarray:
    h = _h_matrix(x)
    if len(x) == 8:
        return (_project(b, h)-a)*sa
    ka, la, kb, lb = _expand(x[8:], shared, quadratic)
    # Compare in *sensor pixels*. Optimizing just distances in the changing
    # undistorted frame can artificially lower cost by shrinking coordinates.
    return (forward(_project(inverse(b, kb, lb), h), ka, la)-a)*sa


def _fit_pair(x0: np.ndarray, fn: Callable[[np.ndarray], np.ndarray],
              noise: float) -> np.ndarray:
    lo = np.r_[np.full(8, -np.inf), np.full(len(x0)-8, -_COEFF_BOUND)]
    hi = np.r_[np.full(8, np.inf), np.full(len(x0)-8, _COEFF_BOUND)]
    return least_squares(lambda x:fn(x).ravel(), x0, bounds=(lo, hi), loss="soft_l1",
                         f_scale=noise, x_scale="jac", max_nfev=65).x


def _visible(pa: np.ndarray, shape: tuple[int, ...], mask: np.ndarray | None) -> np.ndarray:
    h, w = shape[:2]
    keep = (pa[:, 0] >= 0) & (pa[:, 0] < w) & (pa[:, 1] >= 0) & (pa[:, 1] < h)
    if mask is not None:
        if mask.shape != (h, w):
            raise ValueError("calibration mask must match the image")
        px, py = pa[keep].astype(int).T
        keep[keep] = mask[py, px] != 0
    return keep


def _sample(pa: np.ndarray, pb: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Remove co-located SIFT orientations and bound repeated facade/texture votes."""
    rng = np.random.default_rng(2909)
    used_a, used_b = set(), set()
    counts: dict[tuple[int, int], int] = {}
    selected = []
    for i in rng.permutation(len(pa)):
        a, b = tuple(np.rint(pa[i]).astype(int)), tuple(np.rint(pb[i]).astype(int))
        cell = tuple((pa[i]/shape[1::-1]*10).astype(int))
        if a in used_a or b in used_b or counts.get(cell, 0) >= 12:
            continue
        counts[cell] = counts.get(cell, 0)+1
        used_a.add(a)
        used_b.add(b)
        selected.append(i)
    return rng.permutation(np.asarray(selected, dtype=int))


def _pair_split(points_a, points_b, shape_a, shape_b, valid_mask_a=None, valid_mask_b=None):
    """One deterministic split shared by the optimizer and optional spatial audit."""
    pa, pb = (np.asarray(p, dtype=float).reshape(-1, 2) for p in (points_a, points_b))
    if len(pa) != len(pb):
        raise ValueError("correspondence arrays must have the same length")
    valid = _visible(pa, shape_a, valid_mask_a) & _visible(pb, shape_b, valid_mask_b)
    pa, pb = pa[valid], pb[valid]
    ids = _sample(pa, pb, shape_a)
    return pa, pb, ids[::4], np.delete(ids, np.arange(0, len(ids), 4))


def estimate_radial_distortion_pair(
    img_a: np.ndarray, img_b: np.ndarray, *, points_a: np.ndarray | None = None,
    points_b: np.ndarray | None = None, shared: bool = True,
    valid_mask_a: np.ndarray | None = None, valid_mask_b: np.ndarray | None = None,
) -> RadialEstimate:
    """Fit H jointly with shared (default) or per-view Brown coefficients.

    Optional matched Nx2 native pixel coordinates bypass feature detection;
    never pass ideal coordinates. Requires observable camera motion and a
    roughly planar scene or rotational panorama. Severe parallax, insufficient
    spatial support, and noninvertible/insignificant solutions are rejected.
    """
    ca, sa = frame(img_a.shape)
    cb, sb = frame(img_b.shape)
    if (points_a is None) != (points_b is None):
        raise ValueError("supply both correspondence arrays or neither")
    if points_a is None:
        points_a, points_b = pair_observations(img_a, img_b, valid_mask_a, valid_mask_b)
    pa, pb, va, tr = _pair_split(points_a, points_b, img_a.shape, img_b.shape, valid_mask_a, valid_mask_b)
    if len(va) + len(tr) < (28 if shared else 48):
        return RadialEstimate()
    a, b = (pa-ca)/sa, (pb-cb)/sb
    # Loose consensus allows the curved periphery to contribute to calibration.
    h, _ = cv2.findHomography(b[tr], a[tr], cv2.USAC_MAGSAC, .018, maxIters=5000)
    if h is None or not np.isfinite(h).all() or abs(h[2, 2]) < 1e-10:
        return RadialEstimate(reason="no_planar_consensus")
    coarse = np.linalg.norm(_project(b, h)-a, axis=1) < .05
    tr, va = tr[coarse[tr]], va[coarse[va]]
    if len(tr) < 18 or len(va) < 7:
        return RadialEstimate(reason="small_consensus")
    for p, shape in ((pa, img_a.shape), (pb, img_b.shape)):
        hull = cv2.convexHull(p[tr].astype("f"))
        if cv2.contourArea(hull) < .035*shape[0]*shape[1]:
            return RadialEstimate(reason="narrow_support")
    noise = max(.3, sa/2000)
    def residual(x: np.ndarray, i: np.ndarray, q: bool = False) -> np.ndarray:
        return _pair_residual(x, a[i], b[i], sa, shared, q)
    x0 = _fit_pair((h/h[2, 2]).ravel()[:8], lambda x:residual(x, tr), noise)
    n = 1 if shared else 2
    x1 = _fit_pair(np.r_[x0, np.zeros(n)], lambda x:residual(x, tr), noise)
    # Fit the second radial term but keep it only if it carries information.
    # In a narrow overlap r² and r⁴ may otherwise trade enormous coefficients.
    d = np.zeros((n, 2))
    d[:, 0] = x1[8:]
    x2 = _fit_pair(np.r_[x1[:8], d.ravel()], lambda x:residual(x, tr, True), noise)
    err1 = np.linalg.norm(residual(x1, tr), axis=1)
    err2 = np.linalg.norm(residual(x2, tr, True), axis=1)
    # Model selection on training data only; no tuning on hold-out matches.
    trim = err1 <= np.percentile(err1, 90)
    coeff2 = _expand(x2[8:], shared, True)
    q = (physical(*coeff2[:2]) and physical(*coeff2[2:]) and
         _rmse(err1[trim])-_rmse(err2[trim]) > max(.008, .025*_rmse(err1[trim])))
    x = x2 if q else x1
    coeff = _expand(x[8:], shared, q)
    e0 = np.linalg.norm(residual(x0, va), axis=1)
    e1 = np.linalg.norm(residual(x, va, q), axis=1)
    # Remove only gross mismatches unexplained by *either* model, then
    # trim the worst decile by baseline error. Exact same sample for both.
    ok = (np.minimum(e0, e1) < max(2.5, 4*noise)) & (e0 <= np.percentile(e0, 91))
    if ok.sum() < 6 or ok.mean() < .62:
        return RadialEstimate(reason="poor_holdout_consensus", support=int(ok.sum()))
    before, after = _rmse(e0[ok]), _rmse(e1[ok])
    diag = dict(before_rmse=before, after_rmse=after, support=int(ok.sum()))
    if _at_search_bound(coeff):
        return RadialEstimate(reason="parameter_at_search_bound", **diag)
    if not physical(*coeff[:2]) or not physical(*coeff[2:]):
        return RadialEstimate(reason="model_fold", **diag)
    if (before-after < max(.13, .20*before) or np.mean(e1[ok] < e0[ok]) < .62 or
            after > max(2.1, 3.5*noise)):
        return RadialEstimate(reason="insufficient_validation_gain", **diag)
    return RadialEstimate(*coeff, True, "pair_joint_k1k2" if q else "pair_joint_k1", **diag)


def _line_residual(chains: np.ndarray, k: np.ndarray, scale: float) -> np.ndarray:
    k1, k2 = float(k[0]), float(k[1]) if len(k) > 1 else 0.
    pts = inverse(chains, k1, k2)
    v = pts-pts.mean(axis=1, keepdims=True)
    cov_x, cov_y = (v*v).mean(axis=1).T
    cov_xy = (v[:, :, 0]*v[:, :, 1]).mean(axis=1)
    theta = .5*np.arctan2(2*cov_xy, cov_x-cov_y)
    tangent = np.column_stack((np.cos(theta), np.sin(theta)))
    # Anchor eigenvector signs: a nearly vertical line must not flip a
    # residual vector when finite-differencing small parameter increments.
    tangent *= np.where(((pts[:, -1]-pts[:, 0])*tangent).sum(axis=1) > 0, 1., -1.)[:, None]
    dist = v[:, :, 1]*tangent[:, None, 0]-v[:, :, 0]*tangent[:, None, 1]
    # Compare distances in sensor pixels, not a variable scale which can
    # reward shrinking noisy curves. The Brown Jacobian scales radial and
    # tangential directions by d(rd)/d(ru) and rd/ru respectively.
    r2 = (pts*pts).sum(axis=2)
    nr = pts[:, :, 1]*tangent[:, None, 0]-pts[:, :, 0]*tangent[:, None, 1]
    radial_part = np.clip(nr*nr/np.maximum(r2, 1e-15), 0., 1.)
    dr = np.maximum(1+3*k1*r2+5*k2*r2*r2, 1e-6)
    dt = np.maximum(1+k1*r2+k2*r2*r2, 1e-6)
    return scale*dist/np.sqrt(radial_part/dr**2 + (1-radial_part)/dt**2)


def _informative_lines(p: np.ndarray, scale: float) -> np.ndarray:
    """Screen tracks without a camera hypothesis or sign of observed curvature.

    Along an ideal line t*d + b*n, normal displacement per unit k1 is
    b*(t²+b²). The constant and linear parts are absorbed by fitting the
    unknown line. Remaining RMS is the available radial leverage. Judge edge
    roughness separately: pixel jitter, grass and jumped contours have large
    residuals to even a *free cubic*, unlike smoothly imaged building edges.
    """
    candidates = []
    for line in p:
        chord = line[-1]-line[0]
        direction = chord/np.linalg.norm(chord)
        normal = np.array([-direction[1], direction[0]])
        t, z = line @ direction, line @ normal
        unit_t = (t-t.mean())/max(np.ptp(t), 1.e-10)
        basis = np.column_stack([unit_t**j for j in range(4)])
        noise = scale*_rmse(z-basis @ np.linalg.lstsq(basis, z, rcond=None)[0])
        offset = abs(float(z.mean()))
        parabola = t*t
        linear = basis[:, :2]
        leverage = scale*offset*_rmse(parabola-linear @ np.linalg.lstsq(linear, parabola, rcond=None)[0])
        floor = max(.25, scale/3000.)
        information = leverage/max(noise, floor)
        if noise <= max(.70, scale/1000.) and information > 2.5 and offset > .085:
            candidates.append((information, line, direction, normal))
    # Nearby contours on both sides of one frame/mortar gap must not become
    # independent validation votes. Keep the higher information observation.
    distinct = []
    for _, line, direction, normal in sorted(candidates, key=lambda c: -c[0]):
        midpoint = line.mean(axis=0)
        span = np.ptp(line @ direction)
        if any(abs(direction @ prev_dir) > .998 and
               abs((prev.mean(axis=0)-midpoint) @ normal) < .012 and
               abs((prev.mean(axis=0)-midpoint) @ direction) < .45*min(span, np.ptp(prev @ direction))
               for prev, prev_dir in distinct):
            continue
        distinct.append((line, direction))
    return np.array([line for line, _ in distinct])


def _consensus_residual(p: np.ndarray, k: np.ndarray, scale: float,
                        noise: float) -> np.ndarray:
    """Group Cauchy loss: one coherent wrong track is one outlier, not 48."""
    r = _line_residual(p, k, scale)
    energy = np.maximum(np.mean(r*r, axis=1)/noise**2, 1.e-12)
    return r*np.sqrt(np.log1p(energy)/energy)[:, None]


def estimate_radial_distortion_single(img: np.ndarray, *,
                                      chains: list[np.ndarray] | None = None) -> RadialEstimate:
    """Plumb-line calibration from traced edge chains (or optional Nx2 polylines).

    TLS refits each latent straight line at every least-squares iteration. A
    held-out set of whole chains, not points subsampled from fitted chains,
    must exhibit an independent material reduction in orthogonal residual.
    """
    c, s = frame(img.shape)
    raw = edge_chains(img) if chains is None else chains
    rows = []
    for p in raw:
        p = np.asarray(p, dtype=float).reshape(-1, 2)
        if len(p) < 8 or not np.isfinite(p).all() or np.linalg.norm(p[-1]-p[0]) < .10*s:
            continue
        # Equal weight per chain, even for user-supplied samplings of mixed density.
        d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, d[-1], 48)
        rows.append(np.column_stack([np.interp(t, d, col) for col in p.T]))
    if len(rows) < 6:
        return RadialEstimate(reason="few_long_chains")
    p = _informative_lines((np.stack(rows)-c)/s, s)
    if len(p) < 8:
        return RadialEstimate(reason="few_independent_informative_chains")
    # Stratify by geometry-only information, rather than allowing all the long
    # curves to land in one split. Hold out whole, disjoint contours.
    idx = np.arange(len(p))
    va, tr = idx[idx % 3 == 1], idx[idx % 3 != 1]
    noise = max(.45, s*.0007)

    def fit(k0: list[float]) -> np.ndarray:
        return least_squares(lambda k: _consensus_residual(p[tr], k, s, noise).ravel(),
                             k0, bounds=(-_COEFF_BOUND, _COEFF_BOUND)).x

    # Multi-start profile on *training* contours for the redescending loss.
    starts = [float(k) for k in np.linspace(-.4, .5, 10) if physical(k, 0.)]
    seed = min(starts, key=lambda k: _rmse(_consensus_residual(p[tr], np.array([k]), s, noise)))
    k1 = fit([seed])
    k2 = fit([float(k1[0]), 0.])
    e1, e2 = (_line_residual(p[tr], v, s) for v in (k1, k2))
    trim = np.mean(e1*e1, axis=1) <= np.percentile(np.mean(e1*e1, axis=1), 85)
    q = physical(*k2) and _rmse(e1[trim])-_rmse(e2[trim]) > max(.007, .02*_rmse(e1[trim]))
    k = k2 if q else np.r_[k1, 0.]
    e0 = _line_residual(p[va], np.zeros(2), s)
    res = _line_residual(p[va], k, s)
    before, after = _rmse(e0), _rmse(res)
    diag = dict(before_rmse=before, after_rmse=after, support=len(va))
    if _at_search_bound(k):
        return RadialEstimate(reason="parameter_at_search_bound", **diag)
    if not physical(*k):
        return RadialEstimate(reason="model_fold", **diag)
    if (before-after < max(.13, .18*before) or after > max(2.0, .002*s) or
            np.mean(np.mean(res*res, axis=1) < np.mean(e0*e0, axis=1)) < .67):
        return RadialEstimate(reason="insufficient_validation_gain", **diag)
    return RadialEstimate(float(k[0]), float(k[1]), float(k[0]), float(k[1]),
                          True, "plumb_line_k1k2" if q else "plumb_line_k1", **diag)
