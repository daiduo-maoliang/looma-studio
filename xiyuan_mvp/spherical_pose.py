"""Rotation-only spherical camera calibration, adjustment and gauge leveling.

Camera coordinates are OpenCV's (right, down, forward); R maps column camera
rays to world rays. Pixel centres are at integral coordinates. No orientation
is synthesized for a disconnected image, and a missing closure is not zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class MatchEdge:
    """Pixel observations of the same landmarks in frames i and j."""
    i: int
    j: int
    points_i: np.ndarray
    points_j: np.ndarray


def _skew(v: np.ndarray) -> np.ndarray:
    """Cross product matrix for one or more 3-vectors."""
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    return np.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*x.shape, 3, 3)


def so3_exp(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues exponential, supporting a single (3,) or batch (N,3)."""
    return Rotation.from_rotvec(rotvec).as_matrix()


def so3_left_jacobian(rotvec: np.ndarray) -> np.ndarray:
    """J_l(w) for Exp(w + dw) = Exp(J_l(w) dw) Exp(w) + O(|dw|²)."""
    w = np.asarray(rotvec, dtype=float)
    t = np.linalg.norm(w, axis=-1, keepdims=True)[..., None]
    a = 0.5 * np.sinc(t / (2.0 * np.pi))**2
    b = np.where(t < 1.e-3, 1./6 - t*t/120, (t - np.sin(t)) / np.maximum(t**3, 1.e-30))
    K = _skew(w)
    return np.eye(3) + a*K + b*(K @ K)


def _centers(shapes: Sequence[Sequence[int]]) -> np.ndarray:
    sizes = np.asarray([s[:2] for s in shapes], float)
    if sizes.ndim != 2 or sizes.shape[1] != 2 or np.any(sizes < 2) or not np.isfinite(sizes).all():
        raise ValueError("Invalid frame shapes")
    return (sizes[:, ::-1] - 1.) * 0.5


def _focals(f: float | Sequence[float], n: int) -> np.ndarray:
    values = np.broadcast_to(np.asarray(f, float), (n,)).copy()
    if np.any(values <= 0.) or not np.isfinite(values).all():
        raise ValueError("Focal lengths must be finite and positive")
    return values


def _rotations(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, float)
    if (r.ndim != 3 or r.shape[1:] != (3, 3) or len(r) < 2 or not np.isfinite(r).all()
            or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1.e-5)
            or not np.allclose(np.linalg.det(r), 1., atol=1.e-5)):
        raise ValueError("Expected at least two finite camera-to-world SO(3) matrices")
    return r


def unit_rays(centered_xy: np.ndarray, focal: np.ndarray | float) -> np.ndarray:
    """Native centred pixel coordinates -> row-wise unit bearings."""
    q = np.column_stack((centered_xy, np.broadcast_to(focal, len(centered_xy))))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def relative_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Wahba/SVD solution mapping camera-b rays into camera-a coordinates."""
    u, _, vt = np.linalg.svd(a.T @ b)
    u[:, -1] *= np.linalg.det(u @ vt)
    return u @ vt


def _horizon_reference(r: np.ndarray) -> tuple[np.ndarray, str]:
    """Infer vertical only from a well-supported, approximately horizontal plane.

    A compact multi-row capture can have *two* large elevation/yaw components:
    the smallest forward-axis eigenvector alone then has no horizon meaning.
    Camera right vectors, unlike forward vectors, stay horizontal during pitch.
    For a nearly single viewing direction neither family constrains a plane;
    use the consensus vertical without claiming to know gravity.
    """
    downs = r[:, :, 1]
    center = np.sum(downs, axis=0)
    if np.linalg.norm(center) < 1.e-8:
        center = downs[0].copy()
    center /= np.linalg.norm(center)
    # Huber angular weights on the unit sphere; equivariant under a global
    # rotation (unlike taking a component-wise median of the verticals).
    for _ in range(4):
        ang = np.arccos(np.clip(downs @ center, -1., 1.))
        threshold = max(np.deg2rad(10.), 1.5*np.median(ang))
        est = np.sum(downs * np.minimum(1., threshold / np.maximum(ang, 1.e-8))[:, None], axis=0)
        if np.linalg.norm(est) > 1.e-8:
            center = est / np.linalg.norm(est)
    for col, name in ((2, 'optical_axis_sweep'), (0, 'camera_right_axes')):
        vals, axes = np.linalg.eigh(r[:, :, col].T @ r[:, :, col] / len(r))
        n = axes[:, 0]
        agreement = n @ center
        if (vals[1] > np.sin(np.deg2rad(10.))**2 and vals[0] <= .15 * vals[1]
                and abs(agreement) > .5):
            return n if agreement >= 0 else -n, name
    return center, 'mean_vertical'


def level_horizon_rotations(rotations: np.ndarray) -> np.ndarray:
    """Rotate the *world* once; preserve all relative orientations and parallax.

    This fixes the dominant sweep plane, not true gravity. An intentionally
    tilted capture or individual camera wobble cannot be identified as such
    using only orientations.
    """
    r = _rotations(rotations)
    down, _ = _horizon_reference(r)
    target = np.array([0., 1., 0.])
    axis = np.cross(down, target)
    sine = np.linalg.norm(axis)
    cosine = float(np.clip(down @ target, -1., 1.))
    if sine < 1.e-12:
        correction = np.eye(3) if cosine > 0 else np.diag([1., -1., -1.])
    else:
        correction = so3_exp(axis * (np.arctan2(sine, cosine) / sine))
    return correction @ r


@dataclass(frozen=True)
class _Observations:
    i: np.ndarray
    j: np.ndarray
    xy_i: np.ndarray
    xy_j: np.ndarray


def _observations(edges: Sequence[MatchEdge], centers: np.ndarray) -> _Observations:
    ii, jj, ai, bj = [], [], [], []
    reachable = {0}
    for e in edges:
        a, b = np.asarray(e.points_i, float), np.asarray(e.points_j, float)
        if (not (0 <= e.i < len(centers) and 0 <= e.j < len(centers)) or e.i == e.j
                or a.ndim != 2 or a.shape[1] != 2 or a.shape != b.shape or len(a) < 3
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("Invalid camera pair or landmark coordinates")
        ii.append(np.full(len(a), e.i, int))
        jj.append(np.full(len(a), e.j, int))
        ai.append(a - centers[e.i])
        bj.append(b - centers[e.j])
    for _ in range(len(centers)):
        for e in edges:
            if e.i in reachable or e.j in reachable:
                reachable.update((e.i, e.j))
    if len(reachable) != len(centers):
        raise ValueError("The spherical observation graph is disconnected")
    return _Observations(*(np.concatenate(x) for x in (ii, jj, ai, bj)))


def _apply(matrices: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    return np.einsum("nij,nj->ni", matrices, vectors)


def pose_metrics(rotations: np.ndarray, edges: Sequence[MatchEdge],
                 image_shapes: Sequence[Sequence[int]],
                 focals: float | Sequence[float]) -> dict[str, float | int | str | None]:
    """Measure pinhole pixel transfer in both directions and observed closure.

    Loop pixels are angular disagreement times the geometric-mean endpoint
    focal length (arc length, not rectilinear transfer). No end-to-start
    constraint is inferred merely from two consecutive input frames.
    """
    r = _rotations(rotations)
    centers, f = _centers(image_shapes), _focals(focals, len(r))
    if len(r) != len(centers):
        raise ValueError("Expected one shape per camera")
    o = _observations(edges, centers)
    u, v = unit_rays(o.xy_i, f[o.i]), unit_rays(o.xy_j, f[o.j])
    M = r[o.i].transpose(0, 2, 1) @ r[o.j]
    vu, uv = _apply(M, v), _apply(M.transpose(0, 2, 1), u)
    good = (vu[:, 2] > 1.e-6) & (uv[:, 2] > 1.e-6)
    rmse = None
    if np.any(good):
        a = vu[good, :2] / vu[good, 2:] * f[o.i[good], None] - o.xy_i[good]
        b = uv[good, :2] / uv[good, 2:] * f[o.j[good], None] - o.xy_j[good]
        rmse = float(np.sqrt(np.mean(np.sum(a*a+b*b, axis=1)) / 2))
    first, last = (o.i == 0) & (o.j == len(r)-1), (o.j == 0) & (o.i == len(r)-1)
    angle = None
    if len(r) > 2 and (first.any() or last.any()):
        meas = relative_rotation(np.vstack((u[first], v[last])), np.vstack((v[first], u[last])))
        angle = float(Rotation.from_matrix(meas.T @ r[0].T @ r[-1]).magnitude())
    normal, reference = _horizon_reference(r)
    yaw = np.arctan2(r[:, 0, 2], r[:, 2, 2])
    roll_at_yaw = np.arctan2(normal[0]*np.cos(yaw) - normal[2]*np.sin(yaw), normal[1])
    return {
        'reprojection_rmse_px': rmse,
        'loop_error_deg': None if angle is None else float(np.rad2deg(angle)),
        'loop_error_px': None if angle is None else float(angle * np.sqrt(f[0]*f[-1])),
        # Maximum absolute apparent horizon roll over azimuth (level perspective camera).
        'horizon_roll_deg': float(np.rad2deg(np.arctan2(np.hypot(normal[0], normal[2]), normal[1]))),
        'horizon_roll_rms_deg': float(np.sqrt(np.mean(np.rad2deg(roll_at_yaw)**2))),
        'horizon_reference': reference,
        'camera_roll_rms_deg': float(np.sqrt(np.mean(np.rad2deg(np.arctan2(r[:, 1, 0], r[:, 1, 1]))**2))),
        'matches': len(o.i), 'positive_depth_matches': int(good.sum()),
    }


class _Bundle:
    """First camera fixed; all other poses left-perturbed in so(3).

    Residual: world bearing difference times geometric mean focal (chord in
    pixel-equivalent units). Analytic sparse Jacobian has at most two 3×3
    blocks and one optional shared log-focal column per correspondence.
    """
    def __init__(self, o: _Observations, r0: np.ndarray, f0: np.ndarray, opt: bool):
        self.o, self.r0, self.f0, self.opt = o, r0, f0, opt
        self.nvar = 3*(len(r0)-1) + int(opt)

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = x[:3*(len(self.r0)-1)].reshape(-1, 3)
        r = self.r0.copy()
        r[1:] = so3_exp(w) @ r[1:]
        return r, self.f0 * (np.exp(x[-1]) if self.opt else 1.)

    def _bearings(self, x: np.ndarray) -> tuple:
        o = self.o
        r, f = self.unpack(x)
        u, v = unit_rays(o.xy_i, f[o.i]), unit_rays(o.xy_j, f[o.j])
        a, b = _apply(r[o.i], u), _apply(r[o.j], v)
        s = np.sqrt(f[o.i] * f[o.j])[:, None]
        return u, v, a, b, r, s

    def fun(self, x: np.ndarray) -> np.ndarray:
        _, _, a, b, _, s = self._bearings(x)
        return ((a-b) * s).ravel()

    def jac(self, x: np.ndarray):
        u, v, a, b, r, s = self._bearings(x)
        J = np.concatenate((np.eye(3)[None, :, :],
                            so3_left_jacobian(x[:3*(len(r)-1)].reshape(-1, 3))))
        rows, cols, data = [], [], []
        for idx, z, sign in ((self.o.i, a, -1), (self.o.j, b, +1)):
            mask = idx != 0
            block = sign * s[mask, :, None] * (_skew(z[mask]) @ J[idx[mask]])
            row = np.flatnonzero(mask)[:, None, None]*3 + np.arange(3)[None, :, None]
            col = (idx[mask, None, None]-1)*3 + np.arange(3)[None, None, :]
            rows.append(np.broadcast_to(row, block.shape).ravel())
            cols.append(np.broadcast_to(col, block.shape).ravel())
            data.append(block.ravel())
        if self.opt:
            # d u / d log(f) = u_z (e_z - u_z u), including d scale.
            da = u[:, 2:] * (r[self.o.i, :, 2] - u[:, 2:]*a)
            db = v[:, 2:] * (r[self.o.j, :, 2] - v[:, 2:]*b)
            data.append((s*(a-b+da-db)).ravel())
            rows.append(np.arange(3*len(a)))
            cols.append(np.full(3*len(a), self.nvar-1))
        return coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(3*len(a), self.nvar)).tocsr()


def global_rotation_bundle_adjustment(initial_rotations: np.ndarray, edges: Sequence[MatchEdge],
                                      image_shapes: Sequence[Sequence[int]],
                                      focals: float | Sequence[float], optimize_focal: bool = False
                                      ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Joint robust spherical adjustment, optionally calibrating a shared focal scale."""
    r = _rotations(initial_rotations)
    centers, f = _centers(image_shapes), _focals(focals, len(r))
    if len(r) != len(centers):
        raise ValueError("Expected one shape per camera")
    o = _observations(edges, centers)
    problem = _Bundle(o, r, f, optimize_focal)
    x = np.zeros(problem.nvar)
    lo, hi = np.full_like(x, -np.inf), np.full_like(x, np.inf)
    if optimize_focal:
        lo[-1], hi[-1] = np.log(.5), np.log(2.)
    # Rotvecs in radians and the log focal ratio are already dimensionless
    # O(1) coordinates. Default LSMR truncation at nvar iterations can leave
    # the weak yaw/focal modes unresolved (notably with partial arcs). Solve
    # the sparse inner linear system accurately rather than relaxing the
    # nonlinear convergence criterion or allocating hundreds of outer steps.
    robust_scale = 1.5
    initial_residual = problem.fun(x) / robust_scale
    initial_cost = robust_scale**2 * np.sum(np.hypot(1., initial_residual) - 1.)
    solution = least_squares(
        problem.fun, x, jac=problem.jac, bounds=(lo, hi), x_scale=1.,
        loss='soft_l1', f_scale=robust_scale, max_nfev=100, tr_solver='lsmr',
        tr_options={'atol': 1.e-10, 'btol': 1.e-10, 'maxiter': 6*problem.nvar},
    )
    adjusted, calibrated = problem.unpack(solution.x)
    diagnostics = {'before': pose_metrics(r, edges, image_shapes, f),
                   'after': pose_metrics(adjusted, edges, image_shapes, calibrated),
                   'nfev': int(solution.nfev), 'success': bool(solution.success),
                   'status': int(solution.status), 'termination': str(solution.message),
                   'optimality': float(solution.optimality),
                   'initial_robust_cost': float(initial_cost), 'robust_cost': float(solution.cost),
                   'optimized_shared_focal_scale': bool(optimize_focal)}
    return adjusted, calibrated, diagnostics


def estimate_pose_graph(images: Sequence[np.ndarray], focal_px: float | Sequence[float] | None = None,
                        fov_deg: float | Sequence[float] | None = None, *, adjacent_only: bool = False
                        ) -> tuple[list[MatchEdge], np.ndarray, np.ndarray]:
    """Find feature-supported overlaps between *all* pairs; initialize as a chain.

    Supply native pixel focals or horizontal FoVs (scalar or per camera).
    Otherwise calibrate a shared horizontal FoV from matched observations.
    Set adjacent_only=True to exclude all non-adjacent edges even from calibration.
    """
    from .spherical_features import build_graph

    return build_graph(images, focal_px, fov_deg, adjacent_only)
