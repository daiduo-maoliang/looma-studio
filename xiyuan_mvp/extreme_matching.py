"""Progressive, CPU-only RootSIFT registration for dark or oblique photographs.

All public points, the B-to-A homography and reported RMSE use native pixel
centres. Only the robust-fit threshold and internal deduplication radius are
specified in resized feature pixels. No global RNG state or threads are changed.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from ._extreme_features import (
    Features, Frame, abnormal, detect, enhanced, prepare, reciprocal,
    rootsift_descriptors, unique_matches,
)

__all__ = ["ExtremeMatchResult", "match_extreme_pair", "rootsift_descriptors"]


@dataclass
class ExtremeMatchResult:
    """A failed fit has no usable H; candidates and failure diagnostics remain."""
    success: bool
    homography_b_to_a: np.ndarray | None
    pts_a: np.ndarray
    pts_b: np.ndarray
    inlier_mask: np.ndarray
    diagnostics: dict


@dataclass(frozen=True)
class _Limits:
    threshold: float
    matches: int
    inliers: int
    fraction: float


def _native(xy: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return ((xy - scale[:2, 2]) / np.diag(scale)[:2]).astype(np.float32)


def _coverage(xy: np.ndarray, frame: Frame) -> float:
    return cv2.contourArea(cv2.convexHull(xy)) / frame.gray.size if len(xy) >= 3 else 0.


def _valid_h(h: np.ndarray | None, frame_b: Frame) -> bool:
    if h is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
        return False
    height, width = frame_b.gray.shape
    corners = np.array([[0, 0, 1], [width-1, 0, 1], [0, height-1, 1], [width-1, height-1, 1]])
    den = corners @ h[2]
    return bool(np.all(den > 1e-6 * np.abs(den).max()) or np.all(den < -1e-6 * np.abs(den).max()))


def _fit(batches: list[np.ndarray], frames: tuple[Frame, Frame], limits: _Limits,
         stage: int, counts: list[int], masks: tuple[np.ndarray | None, np.ndarray | None]
         ) -> ExtremeMatchResult:
    a, b = frames
    rows = unique_matches(batches)
    pa, pb = np.ascontiguousarray(rows[:, :2]), np.ascontiguousarray(rows[:, 2:4])
    na, nb = _native(pa, a.scale), _native(pb, b.scale)
    # After decimation, recheck exact native mask pixels, not just view masks.
    valid = np.ones(len(rows), bool)
    for mask, xy in zip(masks, (na, nb)):
        if mask is not None:
            ix, iy = np.rint(xy).astype(int).T
            mh, mw = mask.shape
            valid &= (ix >= 0) & (ix < mw) & (iy >= 0) & (iy < mh)
            valid &= mask[np.clip(iy, 0, mh-1), np.clip(ix, 0, mw-1)] != 0
    pa, pb, na, nb = pa[valid], pb[valid], na[valid], nb[valid]
    n = len(pa)
    keep = np.zeros(n, bool)
    h_native = None
    rmse = None
    reason = "insufficient_matches"
    if n >= 4:
        h, mask = cv2.findHomography(pb, pa, cv2.USAC_MAGSAC, limits.threshold,
                                     maxIters=5000, confidence=.999)
        reason = "invalid_homography"
        if _valid_h(h, b) and mask is not None:
            pred = cv2.perspectiveTransform(pb[:, None], h)[:, 0]
            keep = mask.ravel().astype(bool) & (np.linalg.norm(pred-pa, axis=1) <= limits.threshold)
            count = int(keep.sum())
            if count:
                h_native = np.linalg.inv(a.scale) @ h @ b.scale
                h_native /= h_native[2, 2]
                err = cv2.perspectiveTransform(nb[keep, None], h_native)[:, 0] - na[keep]
                rmse = float(np.sqrt(np.mean(np.sum(err.astype(np.float64)**2, axis=1))))
            if n < limits.matches:
                reason = "insufficient_matches"
            elif count < limits.inliers or count/n < limits.fraction:
                reason = "insufficient_consensus"
            elif min(_coverage(pa[keep], a), _coverage(pb[keep], b)) < .001:
                reason = "localized_consensus"
            else:
                reason = "accepted"
    success = reason == "accepted"
    diagnostics = dict(stage=stage, matches=n, inliers=int(keep.sum()), inlier_ratio=float(keep.sum()/max(n, 1)),
                       reprojection_rmse_px=rmse, reason=reason, success=success,
                       coverage_a=_coverage(pa[keep], a), coverage_b=_coverage(pb[keep], b),
                       keypoints_a=int(counts[0]), keypoints_b=int(counts[1]))
    return ExtremeMatchResult(success, h_native if success else None, na, nb, keep, diagnostics)


def _viewpoint(result: ExtremeMatchResult, frames: tuple[Frame, Frame]
               ) -> tuple[float, float, float, float]:
    """Local affine decomposition at the inlier centroid (resized coordinates).

    In A, compress the *most* stretched left-singular direction; in B,
    compress the *least* stretched right-singular direction. Either simulation
    can reduce the relative tilt, even with a camera roll.
    """
    a, b = frames
    if not result.success:
        return 1., 1., 0., 0.
    h = a.scale @ result.homography_b_to_a @ np.linalg.inv(b.scale)
    xy = result.pts_b[result.inlier_mask].mean(axis=0)
    p = b.scale @ [*xy, 1.]
    q = h @ p
    jac = (h[:2, :2] - np.outer(q[:2]/q[2], h[2, :2])) / q[2]
    u, s, vt = np.linalg.svd(jac)
    def rotation(vec: np.ndarray) -> float:
        return float((np.degrees(np.arctan2(vec[1], vec[0])) - 90) % 180)
    return float(s[0]/max(s[1], 1e-10)), float(np.sqrt(s.prod())), rotation(u[:, 0]), rotation(vt[1])


def _guided_views(result: ExtremeMatchResult, frames: tuple[Frame, Frame]
                 ) -> list[tuple[int, float, float, float]]:
    tilt, scale, angle_a, angle_b = _viewpoint(result, frames)
    bank: list[tuple[int, float, float, float]] = []
    if scale > 1.65 or scale < 1/1.65:
        bank.append((0 if scale > 1 else 1, 1., 0., max(.3, min(scale, 1/scale))))
    if tilt > 1.35:
        t = min(3.5, tilt)
        bank.extend(((0, t, angle_a, 1.), (1, t, angle_b, 1.)))
    return bank


def _search_views() -> list[tuple[int, float, float, float]]:
    bank: list[tuple[int, float, float, float]] = []
    # A small fixed hemisphere covering is also available without a usable H.
    # Compare each simulated view to the other base, not every view to every
    # other view. Both input orders and both directions of foreshortening work.
    for angle in (0., 90., 45., 135.):
        for side in (0, 1):
            bank.append((side, 2.4, angle, 1.))
    return bank


def _rank(r: ExtremeMatchResult) -> tuple[bool, int, float]:
    d = r.diagnostics
    rmse = d["reprojection_rmse_px"]
    return r.success, d["inliers"], -rmse if rmse is not None else -np.inf


def match_extreme_pair(
    img_a: np.ndarray, img_b: np.ndarray, *, max_feature_size: int = 1280,
    ratio_test: float = .80, ransac_threshold: float = 3.,
    min_matches: int = 12, min_inliers: int = 8, min_inlier_ratio: float = .25,
    valid_mask_a: np.ndarray | None = None, valid_mask_b: np.ndarray | None = None,
    target_inliers: int = 65, max_stage: int = 3,
) -> ExtremeMatchResult:
    """Match B to A using native, photometrically normalized and tilted views.

    Inputs are grayscale/BGR/BGRA uint8 arrays; optional masks are in their
    respective native image grids (nonzero = valid). Stage 1 is always tried.
    Stage 2 runs on weak support or abnormal exposure/contrast. Stage 3 runs
    on remaining weak evidence, anisotropy or extreme relative magnification.
    `max_stage` truncates the cascade for ablations. `target_inliers` controls
    escalation, *not* whether a solution passes the geometric safety checks.

    Per-stage counts are cumulative candidate-pool counts; raw keypoints are
    descriptor detections across sampled views, not extra geometric votes.
    `stage` is the selected result and `stages_run` is the number evaluated.
    """
    if (max_stage not in (1, 2, 3) or max_feature_size < 12 or not 0 < ratio_test <= 1
            or not np.isfinite(ransac_threshold) or ransac_threshold <= 0 or min_matches < 4
            or min_inliers < 4 or not 0 <= min_inlier_ratio <= 1 or target_inliers < 4):
        raise ValueError("invalid matcher thresholds, feature size or stage limit")
    started = tick = perf_counter()
    masks = valid_mask_a, valid_mask_b
    frames = prepare(img_a, valid_mask_a, max_feature_size), prepare(img_b, valid_mask_b, max_feature_size)
    gray = [f.gray for f in frames]
    limits = _Limits(ransac_threshold, min_matches, min_inliers, min_inlier_ratio)
    counts = [0, 0]
    batches: list[np.ndarray] = []
    trace: list[dict] = []

    def compute(side: int, cap: int, contrast: float, **view: float) -> Features:
        f = detect(gray[side], frames[side].mask, cap, contrast, **view)
        counts[side] += len(f)
        return f

    def fit(stage: int) -> ExtremeMatchResult:
        return _fit(batches, frames, limits, stage, counts, masks)

    def record(result: ExtremeMatchResult, trigger: str, views: int) -> ExtremeMatchResult:
        nonlocal tick
        now = perf_counter()
        trace.append({**result.diagnostics, "trigger": trigger, "simulated_views": views,
                      "elapsed_ms": (now-tick)*1000})
        tick = now
        return result

    base = [compute(i, 3000, .04) for i in (0, 1)]
    batches.append(reciprocal(*base, ratio_test))
    best = record(fit(1), "baseline", 0)

    def weak(r: ExtremeMatchResult) -> bool:
        return not r.success or r.diagnostics["inliers"] < target_inliers

    photometric = any(abnormal(f) for f in frames)
    # Constant/empty frames cannot gain signal from equalization or resampling.
    can_escalate = all(np.ptp(f.gray) > 0 and (f.mask is None or f.mask.any()) for f in frames)
    if max_stage >= 2 and can_escalate and (weak(best) or photometric):
        gray = [enhanced(f) for f in frames]
        base = [compute(i, 4500, .012) for i in (0, 1)]
        batches.append(reciprocal(*base, ratio_test))
        photo = record(fit(2), "abnormal_photometry" if photometric else "weak_support", 0)
        best = max((best, photo), key=_rank)

    tilt, scale, _, _ = _viewpoint(best, frames)
    geometry = tilt > 1.55 or scale > 1.85 or scale < 1/1.85
    if max_stage >= 3 and can_escalate and (weak(best) or geometry):
        guided = _guided_views(best, frames)
        bank = guided + (_search_views() if weak(best) else [])

        def supplement(views: list[tuple[int, float, float, float]]) -> None:
            for side, t, angle, zoom in views:
                simulated = compute(side, 1900, .014, tilt=t, rotation=angle, zoom=zoom)
                pair = (simulated, base[1]) if side == 0 else (base[0], simulated)
                batches.append(reciprocal(*pair, ratio_test))

        supplement(bank)
        affine = fit(3)
        if not guided and affine.success:
            # With no initial H an unguided sweep can only approximate tilt.
            # Once a consensus exists, try its actual affine axes (at most
            # three further samples); there is no recursive/unbounded search.
            guidance = _guided_views(affine, frames)
            if guidance:
                supplement(guidance)
                bank.extend(guidance)
                affine = max((affine, fit(3)), key=_rank)
        record(affine, "viewpoint_or_scale" if geometry else "weak_support", len(bank))
        best = max((best, affine), key=_rank)

    best.diagnostics = {**best.diagnostics, "stages_run": len(trace), "stages": trace,
                        "elapsed_ms": (perf_counter()-started)*1000, "homography_direction": "B_to_A",
                        "ransac_threshold_feature_px": float(ransac_threshold),
                        "photometry_q01_q50_q99": [list(f.levels) for f in frames]}
    return best
