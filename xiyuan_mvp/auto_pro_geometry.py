"""Pixel-only camera diagnosis; heavy renderers run only after sparse evidence gates.

All residuals below are in native A pixels. The initial SIFT fit uses the
legacy matcher and settings. Asking it for unclassified correspondences does
not build a layered warp; it keeps the very observations rejected by global H
that a depth/lens diagnosis needs. No file paths, scene classes or annotations.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from typing import Callable

import cv2
import numpy as np

from .errors import RegistrationError
from .registration import _build_canvas, _multiplane_consensus, estimate_registration, warp_registration
from .types import RegistrationResult

Record = Callable[[int, str, bool, str, dict], None]


def _levels(im):
    # Limit the diagnostic thumbnail, not the native registration or final image.
    h, w = im.shape[:2]
    scale = min(1., 384 / max(h, w))
    if scale < 1.:
        im = cv2.resize(im, (max(1, round(w*scale)), max(1, round(h*scale))),
                        interpolation=cv2.INTER_AREA)
    q05, q50, q95 = np.percentile(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), [5, 50, 95])
    return dict(median=float(q50), p95=float(q95), p95_minus_p05=float(q95-q05))


def _safe_chart(a, b, h, *, max_pixels=40_000_000, max_side=16384):
    """Reject poles, reversed orientation and implausible allocations before warp."""
    bh, bw = b.shape[:2]
    z = np.array([[0, 0, 1], [bw, 0, 1], [0, bh, 1], [bw, bh, 1.]]) @ h[2]
    if (not np.isfinite(h).all() or np.min(np.abs(z)) <= 1e-8 * np.max(np.abs(z))
            or z.min() <= 0 <= z.max() or np.linalg.det(h) / z[0]**3 <= 0):
        raise RegistrationError("单应性在视场内翻折或存在极点。")
    _, (w, hgt) = _build_canvas(a, b, h)
    if (w*hgt > min(40_000_000, max_pixels, 5 * (np.prod(a.shape[:2]) + np.prod(b.shape[:2])))
            or max(w, hgt) > min(16384, max_side)):
        raise RegistrationError("估计画布超出智能模式安全上限。")


def _estimate(a, b, cfg, extreme, masks=(None, None)):
    ev = estimate_registration(a, b, {**cfg, "method": "sift", "warp_mode": "layered_parallax",
                                      "extreme_matching": extreme, "auto_lens_undistort": False}, *masks)
    _safe_chart(a, b, ev.homography_b_to_a, max_pixels=cfg.get("max_canvas_pixels", 40_000_000),
                max_side=cfg.get("max_canvas_side", 16384))
    return ev


def _register(a, b, cfg, record):
    pa, pb = _levels(a), _levels(b)
    try:
        ev = _estimate(a, b, cfg, False)
        failure = None
    except RegistrationError as err:
        ev, failure = None, str(err)
    count = ev.metrics["inliers"] if ev is not None else None
    info = dict(frame_a=pa, frame_b=pb, initial_inliers=count,
                initial_failure=failure, weak_inlier_threshold=28,
                dark_median_threshold=22, dark_highlight_threshold=65, low_contrast_threshold=22)
    triggers = []
    # A backlit silhouette can have a low median but hundreds of dependable
    # features in sunlit detail. Darkness alone is not a matching failure.
    if any(p["median"] < 22 and p["p95"] < 65 for p in (pa, pb)):
        triggers.append("暗部占主导")
    if min(pa["p95_minus_p05"], pb["p95_minus_p05"]) < 22:
        triggers.append("灰度动态范围窄")
    if count is None or count < 28:
        triggers.append("初始几何支持不足")
    if not triggers:
        record(1, "extreme_matching", False,
               f"亮度与对比度未示退化，初始 SIFT 有 {count} 个内点，无需救援。", info)
        return ev, False
    try:
        rescued = _estimate(a, b, cfg, True)
    except RegistrationError as err:
        info["rescue_failure"] = str(err)
        record(1, "extreme_matching", False, "已尝试救援，未得到可验证的新配准", info)
        if ev is None:
            raise RegistrationError("常规与极端匹配均未得到可信配准；请增加重叠或纹理。") from err
        return ev, False
    diag = rescued.metrics["extreme_matching"]
    info.update(stages_run=diag["stages_run"], selected_stage=diag["stage"],
                verified_inliers=diag["inliers"], triggers=triggers)
    if ev is not None:
        # A different repeated facade can also look like a successful rescue.
        # Don't trade a valid primary consensus for a contradictory weak fit.
        native_t = cfg.get("ransac_threshold", 4.) / min(1., cfg.get("max_feature_size", 1600)
                                                          / max(a.shape[:2]))
        _, primary_error = _residuals(ev)
        primary = primary_error <= native_t
        if np.any(primary):
            xy = cv2.perspectiveTransform(ev.pts_b[primary, None], rescued.homography_b_to_a)[:, 0]
            retained = float(np.mean(np.linalg.norm(xy-ev.pts_a[primary], axis=1) <= 1.5*native_t))
            info["initial_consensus_retained"] = retained
            if retained < .60 and diag["inliers"] < 2 * count:
                record(1, "extreme_matching", False, "救援模型与原共识冲突且支持不足，保留常规配准", info)
                return ev, False
    record(1, "extreme_matching", True, "、".join(triggers)
           + f"；采用第 {diag['stage']} 级救援结果，实测 {diag['inliers']} 个内点。", info)
    return rescued, True


def _residuals(ev):
    projected = cv2.perspectiveTransform(ev.pts_b[:, None], ev.homography_b_to_a)[:, 0]
    vectors = ev.pts_a-projected
    return vectors, np.linalg.norm(vectors, axis=1)


def _camera(a, b, ev, cfg, extreme):
    # Cheap rejection on the geometrically plausible (not just RANSAC-inlier)
    # tail. A few gross descriptor outliers cannot justify optimizing a camera.
    _, error = _residuals(ev)
    diag = float(np.hypot(*a.shape[:2]))
    close = error[error < .045*diag]
    p80 = float(np.percentile(close, 80)) if len(close) else None
    info = dict(plausible_matches=len(close), residual_p80_px=p80, minimum_support=28,
                preroute_threshold_px=max(.65, .00035*diag))
    reason = "有效空间支持不足，保留原始镜头"
    if len(close) >= 28 and p80 <= info["preroute_threshold_px"]:
        reason = f"有效匹配残差 P80 仅 {p80:.2f} 像素，无显著径向误差证据。"
    elif len(close) >= 28:
        from .lens_undistort import estimate_radial_distortion_pair
        from .registration_enhancements import rectify_inputs
        try:
            fit = estimate_radial_distortion_pair(a, b, points_a=ev.pts_a, points_b=ev.pts_b)
            info.update(asdict(fit))
            info["solver_accepted"] = info.pop("accepted")
            # Brown coordinates use 0.75 * diagonal; at a sensor corner r=2/3.
            r = 2/3
            shift = .5*diag*abs(fit.k1*r*r + fit.k2*r**4)
            info["corner_shift_px"] = float(shift)
            enough = (fit.accepted and fit.support >= 8 and shift >= 2 and
                      fit.before_rmse - fit.after_rmse >= max(.45, .35*fit.before_rmse))
            reason = "径向模型未通过同一留出集的显著增益守卫"
            if enough:
                from ._auto_pro_lens_guard import broad_lens_support
                enough, spatial = broad_lens_support(a.shape, b.shape, ev.pts_a, ev.pts_b, fit)
                info["spatial_validation"] = spatial
                reason = "独立留出位置未证实跨区域的镜头收益，保留原图检查视差。"
            if enough:
                model = {**asdict(fit), "keep_fov": True, "shape_a": list(a.shape[:2]),
                         "shape_b": list(b.shape[:2])}
                ca, cb, ma, mb = rectify_inputs(a, b, model, None, None)
                corrected = _estimate(ca, cb, cfg, extreme, (ma, mb))
                info["corrected_inliers"] = corrected.metrics["inliers"]
                if corrected.metrics["inliers"] >= .55 * ev.metrics["inliers"]:
                    reason = (f"留出 RMSE 从 {fit.before_rmse:.2f} 降至 {fit.after_rmse:.2f} 像素，"
                              "双图跨区域收益和实际覆盖均通过。")
                    return ca, cb, (ma, mb), corrected, model, reason, info
                reason = "矫正后重配准丢失过多内点，回退原图"
        except (RegistrationError, cv2.error, ValueError, np.linalg.LinAlgError):
            reason = "镜头拟合或矫正后配准不稳定，保留原图"
    return a, b, (None, None), ev, None, reason, info


def _subset(ev, keep, primary):
    return replace(ev, pts_a=ev.pts_a[keep], pts_b=ev.pts_b[keep],
                   metrics={**ev.metrics, "warp_inliers": int(keep.sum()),
                            "secondary_plane_inliers": int((keep & ~primary).sum())})


def _depth(a, b, ev, cfg):
    """Select a model from independent positions and nearby residual-vector votes."""
    from .layered_parallax import _unique_indices, estimate_dual_planes

    delta, err = _residuals(ev)
    scale = min(1., cfg.get("max_feature_size", 1600)/max(a.shape[:2]))
    threshold = float(cfg.get("ransac_threshold", 4.))/scale
    primary = err <= threshold
    # Only fit local warps on independent sites, not SIFT orientation duplicates.
    ids = _unique_indices(ev.pts_a, ev.pts_b)
    t = max(1.35/scale, .0015*np.hypot(*a.shape[:2]))
    plausible = ids[err[ids] < .22*np.hypot(*a.shape[:2])]
    moving = plausible[err[plausible] > t]
    required = max(14, int(.025*len(plausible)))
    info = dict(independent_matches=len(ids), elevated_sites=len(moving), min_coherent_sites=required,
                elevation_threshold_px=float(t), primary_inliers=int(primary.sum()),
                residual_p90_px=float(np.percentile(err[plausible], 90)) if len(plausible) else None)
    global_ev = _subset(ev, primary, primary)
    if len(moving) < required or len(plausible) < 16:
        return "homography", global_ev, info
    # A coherent displacement must have nearby independent votes. A global-H
    # outlier is not in itself a new depth; repetitive facades produce many.
    pts = np.ascontiguousarray(ev.pts_b[plausible], np.float32)
    search = cv2.flann_Index(pts, dict(algorithm=1, trees=2))
    nn = search.knnSearch(np.ascontiguousarray(ev.pts_b[moving], np.float32), 9,
                          params={"checks": 64})[0][:, 1:]
    near = plausible[nn]
    dist = np.linalg.norm(ev.pts_b[near]-ev.pts_b[moving, None], axis=2)
    drift = np.linalg.norm(delta[near]-delta[moving, None], axis=2)
    votes = ((dist < .09*np.hypot(*b.shape[:2])) &
             (drift < np.minimum(.65*t+.22*err[moving, None], .85*err[moving, None])))
    coherent = moving[votes.sum(axis=1) >= 3]
    info["coherent_sites"] = len(coherent)
    if len(coherent) < required:
        return "homography", global_ev, info
    xy = ev.pts_a[coherent]
    hull = cv2.contourArea(cv2.convexHull(xy.astype("f")))/np.prod(a.shape[:2])
    span = np.ptp(xy, axis=0)/a.shape[1::-1]
    info.update(coherent_hull_fraction=float(hull), coherent_max_span=float(span.max()))
    if hull < .012 or span.max() < .25:
        # A small moving island should be handled by motion-aware ownership,
        # not by bending a well-aligned static background around it.
        return "homography", global_ev, info

    local = dict(cfg.get("layered_parallax", {}))
    planes = estimate_dual_planes(ev.pts_a, ev.pts_b,
                                  ransac_threshold=local.get("ransac_threshold", 3.),
                                  min_secondary=local.get("min_secondary", 12))
    if planes.H2 is not None:
        sec = planes.inliers2
        separation = float(np.median(err[sec]))
        # A genuine compact second surface should explain *most* coherent
        # disparities precisely. Graded depth can itself yield a spurious
        # second RANSAC plane on a narrow strip, but leaves many sites between.
        p2 = cv2.perspectiveTransform(ev.pts_b[coherent, None], planes.H2)[:, 0]
        fits = np.linalg.norm(p2-ev.pts_a[coherent], axis=1) < max(t, .14*separation)
        frac = float(fits.mean())
        sec_hull = cv2.contourArea(cv2.convexHull(ev.pts_a[sec].astype("f")))/np.prod(a.shape[:2])
        info.update(secondary_sites=int(sec.sum()), separation_px=separation,
                    secondary_hull_fraction=float(sec_hull), second_explains_coherent=frac)
        if sec.sum() >= required and sec_hull >= .012 and frac >= .68 and separation > 3*t:
            return "layered_parallax", ev, info
    # APAP receives only verified local/primary support. Rejected descriptor
    # matches do not get to distort the mesh or inflate its apparent RMSE gain.
    aa = np.ascontiguousarray(ev.pts_a, np.float32)[:, None]
    bb = np.ascontiguousarray(ev.pts_b, np.float32)[:, None]
    trusted = _multiplane_consensus(bb, aa, primary, ev.homography_b_to_a, threshold, b.shape, a.shape)
    trusted[coherent] = True
    return "apap", _subset(ev, trusted, primary), info


def _render_depth(a, b, masks, ev, registration_config):
    mode, evidence, stats = _depth(a, b, ev, registration_config)
    try:
        reg = warp_registration(a, b, evidence, {**registration_config, "warp_mode": mode}, *masks)
    except (RegistrationError, cv2.error, np.linalg.LinAlgError):
        if mode == "homography":
            raise
        reg = None
        fallback = "invalid_local_warp"
    else:
        fallback = reg.metrics.get("apap_fallback_reason") or reg.metrics.get("layered_fallback_reason")
    if reg is not None and mode != "homography" and reg.metrics["warp_mode_applied"] != "homography":
        base = reg.metrics["global_rmse_px"]
        after = reg.metrics["apap_rmse_px" if mode == "apap" else "layered_rmse_px"]
        stats.update(global_rmse_px=base, candidate_rmse_px=after)
        if base - after < max(.20, .08*base):
            fallback = "insufficient_material_rmse_gain"
            reg = None
    if reg is None:
        primary = _residuals(ev)[1] <= registration_config.get("ransac_threshold", 4.) / min(
            1., registration_config.get("max_feature_size", 1600) / max(a.shape[:2]))
        reg = warp_registration(a, b, _subset(ev, primary, primary),
                                {**registration_config, "warp_mode": "homography"}, *masks)
    applied = reg.metrics["warp_mode_applied"]
    stats.update(proposed_mode=mode, applied_mode=applied, fallback_reason=fallback)
    return reg, mode, stats


def diagnose_geometry(img_a: np.ndarray, img_b: np.ndarray, registration_config: dict,
                      record: Record) -> RegistrationResult:
    """Register two BGR frames and record five actual decisions. CPU/offline only."""
    original, extreme = _register(img_a, img_b, registration_config, record)
    a, b, masks, ev, model, reason, info = _camera(img_a, img_b, original, registration_config, extreme)
    try:
        reg, mode, stats = _render_depth(a, b, masks, ev, registration_config)
    except (RegistrationError, cv2.error, np.linalg.LinAlgError):
        if model is None:
            raise
        # Sparse support cannot certify *raster* overlap after FOV fitting.
        # Never discard a pre-existing unrectified registration in this case.
        model = None
        reason = "矫正后有效画布未通过守卫；已使用原镜头配准重新拼接。"
        info["raster_fallback"] = "rectified_warp_failed"
        reg, mode, stats = _render_depth(img_a, img_b, (None, None), original, registration_config)
    info["accepted"] = model is not None
    record(1, "auto_lens_undistort", model is not None, reason, info)
    applied = reg.metrics["warp_mode_applied"]
    if model is not None:
        # Already rectified exactly once. Persist coordinate-system metadata
        # only now; passing it to warp_registration would rectify twice.
        reg.metrics["radial_distortion"] = model
    if extreme:
        reg.metrics["extreme_matching_requested"] = True
    reason_global = ("无足够连续的空间残差，保留全局单应性。" if mode == "homography" else
                     "局部修正未通过几何守卫，回退全局单应性。")
    reasons = {"homography": reason_global,
               "apap": f"{stats.get('coherent_sites', 0)} 处相邻匹配存在一致残差，局部网格通过几何守卫。",
               "layered_parallax": f"第二平面解释了 {stats.get('second_explains_coherent', 0):.0%} "
                                   "的一致位移，双层网格通过几何守卫。"}
    names = {"homography": "global_homography", "apap": "apap", "layered_parallax": "layered_parallax"}
    for k, name in names.items():
        reason = reasons[k] if k == applied else "未采用：" + reasons[applied]
        record(2, name, k == applied, reason, stats.copy())
    return reg
