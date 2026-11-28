from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .errors import RegistrationError
from .types import RegistrationResult


def _divergence_lattice(height, width):
    return np.meshgrid(np.linspace(.1, .9, 5) * (width - 1),
                       np.linspace(.1, .9, 5) * (height - 1))


def check_registration_divergence(
    h_first: np.ndarray, h_second: np.ndarray, image_shape: tuple[int, ...],
    threshold_px: float = 3.0, *, overlap_mask_b: np.ndarray | None = None,
) -> dict:
    """Compare two B→A estimates in native pixel coordinates (not canvas H's).

    Sample a 5×5 lattice in the central 80% of B. An optional mask is also
    in *B* coordinates. No feature extractor or second registration is run.
    Invalid estimates/empty evidence are warnings, not zero disagreement.
    """
    h, w = image_shape[:2]
    if min(h, w) < 1:
        raise ValueError("expected positive image dimensions")
    x, y = _divergence_lattice(h, w)
    if overlap_mask_b is not None:
        if overlap_mask_b.shape != (h, w):
            raise ValueError("overlap_mask_b must match the right image")
        keep = overlap_mask_b[np.rint(y).astype(int), np.rint(x).astype(int)] != 0
        x, y = x[keep], y[keep]
    return _compare_lattice(h_first, h_second, x, y, threshold_px)


def _compare_lattice(h_first, h_second, x, y, threshold_px):
    if not np.isfinite(threshold_px) or threshold_px < 0:
        raise ValueError("expected a nonnegative finite threshold")
    points = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size)))
    report = dict(warning=True, reason="no_overlap_samples", sample_count=len(points),
                  median_divergence_px=None, threshold_px=float(threshold_px))
    if not len(points):
        return report
    projections = []
    for matrix in (h_first, h_second):
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError("expected two 3x3 homographies")
        if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
            return {**report, "reason": "invalid_homography"}
        # Normalize homogeneous scale before checking for poles.
        projected = points @ (matrix / np.abs(matrix).max()).T
        z = projected[:, 2:]
        if np.any(np.abs(z) < 1e-12):
            return {**report, "reason": "point_at_infinity"}
        projections.append(projected[:, :2] / z)
    median = float(np.median(np.linalg.norm(projections[0] - projections[1], axis=1)))
    warned = median > threshold_px
    return {**report, "warning": bool(warned), "median_divergence_px": median,
            "reason": "divergent" if warned else "consistent"}


def _resize_for_features(image: np.ndarray, max_size: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    scale = min(1.0, max_size / max(height, width))
    resized = image if scale == 1.0 else cv2.resize(
        image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    transform = np.array(
        [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return resized, transform


def _detect_matches(
    image_a: np.ndarray, image_b: np.ndarray, ratio_test: float, *, orb=False
) -> tuple[list[cv2.KeyPoint], list[cv2.KeyPoint], list[cv2.DMatch], str]:
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)

    if not orb and hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=8000)
        norm = cv2.NORM_L2
        method = "SIFT"
    else:
        detector = cv2.ORB_create(nfeatures=8000)
        norm = cv2.NORM_HAMMING
        method = "ORB"

    keypoints_a, descriptors_a = detector.detectAndCompute(gray_a, None)
    keypoints_b, descriptors_b = detector.detectAndCompute(gray_b, None)
    if descriptors_a is None or descriptors_b is None:
        raise RegistrationError("图片纹理不足，无法提取有效特征。")

    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(descriptors_b, descriptors_a, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < ratio_test * pair[1].distance]
    good.sort(key=lambda match: match.distance)
    return keypoints_a, keypoints_b, good, method


def _build_canvas(
    image_a: np.ndarray, image_b: np.ndarray, homography: np.ndarray
) -> tuple[np.ndarray, tuple[int, int]]:
    height_a, width_a = image_a.shape[:2]
    height_b, width_b = image_b.shape[:2]
    corners_a = np.float32(
        [[0, 0], [width_a, 0], [width_a, height_a], [0, height_a]]
    ).reshape(-1, 1, 2)
    corners_b = np.float32(
        [[0, 0], [width_b, 0], [width_b, height_b], [0, height_b]]
    ).reshape(-1, 1, 2)
    warped_b = cv2.perspectiveTransform(corners_b, homography)
    all_corners = np.concatenate([corners_a, warped_b], axis=0).reshape(-1, 2)
    min_x, min_y = np.floor(all_corners.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(all_corners.max(axis=0)).astype(int)
    translation = np.array(
        [[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    size = (int(max_x - min_x), int(max_y - min_y))
    if size[0] <= 0 or size[1] <= 0 or size[0] * size[1] > 150_000_000:
        raise RegistrationError("估计的画布尺寸异常，配准结果不可用。")
    return translation, size


@dataclass
class RegistrationEvidence:
    """Reusable observations in native pixel coordinates, independent of the warp."""

    homography_b_to_a: np.ndarray
    pts_a: np.ndarray
    pts_b: np.ndarray
    match_image: np.ndarray
    metrics: dict


def _multiplane_consensus(source, target, primary, h_global, threshold, shape_b, shape_a):
    """Retain independently supported depth layers, not all global-H outliers.

    Work in matcher coordinates (the same units as the primary RANSAC).
    Each additional homography has to independently explain at least 12
    different positions on *both* images, with area, symmetric transfer and
    locally coherent displacement. The primary estimate is never refitted.
    """
    selected = primary.copy()
    src, dst = source.reshape(-1, 2), target.reshape(-1, 2)
    pred = cv2.perspectiveTransform(source, h_global).reshape(-1, 2)
    delta = dst - pred
    remaining = np.flatnonzero(~primary & (np.linalg.norm(delta, axis=1) < .22 * np.hypot(*shape_a[:2])))
    # Up to three secondary planes handles close objects and receding ground
    # without peeling ever weaker accidental consensuses in repeated textures.
    for _ in range(3):
        if len(remaining) < 12:
            break
        h, mask = cv2.findHomography(src[remaining], dst[remaining], cv2.USAC_MAGSAC, threshold)
        if h is None or mask is None:
            break
        keep = mask.ravel().astype(bool)
        ids, remaining = remaining[keep], remaining[~keep]
        if len(ids) < 12:
            break
        if not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
            continue
        # Re-evaluate the refined fit (RANSAC's provisional mask is not
        # always its final symmetric consensus). Scale inverse tolerance for
        # differing feature image sizes.
        back = cv2.perspectiveTransform(target[ids], np.linalg.inv(h)).reshape(-1, 2)
        forward = cv2.perspectiveTransform(source[ids], h).reshape(-1, 2)
        ratio = np.hypot(*shape_b[:2]) / np.hypot(*shape_a[:2])
        ids = ids[(np.linalg.norm(forward - dst[ids], axis=1) <= threshold)
                  & (np.linalg.norm(back - src[ids], axis=1) <= 1.5 * threshold * ratio)]
        if len(ids) < 12:
            continue
        # Reject isolated correspondences: at least two distinct neighbours
        # must agree within the slope of a plausible local disparity plane.
        loc = np.ascontiguousarray(src[ids])
        neighbours = cv2.flann_Index(loc, dict(algorithm=1, trees=2)).knnSearch(loc, 8, params={})[0]
        spacing = np.linalg.norm(loc[neighbours] - loc[:, None], axis=2)
        drift = np.linalg.norm(delta[ids[neighbours]] - delta[ids, None], axis=2)
        votes = (spacing > 1) & (spacing < .12 * np.hypot(*shape_b[:2])) & (drift < 2*threshold + .25*spacing/ratio)
        ids = ids[votes.sum(axis=1) >= 2]
        # Scale/orientation duplicates at a single SIFT location are not
        # independent observations; nor are repeated matches onto one tile.
        if any(len(np.unique(np.rint(p[ids]), axis=0)) < 12 or
               cv2.contourArea(cv2.convexHull(p[ids])) < .0005 * shape[0]*shape[1]
               for p, shape in ((src, shape_b), (dst, shape_a))):
            continue
        selected[ids] = True
    return selected


def _estimate_registration(
    image_a: np.ndarray, image_b: np.ndarray, config: dict,
    valid_mask_a: np.ndarray | None = None, valid_mask_b: np.ndarray | None = None,
    *, estimate_only=False,
) -> RegistrationEvidence | np.ndarray:
    cv2.setRNGSeed(int(config.get("seed", 2026)) % (2**31 - 1))
    if config.get("extreme_matching") and config.get("method", "sift") == "sift":
        from .registration_enhancements import extreme_evidence
        return extreme_evidence(image_a, image_b, config, valid_mask_a, valid_mask_b,
                                estimate_only=estimate_only)
    max_size = int(config.get("max_feature_size", 1600))
    small_a, scale_a = _resize_for_features(image_a, max_size)
    small_b, scale_b = _resize_for_features(image_b, max_size)
    if config.get("method", "sift") == "loftr":
        from .loftr import detect_matches
        keypoints_a, keypoints_b, matches, method = detect_matches(small_a, small_b, config)
    else:
        keypoints_a, keypoints_b, matches, method = _detect_matches(
            small_a, small_b, float(config.get("ratio_test", 0.75)), orb=config.get("method") == "orb"
        )
    for mask, scale, points, is_a in ((valid_mask_a, scale_a, keypoints_a, True),
                                      (valid_mask_b, scale_b, keypoints_b, False)):
        if mask is not None:
            matches = [m for m in matches if mask[
                min(mask.shape[0]-1, max(0, int(points[m.trainIdx if is_a else m.queryIdx].pt[1]/scale[1, 1]))),
                min(mask.shape[1]-1, max(0, int(points[m.trainIdx if is_a else m.queryIdx].pt[0]/scale[0, 0])))
            ] > 0]

    min_matches = int(config.get("min_matches", 12))
    if len(matches) < min_matches:
        raise RegistrationError(
            f"有效匹配点只有 {len(matches)} 个，至少需要 {min_matches} 个。"
        )

    source = np.float32([keypoints_b[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    target = np.float32([keypoints_a[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    h_small, inlier_mask = cv2.findHomography(
        source,
        target,
        cv2.RANSAC,
        float(config.get("ransac_threshold", 4.0)),
    )
    if h_small is None or inlier_mask is None:
        raise RegistrationError("RANSAC 无法估计有效的单应矩阵。")

    inliers = int(inlier_mask.ravel().sum())
    inlier_ratio = inliers / len(matches)
    if inliers < int(config.get("min_inliers", 8)):
        raise RegistrationError(f"RANSAC 内点只有 {inliers} 个，配准不可靠。")
    if inlier_ratio < float(config.get("min_inlier_ratio", 0.25)):
        raise RegistrationError(f"RANSAC 内点比例仅为 {inlier_ratio:.1%}，配准不可靠。")

    homography = np.linalg.inv(scale_a) @ h_small @ scale_b
    if not np.isfinite(homography).all() or abs(homography[2, 2]) < 1e-10:
        raise RegistrationError("单应矩阵异常，无法构建画布。")
    homography /= homography[2, 2]
    if estimate_only:
        return homography

    accepted = inlier_mask.ravel().astype(bool)
    if config.get("warp_mode", "homography") == "apap":
        accepted = _multiplane_consensus(source, target, accepted, h_small,
                                         float(config.get("ransac_threshold", 4.)), small_b.shape, small_a.shape)
    match_image = cv2.drawMatches(
        small_b,
        keypoints_b,
        small_a,
        keypoints_a,
        matches,
        None,
        matchesMask=accepted.astype(np.uint8).tolist(),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    metrics = {
        "feature_method": method,
        "raw_keypoints_a": len(keypoints_a),
        "raw_keypoints_b": len(keypoints_b),
        "good_matches": len(matches),
        "inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "warp_inliers": int(accepted.sum()),
        "secondary_plane_inliers": int(accepted.sum()) - inliers,
    }
    # A main-plane inlier filter would discard precisely the observations needed
    # by the second RANSAC. Pass unclassified ratio-test matches to that renderer.
    evidence_ids = slice(None) if config.get("warp_mode") == "layered_parallax" else accepted
    return RegistrationEvidence(homography, target[evidence_ids, 0].astype(np.float64) / scale_a[0, 0],
                                source[evidence_ids, 0].astype(np.float64) / scale_b[0, 0], match_image, metrics)


def _global_warp_b(image, transform, size, valid_mask):
    source = np.full(image.shape[:2], 255, np.uint8) if valid_mask is None else valid_mask
    return (cv2.warpPerspective(image, transform, size),
            np.where(cv2.warpPerspective(source, transform, size) > 127, 255, 0).astype(np.uint8))


def _overlap(mask_a, mask_b):
    overlap = cv2.bitwise_and(mask_a, mask_b)
    smaller_area = min(cv2.countNonZero(mask_a), cv2.countNonZero(mask_b))
    return overlap, cv2.countNonZero(overlap) / max(smaller_area, 1)


def warp_registration(image_a, image_b, evidence: RegistrationEvidence, config,
                      valid_mask_a=None, valid_mask_b=None) -> RegistrationResult:
    """Warp original inputs with frozen evidence (including camera correction, if accepted)."""
    started = perf_counter()
    if "radial_distortion" in evidence.metrics:
        from .registration_enhancements import rectify_inputs
        image_a, image_b, valid_mask_a, valid_mask_b = rectify_inputs(
            image_a, image_b, evidence.metrics["radial_distortion"], valid_mask_a, valid_mask_b)
    homography = evidence.homography_b_to_a
    translation, canvas_size = _build_canvas(image_a, image_b, homography)
    canvas_a = cv2.warpPerspective(image_a, translation, canvas_size)
    source_mask_a = np.full(image_a.shape[:2], 255, dtype=np.uint8) if valid_mask_a is None else valid_mask_a
    mask_a = cv2.warpPerspective(source_mask_a, translation, canvas_size)
    mask_a = np.where(mask_a > 127, 255, 0).astype(np.uint8)
    mode = config.get("warp_mode", "homography")
    model = None
    if mode == "apap":
        from .apap_registration import warp_apap
        canvas_b, mask_b, warp_metrics, model = warp_apap(
            image_a, image_b, evidence.pts_a, evidence.pts_b, homography, translation, canvas_size,
            config.get("apap", {}), valid_mask_b=valid_mask_b, return_model=True)
    elif mode == "layered_parallax":
        from .layered_parallax import warp_layered_parallax
        canvas_b, mask_b, warp_metrics, model = warp_layered_parallax(
            image_a, image_b, evidence.pts_a, evidence.pts_b, homography, translation, canvas_size,
            config.get("layered_parallax"), valid_mask_b=valid_mask_b, return_model=True, valid_mask_a=valid_mask_a)
        warp_metrics["warp_inliers"] = warp_metrics["rmse_point_count"]
    elif mode == "homography":
        canvas_b, mask_b = _global_warp_b(image_b, translation @ homography, canvas_size, valid_mask_b)
        pred = cv2.perspectiveTransform(evidence.pts_b[:, None], homography)[:, 0]
        rmse = np.sqrt(np.mean(np.sum((pred - evidence.pts_a)**2, axis=1)))
        warp_metrics = {"warp_mode_applied": "homography", "global_rmse_px": float(rmse),
                        "folded_cells": 0}
    else:
        raise RegistrationError("registration.warp_mode 必须是 homography、apap 或 layered_parallax。")
    overlap, overlap_ratio = _overlap(mask_a, mask_b)
    minimum_overlap = float(config.get("min_overlap_ratio", 0.10))
    if overlap_ratio < minimum_overlap and warp_metrics["warp_mode_applied"] in ("apap", "layered_parallax"):
        # Coverage of feature coordinates cannot see holes in a previous
        # panorama's validity mask. Recheck actual raster overlap before use.
        fallback_started = perf_counter()
        canvas_b, mask_b = _global_warp_b(image_b, translation @ homography, canvas_size, valid_mask_b)
        model.displacement = None
        prefix = "apap" if mode == "apap" else "layered"
        warp_metrics.update(warp_mode_applied="homography", candidate_overlap_ratio=overlap_ratio,
                            folded_cells=0, **{f"{prefix}_fallback_reason": "insufficient_valid_overlap",
                                               f"{prefix}_rmse_px": warp_metrics["global_rmse_px"]})
        overlap, overlap_ratio = _overlap(mask_a, mask_b)
        warp_metrics["elapsed_s"] = warp_metrics.get("elapsed_s", 0.) + perf_counter() - fallback_started
    if overlap_ratio < minimum_overlap:
        raise RegistrationError(f"变换后的有效重叠区域仅为 {overlap_ratio:.1%}。")
    metrics = {
        **evidence.metrics, **warp_metrics,
        "warp_mode_requested": mode, "warp_seconds": perf_counter() - started,
        "overlap_ratio": overlap_ratio,
        "canvas_width": canvas_size[0],
        "canvas_height": canvas_size[1],
    }
    return RegistrationResult(
        image_a=image_a,
        image_b=image_b,
        canvas_a=canvas_a,
        canvas_b=canvas_b,
        mask_a=mask_a,
        mask_b=mask_b,
        overlap_mask=overlap,
        homography_b_to_a=homography,
        canvas_transform=translation,
        match_image=evidence.match_image,
        metrics=metrics,
        apap_model=model,
    )


def _register_images(image_a, image_b, config, valid_mask_a=None, valid_mask_b=None, *, estimate_only=False):
    evidence = _estimate_registration(image_a, image_b, config, valid_mask_a, valid_mask_b, estimate_only=estimate_only)
    if estimate_only:
        return evidence
    return warp_registration(image_a, image_b, evidence, config, valid_mask_a, valid_mask_b)


def cross_check_registration(reg, config, valid_mask_a=None, valid_mask_b=None):
    """Compare independent estimates, without downloading a second matcher or making another panorama."""
    primary = reg.metrics.get("feature_method")
    other = "sift" if primary == "LoFTR" else "orb"
    detail = {"primary_method": primary, "comparison_method": other.upper()}
    if primary == "ORB" and not hasattr(cv2, "SIFT_create"):
        return {**detail, "warning": True, "reason": "independent_method_unavailable",
                "median_divergence_px": None}
    try:
        # reg.image_a/b are the actual camera frames used to compute H.
        # Never calibrate them twice or compare the extreme matcher to itself.
        lens = reg.metrics.get("radial_distortion", {})
        if lens.get("accepted"):
            from .registration_enhancements import rectify_mask
            valid_mask_a = rectify_mask(valid_mask_a, reg.image_a.shape, lens["k1"], lens["k2"])
            valid_mask_b = rectify_mask(valid_mask_b, reg.image_b.shape, lens["k1_b"], lens["k2_b"])
        h2 = _register_images(reg.image_a, reg.image_b, {**config, "method": other,
                              "extreme_matching": False, "auto_lens_undistort": False},
                              valid_mask_a, valid_mask_b, estimate_only=True)
        if reg.apap_model is not None and reg.apap_model.displacement is not None:
            # The overlap mask now lives in a *nonlinearly* warped canvas.
            # Select native B probes through the accepted mesh, then compare
            # the two independent global estimates on those same probes.
            x, y = _divergence_lattice(*reg.image_b.shape[:2])
            native = np.column_stack((x.ravel(), y.ravel()))
            canvas = reg.apap_model.project_b_to_a(native) + reg.canvas_transform[:2, 2]
            rounded = np.rint(canvas)
            h, w = reg.overlap_mask.shape
            ids = np.flatnonzero(np.all((rounded >= 0) & (rounded < (w, h)), axis=1))
            ix, iy = rounded[ids].astype(int).T
            keep = ids[reg.overlap_mask[iy, ix] != 0]
            return {**detail, **_compare_lattice(reg.homography_b_to_a, h2, *native[keep].T,
                                                 config.get("divergence_threshold_px", 3.))}
        # Map the primary overlap to B's native grid; canvas coordinates must not be sampled as B.
        native_mask = cv2.warpPerspective(reg.overlap_mask, reg.canvas_transform @ reg.homography_b_to_a,
                                          reg.image_b.shape[1::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        return {**detail, **check_registration_divergence(reg.homography_b_to_a, h2, reg.image_b.shape,
                config.get("divergence_threshold_px", 3.), overlap_mask_b=native_mask)}
    except (RegistrationError, cv2.error, np.linalg.LinAlgError):
        return {**detail, "warning": True, "reason": "comparison_failed", "median_divergence_px": None}


def _with_matcher_fallback(operation, image_a, image_b, config, valid_mask_a, valid_mask_b):
    method = config.get("method", "sift")
    if config.get("warp_mode", "homography") not in ("homography", "apap", "layered_parallax"):
        raise RegistrationError("registration.warp_mode 必须是 homography、apap 或 layered_parallax。")
    if method not in ("sift", "loftr", "auto"):
        raise RegistrationError("配准方法必须是 sift、loftr 或 auto。")
    for image, mask in ((image_a, valid_mask_a), (image_b, valid_mask_b)):
        if mask is not None and mask.shape != image.shape[:2]:
            raise RegistrationError("有效图像区域与输入尺寸不一致。")
    lens = None
    if config.get("auto_lens_undistort"):
        from .registration_enhancements import estimate_camera_model, rectify_inputs
        lens = estimate_camera_model(image_a, image_b, valid_mask_a, valid_mask_b)
        image_a, image_b, valid_mask_a, valid_mask_b = rectify_inputs(
            image_a, image_b, lens, valid_mask_a, valid_mask_b)
    if method != "auto":
        result = operation(image_a, image_b, config, valid_mask_a, valid_mask_b)
    else:
        try:
            result = operation(image_a, image_b, {**config, "method": "sift"}, valid_mask_a, valid_mask_b)
        except RegistrationError as first_error:
            result = operation(image_a, image_b, {**config, "method": "loftr"}, valid_mask_a, valid_mask_b)
            result.metrics["sift_fallback_reason"] = str(first_error)
    if lens is not None:
        result.metrics["radial_distortion"] = lens
    if config.get("extreme_matching"):
        result.metrics["extreme_matching_requested"] = True
    return result


def estimate_registration(image_a, image_b, config, valid_mask_a=None, valid_mask_b=None) -> RegistrationEvidence:
    """Estimate reusable inliers and a shared global H without rendering a canvas.

    With accepted lens correction, points and H refer to the rectified frames;
    pass the ORIGINAL images to warp_registration to replay the camera maps.
    Select warp_mode=apap when comparing renderers to include the independently
    validated secondary planes in *both* sets of reprojection measurements.
    """
    return _with_matcher_fallback(_estimate_registration, image_a, image_b, config, valid_mask_a, valid_mask_b)


def register_images(image_a, image_b, config, valid_mask_a=None, valid_mask_b=None) -> RegistrationResult:
    return _with_matcher_fallback(_register_images, image_a, image_b, config, valid_mask_a, valid_mask_b)
