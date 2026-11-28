"""Adapters for the opt-in camera and matcher models. The legacy path imports neither."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, TYPE_CHECKING

import cv2
import numpy as np

from .errors import RegistrationError

if TYPE_CHECKING:
    from .registration import RegistrationEvidence


def estimate_camera_model(image_a: np.ndarray, image_b: np.ndarray,
                          mask_a: np.ndarray | None, mask_b: np.ndarray | None) -> dict:
    """Persist the full accept/reject decision, including evidence for identity."""
    try:
        from .lens_undistort import estimate_radial_distortion_pair
        estimate = estimate_radial_distortion_pair(
            image_a, image_b, valid_mask_a=mask_a, valid_mask_b=mask_b)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] == "scipy":
            raise RegistrationError("镜头自动矫正需要 SciPy；请安装 xiyuan-stitch[lens]。") from exc
        raise
    return {**asdict(estimate), "keep_fov": True, "shape_a": list(image_a.shape[:2]),
            "shape_b": list(image_b.shape[:2])}


def rectify_mask(mask: np.ndarray | None, shape: tuple[int, ...],
                 k1: float, k2: float) -> np.ndarray | None:
    """Propagate geometric support, not pixel brightness (black is valid content)."""
    if not (k1 or k2):
        return mask
    from .lens_undistort import undistort_image_radial
    support = (np.full(shape[:2], 255, np.uint8) if mask is None
               else np.where(mask != 0, 255, 0).astype(np.uint8))
    # Use the same bilinear footprint as the color renderer: no padded neighbor
    # may bleed into a pixel labelled valid.
    resampled = undistort_image_radial(support, k1, k2, keep_fov=True)
    return np.where(resampled == 255, 255, 0).astype(np.uint8)


def rectify_inputs(image_a: np.ndarray, image_b: np.ndarray, model: dict,
                   mask_a: np.ndarray | None, mask_b: np.ndarray | None) -> tuple:
    """Apply the recorded camera model to original (not previously rectified) rasters."""
    if not model.get("accepted"):
        return image_a, image_b, mask_a, mask_b
    from .lens_undistort import undistort_image_radial
    if (list(image_a.shape[:2]) != model["shape_a"] or
            list(image_b.shape[:2]) != model["shape_b"]):
        raise RegistrationError("图像尺寸和镜头标定坐标系不一致。")
    a = model["k1"], model["k2"]
    b = model["k1_b"], model["k2_b"]
    return (undistort_image_radial(image_a, *a), undistort_image_radial(image_b, *b),
            rectify_mask(mask_a, image_a.shape, *a), rectify_mask(mask_b, image_b.shape, *b))


def extreme_evidence(image_a: np.ndarray, image_b: np.ndarray, config: dict[str, Any],
                     mask_a: np.ndarray | None, mask_b: np.ndarray | None,
                     *, estimate_only: bool) -> RegistrationEvidence | np.ndarray:
    """Preserve the matcher's verified B→A solution; no second RANSAC on its inliers."""
    from .extreme_matching import match_extreme_pair
    from .registration import RegistrationEvidence, _multiplane_consensus, _resize_for_features

    size = int(config.get("max_feature_size", 1600))
    threshold = float(config.get("ransac_threshold", 4.0))
    result = match_extreme_pair(
        image_a, image_b, valid_mask_a=mask_a, valid_mask_b=mask_b,
        max_feature_size=size, ransac_threshold=threshold,
        ratio_test=float(config.get("ratio_test", .8)), min_matches=int(config.get("min_matches", 12)),
        min_inliers=int(config.get("min_inliers", 8)), min_inlier_ratio=float(config.get("min_inlier_ratio", .25)))
    h, diag = result.homography_b_to_a, result.diagnostics
    if not result.success or h is None:
        raise RegistrationError(f"极端匹配失败：{diag['matches']} 个匹配，{diag['inliers']} 个内点。")
    if estimate_only:
        return h
    a, b = result.pts_a, result.pts_b
    accepted = result.inlier_mask
    if config.get("warp_mode", "homography") == "apap":
        native_threshold = threshold / min(1., size / max(image_a.shape[:2]))
        accepted = _multiplane_consensus(b[:, None], a[:, None], accepted, h, native_threshold,
                                         image_b.shape, image_a.shape)
    # Draw in bounded preview grids; the evidence and RMSE stay in native pixels.
    previews, keypoints = [], []
    for img, pts in ((image_b, b[accepted]), (image_a, a[accepted])):
        small, scale = _resize_for_features(img, size)
        previews.append(small)
        keypoints.append([cv2.KeyPoint(float(x), float(y), 3.) for x, y in pts * scale[0, 0]])
    matches = [cv2.DMatch(i, i, 0.) for i in range(len(keypoints[0]))]
    visual = cv2.drawMatches(previews[0], keypoints[0], previews[1], keypoints[1], matches, None,
                             matchColor=(80, 212, 160), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    metrics = dict(feature_method="RootSIFT", extreme_matching=diag, good_matches=diag["matches"],
                   raw_keypoints_a=diag["keypoints_a"], raw_keypoints_b=diag["keypoints_b"],
                   inliers=diag["inliers"], inlier_ratio=diag["inlier_ratio"], warp_inliers=int(accepted.sum()),
                   secondary_plane_inliers=int(accepted.sum()) - diag["inliers"])
    # Layered parallax fits its own second plane from unclassified matches.
    # Filtering against the primary H here would erase that evidence.
    ids = slice(None) if config.get("warp_mode") == "layered_parallax" else accepted
    return RegistrationEvidence(h, a[ids].astype(np.float64), b[ids].astype(np.float64),
                                visual, metrics)
