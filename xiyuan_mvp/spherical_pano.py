"""Rotation-only panoramas on a full 2:1 sphere, with explicit observation support.

All rotations map camera (right, down, forward) into a common world frame.
Longitude increases to the right; positive latitude is up. A black pixel
outside `coverage_mask` means *unobserved*, not synthesized sky or floor.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from .spherical_pose import (
    MatchEdge, estimate_pose_graph, global_rotation_bundle_adjustment,
    level_horizon_rotations, pose_metrics, so3_exp,
)
from .spherical_render import (
    boundary_metrics, circular_optimal_seam_multiband, equirectangular_to_tiny_planet,
    flat_linear_blend, render_equirectangular,
)

Intrinsics = float | Sequence[float] | np.ndarray


@dataclass
class SphericalPanorama:
    """Leveled render poses, original-frame intrinsics and geometric evidence."""
    equirectangular: np.ndarray
    tiny_planet: np.ndarray
    coverage_mask: np.ndarray
    rotations: np.ndarray
    focals: np.ndarray
    metrics: dict[str, Any]
    edges: Sequence[MatchEdge]
    initial_rotations: np.ndarray
    initial_focals: np.ndarray

    @property
    def cameras(self) -> list[dict]:
        """JSON-ready camera-to-world matrices and pinhole focal lengths in pixels."""
        return [{"R": r.tolist(), "f": float(f)} for r, f in zip(self.rotations, self.focals)]


def stitch_spherical_360(
    images: Sequence[np.ndarray],
    *,
    focal_px: Intrinsics | None = None,
    fov_deg: Intrinsics | None = None,
    width: int = 2048,
    planet_size: int = 1024,
    bundle_adjust: bool = True,
    level_horizon: bool = True,
    blend: str = "circular",
    levels: int = 5,
    seam_longitude_deg: float = -180.0,
) -> SphericalPanorama:
    """Fit an image graph and render it; suitable for partial sweeps as well as rings.

    Inputs are ordered uint8 BGR pinhole images. Set either a known horizontal
    FOV in degrees or focal length(s) in original pixels; if neither is given
    a shared focal scale is estimated. BA uses every verified overlapping pair;
    disabling BA is a *strictly adjacent-only* baseline requiring capture order.
    Leveling is one global change of gauge, not independent pose flattening.
    `seam_longitude_deg` selects the meridian at the left/right output boundary.
    """
    start = perf_counter()
    images = list(images)
    if len(images) < 2:
        raise ValueError("at least two overlapping images required")
    for image in images:
        if (not isinstance(image, np.ndarray) or image.ndim != 3 or
                image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 16):
            raise ValueError("images must be uint8 H x W x 3 BGR arrays")
    if focal_px is not None and fov_deg is not None:
        raise ValueError("provide only one of focal_px or fov_deg")
    if not isinstance(width, (int, np.integer)) or not 16 <= width < 32764 or width % 2:
        raise ValueError("width must be even and in [16,32762] for a 2:1 sphere")
    if not isinstance(planet_size, (int, np.integer)) or not 2 <= planet_size < 32767:
        raise ValueError("planet_size must be an integer in [2,32766]")
    if not isinstance(levels, (int, np.integer)) or not 0 <= levels <= 12:
        raise ValueError("levels must be an integer in [0,12]")
    if not np.isfinite(seam_longitude_deg) or blend not in ("flat", "circular"):
        raise ValueError("invalid seam longitude or blend mode")

    shapes = [im.shape[:2] for im in images]
    edges, initial, f0 = estimate_pose_graph(
        images, focal_px=focal_px, fov_deg=fov_deg, adjacent_only=not bundle_adjust)
    fit_start = perf_counter()
    before = pose_metrics(initial, edges, shapes, f0)
    diagnostics: dict[str, Any] = {}
    if bundle_adjust:
        rotations, focals, diagnostics = global_rotation_bundle_adjustment(
            initial, edges, shapes, f0, optimize_focal=focal_px is None and fov_deg is None)
    else:
        rotations, focals = initial.copy(), f0.copy()
    pre_level = pose_metrics(rotations, edges, shapes, focals)
    if level_horizon:
        rotations = level_horizon_rotations(rotations)
    angle = np.deg2rad(-180.0 - seam_longitude_deg)
    rotations = so3_exp(np.array([0., angle, 0.])) @ rotations
    after = pose_metrics(rotations, edges, shapes, focals)
    render_start = perf_counter()
    pano, support = render_equirectangular(images, rotations, focals, width=width,
                                            blend=blend, levels=levels, return_mask=True)
    support = support.astype(bool, copy=False)
    planet = equirectangular_to_tiny_planet(pano, size=planet_size)
    metrics = {
        "before": before, "pre_level": pre_level, "after": after,
        "optimizer": diagnostics, "bundle_adjust": bundle_adjust, "level_horizon": level_horizon,
        "edge_inliers": [[int(e.i), int(e.j), len(e.points_i)] for e in edges],
        "focal_mode": "estimated" if focal_px is None and fov_deg is None else "supplied",
        "blend": blend, "seam_longitude_deg": float(seam_longitude_deg),
        "coverage_fraction": float(support.mean()),
        "longitude_coverage_deg": float(360. * support.any(axis=0).mean()),
        "equator_coverage_deg": float(360. * support[len(support)//2].mean()),
        "observed_endpoint_overlap": after["loop_error_deg"] is not None,
        **boundary_metrics(pano, support),
        "seconds": {"matching": fit_start-start, "pose": render_start-fit_start,
                    "render_and_planet": perf_counter()-render_start},
    }
    metrics["seconds"]["total"] = perf_counter()-start
    return SphericalPanorama(pano, planet, support, rotations, focals, metrics, edges, initial, f0)


__all__ = [
    "SphericalPanorama", "MatchEdge", "stitch_spherical_360", "global_rotation_bundle_adjustment",
    "level_horizon_rotations", "render_equirectangular", "equirectangular_to_tiny_planet",
    "circular_optimal_seam_multiband", "flat_linear_blend",
]
