"""Inverse spherical warps for calibrated pinhole cameras and tiny planets.

World and camera frames are right-handed: +X right, +Y down, +Z forward.
Each R maps a camera column vector into the world frame. Pixel coordinates
refer to pixel centres; the longitude cut is *between* the last/first column.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, overload

import cv2
import numpy as np

from .spherical_blend import circular_optimal_seam_multiband, flat_linear_blend


def _image(img: np.ndarray) -> None:
    if (not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3
            or img.shape[2] != 3 or min(img.shape[:2]) < 1 or max(img.shape[:2]) >= 32767):
        raise ValueError("Expected non-empty uint8 BGR image (axes below OpenCV remap limit)")


def _dimension(value: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or not 1 <= value < 32767:
        raise ValueError(f"{name} must be an integer in [1,32766]")
    return int(value)


def _warp(img: np.ndarray, rotation: np.ndarray, focal: float, width: int, height: int,
          ) -> tuple[np.ndarray, np.ndarray]:
    """Project output bearings onto one sensor, in bounded working tiles."""
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    theta = ((np.arange(width, dtype=np.float32) + .5) / width - .5) * (2 * np.pi)
    elev = (.5 - (np.arange(height, dtype=np.float32) + .5) / height) * np.pi
    st, ct = np.sin(theta), np.cos(theta)
    # Columns of R are camera basis vectors in world coordinates.
    r = rotation.astype(np.float32)
    proj = st[:, None] * r[0] + ct[:, None] * r[2]
    layer = np.zeros((height, width, 3), np.uint8)
    mask = np.zeros((height, width), bool)
    for start in range(0, height, 96):
        sl = slice(start, min(start + 96, height))
        cs, sn = np.cos(elev[sl, None]), np.sin(elev[sl, None])
        z = cs * proj[:, 2] - sn * r[1, 2]
        invz = np.divide(focal, z, out=np.zeros_like(z), where=z > 1e-6)
        u = cx + (cs * proj[:, 0] - sn * r[1, 0]) * invz
        v = cy + (cs * proj[:, 1] - sn * r[1, 1]) * invz
        valid = (z > 1e-6) & (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1)
        if valid.any():
            tile = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            tile[~valid] = 0
            layer[sl] = tile
            mask[sl] = valid
    return layer, mask


@overload
def render_equirectangular(images: Sequence[np.ndarray], rotations: Sequence[np.ndarray],
                           focals: Sequence[float] | float, width: int = ..., height: int | None = ...,
                           *, blend: str = ..., levels: int = ...,
                           return_mask: Literal[False] = ...) -> np.ndarray: ...


@overload
def render_equirectangular(images: Sequence[np.ndarray], rotations: Sequence[np.ndarray],
                           focals: Sequence[float] | float, width: int = ..., height: int | None = ...,
                           *, blend: str = ..., levels: int = ...,
                           return_mask: Literal[True]) -> tuple[np.ndarray, np.ndarray]: ...


def render_equirectangular(images: Sequence[np.ndarray], rotations: Sequence[np.ndarray],
                           focals: Sequence[float] | float, width: int = 2048, height: int | None = None,
                           *, blend: str = "circular", levels: int = 5,
                           return_mask: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Render the full 360° × 180° domain, with black where no camera observed.

    Intrinsics are square pixels, centered principal point, no distortion.
    'focals' is in original input pixels (one scalar or one per frame).
    'flat' uses planar distance feather; 'circular' uses periodic seam + bands.
    """
    width = _dimension(width, "width")
    height = _dimension(max(1, width // 2) if height is None else height, "height")
    rs = np.asarray(rotations, dtype=np.float64)
    fs = np.broadcast_to(np.asarray(focals, dtype=np.float64), (len(images),))
    if (not len(images) or rs.shape != (len(images), 3, 3) or not np.isfinite(rs).all()
            or not np.allclose(rs.transpose(0, 2, 1) @ rs, np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(rs), 1, atol=1e-4)):
        raise ValueError("Expected one proper camera-to-world rotation per input")
    if not np.isfinite(fs).all() or np.any(fs <= 0):
        raise ValueError("Focal lengths must be finite and positive")
    if blend not in {"flat", "circular"}:
        raise ValueError("blend must be flat or circular")
    layers, masks = [], []
    for img, rotation, focal in zip(images, rs, fs):
        _image(img)
        layer, mask = _warp(img, rotation, float(focal), width, height)
        layers.append(layer)
        masks.append(mask)
    if blend == "flat":
        out = flat_linear_blend(layers, masks)
    else:
        out = circular_optimal_seam_multiband(layers, masks, levels)
    if return_mask:
        mask = masks[0].copy()
        for other in masks[1:]:
            mask |= other
        return out, mask
    return out


def equirectangular_to_tiny_planet(equirect_bgr: np.ndarray, size: int = 1024, *,
                                   yaw_deg: float = 0., pitch_deg: float = 0.,
                                   zoom: float = 1.) -> np.ndarray:
    """Inverse stereographic projection about the nadir, not a polar unwrap.

    A radius of 0.32 * size * zoom reaches the equator before tilt. The centre
    points straight down unless tilted; positive pitch tilts it toward +Z.
    """
    _image(equirect_bgr)
    size = _dimension(size, "size")
    if not np.isfinite([yaw_deg, pitch_deg, zoom]).all() or zoom <= 0:
        raise ValueError("Yaw, pitch and zoom must be finite; zoom must be positive")
    h, w = equirect_bgr.shape[:2]
    # Pad in longitude only, so bilinear interpolation across the first/last
    # texel works for NPOT widths. Clamp latitude rather than wrapping poles.
    src = cv2.copyMakeBorder(equirect_bgr, 0, 0, 1, 1, cv2.BORDER_WRAP)
    if src.shape[1] >= 32767:
        raise ValueError("Texture too wide for wrapped OpenCV remap")
    yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    axis = (np.arange(size, dtype=np.float64) - .5 * (size - 1)) / (.32 * size)
    out = np.empty((size, size, 3), dtype=np.uint8)
    for start in range(0, size, 128):
        sl = slice(start, min(start + 128, size))
        x, y = axis[None, :], axis[sl, None]
        radius = np.hypot(x, y)
        angle = 2 * np.arctan2(radius, zoom)
        factor = np.divide(np.sin(angle), radius, out=np.zeros_like(radius), where=radius > 0)
        xx, yy, zz = x * factor, np.cos(angle), -y * factor
        v, zt = cp * yy - sp * zz, sp * yy + cp * zz
        theta = np.arctan2(cy * xx + sy * zt, cy * zt - sy * xx)
        u = ((theta / (2 * np.pi) + .5) * w + .5).astype(np.float32)
        row = ((np.arcsin(np.clip(v, -1, 1)) / np.pi + .5) * h - .5).clip(0, h - 1)
        out[sl] = cv2.remap(src, u, row.astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    return out


def boundary_metrics(panorama: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | int | None]:
    """Mean absolute luma jump and slope change at the cut-adjacent samples.

    Values are in 8-bit BT.601 luma levels (and levels/pixel). Only rows
    covered at both endpoints and their immediate neighbours participate.
    'None' means that no such measurement exists, NOT perfect continuity.
    """
    _image(panorama)
    h, w = panorama.shape[:2]
    if mask is not None and mask.shape != (h, w):
        raise ValueError("Boundary mask shape must match panorama")
    ok = np.ones(h, bool) if mask is None else np.asarray(mask, bool)[:, [0, 1 % w, -2 % w, -1]].all(axis=1)
    if w < 4:
        ok[:] = False
    vals: dict[str, float | int | None] = dict(boundary_luma_jump=None, boundary_gradient_jump=None,
                                               boundary_valid_rows=int(ok.sum()))
    if ok.any():
        y = panorama[ok][:, [0, 1, -2, -1]].astype(np.float32) @ np.array([.114, .587, .299], np.float32)
        vals["boundary_luma_jump"] = float(np.abs(y[:, 0] - y[:, 3]).mean())
        cross = y[:, 0] - y[:, 3]
        left, right = y[:, 3] - y[:, 2], y[:, 1] - y[:, 0]
        vals["boundary_gradient_jump"] = float((.5 * (np.abs(cross - left) + np.abs(right - cross))).mean())
    return vals
