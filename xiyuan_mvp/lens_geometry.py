"""Centered two-term Brown radial geometry, independent of calibration.

Pixel centers run from (0, 0) to (w-1, h-1). Divide centered coordinates
by 0.75 times the image diagonal; in these units the *forward* mapping is
x_d = x_u (1 + k1 r_u² + k2 r_u⁴). Negative k1 produces barrel distortion.
This is not an estimate of focal length, principal point, or a fisheye model.
"""
from __future__ import annotations

import cv2
import numpy as np


def frame(shape: tuple[int, ...]) -> tuple[np.ndarray, float]:
    h, w = shape[:2]
    if min(h, w) < 2:
        raise ValueError("radial geometry requires width and height >= 2")
    return np.array([w-1, h-1]) * .5, float(.75*np.hypot(w-1, h-1))


def forward(xy: np.ndarray, k1: float, k2: float) -> np.ndarray:
    r2 = (xy**2).sum(axis=-1, keepdims=True)
    return xy * (1 + r2*(k1 + k2*r2))


def _limit(k1: float, k2: float) -> float:
    """First positive stationary radius; the inverse must not cross this fold."""
    b, a = 3*k1, 5*k2
    d = b*b - 4*a
    if a == 0:
        return np.sqrt(-1/b) if b < 0 else np.inf
    if d < 0:
        return np.inf
    # Stable roots of a*s² + b*s + 1 = 0 for s = r².
    q = -.5*(b + np.copysign(np.sqrt(d), b))
    roots = [s for s in (q/a, 1/q) if s > 0]
    return np.sqrt(min(roots)) if roots else np.inf


def _radius(r: np.ndarray | float, k1: float, k2: float) -> np.ndarray | float:
    return r * (1 + r*r * (k1 + k2*r*r))


def _table(k1: float, k2: float, max_rd: float, n: int = 8193) -> tuple[np.ndarray, np.ndarray]:
    limit = _limit(k1, k2)
    high = min(max(1., max_rd*1.1), limit)
    while _radius(high, k1, k2) < max_rd and high < limit:
        high = min(2*high, limit)
    ru = np.linspace(0., high, n)
    return _radius(ru, k1, k2), ru


def physical(k1: float, k2: float) -> bool:
    """Whether inversion exists on the whole distorted sensor (including corners)."""
    limit = _limit(k1, k2)
    return not np.isfinite(limit) or _radius(limit, k1, k2) > 2/3 + 1.e-7


def inverse(xy: np.ndarray, k1: float, k2: float, *, strict: bool = False) -> np.ndarray:
    """Invert on the branch connected to the optical center via monotone 1-D LUT."""
    rd = np.sqrt((xy*xy).sum(axis=-1))
    if not rd.size:
        return xy.copy()
    dr, ur = _table(k1, k2, float(rd.max()))
    if strict and rd.max() > dr[-1] + 1.e-10:
        raise ValueError("distortion is not invertible at the requested radius")
    ru = np.interp(rd, dr, ur)
    return xy * (ru/np.maximum(rd, 1.e-30))[..., None]


def _points(points: np.ndarray, k1: float, k2: float) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64)
    if p.shape[-1:] != (2,) or not np.isfinite(p).all() or not np.isfinite([k1, k2]).all():
        raise ValueError("expected finite (..., 2) points and finite coefficients")
    return p


def distort_points_radial(points: np.ndarray, shape: tuple[int, ...], k1: float,
                          k2: float = 0.) -> np.ndarray:
    """Map ideal to measured pixel coordinates without any FOV rescaling."""
    c, s = frame(shape)
    p = (_points(points, k1, k2) - c)/s
    if np.any((p*p).sum(axis=-1) >= _limit(k1, k2)**2):
        raise ValueError("point beyond the first fold of the radial model")
    return c + s*forward(p, k1, k2)


def undistort_points_radial(points: np.ndarray, shape: tuple[int, ...], k1: float,
                            k2: float = 0.) -> np.ndarray:
    """Map measured pixels back to the ideal native grid (no FOV rescaling)."""
    c, s = frame(shape)
    return c + s*inverse((_points(points, k1, k2)-c)/s, k1, k2, strict=True)


def _remap(img: np.ndarray, k1: float, k2: float, zoom: float, invert: bool,
           interpolation: int, clip: bool = False) -> np.ndarray:
    c, s = frame(img.shape)
    h, w = img.shape[:2]
    if not np.isfinite([k1, k2]).all() or not physical(k1, k2):
        raise ValueError("coefficients do not define a finite, invertible sensor model")
    if k1 == 0 and k2 == 0:
        return img.copy()
    # Map in strips rather than building a float64 H x W x 2 mesh for a 4K image.
    out = np.empty_like(img)
    x = (np.arange(w)[None, :] - c[0])*(zoom/s)
    dr, ur = _table(k1, k2, 2/3)
    limit = _limit(k1, k2)
    for row in range(0, h, 192):
        y = (np.arange(row, min(row+192, h))[:, None]-c[1])*(zoom/s)
        r2 = x*x + y*y
        if invert:
            r = np.sqrt(r2)
            scale = np.interp(r, dr, ur)/np.maximum(r, 1.e-30)
        else:
            scale = 1 + r2*(k1+k2*r2)
        mx, my = c[0]+s*scale*x, c[1]+s*scale*y
        if clip:  # rectangle is inscribed; clamp floating point noise on its perimeter
            np.clip(mx, 0, w-1, out=mx)
            np.clip(my, 0, h-1, out=my)
        elif not invert and np.isfinite(limit):
            mx[r2 >= limit*limit] = -2
        strip = cv2.remap(img, mx.astype("f"), my.astype("f"), interpolation,
                          borderMode=cv2.BORDER_CONSTANT)
        # OpenCV squeezes explicit singleton channels; preserve caller layout.
        out[row:row+len(y)] = strip[:, :, None] if img.ndim == 3 and strip.ndim == 2 else strip
    return out


def distort_image_radial(img: np.ndarray, k1: float, k2: float = 0., *,
                         interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Simulate a physical lens by inverse sampling the ideal photo; outside = 0."""
    return _remap(img, k1, k2, 1., True, interpolation)


def undistort_image_radial(img: np.ndarray, k1: float, k2: float = 0.,
                           keep_fov: bool | None = True, *,
                           interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Rectify in the input resolution. True fits the full sensor (padding may be
    black); False uses an inscribed crop with no external pixels. None keeps
    the exact native ideal coordinate system of undistort_points_radial.
    Rectify a uint8 all-255 mask with INTER_NEAREST to propagate valid coverage.
    """
    c, s = frame(img.shape)
    zoom = 1.
    if keep_fov is not None and (k1 or k2):
        if not np.isfinite([k1, k2]).all() or not physical(k1, k2):
            raise ValueError("distortion is not invertible on the sensor")
        # Every boundary ray is multiplied by ru/rd. Its extrema (for all
        # four sensor edges) occur at an endpoint or k1+2*k2*ru²=0.
        lo, hi = c.min()/s, 2/3
        radii = [lo, hi]
        if k2 and -k1/(2*k2) > 0:
            ru = np.sqrt(-k1/(2*k2))
            rd = _radius(ru, k1, k2)
            if ru < _limit(k1, k2) and lo < rd < hi:
                radii.append(rd)
        p = np.column_stack((radii, np.zeros(len(radii))))
        factors = inverse(p, k1, k2, strict=True)[:, 0]/radii
        zoom = float(max(factors) if keep_fov else min(factors))
    return _remap(img, k1, k2, zoom, False, interpolation, clip=keep_fov is False)
