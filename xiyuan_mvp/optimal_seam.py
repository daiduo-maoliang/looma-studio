"""Content-aware binary ownership for a pair of registered BGR canvases.

The s-t graph is solved at a bounded working resolution. Only the labels,
never the source pixels, are interpolated back onto the native grid.
"""
from __future__ import annotations

import cv2
import numpy as np


def _gradient_detail(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = gray.astype(np.float32)
    dx = cv2.Scharr(g, cv2.CV_32F, 1, 0, scale=1 / 16)
    dy = cv2.Scharr(g, cv2.CV_32F, 0, 1, scale=1 / 16)
    return cv2.magnitude(dx, dy), g - cv2.GaussianBlur(g, (0, 0), 1.6)


def _preferred_source(a, b, ma, mb):
    """Detect *consistent* resampling blur, not one sharp foreground object.

    Compare contrast-normalized detail-band ratios on native pixels (resizing
    first would erase the evidence). At most 144 small tiles are inspected;
    return 0 for a tie, inconsistent votes, flat or unrelated imagery.
    """
    h, w = ma.shape
    side = 64
    if min(h, w) < side:
        return 0
    votes, correlations, noise = [], [], []
    hp = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    ys = np.linspace(0, h-side, min(12, 1 + (h-side)//32), dtype=int)
    xs = np.linspace(0, w-side, min(12, 1 + (w-side)//32), dtype=int)

    def features(tile):
        g = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32)
        p, q, r = (cv2.GaussianBlur(g, (0, 0), sigma) for sigma in (.6, 1.6, 3.2))
        fine = float(np.mean((p-q)**2))
        coarse = float(np.mean((q-r)**2))
        floor = np.median(abs(cv2.filter2D(g, -1, hp))) / 4.0469
        return fine, coarse, g-g.mean(), floor

    for y in ys:
        for x in xs:
            region = np.s_[y:y+side, x:x+side]
            if not (ma[region].all() and mb[region].all()):
                continue
            fa, ca, ga, na = features(a[region])
            fb, cb, gb, nb = features(b[region])
            if min(fa, fb, ca, cb) < .25:
                continue
            votes.append(np.log((fa / ca) / (fb / cb)))
            correlations.append(np.sum(ga * gb) / max(np.linalg.norm(ga) * np.linalg.norm(gb), 1e-6))
            noise.append((na, nb))
    if len(votes) < 8 or np.median(correlations) < .70:
        return 0
    votes = np.asarray(votes)
    direction = np.sign(np.median(votes))
    # Strong consensus about a meaningful detail difference. A noise floor
    # imbalance is not trustworthy evidence of extra signal bandwidth.
    if abs(np.median(votes)) < .04 or np.mean(direction * votes > 0) < .90:
        return 0
    na, nb = np.median(noise, axis=0)
    high, low = (na, nb) if direction > 0 else (nb, na)
    return 0 if high > max(5.0, 2.5 * low) else int(direction)


def _cut_cost(a, b, ma, mb, preference=0, bridge_motion=False):
    """Cost of breaking ownership continuity at a pixel (working-grid units)."""
    lab_a, lab_b = (cv2.cvtColor(im, cv2.COLOR_BGR2LAB) for im in (a, b))
    difference = lab_a.astype(np.float32) - lab_b
    overlap = (ma & mb) != 0
    # A global exposure cast is not a moving object; keep a smaller absolute
    # appearance term as well, to avoid conspicuous jumps on a genuine edge.
    offset = np.median(difference[overlap], axis=0)
    color = np.linalg.norm(difference - offset, axis=2)
    color += .20 * np.linalg.norm(difference, axis=2)
    grad_a, detail_a = _gradient_detail(lab_a[:, :, 0])
    grad_b, detail_b = _gradient_detail(lab_b[:, :, 0])
    mismatch = color + .8 * abs(grad_a - grad_b) + 1.5 * abs(detail_a - detail_b)
    mismatch[~overlap] = 0
    # Discourage slipping through the tiny gaps between two shifted contours.
    peak = cv2.dilate(mismatch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cost = 2.0 + mismatch + .65 * peak + .35 * cv2.blur(mismatch, (9, 9))
    if bridge_motion:
        # The shared middle of a shifted solid object can match perfectly.
        # A cut there selects *both* outer contours (a stretched pedestrian)
        # even though it never crosses a pixel with high pointwise error.
        # Close nearby disagreement lobes at the bounded seam resolution.
        radius = min(24, max(7, round(.045 * max(ma.shape))))
        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        envelope = cv2.morphologyEx(peak, cv2.MORPH_CLOSE, brush)
        cost += 1.5 * envelope * overlap
    # Weak centrality prior resolves ambiguous flat areas without forcing a
    # straight cut through an obstacle. No prior depends on a case id.
    da = cv2.distanceTransform(ma, cv2.DIST_L2, 3)
    db = cv2.distanceTransform(mb, cv2.DIST_L2, 3)
    cost += 8.0 * abs(da - db) / np.maximum(da + db, 1)
    if preference:
        # Traversing deep into a reliably sharper frame sacrifices texture.
        # This is a soft *edge cost*, not a forced label: a long high-cost
        # obstacle at the edge can still push the cut back into the interior.
        depth = da if preference > 0 else db
        cost += np.minimum(4.0 * depth, 1024.)
    return cost


def _working_labels(a, b, ma, mb, preference=0, bridge_motion=False, motion=None):
    overlap = ma & mb
    if not np.any(overlap) or not np.any(mb > ma):
        return ma
    if not np.any(ma > mb):
        return np.zeros_like(ma)
    cost = _cut_cost(a, b, ma, mb, preference, bridge_motion)
    if motion is not None:
        # Penalize changing ownership across a moving silhouette, not owning
        # it with either particular camera. A guard pixel accommodates label
        # interpolation on the way back to the native grid.
        obstacle = cv2.dilate(motion, np.ones((5, 5), np.uint8))
        cost += 6000.0 * ((obstacle != 0) & (overlap != 0))
    # COST_COLOR puts ||I1(p)-I2(p)|| + ||I1(q)-I2(q)|| on adjacent
    # graph nodes p,q. Encode *our* scalar cost in just one channel.
    field = np.zeros((*ma.shape, 3), np.float32)
    field[..., 0] = cost
    masks = [cv2.UMat(ma), cv2.UMat(mb)]
    finder = cv2.detail_GraphCutSeamFinder("COST_COLOR", 1e6, 1e4)
    cut = finder.find([np.zeros_like(field), field], [(0, 0), (0, 0)], masks)
    return (cut if cut is not None else masks)[0].get()


def optimal_seam(
    warped_a: np.ndarray, warped_b: np.ndarray,
    mask_a: np.ndarray, mask_b: np.ndarray, *, max_size: int = 512, bridge_motion: bool = False,
    motion_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (owns_a, owns_b, seam), three native-resolution boolean masks.

    Each nonzero mask sample denotes a valid pixel, regardless of its color.
    The seam marks touching A/B ownership inside overlap (both sides of a
    four-neighbor edge); disconnected overlap may have several separate cuts.
    A contained frame needs no cut and the containing frame owns the overlap.
    An optional native motion mask increases cut costs inside moving objects.
    """
    if (warped_a.shape != warped_b.shape or warped_a.ndim != 3 or warped_a.shape[2] != 3
            or warped_a.dtype != np.uint8 or warped_b.dtype != np.uint8):
        raise ValueError("expected equally sized uint8 BGR canvases")
    h, w = warped_a.shape[:2]
    if not h or not w or mask_a.shape != (h, w) or mask_b.shape != (h, w):
        raise ValueError("expected one non-empty single-channel validity mask per canvas")
    if not isinstance(max_size, (int, np.integer)) or not 16 <= max_size <= 1024:
        raise ValueError("max_size must be an integer in [16, 1024]")
    if motion_mask is not None and (not isinstance(motion_mask, np.ndarray)
                                    or motion_mask.shape != (h, w)):
        raise ValueError("motion_mask must be a single-channel mask on the native canvas")

    scale = min(1., max_size / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    a, b = (cv2.resize(im, size, interpolation=cv2.INTER_AREA)
            for im in (warped_a, warped_b))
    valid_a, valid_b = (m != 0 for m in (mask_a, mask_b))
    ma, mb = (255 * cv2.resize(v.view(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT)
              for v in (valid_a, valid_b))
    preference = _preferred_source(warped_a, warped_b, valid_a, valid_b)
    motion = None
    if motion_mask is not None:
        # Area pooling rather than nearest sampling keeps thin moving limbs.
        motion = cv2.resize(((motion_mask != 0) & valid_a & valid_b).astype(np.float32),
                            size, interpolation=cv2.INTER_AREA) > 0
        motion = motion.astype(np.uint8)
    coarse = _working_labels(a, b, ma, mb, preference, bridge_motion, motion)

    # Interpolate the level set rather than replicating blocks. Re-project
    # to exact full-resolution supports (including thin holes/islands which
    # disappear on the graph grid). Full-canvas temporaries are byte masks.
    selected = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
    owns_a = valid_a & ((selected >= 128) | ~valid_b)
    owns_b = valid_b & ~owns_a
    del selected
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    seam = owns_a & cv2.dilate(owns_b.view(np.uint8), cross).view(bool)
    seam |= owns_b & cv2.dilate(owns_a.view(np.uint8), cross).view(bool)
    seam &= valid_a
    seam &= valid_b
    return owns_a, owns_b, seam


def registered_ownership(registration, *, motion_mask=None, fast=False, audit=None):
    """Shared by HDR and ordinary multiband: owner, geometric cut, donor veto.

    A better exposure is not a better observation on a moving foreground
    object or inside a sheared cell of the second camera.
    """
    views = (registration.canvas_a, registration.canvas_b, registration.mask_a, registration.mask_b)
    protected = motion_mask
    layered = registration.metrics.get("warp_mode_applied") == "layered_parallax" and registration.apap_model is not None
    # DP has no layered-cell or moving-silhouette cost. Keep the constrained
    # cut (including bridge_motion) whenever those protections were requested.
    if fast and not layered and motion_mask is None:
        from .perf_engine import fast_hierarchical_optimal_seam
        owner, _, seam = fast_hierarchical_optimal_seam(*views)
        if audit is not None:
            audit["seam_backend"] = "fast_hierarchical"
        return owner, seam, None
    if audit is not None:
        audit["seam_backend"] = "protected_graphcut" if layered or motion_mask is not None else "graphcut"
    if layered:
        from .layered_parallax import _layered_cut
        owner, _, seam, veto = _layered_cut(*views, registration.apap_model, motion_mask=motion_mask)
        if veto is not None:
            protected = veto if protected is None else np.logical_or(veto, protected)
    else:
        owner, _, seam = optimal_seam(*views, motion_mask=motion_mask, bridge_motion=motion_mask is not None)
    return owner, seam, protected

