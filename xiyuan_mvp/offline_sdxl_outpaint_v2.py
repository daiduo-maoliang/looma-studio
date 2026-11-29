"""Native BGR structural prior and progressive write masks for offline SDXL.

No model, network client or torch import here. The injected denoiser sees a fully
initialised photograph; its response is only a *proposal* on the current shell.
Mask polarity: nonzero in valid_mask = measured/protected; True in a ring = edit.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .cloud_seam_repair import boundary_jump


def _valid(mask):
    if (not isinstance(mask, np.ndarray) or mask.dtype not in (np.uint8, np.bool_)
            or mask.ndim != 2 or not mask.size):
        raise ValueError("Expected nonempty uint8 or boolean HxW valid_mask")
    valid = mask != 0
    if not valid.any():
        raise ValueError("No valid pixels: a structural prior requires measured context")
    return valid


def _check_photo(photo, shape):
    if (not isinstance(photo, np.ndarray) or photo.dtype != np.uint8
            or photo.shape != (*shape, 3)):
        raise ValueError("Expected same-grid HxWx3 uint8 BGR image")


def _distance(mask):
    """Native shortest distance to any zero pixel (unit isotropic image grid)."""
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _moments(photo, support, front, donor):
    """Sample masked local means/std at front and donor from 48px neighbourhoods.

    Box sums are independent of the brightness/sentinel values in the void.
    Work one channel at a time, to avoid two full-grid float RGB moment stacks.
    """
    def summed(a):
        return cv2.boxFilter(a, cv2.CV_32F, (97, 97), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)

    weight = support.astype(np.float32)
    n = np.maximum(summed(weight), 1.)
    moments = []
    for i in range(3):
        sample = photo[:, :, i].astype(np.float32) * weight
        mu = summed(sample) / n
        sigma = np.sqrt(np.maximum(summed(sample * sample) / n - mu * mu, 0.))
        moments.append((mu[front], sigma[front], mu[donor], sigma[donor]))
    return (np.stack(v, axis=-1) for v in zip(*moments))


def initialize_outpaint_prior(photo, valid_mask, *, seed=42):
    """Extend real texture along boundary normals; match local colour statistics.

    The VAE input has no (0,0,0) sentinel in an unmeasured pixel. We do not clip
    every dark texel to a 'passing' DN: legitimate night scenes can stay near
    black. Only exact zero after quantisation is raised by one DN as a last resort.
    """
    valid = _valid(valid_mask)
    _check_photo(photo, valid.shape)
    out = photo.copy()
    if valid.all():
        return out

    # Stitch halos can include one or two very dark yet valid anti-aliased rows.
    # Ignore these as donors without changing a single measured output byte.
    support = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    if not support.any():
        support = valid
    y, x = np.nonzero(~valid)
    nearest = distance_transform_edt(~support, return_distances=False, return_indices=True)
    by, bx = nearest[0, y, x], nearest[1, y, x]
    del nearest
    dy, dx = (by - y).astype(np.float32), (bx - x).astype(np.float32)
    depth = np.hypot(dx, dy)
    # Reflect exactly close to the contour. Farther out, slow the sampling rate
    # so a sky/road wedge does not copy buildings from across the panorama.
    scale = np.minimum(1., .35 + 48. / np.maximum(depth, 1.))
    h, w = valid.shape
    for _ in range(12):
        ry = np.clip(np.rint(by + scale * dy).astype(np.intp), 0, h - 1)
        rx = np.clip(np.rint(bx + scale * dx).astype(np.intp), 0, w - 1)
        outside = ~support[ry, rx]
        if not outside.any():
            break
        # An inward ray can cross the opposite side of a narrow/concave shape.
        scale[outside] *= .5
    ry[outside], rx[outside] = by[outside], bx[outside]
    front_mu, front_sd, donor_mu, donor_sd = _moments(photo, support, (by, bx), (ry, rx))
    mirror = photo[ry, rx].astype(np.float32)
    gain = np.clip((front_sd + 3.) / (donor_sd + 3.), .65, 1.5)
    matched = front_mu + gain * (mirror - donor_mu)
    mix = (.65 * np.minimum(depth / 48., 1.))[:, None]
    tex = mirror + mix * (matched - mirror)
    # Micro-grain follows local contrast; a common luma perturbation avoids chroma speckle.
    rng = np.random.default_rng(seed)
    grain = rng.standard_normal((len(y), 1), dtype=np.float32)
    tex += grain * np.clip(.04 * front_sd.mean(axis=1, keepdims=True), .25, 1.5)
    tex = np.uint8(np.clip(np.rint(tex), 0, 255))
    zero = ~np.any(tex, axis=1)
    tex[zero] = np.maximum(np.rint(front_mu[zero]), 1).astype(np.uint8)
    out[y, x] = tex
    return out


def plan_progressive_rings(valid_mask, *, ring_width=128):
    """Balanced, nonoverlapping native distance shells, inner -> outer.

    Distance is the isotropic shortest path to the nearest valid pixel. The path
    to a nearest support cannot cross another support first. Nominal widths
    never exceed ring_width; a shallow wedge needs only one pass. Beyond three
    widths we add passes instead of silently making the last ring unbounded.
    """
    valid = _valid(valid_mask)
    if (isinstance(ring_width, (bool, np.bool_))
            or not isinstance(ring_width, (int, np.integer)) or ring_width < 1):
        raise ValueError("ring_width must be a positive integer in native pixels")
    if valid.all():
        return []
    distance = _distance(~valid)
    depth = float(distance.max())
    count = math.ceil(depth / ring_width)
    edges = np.linspace(0., depth, count + 1)
    rings = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ring = (distance > lo) & (distance <= hi)
        if np.any(ring):
            rings.append(ring)
    return rings


def measure_outpaint_border_quality(original, result, valid_mask):
    """Measure on the original hole/valid grid, never inferred from output colour.

    Near-black uses max(B,G,R) <= 16, divided by *all original void pixels*.
    Luma gap is |mean(Y'_outer32) - mean(Y'_inner32)|, Rec.601 in DN.
    Boundary step is the native Order 12 four-neighbour mean absolute RGB jump.
    """
    valid = _valid(valid_mask)
    _check_photo(original, valid.shape)
    _check_photo(result, valid.shape)
    void = ~valid
    pixels = int(void.sum())
    v = result[void]
    dark = int((v.max(axis=1) <= 16).sum()) if pixels else 0
    changed = np.any(original != result, axis=2)
    core = cv2.erode(valid.astype(np.uint8), np.ones((17, 17), np.uint8)) != 0
    step = gap = None
    if pixels:
        step = boundary_jump(result, valid)
        inner = valid & (_distance(valid) <= 32.)
        outer = void & (_distance(void) <= 32.)
        luma = cv2.cvtColor(result.astype(np.float32), cv2.COLOR_BGR2GRAY)
        gap = abs(float(luma[outer].mean(dtype=np.float64)) -
                  float(luma[inner].mean(dtype=np.float64)))
    return dict(void_pixels=pixels, remaining_black_pixels=int((~v.any(axis=1)).sum()),
                void_near_black_rgb_max_le16_px=dark,
                void_near_black_pct=100. * dark / pixels if pixels else 0.,
                boundary_jump=step, boundary_luma_gap_dn=gap,
                valid_changed_pixels=int(np.count_nonzero(changed & valid)),
                core_valid_changed_pixels=int(np.count_nonzero(changed & core)))


def _shell_composite(proposal, prior, canvas, known, ring):
    """Anchor SDXL low-frequency Lab to real exposure, retain generated detail.

    A previous shell is an immutable inner boundary. Propagate its *residual*
    from the structural prior a short distance through the new shell, so the
    transition does not reset to the original prior at every internal boundary.
    """
    y, x = np.nonzero(ring)
    nearest = distance_transform_edt(~known, return_distances=False, return_indices=True)
    by, bx = nearest[0, y, x], nearest[1, y, x]
    dist = np.hypot((y - by).astype(np.float32), (x - bx).astype(np.float32))
    del nearest
    ref = prior.copy()
    residual = canvas[by, bx].astype(np.float32) - prior[by, bx]
    ref[y, x] = np.clip(prior[y, x] + residual * np.exp(-dist[:, None] / 16.), 0, 255)

    # Normalised 49px averaging excludes unrelated proposals outside this ring
    # (including editor responses which modify *every* protected pixel).
    def box(a):
        return cv2.boxFilter(a, cv2.CV_32F, (49, 49), normalize=False,
                             borderType=cv2.BORDER_CONSTANT)[y, x]
    weight = ring.astype(np.float32)
    denom = np.maximum(box(weight), 1.)[:, None]
    def lab_and_low(im):
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        return lab[y, x].astype(np.float32), box(lab * weight[:, :, None]) / denom

    candidate, cand_low = lab_and_low(proposal)
    _, ref_low = lab_and_low(ref)
    # A gain driven by *local exposure collapse*, not by the benchmark cutoff:
    # prefer the real donor's low frequencies smoothly as an implausible shadow
    # appears; preserve plausible generated texture/colour variation otherwise.
    collapse = np.clip((ref_low[:, 0] - cand_low[:, 0] - 25.) /
                       np.maximum(ref_low[:, 0] * .70, 25.), 0., 1.)
    correction = ref_low - cand_low
    candidate[:, 0] += (.45 + .55 * collapse) * correction[:, 0]
    candidate[:, 1:] += .55 * correction[:, 1:]
    # OpenCV's 1-column colour conversion returns Nx1x3. No full-image Lab inverse needed.
    corrected = cv2.cvtColor(np.clip(np.rint(candidate), 0, 255).astype(np.uint8)[:, None],
                             cv2.COLOR_LAB2BGR)[:, 0, :]
    feather = np.minimum(dist / 12., 1.)
    alpha = (feather * (1. - .75 * collapse))[:, None]
    native = np.uint8(np.clip(np.rint(ref[y, x] + alpha * (corrected.astype(np.float32) -
                                                            ref[y, x])), 0, 255))
    canvas[y, x] = native
    return dict(mean_exposure_rescue=float(collapse.mean()),
                mean_proposal_weight=float(alpha.mean()),
                raw_near_black_pixels=int(np.count_nonzero(proposal[y, x].max(axis=1) <= 16)))


def run_progressive_ring_outpaint(photo, valid_mask,
                                  infer_ring: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
                                  *, ring_width=128, seed=42):
    """Denoise one ring per call, with all previously accepted samples as context.

    infer_ring(initialised_bgr, bool_editable_ring, zero_based_index) returns a
    same-grid uint8 BGR proposal. Only this shell is committed. No cloud/CPU
    substitution or silent recovery if the diffusion editor fails.
    """
    valid = _valid(valid_mask)
    _check_photo(photo, valid.shape)
    rings = plan_progressive_rings(valid, ring_width=ring_width)
    prior = initialize_outpaint_prior(photo, valid, seed=seed)
    canvas = prior.copy()
    known = valid.copy()
    audits = []
    for index, ring in enumerate(rings):
        # A mutable/in-place denoiser must not corrupt earlier shells or the caller's arrays.
        generated = infer_ring(canvas.copy(), ring.copy(), index)
        _check_photo(generated, valid.shape)
        stats = _shell_composite(generated, prior, canvas, known, ring)
        canvas[valid] = photo[valid]  # native protected-core lock after *every* pass
        known |= ring
        audits.append(dict(index=index, pixels=int(ring.sum()), **stats))
    audit = measure_outpaint_border_quality(photo, canvas, valid)
    audit.update(ring_count=len(rings), ring_width=int(ring_width), rings=audits, prior_seed=int(seed))
    return canvas, audit
