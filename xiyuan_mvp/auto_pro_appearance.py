"""Paired, support-aware observations for the Smart Auto-Pro controller.

The thresholds are in CIE Lab units, native pixels or dimensionless ratios.
No scene names, training examples or reference panorama enter this module.
"""
from __future__ import annotations

import cv2
import numpy as np

from .dynamic_ghost_cleaner import combine_motion_masks, detect_moving_objects
from .types import RegistrationResult


def _paired_samples(reg):
    x, y, w, h = cv2.boundingRect(reg.overlap_mask)
    step = max(1, int(np.ceil(np.sqrt(w * h / 65536))))
    roi = np.s_[y:y+h:step, x:x+w:step]
    valid = reg.overlap_mask[roi] != 0
    return reg.canvas_a[roi][valid], reg.canvas_b[roi][valid]


def diagnose_light(reg: RegistrationResult):
    a, b = _paired_samples(reg)
    # Saturated channels have no reliable white-balance evidence. Do not
    # infer a global response from a handful of visible moving silhouettes.
    good = ((a.min(1) >= 8) & (b.min(1) >= 8) & (a.max(1) <= 248) & (b.max(1) <= 248))
    evidence = dict(samples=len(a), usable=int(good.sum()), delta_L=None,
                    delta_ab=None, agreement=None, threshold_L=9., threshold_ab=6.)
    if good.sum() < max(32, .08*len(a)):
        return False, evidence
    lab_a, lab_b = (cv2.cvtColor(frame[good, None].astype(np.float32)/255,
                                  cv2.COLOR_BGR2LAB)[:, 0] for frame in (a, b))
    delta = lab_b - lab_a
    center = np.median(delta, axis=0)
    d_l, d_ab = float(abs(center[0])), float(np.linalg.norm(center[1:]))
    # A median above threshold alone can be caused by disjoint objects.
    # Require a same-direction change on most paired samples as well.
    if d_l / 9. >= d_ab / 6.:
        agreement = float(np.mean(delta[:, 0] * np.sign(center[0]) >= 4.5))
    else:
        agreement = float(np.mean(delta[:, 1:] @ center[1:] / max(d_ab, .01) >= 3.))
    evidence.update(delta_L=d_l, delta_ab=d_ab, agreement=agreement)
    return bool(agreement >= .72 and (d_l >= 9. or d_ab >= 6.)), evidence


def _match_response(reg):
    """Monotone radiometry normalization for *detection only*, never rendering."""
    a, b = _paired_samples(reg)
    q = np.linspace(0, 100, 41)
    lut = np.empty((256, 1, 3), np.uint8)
    for i in range(3):
        src, idx = np.unique(np.percentile(b[:, i], q), return_index=True)
        dst = np.percentile(a[:, i], q)[idx]
        lut[:, 0, i] = np.rint(np.interp(np.arange(256), src, dst))
    return cv2.LUT(reg.canvas_b, lut)


def diagnose_motion(reg, hdr):
    """Keep large compact disagreements; two photos cannot identify a person."""
    n = cv2.countNonZero(reg.overlap_mask)
    floor = max(80, int(np.ceil(n * .002)))
    info = dict(overlap_pixels=n, minimum_area=floor, candidates=0, boxes_xywh=[],
                protected_pixels=0, exposure_normalized=hdr)
    if cv2.norm(reg.canvas_a, reg.canvas_b, cv2.NORM_INF, reg.overlap_mask) <= 6:
        return None, info
    b = _match_response(reg) if hdr else reg.canvas_b
    candidates = detect_moving_objects(reg.canvas_a, b, reg.mask_a, reg.mask_b)
    info["candidates"] = len(candidates)
    kept = []
    for c in candidates:
        _, _, w, h = c.bbox
        # Thin facade edges and diffuse full-frame parallax/exposure changes
        # are not localized moving subjects.
        if floor <= c.area <= .25*n and c.area >= .22*w*h and min(w, h) >= max(7, .09*max(w, h)):
            kept.append(c)
    if not kept or sum(c.area for c in kept) > .40*n:
        return None, info
    mask = combine_motion_masks(kept, reg.overlap_mask.shape)
    info.update(boxes_xywh=[list(c.bbox) for c in kept], protected_pixels=int(mask.sum()))
    return mask, info


def diagnose_focus(reg, motion):
    """Compare identical textured patches *at native scale*, not different
    objects in exclusive zones. Normalize by contrast to discount exposure.
    """
    x, y, w, h = cv2.boundingRect(reg.overlap_mask)
    side = min(40, w//3, h//3)
    ratios = []
    if side >= 12:
        for top in np.linspace(y, y+h-side, 5, dtype=int):
            for left in np.linspace(x, x+w-side, 6, dtype=int):
                roi = np.s_[top:top+side, left:left+side]
                if not reg.overlap_mask[roi].all() or (motion is not None and motion[roi].any()):
                    continue
                a, b = (cv2.cvtColor(im[roi], cv2.COLOR_BGR2GRAY).astype(np.float32)
                        for im in (reg.canvas_a, reg.canvas_b))
                sa, sb = float(a.std()), float(b.std())
                if min(sa, sb) < 6:
                    continue
                # Misregistration invalidates a same-content focus comparison.
                corr = np.mean((a-a.mean())*(b-b.mean())) / (sa*sb)
                if corr < .75:
                    continue
                fa, fb = (float(cv2.Laplacian(im, cv2.CV_32F)[1:-1, 1:-1].std()) / s
                          for im, s in ((a, sa), (b, sb)))
                if fa > .15:
                    ratios.append(fb/fa)
    ratio = float(np.median(ratios)) if ratios else None
    votes = float(np.mean(np.asarray(ratios) < .62)) if ratios else None
    info = dict(textured_patches=len(ratios), median_relative_acutance=ratio,
                agreeing_fraction=votes, ratio_threshold=.62)
    return bool(len(ratios) >= 5 and votes >= .75), info
