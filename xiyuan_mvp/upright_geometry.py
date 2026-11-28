"""Conservative, single-plane upright correction for rectilinear BGR photographs.

Coordinates are pixel centres, with positive y down. This is not a spherical
reprojection: apply to rectilinear views, not to an entire 360-degree sphere.
"""
from __future__ import annotations

import cv2
import numpy as np


def _check(bgr):
    if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
            bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 2):
        raise ValueError("expected a uint8 BGR image of at least 2x2 pixels")


def _weighted_median(values, weights):
    order = np.argsort(values)
    return float(values[order[np.searchsorted(np.cumsum(weights[order]), weights.sum() * .5)]])


def _detect(bgr):
    h, w = bgr.shape[:2]
    scale = min(1., 1500 / max(w, h))
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    if min(rw, rh) < 12:
        return np.empty((0, 4)), scale
    small = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    seg = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(
        cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))[0]
    if seg is None:
        return np.empty((0, 4)), scale
    # Resize maps pixel centres, and the x/y factors can differ by rounding.
    lines = (seg.reshape(-1, 4).astype(float) + .5) * [w/rw, h/rh, w/rw, h/rh] - .5
    return lines, scale


def _family(lines, w, h, scale, vertical):
    # Normalized line equation x = m*y + u (swap x,y for horizontals).
    # All concurrent lines satisfy m = a - c*u: their common homogeneous
    # point is (a, 1, c). This also represents a VP at infinity (c == 0).
    seg = lines if vertical else lines[:, [1, 0, 3, 2]]
    cross, along = (w, h) if vertical else (h, w)
    dx, dy = seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]
    length = np.hypot(dx, dy)
    keep = (length >= max(14/scale, .038*min(w, h))) & (abs(dx) < .625*abs(dy))
    ids = np.flatnonzero(keep)
    ids = ids[np.argsort(-length[ids], kind="stable")[:750]]
    empty = {"reliable": False, "lines": [], "mean_deg": None, "median_deg": None,
             "a": 0., "c": 0., "support_fraction": 0., "candidate_count": len(ids)}
    if not len(ids):
        return empty
    L = length[ids]
    m = dx[ids] / dy[ids]
    u = ((seg[ids, 0]+seg[ids, 2]-cross+1) -
         m*(seg[ids, 1]+seg[ids, 3]-along+1)) / (2*max(w, h))
    angles = np.arctan(m)
    # Long lines constrain direction better. Gently downweight the least
    # axis-like edges without suppressing opposite sides of a converging facade.
    weight = L**1.3 / (1 + (angles/.50)**2)
    tol = np.deg2rad(1.15) + np.minimum(np.deg2rad(1.6), .8 / (scale*L))
    rng = np.random.default_rng(23)
    pairs = rng.choice(len(m), (600, 2), p=weight/weight.sum())
    i, j = pairs.T
    distinct = abs(u[i]-u[j]) > .055*cross/max(w, h)
    i, j = i[distinct], j[distinct]
    c = (m[j]-m[i]) / (u[i]-u[j])
    a = m[i]+u[i]*c
    valid = (abs(a) < .65) & (abs(c)*cross/max(w, h) < 1.3)
    # Parallel hypotheses are important when the vanishing point is far away.
    pp = np.linspace(0, len(ids)-1, min(40, len(ids)), dtype=int)
    aa, cc = np.r_[m[pp], a[valid]], np.r_[np.zeros(len(pp)), c[valid]]
    residual = abs(np.arctan(aa[:, None]-cc[:, None]*u)-angles) / tol
    best = np.argmax(np.maximum(0., 1-residual**2) @ weight)
    a, c = aa[best], cc[best]
    for _ in range(3):
        r = abs(np.arctan(a-c*u)-angles) / tol
        ww = weight * np.maximum(0., 1-r**2)**2
        if ww.sum() == 0:
            break
        um = np.average(u, weights=ww)
        mm = np.average(m, weights=ww)
        denom = np.sum(ww*(u-um)**2)
        c = -np.sum(ww*(u-um)*(m-mm)) / denom if denom > 1.e-8*ww.sum() else 0.
        a = mm + c*um
    agree = abs(np.arctan(a-c*u)-angles) < tol
    if not np.any(agree):
        return empty
    uu, ww, angle = u[agree], weight[agree], np.abs(np.rad2deg(angles[agree]))
    support = ww.sum()/weight.sum()
    # Several genuinely separate edges (not just the two sides of one pole),
    # reasonable line length and width coverage, and dominant orientation.
    occupied = 1
    last = min(uu)
    for val in np.sort(uu):
        if val-last > max(.026*cross, 5/scale)/max(w, h):
            occupied += 1
            last = val
    reliable = (occupied >= 3 and np.ptp(uu)*max(w, h) >= .14*cross and
                L[agree].sum() >= .72*min(w, h) and support >= .36 and
                abs(a) <= .65 and abs(c)*cross/max(w, h) <= 1.3)
    # A sea/sky horizon can be a single long edge. Use it for explicit
    # leveling only if its near-parallel family dominates the candidate set.
    # Never use that shortcut to infer a vertical VP from a single pole.
    if not reliable and not vertical and L[0] >= .55*w:
        near = np.abs(angles-angles[0]) < tol
        share = weight[near].sum()/weight.sum()
        if share >= .62:
            agree, ww, support = near, weight[near], share
            angle = np.abs(np.rad2deg(angles[agree]))
            a, c = _weighted_median(m[near], ww), 0.
            reliable = True
    return dict(reliable=bool(reliable), lines=lines[ids[agree]].round(3).tolist(),
                mean_deg=float(np.average(angle, weights=ww)),
                median_deg=_weighted_median(angle, ww), a=float(a), c=float(c),
                support_fraction=float(support), candidate_count=len(ids))


def analyze_vertical_tilt(bgr):
    """Measure absolute vertical/horizontal errors (degrees) of LSD consensus edges.

    Errors are length/angle-weighted, or None when no line is measurable.
    A weak measurement is diagnostic only: the reliable flags govern correction.
    Homogeneous VP coordinates (x, y, w) are in the original pixel frame.
    """
    return _analyze(bgr)


def _analyze(bgr, footprint=None):
    _check(bgr)
    h, w = bgr.shape[:2]
    lines, scale = _detect(bgr)
    if footprint is not None and len(lines):
        # An uncropped warp has artificial straight black borders. Use its
        # transformed pixel support, *not* a black-pixel threshold: real
        # night-time architecture can also be black. Test the interior 80%
        # so a genuine horizon is allowed to terminate at a frame edge.
        p0, p1 = lines[:, :2], lines[:, 2:]
        keep = np.ones(len(lines), dtype=bool)
        for a, b in zip(footprint, np.roll(footprint, -1, axis=0)):
            dx, dy = b - a
            margin = 4./scale * np.hypot(dx, dy)
            for point in (.9*p0+.1*p1, .1*p0+.9*p1):
                keep &= dx*(point[:, 1]-a[1]) - dy*(point[:, 0]-a[0]) > margin
        lines = lines[keep]
    v = _family(lines, w, h, scale, True)
    q = _family(lines, w, h, scale, False)
    a, c = v["a"], v["c"]
    vp = [max(w,h)*a + (w-1)/2*c, max(w,h) + (h-1)/2*c, c]
    return {"vertical_mean_deg": v["mean_deg"], "vertical_median_deg": v["median_deg"],
            "horizontal_mean_deg": q["mean_deg"], "horizontal_median_deg": q["median_deg"],
            "vertical_lines": v["lines"], "horizontal_lines": q["lines"],
            "vertical_reliable": v["reliable"], "horizontal_reliable": q["reliable"],
            "vertical_support_fraction": v["support_fraction"],
            "horizontal_support_fraction": q["support_fraction"],
            "vertical_candidate_count": v["candidate_count"], "horizontal_candidate_count": q["candidate_count"],
            "vertical_vp_homogeneous": vp if v["reliable"] else None,
            "vertical_direction_deg": float(np.degrees(np.arctan(a))),
            "horizontal_direction_deg": float(np.degrees(np.arctan(q["a"]))),
            "vertical_convergence": c}


def _largest_crop(mask):
    """Exact largest all-valid axis-aligned pixel rectangle for solid scan lines.

    Each row of a warped rectangular footprint is an interval. For a fixed
    top and every possible bottom intersect the row intervals (even with
    raster rounding). O(min(h,w)^2 + h*w), vectorized; independent of RGB.
    """
    if mask.shape[0] > mask.shape[1]:
        y, x, h, w = _largest_crop(mask.T)
        return x, y, w, h
    h, w = mask.shape
    left = np.argmax(mask, axis=1)
    right = w - np.argmax(mask[:, ::-1], axis=1)
    right[~mask.any(axis=1)] = 0
    best, box = 0, (0, 0, 0, 0)
    heights = np.arange(1, h+1)
    for y in range(h):
        l = np.maximum.accumulate(left[y:])
        r = np.minimum.accumulate(right[y:])
        areas = (r-l)*heights[:h-y]
        i = int(areas.argmax())
        if areas[i] > best:
            best, box = areas[i], (int(l[i]), y, int(r[i]-l[i]), i+1)
    return box


def _translate(tx, ty):
    return np.array([[1., 0., tx], [0., 1., ty], [0., 0., 1.]])


def _project(H, corners):
    q = np.c_[corners, np.ones(len(corners))] @ H.T
    return q[:, :2]/q[:, 2:]


def _warp(image, H, size, *, interpolation=cv2.INTER_LINEAR):
    """Warp into the final grid, with bounded local coordinates on huge images.

    OpenCV builds using signed-short remap coordinates cannot safely address a
    source 32767+ pixels wide/tall. A bounded projective transform maps each
    destination tile to a source quadrilateral. Its bbox plus a one-sample
    interpolation halo suffices; nothing is independently resized or blended.
    """
    h, w = image.shape[:2]
    ow, oh = size
    if max(h, w, oh, ow) < 32767:
        return cv2.warpPerspective(image, H, size, flags=interpolation)

    inv = np.linalg.inv(H)
    out = np.zeros((oh, ow, *image.shape[2:]), dtype=image.dtype)
    for y0 in range(0, oh, 1024):
        for x0 in range(0, ow, 1024):
            tiles = [(x0, y0, min(ow, x0+1024), min(oh, y0+1024))]
            while tiles:
                x, y, right, bottom = tiles.pop()
                xy = _project(inv, [[x,y], [right-1,y], [right-1,bottom-1], [x,bottom-1]])
                sx, sy = np.maximum(0, np.floor(xy.min(axis=0)).astype(int)-1)
                sr, sb = np.minimum([w,h], np.ceil(xy.max(axis=0)).astype(int)+2)
                if sr <= sx or sb <= sy:
                    continue  # whole tile samples BORDER_CONSTANT
                if max(sr-sx, sb-sy) >= 32767:
                    if right-x >= bottom-y:
                        mid = (x+right)//2
                        tiles.extend(((x,y,mid,bottom), (mid,y,right,bottom)))
                    else:
                        mid = (y+bottom)//2
                        tiles.extend(((x,y,right,mid), (x,mid,right,bottom)))
                    continue
                local = _translate(-sx, -sy) @ inv @ _translate(x, y)
                out[y:bottom, x:right] = cv2.warpPerspective(
                    image[sy:sb, sx:sr], local, (right-x, bottom-y),
                    flags=interpolation | cv2.WARP_INVERSE_MAP,
                )
    return out


def warp_upright_mask(mask, report, output_size):
    """Carry a native selection to the rectified (and possibly cropped) export grid."""
    return _warp(mask, np.asarray(report["homography"]), output_size, interpolation=cv2.INTER_NEAREST)


def auto_upright_perspective(bgr, mode="auto_full", strength=1.0, auto_crop=True):
    """Return (corrected BGR, JSON-compatible diagnostics); never modifies input.

    vertical_only uses just a vertical VP; auto_full also uses corroborating
    horizontals for roll. level_only rotates but does not alter perspective.
    Without trustworthy evidence (or at zero strength) the mapping is identity.
    The expanded canvas preserves the transformed footprint; auto_crop takes
    its largest valid integer rectangle. retained_fraction measures the area
    of input covered by the crop, not its potentially magnified output area.
    """
    _check(bgr)
    if mode not in {"auto_full", "level_only", "vertical_only"}:
        raise ValueError("unknown upright mode")
    if not np.isscalar(strength) or not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    h, w = bgr.shape[:2]
    b = analyze_vertical_tilt(bgr)
    eye = np.eye(3)
    report = dict(mode=mode, strength=float(strength), before=b, after=b, applied=False,
                  reason="insufficient_line_evidence", roll_correction_deg=0.,
                  retained_fraction=1., homography=eye.tolist(), crop_xywh=[0,0,w,h],
                  stretch_limited=False)
    if strength == 0:
        report["reason"] = "zero_strength"
        return bgr.copy(), report
    good_v, good_h = b["vertical_reliable"], b["horizontal_reliable"]
    if not good_v and not (mode == "level_only" and good_h):
        return bgr.copy(), report
    rotation = -b["vertical_direction_deg"]
    hor = b["horizontal_direction_deg"]
    if mode == "level_only" and good_h:
        if good_v and abs(hor-rotation) > 5.:
            # A receding roofline can look more like a horizon than the
            # actual horizon does. Pure roll cannot reconcile both families;
            # don't rotate a level facade on this ambiguous evidence.
            report["reason"] = "conflicting_axis_directions"
            return bgr.copy(), report
        rotation = hor
    elif mode == "auto_full" and good_h and abs(hor-rotation) < 1.0:
        rotation = .8*rotation + .2*hor
    # First rotate the VP's ray towards vertical, then send it to infinity.
    # At optical centre (0,0) the divisor is 1 and J == R exactly.
    c = b["vertical_convergence"]*np.cos(np.radians(b["vertical_direction_deg"]))
    c = 0. if mode == "level_only" else c/max(w,h)
    if abs(rotation) < .09 and abs(c)*w < .002:
        report["reason"] = "already_upright"
        return bgr.copy(), report
    theta = float(np.clip(rotation, -22., 22.)) * strength
    limited = abs(rotation) > 22.
    cx, cy = (w-1)/2, (h-1)/2
    corners = np.array([[0,0], [w-1,0], [w-1,h-1], [0,h-1]], dtype=float)
    # Bound the corner projective denominator and the expanded canvas even
    # for long panoramas (where a modest roll can otherwise allocate many GB).
    for _ in range(40):
        co, si = np.cos(np.radians(theta)), np.sin(np.radians(theta))
        R = np.array([[co, si, 0.], [-si, co, 0.], [0., 0., 1.]])
        limit = .26 / max(1., abs(si)*cx + abs(co)*cy)
        k = np.clip(c*strength, -limit, limit)
        limited |= abs(k - c*strength) > 1.e-15
        P = np.eye(3)
        P[2, 1] = -k
        centered = _translate(cx, cy) @ P @ R @ _translate(-cx, -cy)
        frame = _project(centered, corners)
        left, top = np.floor(frame.min(axis=0)).astype(int)
        width, height = np.ceil(frame.max(axis=0)).astype(int) - [left, top] + 1
        if width*height <= 3*w*h:
            break
        theta *= .8
        limited = True
    H = _translate(-left, -top) @ centered
    size = int(width), int(height)
    # Use the identical interpolation footprint to test for black-edge mixing.
    # Warp colour just once, and only into the final crop.
    x, y, cw, ch = 0, 0, *size
    retained = 1.
    if auto_crop:
        valid = _warp(np.full((h,w), 255, np.uint8), H, size) == 255
        x, y, cw, ch = _largest_crop(valid)
        if min(cw, ch) < 2:
            return bgr.copy(), report
        H = _translate(-x, -y) @ H
        src_quad = _project(np.linalg.inv(H), [[0,0], [cw-1,0], [cw-1,ch-1], [0,ch-1]])
        retained = min(1., abs(cv2.contourArea(src_quad.astype(np.float32))) / ((w-1)*(h-1)))
    out = _warp(bgr, H, (cw, ch))
    after = _analyze(out, footprint=None if auto_crop else _project(H, corners))
    report.update(after=after, applied=True, reason="corrected",
                  roll_correction_deg=float(theta), stretch_limited=bool(limited),
                  retained_fraction=float(retained), crop_xywh=[x,y,cw,ch], homography=H.tolist())
    return out, report
