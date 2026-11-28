"""No-reference seam inspection in native canvas coordinates.

Inputs are pixel arrays, never case identifiers or paths. All feature scales below
are camera-domain constants (pixels, 8-bit luma, CIE Lab); scores are NOT
per-picture min/max normalized. A uniform or empty canvas has zero evidence.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import cv2
import numpy as np


SKIP_KEEP_SEAM = "SKIP_KEEP_SEAM"
LOCAL_SDXL = "LOCAL_SDXL"
CLOUD_GPT26 = "CLOUD_GPT26"
_SIGNALS = ("edge_break", "sharpness_drop", "lab_jump", "source_conflict")
_LOW, _HIGH = .45, .72


def _get(cfg, name, default):
    if isinstance(cfg, Mapping):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _thresholds(low, high):
    low, high = float(low), float(high)
    if not 0 < low < high <= 1:
        raise ValueError("Expected 0 < low_thresh < high_thresh <= 1")
    return low, high


def _photo(im, shape=None):
    if (not isinstance(im, np.ndarray) or im.dtype != np.uint8 or im.ndim != 3
            or im.shape[2] != 3 or not im.size or (shape is not None and im.shape[:2] != shape)):
        raise ValueError("Expected nonempty uint8 BGR canvas on the common pixel grid")


def _mask(im, shape):
    if not isinstance(im, np.ndarray) or im.shape != shape or im.dtype not in (bool, np.uint8):
        raise ValueError("Expected a uint8 or bool mask on the common pixel grid")
    return (im != 0).astype(np.uint8)


def _ramp(value, floor, span):
    return float(min(1., max(0., (value-floor)/span)))


def _paths(band, stride):
    """Sample runs on two coordinate axes. Whichever axis is mainly tangent
    to a cut is retained. This also handles bends, islands, crossing cuts and
    horizontal masks without having to trace or order a global skeleton.
    """
    ox, oy, w, h = cv2.boundingRect(band)
    crop = band[oy:oy+h, ox:ox+w]
    if not crop.size:
        return
    for transposed in (False, True):
        view = crop.T if transposed else crop
        rows, cols = view.shape

        def runs(row):
            idx = np.flatnonzero(np.diff(view[row].astype(np.int8), prepend=0, append=0))
            return [(float((i+j-1)/2), (j-i)/2) for i, j in idx.reshape(-1, 2)]

        # Include endpoints; sparse short disconnected pieces are picked up on
        # their active rows even when they fall between regular scan lines.
        active = np.any(view, axis=1).astype(np.int8)
        ends = np.flatnonzero(np.diff(active, prepend=0, append=0)).reshape(-1, 2)
        for start, end in ends:
            locs = list(range(start, end, stride))
            if end-1-locs[-1] >= stride//2:
                locs.append(end-1)
            for row in locs:
                before = max(start, row-stride)
                after = min(end-1, row+stride)
                previous, following = runs(before), runs(after)
                for center, radius in runs(row):
                    # The perpendicular pass samples these long runs instead.
                    if 2*radius > max(4*stride, end-start)*1.5:
                        continue
                    a = min(previous, key=lambda p: abs(p[0]-center))[0]
                    b = min(following, key=lambda p: abs(p[0]-center))[0]
                    slope = (b-a)/max(1, after-before)
                    if abs(slope) > 1.2:
                        continue
                    k = 1./math.hypot(1., slope)
                    # Normal and center in image xy.
                    nx, ny = ((-slope*k, k) if transposed else (k, -slope*k))
                    x, y = ((row, center) if transposed else (center, row))
                    yield x+ox, y+oy, nx, ny, float(radius*k)


def _sample(im, mx, my, nearest=False):
    # Crop before remap: OpenCV's remap has a signed-short source-size limit.
    h, w = im.shape[:2]
    x0 = max(0, math.floor(float(mx.min()))-2)
    y0 = max(0, math.floor(float(my.min()))-2)
    x1 = min(w, math.ceil(float(mx.max()))+3)
    y1 = min(h, math.ceil(float(my.max()))+3)
    return cv2.remap(im[y0:y1, x0:x1], (mx-x0).astype(np.float32), (my-y0).astype(np.float32),
                     cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _stencil_valid(mask, radius):
    """Valid output centers of a filter that reads a square of this radius."""
    return cv2.erode(mask.astype(np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8),
                     borderType=cv2.BORDER_REPLICATE).astype(bool)


def _detail_fields(gray):
    # Derivatives of bandpasses do not respond to a smooth exposure ramp.
    # Fixed kernels (largest support radius four, then Scharr radius one)
    # make the overlap footprint explicit and independent of OpenCV defaults.
    g1 = cv2.GaussianBlur(gray, (5, 5), .85)
    g2 = cv2.GaussianBlur(gray, (9, 9), 2.)
    hp, dog = gray-g1, g1-g2
    def gradient(a):
        return [cv2.Scharr(a, cv2.CV_32F, *axis, scale=1/32) for axis in ((1, 0), (0, 1))]
    hx, hy = gradient(gray-g2)
    gx, gy = gradient(g1)
    # Two octaves, multiple filters; no variance ratios dominated by a
    # single Laplacian outlier and no per-picture percentile normalization.
    fine = .35*np.abs(cv2.Laplacian(gray, cv2.CV_32F))*.25 + .35*abs(hp) + .30*cv2.magnitude(hx, hy)
    dx, dy = gradient(dog)
    medium = .65*abs(dog) + .35*cv2.magnitude(dx, dy)
    # A contrast-weighted double-angle orientation vector (x/y imbalance,
    # diagonal imbalance). It can detect smearing along either axis; an
    # isotropic stochastic texture gives a vector near the origin.
    magnitude = cv2.magnitude(gx, gy)
    denominator = magnitude+.8
    fields = np.stack((fine, medium, (gx*gx-gy*gy)/denominator,
                       2*gx*gy/denominator, magnitude), axis=-1)
    return fields, gy


def _bilateral_evidence(fields, valid, half_width):
    """Scan seam-parallel strips; compare like tangent intervals on BOTH sides.

    Prefix sums amortize the several widths, background distances and normal
    offsets. Each comparison has three tangent cells to reject an intersection
    with one isolated object or two textured flanks at unrelated positions.
    """
    h, w = valid.shape
    x0 = w//2
    if h < 3 or x0 < 8:
        return 0., 0.
    starts = np.linspace(0, h, 4, dtype=int)
    packed = np.concatenate((fields*valid[..., None], valid[..., None]), axis=2)
    cells = np.add.reduceat(packed, starts[:-1], axis=0, dtype=np.float64)
    integral = np.pad(np.cumsum(cells, axis=1), ((0, 0), (1, 0), (0, 0)))
    sizes = np.diff(starts)
    # Near and distant controls handle narrow feather and wide co-blur:
    # radius is not a prediction that the damage fills the supplied mask.
    r0 = max(1, int(round(half_width)))
    radii = sorted({2, 5, 10, max(3, round(.55*r0)), max(3, r0-2),
                    min(x0//2, max(16, round(1.35*r0)))})
    candidates, natural = [], []
    for r in radii:
        if r < 2:
            continue
        cr = min(r, max(2, (x0-r0-3)//3))
        probe = np.arange(cr, w-cr, max(1, cr//3))
        probe = probe[abs(probe-x0) >= r0+cr+2]
        # A normal repeated material can itself have lanes of low detail
        # (e.g. parallel bars). Calibrate each width against same-width
        # parallel strips in the protected background, on matching rows.
        control = np.full((3, 4), np.inf)
        if len(probe) >= 4:
            t = integral[:, probe+cr+1]-integral[:, probe-cr]
            for cell in range(3):
                covered = t[cell, :, -1] >= max(6, sizes[cell]*(2*cr+1)*.5)
                if covered.sum() >= 4:
                    pool = t[cell, covered]
                    p = pool[:, :-1]/pool[:, -1:]
                    axes = .5*np.stack((p[:, 4]+p[:, 2], p[:, 4]-p[:, 2]), axis=-1)
                    # Strongly seam-parallel ruled material regularly has
                    # very deep, narrow valleys between lines. The lowest
                    # recurring control strips are the proper baseline here.
                    normal_dominance = axes[:, 0].mean()/(axes.sum(axis=1).mean()+.3)
                    percentile = 3 if normal_dominance > .86 else 20
                    control[cell] = np.percentile(np.c_[p[:, :2], axes], percentile, axis=0)
        offset = min(max(3, r0-r//2), x0//3)
        centers = sorted({0, -offset, offset, -round(offset/2), round(offset/2)})
        side = max(7, min(20, r+5))
        for c in centers:
            for d in {r+3, max(r+6, r0+4), max(15, 2*r+3)}:
                ranges = ((c-r, c+r+1), (c-d-side+1, c-d+1), (c+d, c+d+side))
                # Controls must remain bilateral; never silently use padding.
                ranges = [(max(0, lo+x0), min(w, hi+x0)) for lo, hi in ranges]
                if min(hi-lo for lo, hi in ranges) < 5:
                    continue
                candidates.append(ranges)
                natural.append(control)
    if not candidates:
        return 0., 0.
    intervals = np.array(candidates)
    widths = intervals[..., 1]-intervals[..., 0]
    total = integral[:, intervals[..., 1], :]-integral[:, intervals[..., 0], :]
    counts = total[..., -1]
    # Require real support on BOTH sides in the same tangent cell.
    ok = (counts >= np.maximum(6, sizes[:, None, None]*widths[None, ...]*.45)).all(axis=2)
    stats = total[..., :-1]/np.maximum(counts[..., None], 1)
    inner, left, right = (stats[:, :, i] for i in range(3))
    control = np.stack(natural, axis=1)
    ref = np.minimum(np.minimum(left[..., :2], right[..., :2]), control[..., :2])
    # Noise floors in 8-bit luma, not individually rescaled image contrast.
    # A rectified filter amplitude estimates the local scale of contrast;
    # square the normalized amplitude ratio to compare *power*. The offset
    # and dead zone suppress quantization and harmless small gain changes.
    ratio = (inner[..., :2]+.4)/(ref+.4)
    deficit = np.clip(1.-ratio*ratio-.07, 0, 1)
    texture_support = np.clip((ref-(.55, .35))/(1.75, 1.15), 0, 1)
    df, dm = np.moveaxis(deficit*texture_support, -1, 0)
    # Very fine weave and medium-period stripes need not occupy the same
    # octave. Require some corroboration, without vetoing either material.
    loss = .72*np.maximum(df, dm)+.28*np.minimum(df, dm)

    def axis_energy(s):
        return .5*np.stack((s[..., 4]+s[..., 2], s[..., 4]-s[..., 2]), axis=-1)
    # Directional drag can erase one family of contours while preserving the
    # orthogonal weave (nearly unchanged total contrast). Use the stronger
    # bilateral loss of the two axes. Demand resolved bandpass texture AND
    # loss of at least some bandpass energy; this excludes smooth shading.
    directional_ref = np.minimum(np.minimum(axis_energy(left), axis_energy(right)), control[..., 2:])
    axis_ratio = (axis_energy(inner)+.65)/(directional_ref+.65)
    axis_drop = np.max(np.clip(1.-axis_ratio*axis_ratio-.09, 0, 1)
                       * np.clip((directional_ref-.9)/2., 0, 1), axis=-1)
    axis_drop *= np.clip((ref[..., 1]-.4)/1.15, 0, 1)
    loss = np.maximum(loss, .63*axis_drop+.37*np.maximum(df, dm))

    def orientation(s):
        return s[..., 2:4]/(1.2+s[..., 4:5])
    a, b, c = (orientation(s) for s in (inner, left, right))
    distance = lambda p, q: np.linalg.norm(p-q, axis=-1)
    shift = np.maximum(0, np.minimum(distance(a, b), distance(a, c))-.6*distance(b, c))
    shift *= np.clip((np.minimum(inner[..., 4], np.minimum(left[..., 4], right[..., 4]))-.9)/3., 0, 1)
    # A directional change without texture loss or a crossing discontinuity
    # is at most corroboration (an ordinary scene can change orientation).
    def pool(signal):
        n = ok.sum(axis=0)
        supported = n >= 2
        v = np.where(ok, signal, 0)
        mean = v.sum(axis=0)/np.maximum(n, 1)
        # For n>=2 the second-largest requires more than one tangent cell.
        sustained = np.sort(v, axis=0)[-2]
        return np.where(supported, .55*mean+.45*np.minimum(mean, sustained), 0)
    texture_loss = pool(loss)
    directional = np.clip((pool(shift)-.19)/.75, 0, 1)
    sharp = np.clip((texture_loss-.18)/.60, 0, 1)
    sharp += (1.-sharp)*directional*np.minimum(.28, texture_loss)
    return float(sharp.max()), float(directional.max())


def _features(photo, valid, half_width, sources, source_valid=None):
    # Rectified patch: x is the seam normal, y is the tangent. Unknown pixels
    # are identified by coverage masks; zero or near-zero luma is valid data.
    h, w = valid.shape
    u = np.arange(w)-w//2
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fields, tangential = _detail_fields(gray)
    base_support = _stencil_valid(valid, 5)
    sharp, direction = _bilateral_evidence(fields, base_support, half_width)
    lab = cv2.cvtColor(photo.astype(np.float32)/255., cv2.COLOR_BGR2LAB)
    near = min(max(3, int(round(half_width))+2), w//2-8)
    jumps, breaks = 0., 0.

    for delta in (3, 6):
        # Compare crossing contours with equally spaced parallel controls on
        # either side, at two baselines. A continuous slanted edge incurs a
        # similar phase advance on each step and is not a break.
        cols = np.arange(2*delta+3, w-2*delta-3)
        if not len(cols):
            continue
        offsets = (-delta-delta//2, -delta//2, delta-delta//2, 2*delta-delta//2)
        support = _stencil_valid(valid, 3)
        ok = np.logical_and.reduce([support[:, cols+d] for d in offsets])
        n = ok.sum(0)
        inside = (abs(cols-w//2) <= near) & (n >= max(6, h//3))
        outside = (abs(cols-w//2) >= near+3) & (n >= max(6, h//3))
        if not inside.any() or not outside.any():
            continue
        weight = ok/np.maximum(n, 1)
        def average(a):
            return (weight*a).sum(axis=0)
        def excess(v):
            # Compare against multiple parallel pseudo-cuts, not a global
            # Min/Max transform or the single strongest natural edge.
            return float(v[inside].max()-max(0., np.percentile(v[outside], 96)))

        ta, tb, tc, td = (tangential[:, cols+d] for d in offsets)
        across = average(abs(tb-tc))
        within = np.maximum(average(abs(ta-tb)), average(abs(tc-td)))
        anomalous = np.maximum(0., across-1.22*within)*np.clip((across/(within+.8)-1.1)/1.3, 0, 1)
        amplitude = _ramp(excess(anomalous), 1.2, 5.5)
        def correlation(a, b, weights=weight):
            a, b = a-(weights*a).sum(0), b-(weights*b).sum(0)
            return (weights*a*b).sum(0)/np.sqrt(((weights*a*a).sum(0)+1.5)*
                                                  ((weights*b*b).sum(0)+1.5))
        ca, cb, cc = (correlation(a, b) for a, b in ((ta, tb), (tb, tc), (tc, td)))
        reference = np.minimum(ca, cc)
        if delta == 3:
            # Fit a short slanted continuation using the two control pairs
            # only. Test the SAME geometry across the seam, without letting
            # the hypothesized cut select its own favorable displacement.
            for shift_y in (-4, -2, 2, 4):
                old = slice(None, -shift_y) if shift_y > 0 else slice(-shift_y, None)
                new = slice(shift_y, None) if shift_y > 0 else slice(None, shift_y)
                shared = ok[old] & ok[new]
                support_n = shared.sum(0)
                weights = shared/np.maximum(support_n, 1)
                slope_ref = np.minimum(correlation(ta[old], tb[new], weights),
                                       correlation(tc[old], td[new], weights))
                better = (slope_ref > reference+.015) & (support_n >= max(6, h//3))
                cb = np.where(better, correlation(tb[old], tc[new], weights), cb)
                reference = np.where(better, slope_ref, reference)
        # NCC is gain/exposure insensitive. Only trust the cross-seam phase
        # error if BOTH within-material profiles are predictable.
        phase = np.maximum(0., reference-cb)*np.clip((reference-.28)/.5, 0, 1)
        phase *= np.clip((np.minimum(average(abs(tb)), average(abs(tc)))-.8)/2.5, 0, 1)
        phase_error = _ramp(excess(phase), .30, .96)
        breaks = max(breaks, amplitude, phase_error*(.75+.25*amplitude))

        if delta == 3:
            mid = (lab[:, cols+1]-lab[:, cols-1])*.5
            left_step = (lab[:, cols-1]-lab[:, cols-4])/3.
            right_step = (lab[:, cols+5]-lab[:, cols+2])/3.
            exc = mid-(left_step+right_step)*.5
            coherent = np.linalg.norm((weight[..., None]*exc).sum(axis=0), axis=1)
            incoherent = average(np.linalg.norm(exc, axis=2))
            natural = .5*average(np.linalg.norm(left_step, axis=2)+np.linalg.norm(right_step, axis=2))
            z = coherent-.35*natural-1.8*incoherent/np.sqrt(np.maximum(n, 1))
            jumps = _ramp(excess(z), 2., 11.)
    breaks = max(breaks, .38*direction)
    conflict = 0.
    if sources is not None:
        pair_valid = valid if source_valid is None else valid & source_valid
        good = _stencil_valid(pair_valid, 5)
        zone = good & (abs(u) <= max(5, half_width))
        if zone.sum() >= 24:
            def residual(im):
                return im-cv2.GaussianBlur(im, (9, 9), 2.)
            # A natural blank stripe corroborated by both donors is not a
            # stitch defect. Allow small exposure gain/offset and sensor noise
            # but require near identity across all channels in interior and
            # both flanks. Never explain away a region outside shared coverage.
            if good.sum() >= .96*base_support.sum():
                base_pixels = photo[good].astype(np.float32)
                lateral = np.broadcast_to(u, good.shape)[good]
                groups = (abs(lateral) <= max(5, half_width), lateral < -max(5, half_width),
                          lateral > max(5, half_width))
                def agrees(src):
                    donor = src[good].astype(np.float32)
                    centered = donor-donor.mean(0)
                    gain = np.clip((centered*(base_pixels-base_pixels.mean(0))).mean(0)/
                                   ((centered**2).mean(0)+.01), .90, 1.11)
                    error = base_pixels-gain*donor
                    error -= np.median(error, axis=0)
                    err2 = np.square(error).mean(1)
                    return all(g.sum() >= 16 and err2[g].mean() < 4. and
                               np.percentile(err2[g], 97) < 20. for g in groups)
                if all(agrees(src) for src in sources):
                    return [0., 0., 0., 0.], 0.
            a, b = (residual(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32))[zone]
                    for s in sources)
            base = residual(gray)[zone]
            # Selecting one sharp, consistent owner is not an error.
            rms = lambda v: float(np.sqrt(np.mean(v*v)))
            disagreement = rms(a-b)
            residual_to_owner = min(rms(a-base), rms(b-base))
            signal = max(rms(a), rms(b))
            conflict = (_ramp(disagreement, 1.5, 9.)*_ramp(disagreement/(signal+1.), .22, .75)
                        *_ramp(residual_to_owner/(signal+1.), .08, .45))
            # In registered overlap a base that loses detail present in BOTH
            # views is directly testable, even when its outer flanks are soft.
            ref = min(float(abs(a).mean()), float(abs(b).mean()))
            deficit = (ref-float(abs(base).mean()))/(ref+1.)
            sharp = max(sharp, _ramp(ref, 1.8, 4.)*_ramp(deficit, .27, .56))
    values = [breaks, sharp, jumps, conflict]
    principal = max(.89*breaks, sharp, .89*jumps)
    # Conflicting registrations cannot turn an undamaged selected owner into
    # a repair request. Reinforce visible evidence, rather than add a prior.
    score = principal + (1.-principal)*principal*(.20*min(breaks+jumps, 1.)+.57*conflict)
    return values, float(min(1., score))

def _spatial_bins(x, y, width):
    """Nine neighboring hash buckets; costs scale with local seam density."""
    i, j = math.floor(x/width), math.floor(y/width)
    for u in range(i-1, i+2):
        for v in range(j-1, j+2):
            yield u, v


def _interior_windows(seam, stride):
    # Near diagonals the two scan passes can hit nearly the same native
    # position. Do not count duplicate samples as independent observations.
    bins = {}
    for x, y, nx, ny, radius in _paths(seam, stride):
        if any((xx-x)**2+(yy-y)**2 < (.7*stride)**2 and abs(nx*ax+ny*ay) > .85
               for key in _spatial_bins(x, y, stride)
               for xx, yy, ax, ay in bins.get(key, ())):
            continue
        bins.setdefault((int(x//stride), int(y//stride)), []).append((x, y, nx, ny))
        yield x, y, nx, ny, radius


def _supported_runs(windows, scores, stride, low):
    # Require *distinct* adjacent abnormal samples along a consistent tangent.
    # Merely brushing a different, nearby parallel/crossing cut is not support.
    active = np.flatnonzero(scores >= low)
    neighbors = {int(i): [] for i in active}
    bins = {}
    # Axis scans of a diagonal can be sqrt(2) strides apart. Never jump
    # across an intervening negative sample on a straight cut.
    cell = 1.78*stride
    for i in active:
        x, y, nx, ny, _ = windows[i]
        for key in _spatial_bins(x, y, cell):
            for j in bins.get(key, ()):
                xx, yy, ax, ay, _ = windows[j]
                dx, dy = x-xx, y-yy
                if dx*dx+dy*dy > cell**2 or abs(nx*ax+ny*ay) < .73:
                    continue
                if max(abs(dx*nx+dy*ny), abs(dx*ax+dy*ay)) > .72*stride:
                    continue
                if min(abs(dy*nx-dx*ny), abs(dy*ax-dx*ay)) < .50*stride:
                    continue
                neighbors[i].append(j)
                neighbors[j].append(i)
        bins.setdefault((int(x//cell), int(y//cell)), []).append(i)
    visited = set()
    runs = []
    for i in active:
        if i in visited or not neighbors[i]:
            continue
        stack, members = [i], []
        visited.add(i)
        while stack:
            idx = stack.pop()
            members.append(idx)
            for j in neighbors[idx]:
                if j not in visited:
                    stack.append(j)
                    visited.add(j)
        runs.append(members)
    return runs


def _robust_strength(values):
    """Upper quartile and central trimmed mean, never a lone window maximum."""
    a = np.sort(values, axis=0)
    trim = len(a)//5
    central = a[trim:len(a)-trim]
    return .45*np.quantile(a, .75, axis=0)+.55*central.mean(axis=0)


def _corridor_evidence(windows, values, scores, stride, size, low, high):
    n = len(windows)
    scores = np.array(scores, dtype=np.float64)
    runs = _supported_runs(windows, scores, stride, low)
    below_low = .94*low
    local_ceiling = low+.84*(high-low)
    q85 = float(np.quantile(scores, .85)) if n else 0.
    trimmed = float(_robust_strength(scores)) if n else 0.
    values = np.asarray(values).reshape(-1, len(_SIGNALS))
    sub = np.quantile(values, .85, axis=0) if n else np.zeros(len(_SIGNALS))
    confirmed = sum(map(len, runs))
    frac = confirmed/max(1, n)
    abnormal = float(np.mean(scores >= low)) if n else 0.
    score, longest, strongest, sustained = min(below_low, .5*(q85+trimmed)), 0., 0., False
    for run in runs:
        points = np.asarray([windows[i][:2] for i in run])
        # Native spatial extent; compact knots do not get credit for the sum
        # of overlapping window widths. Add just one sampling interval.
        length = float(np.linalg.norm(np.ptp(points, axis=0)))+stride
        strength = float(_robust_strength(scores[run]))
        sub = np.maximum(sub, _robust_strength(values[run]))
        longest, strongest = max(longest, length), max(strongest, strength)
        # Widespread moderate evidence and one long, strong local stretch
        # are both important. No minimum full-canvas fraction is imposed:
        # single objects may occupy a small part of a very long panorama.
        span = _ramp(length/size, .65, 1.55)
        density = _ramp(frac, .04, .40)
        breadth = _ramp(.6*q85+.4*trimmed, .7*low, high-.7*low)
        persistence = .45*span+.35*density+.20*breadth
        candidate = strength+(1.-strength)*.62*persistence
        # A pair of windows in a small neighborhood is local evidence only.
        # The high tier has to be backed by a physical run and several votes.
        long_enough = len(run) >= 4 and length >= size
        if not long_enough:
            candidate = min(local_ceiling, candidate)
        elif candidate >= high:
            sustained = True
        score = max(score, candidate)
    info = dict(interior_windows=n, abnormal_windows=int(np.sum(scores >= low)),
                confirmed_windows=confirmed, abnormal_fraction=abnormal, confirmed_fraction=frac,
                corridor_q85=q85, corridor_trimmed_strength=trimmed, confirmed_runs=len(runs),
                longest_run_px=longest, strongest_run_strength=strongest, sustained=sustained)
    return float(score), runs, sub, info


def _valid_footprint(mask):
    # A nearest-neighbor lookup of this interior is conservative for *every*
    # possible contributor to the BGR bilinear interpolation. Never infer
    # visibility from intensity (a black pixel can be real scene content).
    return (None if mask is None else cv2.erode(mask, np.ones((3, 3), np.uint8),
                                                borderType=cv2.BORDER_CONSTANT, borderValue=0))


def _paint_evidence(heat, geometry, score, size, band):
    x, y, nx, ny, r = geometry
    rn, rt = max(r+1, size/5.), size/4.
    dx, dy = math.ceil(abs(nx)*rn+abs(ny)*rt), math.ceil(abs(ny)*rn+abs(nx)*rt)
    h, w = heat.shape
    x0, x1 = max(0, math.floor(x)-dx), min(w, math.ceil(x)+dx+1)
    y0, y1 = max(0, math.floor(y)-dy), min(h, math.ceil(y)+dy+1)
    vy, vx = np.ogrid[y0:y1, x0:x1]
    normal = ((vx-x)*nx+(vy-y)*ny)/rn
    tangent = ((vy-y)*nx-(vx-x)*ny)/rt
    weight = np.maximum(1.-.65*normal**2-.65*tangent**2, 0.)
    weight *= (abs(normal) <= 1.) & (abs(tangent) <= 1.)
    if band is not None:
        weight *= band[y0:y1, x0:x1]
    roi = heat[y0:y1, x0:x1]
    np.maximum(roi, score*weight, out=roi)


def detect_seam_defects(base_bgr, warped_a=None, warped_b=None, seam_mask=None,
                        overlap_mask=None, config=None, *, source_overlap_mask=None,
                        base_valid_mask=None):
    """Scan an ownership line or frozen binary editing corridor in native pixels.

    overlap_mask authorizes seam/paint positions. base_valid_mask is valid
    composite content (normally the union); source_overlap_mask is where both
    supplied sources are relevant AND valid. Without separate geometry, each
    defaults to overlap_mask, or the finite canvas if overlap_mask is absent.
    """
    _photo(base_bgr)
    shape = base_bgr.shape[:2]
    seam = _mask(seam_mask, shape)
    allowed = None if overlap_mask is None else _mask(overlap_mask, shape)
    base_mask = allowed if base_valid_mask is None else _mask(base_valid_mask, shape)
    pair_mask = allowed if source_overlap_mask is None else _mask(source_overlap_mask, shape)
    if allowed is not None:
        seam &= allowed
    if base_mask is not None:
        seam &= base_mask
    if (warped_a is None) != (warped_b is None):
        raise ValueError("Provide both registered sources or neither")
    if warped_a is not None:
        _photo(warped_a, shape)
        _photo(warped_b, shape)
    low, high = _thresholds(_get(config, "low_thresh", _LOW), _get(config, "high_thresh", _HIGH))
    size = int(_get(config, "window_size", 64))
    if not 24 <= size <= 256:
        raise ValueError("window_size must be in [24, 256]")
    kind = _get(config, "seam_kind", "auto")
    if kind not in ("auto", "band", "line"):
        raise ValueError("seam_kind must be auto, band or line")
    is_band = kind == "band" or (kind == "auto" and
              bool(cv2.erode(seam, np.ones((5, 5), np.uint8)).any()))
    base_support = _valid_footprint(base_mask)
    pair_support = (None if warped_a is None else
                    base_support if pair_mask is base_mask else _valid_footprint(pair_mask))
    stride = max(4, size//5)
    geometries, features, scores = [], [], []
    excluded = matched = 0
    for x, y, nx, ny, radius in _interior_windows(seam, stride):
        r = min(radius, size*1.5)
        width = max(size//2, math.ceil(r)+20, min(192, math.ceil(2*r)+size//2))
        u = np.arange(-width, width+1, dtype=np.float32)[None, :]
        v = np.arange(-(size//4), size//4+1, dtype=np.float32)[:, None]
        mx, my = x+u*nx-v*ny, y+u*ny+v*nx
        valid = (mx >= 1) & (mx <= shape[1]-2) & (my >= 1) & (my <= shape[0]-2)
        if base_support is not None:
            valid &= _sample(base_support, mx, my, True) != 0
        inner = abs(u[0]) <= math.ceil(r)+10
        # Neither clipped end caps nor one-sided flanks provide a negative
        # control. Reject those windows, rather than scoring replicated padding.
        if not valid[:, inner].all():
            excluded += 1
            continue
        patch = _sample(base_bgr, mx, my)
        sources = pair_valid = None
        clean = False
        if warped_a is not None:
            pair_valid = valid if pair_support is None else valid & (_sample(pair_support, mx, my, True) != 0)
            if pair_valid[:, inner].any():
                sources = [_sample(src, mx, my) for src in (warped_a, warped_b)]
                # Agreement of BOTH sources with the base indicates no
                # stitch-specific alteration. One owner alone may be blurry;
                # its true bilateral sharpness loss still needs inspection.
                clean = (pair_valid[:, inner].all() and
                         all(np.array_equal(src[:, inner], patch[:, inner]) for src in sources))
        if clean:
            vals, strength = [0.]*len(_SIGNALS), 0.
            matched += 1
        else:
            vals, strength = _features(patch, valid, r, sources, source_valid=pair_valid)
        geometries.append((x, y, nx, ny, r))
        features.append(vals)
        scores.append(strength)

    score, runs, sub, info = _corridor_evidence(geometries, features, scores, stride, size, low, high)
    info.update(rejected_windows=excluded, owner_matched_windows=matched)
    heat = np.zeros(shape, np.float32)
    for run in runs:
        for i in run:
            _paint_evidence(heat, geometries[i], scores[i], size, seam if is_band else None)
    if allowed is not None:
        heat *= allowed
    if base_mask is not None:
        heat *= base_mask
    # The score threshold already selected supported window centers. A softer
    # spatial threshold paints their interior without making a barely positive
    # but sustained run vanish during morphology.
    binary = (heat >= .72*low).astype(np.uint8)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, brush)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(n, np.uint8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if area >= max(12, stride):
            keep[i] = 255
            boxes.append((x, y, w, h))
    mask = keep[labels]
    if not boxes:
        score = min(score, .94*low)
        info["sustained"] = False
    overlay = base_bgr.copy()
    x, y, w, h = cv2.boundingRect((heat > 0).astype(np.uint8))
    if w:
        roi = np.s_[y:y+h, x:x+w]
        signal = heat[roi]
        color = cv2.applyColorMap((signal*255).astype(np.uint8), cv2.COLORMAP_TURBO)
        alpha = (.68*signal)[..., None]
        overlay[roi] = np.rint((1.-alpha)*base_bgr[roi]+alpha*color).astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(overlay, contours, -1, (60, 255, 255), 1, cv2.LINE_AA)
    for x, y, w, h in boxes:
        cv2.rectangle(overlay, (x, y), (x+w-1, y+h-1), (240, 220, 30), 1)
    return dict(defect_score=score, subscores=dict(zip(_SIGNALS, map(float, sub))),
                defect_heatmap=heat, defect_overlay=overlay, auto_repair_mask=mask,
                persistence=info, boxes=boxes, low_thresh=low, high_thresh=high, windows=len(scores))


def _project_cloud_available():
    """Check the bound project credential locally; no network or logging."""
    try:
        from gpt_fusion_mvp import local_provider
        return bool(local_provider.read_settings() and local_provider.read_credential())
    except (ImportError, ValueError, OSError):
        return False


def route_seam_repair(defect_report, policy="hybrid_auto", *, cloud_available=None):
    """Pass cloud_available=True ONLY to replay an available cached cloud arm
    or when actual access and user consent are known to the caller.
    """
    if policy not in ("hybrid_auto", "local_only"):
        raise ValueError("policy must be hybrid_auto or local_only")
    low, high = _thresholds(defect_report.get("low_thresh", _LOW),
                            defect_report.get("high_thresh", _HIGH))
    score = float(defect_report["defect_score"])
    if not 0. <= score <= 1.:
        raise ValueError("Invalid defect_score")
    if score < low:
        return SKIP_KEEP_SEAM
    if policy == "local_only" or score < high:
        return LOCAL_SDXL
    if cloud_available is None:
        cloud_available = _project_cloud_available()
    return CLOUD_GPT26 if cloud_available else LOCAL_SDXL


def _guard_component(before, after, hard):
    """Measure the same local footprint before/after; never compare inside
    candidate means against unrelated distant sky, black canvas padding etc.
    """
    before_lab, after_lab = (cv2.cvtColor(im.astype(np.float32)/255., cv2.COLOR_BGR2LAB)
                             for im in (before, after))
    inner = cv2.erode(hard.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    sel = inner if inner.any() else hard
    l0, l1 = (im[..., 0] for im in (before_lab, after_lab))
    hf0, hf1 = (float(np.sqrt(np.mean(cv2.Laplacian(g, cv2.CV_32F)[sel]**2)))
                for g in (l0, l1))
    # Protected annulus measures plausible restored detail in the local
    # material. Do not reject restored texture just because the base was flat.
    ring = (cv2.dilate(hard.astype(np.uint8), np.ones((13, 13), np.uint8)) != 0)
    ring &= cv2.dilate(hard.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    flank_hf = (float(np.sqrt(np.mean(cv2.Laplacian(l0, cv2.CV_32F)[ring]**2)))
                if ring.any() else hf0)
    flank_edges = []
    boundary = [[], []]
    for axis in (0, 1):
        flank_pair = ((ring[:-1] & ring[1:]) if axis == 0 else (ring[:, :-1] & ring[:, 1:]))
        if flank_pair.any():
            flank_edges.append(np.linalg.norm(np.diff(before_lab, axis=axis)[flank_pair], axis=1))
        crossing = np.diff(hard, axis=axis)
        if crossing.any():
            for collection, im in zip(boundary, (before_lab, after_lab)):
                grads = np.diff(im, axis=axis)[crossing]
                collection.append(np.linalg.norm(grads, axis=1))
    # Paired boundary increase robust to an already high-contrast natural edge.
    if boundary[0]:
        old, new = map(np.concatenate, boundary)
        b0, b1 = float(old.mean()), float(new.mean())
        tail = float(np.percentile(new-old, 90))
    else:
        b0 = b1 = tail = 0.
    shift = float(np.linalg.norm(np.median((after_lab-before_lab)[hard], axis=0)))
    flank_jump = float(np.concatenate(flank_edges).mean()) if flank_edges else b0
    return dict(sharpness_context=flank_hf, boundary_context=flank_jump, sharpness_before=hf0, sharpness_after=hf1, boundary_before=b0,
                boundary_after=b1, boundary_increase_p90=tail, median_color_shift=shift)


def verify_repaired_seam(base_bgr, candidate_bgr, repair_mask, config=None):
    """All-or-nothing no-reference guard, with exact exterior pixel locking.

    Per-component checks prevent a small newly introduced block or texture
    collapse being hidden by an unrelated large unchanged component.
    """
    _photo(base_bgr)
    _photo(candidate_bgr, base_bgr.shape[:2])
    binary = _mask(repair_mask, base_bgr.shape[:2])
    reasons = []
    stats_list = []
    output = base_bgr.copy()
    if not binary.any():
        reasons.append("empty_repair_mask")
    else:
        n, labels, boxes, _ = cv2.connectedComponentsWithStats(binary)
        for i in range(1, n):
            x, y, w, h, _ = map(int, boxes[i])
            crop = np.s_[max(0, y-8):y+h+8, max(0, x-8):x+w+8]
            which = labels[crop] == i
            old = base_bgr[crop]
            new = old.copy()
            new[which] = candidate_bgr[crop][which]
            stats = _guard_component(old, new, which)
            stats_list.append(stats)
            b0, b1 = stats["boundary_before"], stats["boundary_after"]
            f0, f1 = stats["sharpness_before"], stats["sharpness_after"]
            expected_boundary = max(b0, stats["boundary_context"])
            if (b1-expected_boundary > max(float(_get(config, "guard_boundary_delta", 4.)), .4*b0) or
                    (stats["boundary_increase_p90"] > 14. and b1 > expected_boundary+1.5)):
                reasons.append("new_boundary_jump")
            if f0 > 2.5 and f1 < .32*f0:
                reasons.append("texture_collapsed")
            if f1 > max(11., 3.5*f0+3., 2.5*stats["sharpness_context"]+3.):
                reasons.append("excess_high_frequency")
            if stats["median_color_shift"] > 22. and (b1 > b0+1. or f1 < .55*f0 or which.all()):
                reasons.append("local_color_block")
        if not reasons:
            active = binary != 0
            output[active] = candidate_bgr[active]
    return dict(accepted=not reasons, reasons=list(dict.fromkeys(reasons)), image=output,
                metrics={"components": stats_list}, blend_weight=0. if reasons else 1.)

