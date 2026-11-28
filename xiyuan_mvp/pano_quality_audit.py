"""Deterministic single-image panorama diagnostics (uint8 BGR, no model or reference).

Scores are bounded health indices, not probabilities. Input masks identify support
and optionally a seam *on the audited output*; no source/reference image, method
identifier, benchmark label or learned rank calibration is used.
"""
from __future__ import annotations

import math

from .pano_quality_report import export_audit_report_html, render_audit_card_png

import cv2
import numpy as np


WEIGHTS = {
    "structural_continuity": .20, "ghost_free": .20, "photometric_uniformity": .16,
    "sharpness_consistency": .14, "geometric_uprightness": .12, "border_integrity": .18,
}
DIMENSIONS = tuple(WEIGHTS)
# Mid-scale placeholder maintains a numeric API without calling absence of
# texture or vertical structure a successful measurement.
_UNOBSERVED = 50.
_LIMITED_ADVICE = {
    "ghost_free": "缺少可测量的高频结构，不能判断重影；此项以中性分计入，请人工复核。",
    "sharpness_consistency": "没有足够的纹理块可比较焦点；此项以中性分计入，不据此建议锐化。",
    "geometric_uprightness": "缺少可信近竖线；竖直方向按中性分计入，并单独检查画幅边沿。",
}

_ADVICE = dict(zip(DIMENSIONS, (
    "复核热点处的线条与拼缝；尝试 APAP 局部对齐，再用最优缝与多频带融合。",
    "放大检查平行双轮廓；尝试 APAP 或运动区域避缝，必要时仅在缝区修复。",
    "检查分区曝光和白平衡；尝试 HDR 曝光均衡与渐变校正。",
    "比较热点及另一侧原片的焦点；优先选择清晰源图，避免二次缩放。",
    "复核建筑竖线与有效画幅；尝试水平校正或柱面投影。",
    "检查边框及掩膜；尝试有效区域裁切，或锁定原像素的无损 AI 补边。",
)))


def _mask(a, shape, name):
    if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype.kind not in "bui":
        raise ValueError(f"{name} must be a boolean/integer HxW array matching bgr")
    return np.ascontiguousarray(a != 0, dtype=np.uint8)


def _infer_valid(im):
    # A padded ring lets a single 4-connected flood select ALL dark frame
    # components, but never an isolated black object in the interior.
    dark = cv2.inRange(im, (0, 0, 0), (3, 3, 3))
    dark = cv2.copyMakeBorder(dark, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    cv2.floodFill(dark, None, (0, 0), 127, flags=4)
    return (dark[1:-1, 1:-1] != 127).astype(np.uint8)


def _tiles(shape, rows, cols):
    h, w = shape
    ys = np.linspace(0, h, rows+1, dtype=int).tolist()
    xs = np.linspace(0, w, cols+1, dtype=int).tolist()
    for y, b in zip(ys, ys[1:]):
        for x, r in zip(xs, xs[1:]):
            if r > x and b > y:
                yield x, y, r-x, b-y


def _region(a, box):
    x, y, w, h = box
    return a[y:y+h, x:x+w]


def _profiles(valid):
    present = valid.any(axis=0)
    top = valid.argmax(axis=0)
    bottom = valid.shape[0]-1-valid[::-1].argmax(axis=0)
    return present, top, bottom


def _jagged(v):
    # Excess local boundary travel; a sloped straight edge is not a sawtooth.
    p, a, b = _profiles(v)
    neighbors = p[:-2] & p[1:-1] & p[2:]
    if not neighbors.any():
        return 0.
    return .5 * sum(float(np.abs(np.diff(edge, n=2))[neighbors].mean()) for edge in (a, b))


def _border(valid):
    utilization = float(valid.mean())
    loss = 1-utilization
    jagged = .5 * (_jagged(valid) + _jagged(valid.T)) if 0 < loss < 1 else 0.
    evidence = {"valid_pixels": int(np.count_nonzero(valid)), "canvas_pixels": int(valid.size),
                "utilization": utilization, "missing_fraction": loss, "edge_roughness_px": jagged}
    damage = 1 - utilization**3 * math.exp(-1.6*math.sqrt(loss)-.12*min(4., jagged))
    spots = []
    if loss:
        for box in _tiles(valid.shape, 6, 8):
            patch = _region(valid, box)
            if patch.all():
                continue
            x, y, _, _ = box
            xx, yy, ww, hh = cv2.boundingRect(1-patch)
            spots.append((max(.08, 1-float(patch.mean())), (x+xx, y+yy, ww, hh)))
    return 100*(1-damage), evidence, spots


def _window(length):
    return max(3, min(63, int(length) | 1))


def _broad_step(c, valid):
    """Robust side-to-side Lab change that persists beyond a thin object.

    First pool along the seam tangent, then apply a 1-D median filter across
    it. This prevents a narrow natural object (e.g. a window post) from being
    counted as an exposure step merely because its edge is long and straight.
    """
    h, w = valid.shape
    filt = max(3, min(127, (w//8)|1))
    offset = max(2, min(12, w//40))
    out = np.zeros((h, w), np.float32)
    for _, y, _, bh in _tiles((h,w), 4, 1):
        v = valid[y:y+bh].astype(bool)
        cols = v.mean(axis=0) >= .65
        if cols.sum() < 2*offset+1:
            continue
        patch = c[y:y+bh, cols]
        mask = v[:,cols]
        # All selected columns contain valid pixels, so no all-NaN median.
        profile = np.nanmedian(np.where(mask[:,:,None], patch, np.nan), axis=0)
        xs = np.flatnonzero(cols)
        pooled = np.stack([np.interp(np.arange(w), xs, channel) for channel in profile.T], axis=-1)
        pooled[:,0] *= 2.55
        pooled[:,1:] += 128
        filtered = cv2.medianBlur(pooled.clip(0,255).astype(np.uint8)[None], filt).astype(np.float32)[0]
        filtered[:,0] /= 2.55
        delta = np.linalg.norm(filtered[2*offset:] - filtered[:-2*offset], axis=1)
        ok = (cv2.erode(cols.astype(np.uint8)[None], np.ones((1,2*offset+1),np.uint8))[0] > 0)
        out[y:y+bh, offset:-offset] = delta * ok[offset:-offset]
    return out


def _jump_maps(lab, gray, valid):
    """Oriented strip averages: coherent hard transitions vs two nearby flanks.

    Thin support responds to a hard seam; broader Lab strips suppress small
    texture and measure a sustained luminance/chroma change. Reflect-padding
    from OpenCV is excluded at shifted strip endpoints (no toroidal edges).
    """
    h, w = gray.shape
    hard = np.zeros((h, w), np.float32)
    color = hard.copy()
    for transpose in (False, True):
        g = gray.T if transpose else gray
        c = lab.transpose(1, 0, 2) if transpose else lab
        v = valid.T if transpose else valid
        hh, ww = g.shape
        broad = _broad_step(c, v)
        length = _window(hh/8)
        size = max(2, min(10, ww//32))
        smooth = cv2.blur(g, (1, length))
        jump = np.abs(np.diff(smooth, axis=1, prepend=smooth[:, :1]))
        base = cv2.blur(jump, (9, 1))
        response = np.maximum(jump - base, 0)
        # Mean absolute gradient catches offsets whose signed contrast cancels
        # along the seam; subtract its local flank to reject uniform texture.
        energy = cv2.blur(np.abs(np.diff(g, axis=1, prepend=g[:, :1])), (1, length))
        response += .65*np.maximum(0., energy-cv2.blur(energy, (11, 1)))
        support = cv2.erode(v, np.ones((length, 9), np.uint8))
        response *= support * (.12 + .88 * np.minimum(1., broad/18.))
        response[:, :2] = response[:, -2:] = 0
        hard = np.maximum(hard, response.T if transpose else response)
        smooth_c = cv2.blur(c, (size, length))
        d = np.linalg.norm(smooth_c[:, 2*size:]-smooth_c[:, :-2*size], axis=2)
        # Subtract neighborhood background: slow natural gradients should not
        # look like a local exposure break.
        excess = np.maximum(d - .6*cv2.blur(d, (4*size+1, 1)), 0.)
        response = np.zeros_like(g)
        response[:, size:-size] = excess
        response = .18*response + .82*np.minimum(broad, response+.42*broad)
        response *= cv2.erode(v, np.ones((length, 3*size+1), np.uint8))
        color = np.maximum(color, response.T if transpose else response)
    return hard, color


def _broken_contours(gray, valid):
    """Tangential registration along a candidate cut, independent of mean color.

    An edge crossing an intact seam should have nearly the same tangential
    derivative on both sides. Require a non-zero tangent displacement to explain
    the mismatch better than exact alignment AND a mismatch spike relative to
    parallel neighboring cuts. This rejects smooth sloping contours and reduces
    (but cannot eliminate) false responses on texture or natural occlusions.
    """
    out = np.zeros(gray.shape, np.float32)
    for transposed in (False, True):
        g = gray.T if transposed else gray
        v = valid.T if transposed else valid
        h, w = g.shape
        # Soft sign preserves edge polarity but suppresses exposure/gain changes.
        tang = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
        field = np.tanh(tang/12)
        left, right = field[:, :-4], field[:, 4:]
        span = _window(h/7)
        def loss(r):
            return cv2.blur((left-r)**2, (1, span))
        centered = loss(right)
        best = centered.copy()
        for lag in (-12, -9, -6, -3, 3, 6, 9, 12):
            if abs(lag) < h//2:
                best = np.minimum(best, loss(np.roll(right, lag, axis=0)))
        # No use of wrapped samples in the accepted region.
        guard = min(12, h//2) + span//2
        gain = np.maximum(0., centered-3*best-.02)
        spike = np.maximum(0., centered-cv2.blur(centered, (13, 1)))
        response = np.zeros_like(g)
        if 2*guard < h:
            response[guard:-guard, 2:-2] = np.minimum(gain, spike)[guard:-guard]
        response *= cv2.erode(v, np.ones((min(h, 2*guard+1), 5), np.uint8))
        out = np.maximum(out, response.T if transposed else response)
    return out


def _strip_evidence(response, support, floor, scale):
    # Use the peak of robust line profiles rather than a lone pixel. A genuine
    # seam need only cross part of the frame, not its entire height.
    vals = []
    for box in _tiles(response.shape, 4, 6):
        img, use = _region(response, box), _region(support, box).astype(bool)
        if not use.any():
            continue
        img = np.where(use, img, 0.)
        # A thin input seam must retain its evidence. Average only supported
        # samples; require multiple measurements for each line hypothesis.
        peaks = []
        for axis in (0, 1):
            count = use.sum(axis=axis)
            ok = count >= min(5, img.shape[axis])
            if ok.any():
                peaks.append(float((img.sum(axis=axis)[ok]/count[ok]).max()))
        if not peaks:
            continue
        strength = max(peaks)
        ix = int(np.argmax(img))
        yy, xx = np.unravel_index(ix, img.shape)
        x, y, w, h = box
        rw, rh = max(6, w//2), max(6, h//2)
        left, top = max(x, x+xx-rw//2), max(y, y+yy-rh//2)
        vals.append((strength, (left, top, min(rw, x+w-left), min(rh, y+h-top))))
    if not vals:
        return 0., 0., []
    strengths = sorted((s for s, _ in vals), reverse=True)
    statistic = .40*strengths[0]+.60*float(np.mean(strengths[:4]))
    penalty = max(0., statistic-floor)
    spots = [(min(1., (s-floor)/scale), b) for s, b in vals if s > floor]
    return statistic, 100*(1-math.exp(-penalty/scale)), spots


def _vignette(L, valid):
    # Require darkening at *all four* corners relative to the center. A dark
    # object or a bright sky on just one side is not radial falloff.
    h, w = L.shape
    rh, rw = max(1, h//4), max(1, w//4)
    center = (w//2-rw//2, h//2-rh//2, rw, rh)
    corners = [(x, y, rw, rh) for x in (0, w-rw) for y in (0, h-rh)]
    med = []
    for b in [center, *corners]:
        v = _region(valid, b).astype(bool)
        if v.mean() < .5:
            return 0., []
        med.append(float(np.median(_region(L, b)[v])))
    falloff = max(0., med[0]-max(med[1:]))
    return falloff, [(min(1., falloff/60), b) for b in corners] if falloff > 10 else []


def _echo(patch, mask):
    """Windowed high-frequency autocorrelation peak with same-polarity phase.

    A displaced semi-transparent copy introduces a pair of positive nonzero
    lag peaks in the signed high-pass autocorrelation. Suppress smooth lobes
    and peaks repeated at twice the lag (periodic facades / regular textures).
    """
    h, w = patch.shape
    if min(h, w) < 16:
        return None
    high = patch - cv2.GaussianBlur(patch, (0, 0), 1.3)
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)*mask
    signal = high*window
    if np.sum(signal*signal) < max(1, np.sum(window*window)):
        return None
    # Zero padding makes this linear autocorrelation (no wrap-around ghost).
    n = (cv2.getOptimalDFTSize(2*h-1), cv2.getOptimalDFTSize(2*w-1))
    f = np.fft.rfft2(signal, s=n, axes=(0, 1))
    corr = np.fft.irfft2(np.abs(f)**2, s=n, axes=(0, 1))
    corr /= max(1e-6, corr[0, 0])
    r = min(14, (min(h, w)-2)//4)
    dy, dx = np.mgrid[-r:r+1, -r:r+1]
    peak = corr[dy, dx]
    # Local peak above its adjacent lags in the direction of displacement.
    sy, sx = np.sign(dy), np.sign(dx)
    flank = (corr[dy+2*sy, dx+2*sx]+corr[dy-2*sy, dx-2*sx]) * .5
    contrast = peak - .65*np.maximum(0., flank) - .65*np.maximum(0., corr[2*dy, 2*dx])
    good = (dx*dx+dy*dy >= 9) & (dx*dx+dy*dy <= r*r)
    return float(max(0., contrast[good].max())) if good.any() else 0.


def _ghost(gray, valid):
    vals = []
    h, w = gray.shape
    for box in _tiles((h, w), max(1, min(8, h//64)), max(1, min(14, w//64))):
        p, v = _region(gray, box), _region(valid, box)
        if v.mean() < .80:
            continue
        echoes = [_echo(p, v)]
        if min(v.shape) >= 48:
            echoes.append(_echo(cv2.pyrDown(p), cv2.erode(v, np.ones((5, 5), np.uint8))[::2, ::2]))
        usable = [e for e in echoes if e is not None]
        if usable:
            vals.append((max(usable), box))
    if not vals:
        return _UNOBSERVED, {"status": "insufficient_high_frequency_support",
                             "usable_tiles": 0, "echo_index": None}, []
    s = sorted((e for e, _ in vals), reverse=True)
    level = .65*float(np.mean(s[:max(1, len(s)//4)])) + .35*float(np.median(s))
    # Nonzero floor absorbs chance autocorrelation in finite texture windows.
    penalty = max(0., level-.12)
    return 100*math.exp(-3.0*penalty), {"usable_tiles": len(s), "echo_index": level}, [
        (min(1., (e-.12)*2.8), b) for e,b in vals if e > .16]


def _sharp(gray, valid):
    gx, gy = [cv2.Sobel(gray, cv2.CV_32F, *d, ksize=3, scale=1/8) for d in ((1,0), (0,1))]
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    h, w = gray.shape
    vals = []
    for b in _tiles((h, w), min(4, max(1, h//24)), min(8, max(2, w//32))):
        v = _region(valid, b).astype(bool)
        p = _region(gray, b)
        if v.mean() < .6 or np.std(p[v]) < 2:
            continue  # A flat sky has no focus evidence.
        ten = float(np.mean(_region(gx, b)[v]**2+_region(gy, b)[v]**2))
        lap_rms = float(np.sqrt(np.mean(_region(lap, b)[v]**2)))
        # Fraction of derivative energy at one-pixel scale, less affected by
        # scene contrast than raw variance of the Laplacian.
        acutance = lap_rms/(math.sqrt(ten)+1.)
        vals.append((acutance, ten, b))
    if not vals:
        return _UNOBSERVED, {"status": "insufficient_textured_tiles",
                             "usable_tiles": 0, "median_acutance": None}, []
    levels = [a for a, _, _ in vals]
    lo, mid, hi = np.percentile(levels, [20, 50, 80])
    log_span = math.log((hi+.15)/(lo+.15))
    halves = [[a for a, _, b in vals if (b[0]+b[2]/2 < w/2) == left] for left in (True, False)]
    lr = abs(math.log((np.median(halves[0])+.15)/(np.median(halves[1])+.15))) if all(halves) else 0.
    penalty = .34*max(0., log_span-.65) + .42*max(0., lr-.3) + max(0., .7-mid)*.85
    return 100*math.exp(-penalty), {"usable_tiles":len(vals), "median_acutance":float(mid),
        "median_tenengrad":float(np.median([t for _,t,_ in vals])), "log_interquintile_span":log_span,
        "left_right_log_ratio":lr}, [(min(1., 1-a/max(.7, hi)), b) for a, _, b in vals if a < max(.6, hi*.55)]


def _geometry(gray, valid):
    h, w = gray.shape
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray.astype(np.uint8))[0]
    angles, lengths, spots = [], [], []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = float(x2-x1), float(y2-y1)
            length = math.hypot(dx, dy)
            if length < max(10., h*.07) or abs(dx) > abs(dy)*.47:
                continue
            xx = np.clip(np.linspace(x1,x2,9).astype(int), 0,w-1)
            yy = np.clip(np.linspace(y1,y2,9).astype(int), 0,h-1)
            if not valid[yy,xx].all():
                continue
            angle = math.degrees(math.atan(dx/dy))
            angles.append(angle)
            lengths.append(length)
            if abs(angle) > 3:
                x, y = max(0, int(min(x1,x2))-2), max(0,int(min(y1,y2))-2)
                spots.append((min(1., abs(angle)/18), (x,y,min(w-x, math.ceil(abs(dx))+5),
                                                        min(h-y, math.ceil(abs(dy))+5))))
    tilt = None
    if angles:
        order = np.argsort(angles)
        idx = np.searchsorted(np.cumsum(np.array(lengths)[order]), sum(lengths)*.5)
        tilt = float(np.array(angles)[order[idx]])
    present, top, bottom = _profiles(valid)
    wave = 0.
    if present.sum() >= 8:
        # Span includes linear roll plus curvature of top/bottom support.
        for edge in (top, bottom):
            low, high = np.percentile(edge[present], [5, 95])
            wave = max(wave, (high-low)/h)
            if (high-low)/h > .05:
                x = int(np.flatnonzero(present)[np.argmax(np.abs(edge[present]-np.median(edge[present])))])
                y = max(0, int(edge[x])-h//12)
                left = max(0, x-w//12)
                spots.append((min(1., 3*(high-low)/h), (left,y,min(w-left, max(1,w//6)),
                                                         min(h-y, max(1,h//6)))))
    if tilt is None:
        line_score, status = _UNOBSERVED, "no_vertical_line_support"
    else:
        line_score, status = 100*math.exp(-.065*max(0., abs(tilt)-.75)), "measured"
    score = line_score*math.exp(-2.5*max(0., wave-.012))
    return score, {"status":status, "vertical_segments":len(angles), "median_tilt_deg":tilt,
                   "boundary_span_fraction":float(wave)}, spots


def audit_panorama(bgr, valid_mask=None, seam_mask=None):
    """Audit an uint8 H×W×3 BGR raster. Return a JSON-serializable dictionary.

    Masks are integer/bool H×W with nonzero = valid / investigate. When no
    valid mask is provided, only frame-connected near-black (B,G,R <= 3)
    pixels are treated as missing. Border area is counted at native resolution;
    other diagnostics are standardized to a longest side of at most 960 px.
    Defect boxes are [x, y, width, height] in original image coordinates.
    """
    if (not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3
            or bgr.dtype != np.uint8 or min(bgr.shape[:2]) < 16):
        raise ValueError("bgr must be an HxWx3 uint8 BGR image of at least 16x16")
    h, w = bgr.shape[:2]
    valid = _infer_valid(bgr) if valid_mask is None else _mask(valid_mask, (h,w), "valid_mask")
    seam = None if seam_mask is None else _mask(seam_mask, (h,w), "seam_mask")
    if seam is not None and not np.any(seam & valid):
        raise ValueError("seam_mask must overlap valid image support")
    border = _border(valid)
    # Nonblack mask holes and native dark padding are different observations.
    native_dark = (1-_infer_valid(bgr)) if valid_mask is not None else (1-valid)
    border[1]["frame_connected_dark_pixels"] = int(np.count_nonzero(native_dark))
    border[1]["frame_connected_dark_fraction"] = float(native_dark.mean())
    del native_dark
    factor = min(1., 960/max(h,w))
    size = (max(16, round(w*factor)), max(16, round(h*factor)))
    if size != (w,h):
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        valid = cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST_EXACT)
        if seam is not None:
            seam = (cv2.resize(seam.astype(np.float32), size, interpolation=cv2.INTER_AREA)>0).astype(np.uint8)
    roi = cv2.erode(valid, np.ones((5,5), np.uint8))
    result = {"schema_version":1, "image_size":[w,h], "analysis_size":list(size),
              "valid_mask_source":"supplied" if valid_mask is not None else "frame_connected_dark",
              "weights":dict(WEIGHTS), "scores":{}, "details":{}, "defects":[], "recommendations":[]}
    if roi.any():
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lab = cv2.cvtColor(bgr.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
        hard, color = _jump_maps(lab, gray, valid)
        band = roi if seam is None else roi*cv2.dilate(seam, np.ones((5,5), np.uint8))
        if seam is not None and not band.any():
            raise ValueError("seam_mask is outside analyzable support")
        edge, p1, spots = _strip_evidence(hard, band, 4., 40.)
        slip, slip_penalty, slip_spots = _strip_evidence(_broken_contours(gray, valid), band, .015, .25)
        s = (100-max(p1, slip_penalty), {"coherent_step_dn":edge, "tangent_slip_gain":slip,
             "candidate_region":"auto" if seam is None else "seam_mask",
             "support_pixels":int(band.sum())}, spots+slip_spots)
        chroma, p2, spots = _strip_evidence(color, roi, 2., 27.)
        falloff, corners = _vignette(lab[:,:,0], roi)
        p = (max(0., 100-p2)*math.exp(-max(0., falloff-9)/75),
             {"cross_strip_delta_lab":chroma, "four_corner_falloff_L":falloff}, spots+corners)
        measurements = [s, _ghost(gray, roi), p, _sharp(gray, roi), _geometry(gray, roi), border]
    else:
        measurements = [(0., {"status":"insufficient_valid_support"}, []) for _ in DIMENSIONS[:-1]] + [border]
    for key, (score, data, spots) in zip(DIMENSIONS, measurements):
        score = round(float(np.clip(score, 0, 100)), 4)
        result["scores"][key] = score
        result["details"][key] = data
        status = data.setdefault("status", "measured")
        data["recommendation"] = None
        if status in {"no_vertical_line_support", "insufficient_high_frequency_support", "insufficient_textured_tiles"}:
            data["recommendation"] = _LIMITED_ADVICE[key]
        elif status == "measured" and score < 85:
            data["recommendation"] = _ADVICE[key]
        if data["recommendation"]:
            result["recommendations"].append(data["recommendation"])
        boxes = sorted(spots, key=lambda item:-item[0])
        for strength, (x,y,bw,bh) in boxes[:6]:
            if strength < .10:
                continue
            sx, sy = (1., 1.) if key == "border_integrity" else (w/size[0], h/size[1])
            x0, y0 = math.floor(x*sx), math.floor(y*sy)
            x1, y1 = min(w, math.ceil((x+bw)*sx)), min(h, math.ceil((y+bh)*sy))
            result["defects"].append({"dimension":key, "severity":round(float(strength), 4),
                                      "box":[x0,y0,x1-x0,y1-y0]})
    total = round(sum(WEIGHTS[k]*s for k,s in result["scores"].items()), 4)
    result["limited_dimensions"] = [k for k,d in result["details"].items() if d["status"] != "measured"]
    result["overall_score"] = total
    result["grade"] = next((g for floor,g in [(92,"S"),(85,"A"),(75,"B"),(60,"C")] if total >= floor), "D")
    return result


def audit_panorama_pair(before_bgr, after_bgr, *, before_valid_mask=None, after_valid_mask=None,
                        before_seam_mask=None, after_seam_mask=None):
    """Audit independently, then subtract before from after; no pixel alignment required."""
    before = audit_panorama(before_bgr, before_valid_mask, before_seam_mask)
    after = audit_panorama(after_bgr, after_valid_mask, after_seam_mask)
    return {"before":before, "after":after,
            "deltas":{k:round(after["scores"][k]-before["scores"][k],4) for k in DIMENSIONS},
            "overall_delta":round(after["overall_score"]-before["overall_score"],4)}
