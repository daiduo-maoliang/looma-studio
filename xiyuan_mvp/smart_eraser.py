"""Mask-locked local object removal for uint8 BGR panoramas (no JPEG round trip).

The offline solver propagates isophotes and, where the observed exterior admits
a matching clean exemplar, transfers its mid/fine detail. The optional project
editor sees one bounded square plus its alpha mask. That square can include
the whole input when the image is small or the selection is large.
"""
from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from .cloud_seam_repair import MODEL, SIZE, Square, boundary_jump, lab_anchor, project_edit
from .multiband import multiband_blend


_PROMPT = (
    "Remove the entire indicated person or unwanted object and its marked shadow "
    "from this photograph. The transparent part of the separate alpha mask is the "
    "only editable area. Reconstruct the empty background that the object was hiding, "
    "following the existing surfaces, perspective lines, fine textures, lighting and "
    "local noise. Do not replace it with another person or object. Keep the exact "
    "composition and alignment and do not change protected pixels. Return an opaque "
    "1024 by 1024 photograph with identical framing."
)


def _window(hard, bbox):
    x, y, w, h = bbox
    H, W = hard.shape
    span = max(w, h)
    side = ((span + 2 * max(48, (2 * span) // 3) + 31) // 32) * 32
    if side > 4096:
        raise ValueError("Selection too large for a single cloud ROI; use a smaller mask.")

    def start(pos, length, size):
        # Favor real over reflected context when fitting the square at an edge.
        return int(np.clip(pos - (side - length) // 2, min(0, size - side), max(0, size - side)))

    return Square(start(x, w, W), start(y, h, H), side, W, H)


def _structure_fill(src, hard):
    if any(np.any(side) for side in (hard[0], hard[-1], hard[:,0], hard[:,-1])):
        # OpenCV's edge stencil may sample hidden bytes at the physical image
        # border. Initialize the entire selection from OBSERVED boundary colors,
        # then move the physical edge outside the solver stencil. The extension
        # reflects both color and mask, i.e. it is not an invented visible collar.
        ring = cv2.subtract(cv2.dilate(hard, np.ones((3,3), np.uint8)), hard)
        masked = src.copy()
        masked[hard != 0] = np.rint(cv2.mean(src, mask=ring)[:3]).astype(np.uint8)
        pad = 6
        extended = cv2.copyMakeBorder(masked, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        m = cv2.copyMakeBorder(hard, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        telea = cv2.inpaint(extended, m, 3, cv2.INPAINT_TELEA)
        ns = cv2.inpaint(extended, m, 4, cv2.INPAINT_NS)
        inner = np.s_[pad:-pad, pad:-pad]
        return cv2.addWeighted(telea[inner], .40, ns[inner], .60, 0)
    telea = cv2.inpaint(src, hard, 3, cv2.INPAINT_TELEA)
    ns = cv2.inpaint(src, hard, 4, cv2.INPAINT_NS)
    return cv2.addWeighted(telea, .40, ns, .60, 0)


def _local_texture(src, hard, base):
    """Front-to-back small exemplars when no *whole-hole* translation fits.

    NS/Telea guides hidden low frequencies weakly; actual observed pixels and
    the already filled frontier receive much higher weight. Only pristine
    rectangular donors qualify. Bounding tile count keeps CPU cost predictable.
    """
    H, W = hard.shape
    iy, ix = np.nonzero(hard)
    side = int(np.clip(np.sqrt(len(ix)) / 11, 8, 22))
    count_x = (W+side-1)//side
    cells = np.unique((iy//side)*count_x + ix//side)
    if len(cells) > 500 or len(ix) > 160000:
        return base, 0
    distance = cv2.distanceTransform(hard, cv2.DIST_L2, 5)
    patches = []
    for cell in cells:
        row, col = divmod(int(cell), count_x)
        x, y = col*side, row*side
        d = distance[y:y+side, x:x+side]
        patches.append((float(d[d > 0].mean()), x, y))
    result = base.copy()
    known = (1-hard).astype(np.float32)
    donor_mask = cv2.integral(hard, sdepth=cv2.CV_64F)
    search = max(36, side*6)
    filled = 0
    for _, x, y in sorted(patches):
        # Halo contains actual observations and previous repairs; the core is written once.
        halo = max(4, side//2)
        l, t, r, b = max(0, x-halo), max(0, y-halo), min(W, x+side+halo), min(H, y+side+halo)
        ph, pw = b-t, r-l
        sl, st, sr, sb = max(0, l-search), max(0, t-search), min(W, r+search), min(H, b+search)
        # Integral-image rectangle test, not a downsampled or probabilistic validity check.
        ii = donor_mask[st:sb+1, sl:sr+1]
        bad = (ii[ph:, pw:] - ii[:-ph, pw:] - ii[ph:, :-pw] + ii[:-ph, :-pw]) > 0
        if bad.all():
            continue
        weights = .13 + .87 * known[t:b, l:r]
        score = cv2.matchTemplate(src[st:sb, sl:sr], result[t:b, l:r], cv2.TM_SQDIFF,
                                  mask=weights.copy())
        dy, dx = np.ogrid[st:sb-ph+1, sl:sr-pw+1]
        rank = np.sqrt(np.maximum(0, score) / (3 * float((weights**2).sum()))) + .045*np.hypot(dx-l, dy-t)
        rank[bad | ~np.isfinite(rank)] = np.inf
        if not np.isfinite(rank).any():
            continue
        cy, cx = np.unravel_index(rank.argmin(), rank.shape)
        donor = src[st+cy:st+cy+ph, sl+cx:sl+cx+pw].astype(np.float32)
        shift = (np.average((result[t:b, l:r]-donor).reshape(-1,3), axis=0,
                            weights=(weights**2).ravel())).clip(-18, 18)
        core = np.s_[y-t:min(H,y+side)-t, x-l:min(W,x+side)-l]
        c = np.s_[y:y+side, x:x+side]
        blend = (.87*np.minimum(1., distance[c]/3.))[..., None]
        result[c] = np.rint((1-blend)*result[c] + blend*(donor[core]+shift)).clip(0,255).astype(np.uint8)
        known[c] = np.maximum(known[c], .82)
        filled += 1
    return result, filled


def _offline(src, hard):
    base = _structure_fill(src, hard)
    if any(np.any(side) for side in (hard[0], hard[-1], hard[:,0], hard[:,-1])):
        # Keep masked bytes out of FFT roundoff/ties during donor ranking too.
        src = base
    # Match only *observed* context. The search runs on a bounded grid, then
    # the full-resolution donor, including its halo, is checked for contamination.
    s = min(1., 352 / max(hard.shape))
    scaled = (max(1, round(src.shape[1]*s)), max(1, round(src.shape[0]*s)))
    small = cv2.resize(src, scaled, interpolation=cv2.INTER_AREA) if s < 1 else src
    hsmall, wsmall = small.shape[:2]
    m = (cv2.resize(hard.astype(np.float32), (wsmall, hsmall), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(m)
    radius = max(3, min(10, (max(w, h) + 7) // 8))
    outer = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2))
    x1, y1, ww, hh = cv2.boundingRect(outer)
    ring = (outer - m)[y1:y1+hh, x1:x1+ww]
    info = {"method": "telea_ns", "donor_offset_xy": None}

    def local_fallback():
        filled, n = _local_texture(src, hard, base)
        if n:
            info.update(method="telea_ns_guided_local_exemplars", donor_tiles=n)
        return filled, info

    if ring.sum() < 12 or not (m == 0).any() or min(w, h) < 3:
        return base, info
    # Penalize spatially remote donors and edge/color disagreement along the
    # two-dimensional ring. Never compare original pixels inside the hole.
    obs = small.astype(np.float32)
    tmpl = obs[y1:y1+hh, x1:x1+ww]
    ssd = cv2.matchTemplate(obs, tmpl, cv2.TM_SQDIFF, mask=ring.copy())
    score = np.sqrt(np.maximum(0, ssd) / (3 * np.count_nonzero(ring)))
    invalid = cv2.matchTemplate(m, np.ones((hh, ww), np.uint8), cv2.TM_CCORR) > .5
    yy, xx = np.ogrid[:score.shape[0], :score.shape[1]]
    rank = score + 0.018 * np.hypot(yy - y1, xx - x1)
    rank[invalid | ~np.isfinite(rank)] = np.inf
    if not np.isfinite(rank).any():
        return local_fallback()
    by, bx = np.unravel_index(np.argmin(rank), rank.shape)
    if score[by, bx] > 26:
        return local_fallback()
    dx = round((int(bx) - x1) * hard.shape[1] / wsmall)
    dy = round((int(by) - y1) * hard.shape[0] / hsmall)
    x, y, w, h = cv2.boundingRect(hard)
    left, top = x+dx, y+dy
    if not (0 <= left <= src.shape[1]-w and 0 <= top <= src.shape[0]-h):
        return local_fallback()
    donor = src[top:top+h, left:left+w]
    if np.any(hard[top:top+h, left:left+w]):
        return local_fallback()
    # Keep the propagated low frequencies. Transfer two octave bands with
    # increasing weight toward the core; suppress incompatible exemplars.
    donor = donor.astype(np.float32)
    mid = cv2.GaussianBlur(donor, (0, 0), 1.4)
    low = cv2.GaussianBlur(mid, (0, 0), 5.0)
    rmse = float(score[by, bx])
    confidence = float(np.exp(-((rmse / 42.) ** 2)))
    blend = np.minimum(cv2.distanceTransform(hard, cv2.DIST_L2, 5)[y:y+h, x:x+w] / 4., 1.)
    detail = donor - mid + .8 * (mid - low)
    area = base[y:y+h, x:x+w]
    area[:] = np.clip(np.rint(area + (confidence * blend)[..., None] * detail), 0, 255).astype(np.uint8)
    info.update(method="telea_ns_multiscale_exemplar", donor_offset_xy=[int(dx), int(dy)],
                donor_ring_rmse=rmse, donor_confidence=confidence)
    return base, info


def _cloud_feather(original, mask, merged, width):
    """Inward-only normalized convolution. No foreground pixels feed the edge color."""
    if width == 0:
        return merged
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8, copy=False))
    margin = 4*width + 2
    l, t = max(0, x-margin), max(0, y-margin)
    r, b = min(mask.shape[1], x+w+margin), min(mask.shape[0], y+h+margin)
    roi = np.s_[t:b, l:r]
    m = (mask[roi] != 0).astype(np.uint8)
    support = (1-m).astype(np.float32)
    support_color = original[roi] * support[..., None]
    sigma = max(1., float(width)/2)
    blur = lambda im: cv2.GaussianBlur(im, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    norm = blur(support)
    edge = blur(support_color) / np.maximum(norm[..., None], 1e-6)
    d = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    band = (d > 0) & (d < width+1) & (norm > 1e-5)
    u = ((d[band]-.5) / width).clip(0, 1)[:, None]
    alpha = u*u*(3-2*u)
    result = merged.copy()
    result[roi][band] = np.rint(alpha*merged[roi][band] + (1-alpha)*edge[band]).clip(0,255).astype(np.uint8)
    return result


def erase_object_in_panorama(bgr, mask, backend="offline", *, editor=None, hint="", cloud_feather_px=3):
    """Return (BGR copy, JSON-safe metrics). Nonzero binary mask means editable.

    Supply a silhouette with a few pixels of background margin and include
    shadows/reflections that should disappear. No blending outside the mask.
    An empty selection is a zero-cost edit (not an API request); a full mask
    has no background and is rejected. For cloud edits the native window is
    scaled *isotropically* to 1024². editor(photo, alpha, prompt) is an optional
    test/integration hook accepting and returning uint8 arrays, 0 alpha=edit.
    cloud_feather_px is 0–8 native pixels, always *inside* the selection.
    """
    start = perf_counter()
    if (not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3
            or bgr.dtype != np.uint8 or min(bgr.shape[:2]) < 1):
        raise ValueError("Expected a nonempty uint8 BGR image.")
    if (not isinstance(mask, np.ndarray) or mask.shape != bgr.shape[:2]
            or mask.dtype not in (np.bool_, np.uint8)):
        raise ValueError("Expected matching 2D binary bool/uint8 mask (0, 1 or 255).")
    if backend not in ("offline", "cloud_gpt26"):
        raise ValueError("Unknown eraser backend.")
    if not isinstance(hint, str) or len(hint) > 1000:
        raise ValueError("Hint must be a short scene description.")
    if type(cloud_feather_px) is not int or not 0 <= cloud_feather_px <= 8:
        raise ValueError("cloud_feather_px must be an integer from 0 to 8.")
    info = dict(backend=backend, window=None, elapsed_s=None, outside_changed_pixels=0,
                editable_changed_pixels=0, boundary_before=None, boundary_after=None,
                boundary_metric="mean absolute BGR step across 4-neighbor mask edges (0–255)")
    if not mask.any():
        # No full-frame normalized mask, validation table, or difference image.
        out = bgr.copy()
        info["elapsed_s"] = perf_counter() - start
        return out, info
    stripe = max(1, (1 << 20) // mask.shape[1])
    if mask.dtype == np.uint8 and mask.max() > 1:
        for first in range(0, mask.shape[0], stripe):
            part = mask[first:first + stripe]
            if np.any((part > 1) & (part < 255)):
                raise ValueError("Expected matching 2D binary bool/uint8 mask (0, 1 or 255).")
        hard = np.empty(mask.shape, dtype=np.uint8)
        np.not_equal(mask, 0, out=hard)
    else:
        hard = np.ascontiguousarray(mask).view(np.uint8)
    if hard.all():
        raise ValueError("No protected background available for filling.")
    bbox = cv2.boundingRect(hard)
    x, y, w, h = bbox
    out = bgr.copy()

    if backend == "offline":
        margin = max(40, min(512, 2*max(w, h)))
        l, t = max(0, x-margin), max(0, y-margin)
        r, b = min(hard.shape[1], x+w+margin), min(hard.shape[0], y+h+margin)
        m = hard[t:b, l:r]
        candidate, details = _offline(bgr[t:b, l:r], m)
        info.update(details, window={"valid_xyxy": [l, t, r, b]})
    else:
        win = _window(hard, bbox)
        l, t, r, b = win.valid
        src = win.cut(bgr, reflect=True)
        m = win.cut(hard)
        valid = np.zeros_like(m)
        win.interior(valid)[:] = 1
        if not np.any((valid == 1) & (m == 0)):
            raise ValueError("No real protected context in the cloud ROI.")
        size = (SIZE, SIZE)
        native_base = _structure_fill(bgr[t:b, l:r], hard[t:b, l:r])
        pl, pt, pr, pb = win.pad
        clean = cv2.copyMakeBorder(native_base, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
        # If padding is unavoidable do not duplicate foreground into protected context.
        src[valid == 0] = clean[valid == 0]
        image = cv2.resize(src, size, interpolation=cv2.INTER_LANCZOS4)
        alpha = cv2.resize((1-m)*255, size, interpolation=cv2.INTER_NEAREST_EXACT)
        if np.min(alpha) == np.max(alpha):
            raise ValueError("No representable editable/protected boundary at request resolution.")
        tic = perf_counter()
        receipt = {}
        prompt = _PROMPT + (" Scene detail: " + hint if hint else "")
        edited = (project_edit(image, alpha, prompt, response_info=receipt) if editor is None
                  else editor(image, alpha, prompt))
        api_time = perf_counter() - tic
        if receipt.get("response_model_matches") is False:
            raise ValueError("Project service returned an explicitly different model.")
        if not isinstance(edited, np.ndarray) or edited.dtype != np.uint8 or edited.shape != (SIZE, SIZE, 3):
            raise ValueError("Expected opaque uint8 BGR 1024-square edit.")
        native = cv2.resize(edited, (win.side, win.side), interpolation=cv2.INTER_LANCZOS4)
        anchored, anchor_stats = lab_anchor(src, native, m, valid)
        full = np.ones_like(m)
        # Crossfade into a filled background, NEVER into the original object:
        # directly feathering the old foreground creates a ghost silhouette.
        candidate = win.interior(multiband_blend(anchored, clean, full, full, m, levels=4))
        m = win.interior(m)
        candidate = _cloud_feather(bgr[t:b,l:r], m, candidate, cloud_feather_px)
        info.update(window=win.describe(), requested_model=receipt.get("requested_model", MODEL), api_elapsed_s=api_time,
                    api_size=[SIZE, SIZE], anchor=anchor_stats, receipt=receipt, cloud_feather_px=cloud_feather_px)
    # Final scatter, not a full-frame resize/composite/encode. This is the only write.
    cv2.copyTo(candidate, m, out[t:b, l:r])
    external = interior = 0
    for first in range(0, hard.shape[0], stripe):
        sl = np.s_[first:first+stripe]
        changed = np.any(out[sl] != bgr[sl], axis=2)
        external += int(np.count_nonzero(changed & (hard[sl] == 0)))
        interior += int(np.count_nonzero(changed & (hard[sl] == 1)))
    info.update(outside_changed_pixels=external,
                editable_changed_pixels=interior,
                boundary_before=boundary_jump(bgr[t:b, l:r], hard[t:b, l:r]),
                boundary_after=boundary_jump(out[t:b, l:r], hard[t:b, l:r]),
                elapsed_s=perf_counter()-start)
    return out, info
