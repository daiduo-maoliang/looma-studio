"""Registered-frame motion candidates and strictly mask-locked clone removal.

Two views identify *disagreement*, not the identity or number of people: choose
the redundant pose explicitly. A pose outside the overlap is not observable by
a difference detector but may still be removed using its native panorama mask.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import sys

import cv2
import numpy as np

from .cloud_seam_repair import MODEL, SIZE, _hard, _photo, lab_anchor, square_window
from .errors import CancelledError
from .multiband import multiband_blend
from .outpaint_borders import _cloud, _tile_edit


@dataclass(frozen=True)
class MotionObject:
    """A connected region on the native canvas; bbox uses OpenCV (x,y,w,h)."""
    bbox: tuple[int, int, int, int]
    roi_mask: np.ndarray
    shape: tuple[int, int]
    touches_a_only: bool
    touches_b_only: bool

    @property
    def touches_single_side(self):
        return self.touches_a_only or self.touches_b_only

    @property
    def mask(self):
        return combine_motion_masks([self], self.shape)

    @property
    def area(self):
        return int(np.count_nonzero(self.roi_mask))


def combine_motion_masks(candidates, shape):
    """Union stored component ROIs without materializing N canvas-sized masks."""
    result = np.zeros(shape, bool)
    for obj in candidates:
        if obj.shape != result.shape:
            raise ValueError("motion candidate belongs to another canvas")
        x, y, w, h = obj.bbox
        result[y:y+h, x:x+w] |= obj.roi_mask
    return result


def detect_moving_objects(warped_a, warped_b, mask_a, mask_b):
    """Return structured motion candidates, largest first, strictly in overlap.

    Estimate a robust global Lab offset on the overlap before comparing color
    and signed gradient vectors. Closing and filling outer contours protects
    uniform interiors even when only the two silhouettes disagree.
    """
    _photo(warped_a)
    _photo(warped_b, warped_a.shape)
    h, w = warped_a.shape[:2]
    if any(not isinstance(m, np.ndarray) or m.shape != (h, w) for m in (mask_a, mask_b)):
        raise ValueError("expected a single-channel validity mask on each canvas")
    va, vb = mask_a != 0, mask_b != 0
    overlap = va & vb
    if not overlap.any():
        return []
    scale = min(1., 1280/max(h, w))
    sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
    size = (sw, sh)
    common = cv2.resize(overlap.view(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT)
    if min(sw, sh) < 3 or common.sum() < 12:
        return []
    # Both photos get exactly the same normalized smoothing kernel. Invalid
    # warp padding must never generate a spurious contour along a mask edge.
    mass = cv2.resize(overlap.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    den = np.maximum(cv2.GaussianBlur(mass, (5, 5), .9), 1.e-6)

    def appearance(im):
        sample = cv2.resize(cv2.bitwise_and(im, im, mask=overlap.view(np.uint8)), size,
                            interpolation=cv2.INTER_AREA).astype(np.float32)
        sample = np.clip(np.rint(cv2.GaussianBlur(sample, (5, 5), .9) / den[..., None]),
                         0, 255).astype(np.uint8)
        lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB).astype(np.float32)
        gx = cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0, scale=.125)
        gy = cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1, scale=.125)
        return lab, gx, gy

    la, ax, ay = appearance(warped_a)
    lb, bx, by = appearance(warped_b)
    delta = la - lb
    inside = common != 0
    delta -= np.median(delta[inside][::4], axis=0)
    color = np.linalg.norm(delta, axis=2)
    edge = cv2.magnitude(ax-bx, ay-by)
    score = color + .85*np.minimum(edge, 64.)
    sample = score[inside][::4]
    med = np.median(sample)
    mad = 1.4826*np.median(abs(sample-med))
    # Hysteresis: weak contour continuations need a strong, connected seed.
    strong = (score >= max(21., med + 4.5*mad)) & inside
    weak = ((score >= max(11., med + 2.5*mad)) & inside).astype(np.uint8)
    radius = max(2, min(6, round(min(sw, sh)/130)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    closed = cv2.morphologyEx(weak, cv2.MORPH_CLOSE, kernel) & common
    # A single disagreeing pixel may acquire a halo after smoothing.
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) & common
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    floor = max(16, round(int(inside.sum())*.00012))
    edge_kernel = np.ones((3, 3), np.uint8)
    a_edge = cv2.dilate((va & ~vb).view(np.uint8), edge_kernel)
    b_edge = cv2.dilate((vb & ~va).view(np.uint8), edge_kernel)
    result = []
    for label in range(1, count):
        x, y, cw, ch, n = map(int, stats[label])
        if n < floor or min(cw, ch) < 3:
            continue
        region = np.s_[y:y+ch, x:x+cw]
        component = (labels[region] == label).astype(np.uint8)
        if np.count_nonzero(strong[region] & (component != 0)) < max(4, n*.035):
            continue
        contours = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(component, contours, -1, 1, cv2.FILLED)
        l, t = x*w//sw, y*h//sh
        r, b = ((x+cw)*w + sw-1)//sw, ((y+ch)*h + sh-1)//sh
        roi = np.s_[t:b,l:r]
        native = cv2.resize(component, (r-l,b-t), interpolation=cv2.INTER_NEAREST_EXACT).view(bool)
        native &= overlap[roi]
        if not native.any():
            continue
        result.append(MotionObject((l,t,r-l,b-t), native, (h,w),
                                   bool(np.any(native & a_edge[roi])),
                                   bool(np.any(native & b_edge[roi]))))
    return sorted(result, key=lambda item: (-item.area, item.bbox))


ERASE_PROMPT = (
    "Remove the entire redundant person inside the transparent edit mask, including "
    "all limbs, clothing and their ghost contours. Reconstruct the empty background "
    "behind that pose using the adjoining grass, flooring, wall or distant objects. "
    "Continue the surface perspective, lines, texture, lighting and grain. Do not "
    "draw any human, reflection, silhouette, shadow of the removed person, new "
    "object or text. Leave every other person and all opaque context untouched. "
    "Return an opaque, precisely registered 1024x1024 photograph."
)


def _background_plate(src, hard, valid):
    """Diffuse a temporary background so the pyramid cannot reintroduce the foreground."""
    # Reflected crop padding may itself contain the clone. Fill the reflected
    # silhouette too (for this temporary background proxy only).
    x, y, w, h = cv2.boundingRect(valid)
    ys, xs = slice(y, y+h), slice(x, x+w)
    crop = src[ys, xs]
    cm = hard[ys, xs]
    # NS operates entirely on genuine native samples, including boundary ROIs.
    plate_crop = cv2.inpaint(crop, cm, 4, cv2.INPAINT_NS)
    plate = cv2.copyMakeBorder(plate_crop, ys.start, src.shape[0]-ys.stop,
                               xs.start, src.shape[1]-xs.stop, cv2.BORDER_REFLECT_101)
    return plate


def _exemplar(src, hard, valid, plate):
    """Score observed donor offsets on a protected ring and the rough interior
    plate, so a different sharply contrasting pedestrian is not a good donor."""
    result = plate.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
    # Reject a donor if its box includes even one masked or off-canvas sample.
    excluded = cv2.integral(((hard != 0) | (valid == 0)).astype(np.uint8))
    side = src.shape[0]
    for idx in range(1, count):
        x,y,w,h,_ = map(int, stats[idx])
        halo = max(3, min(16, round(max(h,w)*.12)))
        l,t,r,b = max(0,x-halo),max(0,y-halo),min(side,x+w+halo),min(side,y+h+halo)
        component = (labels[t:b,l:r] == idx).astype(np.uint8)
        ring = cv2.dilate(component, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*halo+1,)*2))
        ring &= ((hard[t:b,l:r] == 0) & (valid[t:b,l:r] != 0)).view(np.uint8)
        ry,rx = np.nonzero(ring)
        py,px = np.nonzero(component)
        if not len(ry):
            continue
        ry,rx = ry+t,rx+l
        py,px = py+t,px+l
        step_r,step_p = max(1,len(ry)//256),max(1,len(py)//256)
        ay,ax = ry[::step_r],rx[::step_r]
        sy,sx = py[::step_p],px[::step_p]
        context, prior = src[ay,ax].astype(np.float32), plate[sy,sx].astype(np.float32)
        # Include the closest offsets on each axis even if the search grid is
        # coarse; prefer donors at the same image height for ground perspective.
        span = min(side, max(48,2*max(w,h)))
        stride = max(2,span//12)
        dxs = np.unique(np.r_[np.arange(-span,span+1,stride), -w-halo, 0, w+halo])
        dys = np.unique(np.r_[np.arange(-span,span+1,stride), -h-halo, 0, h+halo])
        best, shift = float("inf"), None
        for dy in dys:
            for dx in dxs:
                ll,tt,rr,bb = l+dx,t+dy,r+dx,b+dy
                if ll < 0 or tt < 0 or rr > side or bb > side:
                    continue
                if excluded[bb,rr]-excluded[bb,ll]-excluded[tt,rr]+excluded[tt,ll]:
                    continue
                delta = src[ay+dy,ax+dx].astype(np.float32) - context
                bias = np.median(delta, axis=0)
                if np.max(abs(bias)) > 28:
                    continue
                donor = src[sy+dy,sx+dx].astype(np.float32)-bias
                cost = (np.mean(abs(delta-bias)) + .55*np.mean(abs(donor-prior)) +
                        .35*np.mean(abs(bias)) + .012*abs(dy) + .003*abs(dx))
                if cost < best:
                    best, shift = cost, (dx, dy, bias)
        if shift is not None:
            dx,dy,bias = shift
            result[py,px] = np.clip(np.rint(src[py+dy,px+dx]-bias),0,255).astype(np.uint8)
    return result


def _commit_erase(base, hard, win, crop, diag):
    """The only panorama write, including for untrusted external worker pixels."""
    x, y, r, b = win.valid
    mask = hard[y:b, x:r]
    out = base.copy()
    cv2.copyTo(crop, mask, out[y:b, x:r])
    changed = np.any(out[y:b, x:r] != base[y:b, x:r], axis=2)
    diag.update(window=win.describe(), editable_pixels=int(cv2.countNonZero(mask)),
                protected_changed_pixels=int(np.count_nonzero(changed & (mask == 0))),
                editable_changed_pixels=int(np.count_nonzero(changed & (mask != 0))))
    return out, diag


def erase_dynamic_clone(pano_bgr, clone_mask, engine="fast_local", *, editor=None,
                        checkpoint_dir=None, sdxl_options=None, hint="", progress=None, cancelled=None):
    """Erase only the selected pose; return (BGR, JSON-compatible diagnostics).

    Cloud and SDXL get one square and a separate alpha mask. The optional
    checkpoint directory stores only content-addressed, validated PNG responses.
    A custom editor takes (BGR square, uint8 alpha, prompt), with 0 editable.
    """
    if engine not in ("fast_local","cloud_gpt26","local_sdxl"):
        raise ValueError("unknown dynamic clone engine")
    _photo(pano_bgr)
    hard = _hard(clone_mask, pano_bgr.shape[:2])
    diag = dict(engine=engine, cached=False, window=None, protected_changed_pixels=0,
                editable_changed_pixels=0, editable_pixels=int(np.count_nonzero(hard)))
    if not hard.any():
        return pano_bgr.copy(), diag
    if hard.all():
        raise ValueError("clone removal requires protected background context")
    if cancelled and cancelled():
        raise CancelledError("已取消克隆消除。")
    win = square_window(hard)
    from .local_gpu_runtime import external_requested
    if engine == "local_sdxl" and editor is None and external_requested():
        from .local_gpu_runtime import run_external
        result, worker_diag = run_external("clone", {"base": pano_bgr, "mask": hard}, dict(
            sdxl_options=sdxl_options, hint=hint,
            checkpoint_dir=str(checkpoint_dir) if checkpoint_dir is not None else None,
        ), progress=progress, cancelled=cancelled)
        _photo(result, pano_bgr.shape)
        if cancelled and cancelled():
            raise CancelledError("已取消克隆消除。")
        x, y, r, b = win.valid
        return _commit_erase(pano_bgr, hard, win, result[y:b, x:r],
                             {**diag, **worker_diag, "engine": engine, "external_runtime": True})
    cut, src = win.cut(hard), win.cut(pano_bgr, reflect=True)
    valid = np.zeros_like(cut)
    win.interior(valid)[:] = 1
    plate = _background_plate(src, cut, valid)
    local = None
    if engine == "fast_local" and editor is None:
        native = _exemplar(src, cut, valid, plate)
    else:
        prompt = ERASE_PROMPT + (" Scene detail: "+hint.strip() if hint.strip() else "")
        namespace = "dynamic-erase-v1:"+engine
        if editor is not None:
            namespace += ":custom"
        elif engine == "cloud_gpt26":
            namespace += ":"+MODEL
            def editor(image, alpha, prompt):
                return _cloud(image, alpha, prompt, cancelled, confirmed_rejection_only=True)
        else:
            from .sdxl_inpainting import SquareDiffusionInpainter
            opts = dict(sdxl_options or {})
            opts.update(family="sdxl", local_files_only=True)
            opts.setdefault("negative_prompt", "person, human, limbs, silhouette, clothing, double contours, ghost, blur")
            local = SquareDiffusionInpainter(opts)
            namespace += json.dumps(local.config, sort_keys=True, default=str)
            def editor(image, alpha, prompt):
                local.load()
                return local._generate(image,255-alpha,prompt,progress,cancelled)[0]
        image = cv2.resize(src, (SIZE,SIZE), interpolation=cv2.INTER_LANCZOS4)
        alpha = cv2.resize(255*(1-cut), (SIZE,SIZE), interpolation=cv2.INTER_NEAREST_EXACT)
        if not np.any(alpha == 0) or not np.any(alpha == 255):
            raise ValueError("Clone or its protected context vanished at request resolution")
        try:
            # Black is a legitimate observed surface, not necessarily an
            # unfilled border void as it would be in perimeter outpainting.
            generated,cached = _tile_edit(image,alpha,editor,prompt,namespace,checkpoint_dir,
                                          reject_black_void=False)
        finally:
            if local is not None:
                local.close()
        if cancelled and cancelled():
            raise CancelledError("已取消克隆消除。")
        diag.update(cached=bool(cached), request_size=[SIZE,SIZE])
        native = cv2.resize(generated,(win.side,win.side),interpolation=cv2.INTER_LANCZOS4)
    candidate,anchor = lab_anchor(src,native,cut,valid)
    full = np.ones_like(cut)
    merged = multiband_blend(candidate,plate,full,full,cut,levels=5)
    diag["anchor"] = anchor
    return _commit_erase(pano_bgr, hard, win, win.interior(merged), diag)


def restore_observed_pose(pano, donor, valid_donor, editable_mask, feather=58):
    """Restore a selected pose/background from an already registered observation.

    Returns a new uint8 BGR panorama. Nonzero edit pixels must all be covered
    by the donor, even when their inward feather weight is zero. With positive
    feather (native pixels) the outermost supported sample stays fixed and a
    smoothstep ramp reaches the exact measured donor in the interior. A zero
    feather makes a hard masked copy. No geometric alignment or synthesis.
    """
    _photo(pano)
    _photo(donor, pano.shape)
    hard = _hard(editable_mask, pano.shape[:2])
    valid = _hard(valid_donor, pano.shape[:2])
    if (not isinstance(feather, (int, float, np.integer, np.floating))
            or isinstance(feather, (bool, np.bool_)) or not np.isfinite(feather) or feather < 0):
        raise ValueError("feather must be a finite nonnegative pixel distance")
    x, y, w, h = cv2.boundingRect(hard)
    out = pano.copy()
    if not w:
        return out
    roi = np.s_[y:y+h, x:x+w]
    m = hard[roi]
    if np.any((m != 0) & (valid[roi] == 0)):
        raise ValueError("Editable region extends outside the registered donor's valid support")
    if not feather:
        cv2.copyTo(donor[roi], m, out[roi])
        return out
    # Explicit exterior also covers masks touching the native canvas edge.
    # Invalid islands/holes are exterior too; never expand the edit domain.
    padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    u = np.clip((distance.astype(np.float64) - 1.) / float(feather), 0., 1.).astype(np.float32)
    weight = (u*u*(3-2*u))[..., None]
    before = pano[roi].astype(np.float32)
    restored = np.rint(before + weight*(donor[roi]-before)).astype(np.uint8)
    cv2.copyTo(restored, m, out[roi])
    return out
