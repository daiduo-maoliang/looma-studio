"""Mask-locked panorama outpainting. Only missing samples are ever written.

The optional square editor uses the project PNG mask convention (alpha=0 edits).
Tile responses, not credentials or transport envelopes, may be cached on disk.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import tempfile
from time import perf_counter, sleep

import cv2
import numpy as np

from .cloud_seam_repair import MODEL, SIZE, boundary_jump, lab_anchor, project_edit
from .errors import CancelledError
from .multiband import multiband_blend
from .outpaint_alignment import align_generated_tile


PROMPT = (
    "Complete the missing perimeter of this real panoramic photograph. Fill every transparent "
    "mask pixel, including the corners, by naturally continuing the adjacent scene. Match sky "
    "gradients, foliage, buildings, paving and perspective lines, nearby textures, sharpness, "
    "noise and exposure exactly. No frames, black margins, vignettes, mirrored features, new "
    "landmarks, people, lettering or decoration. Keep all opaque pixels and their positions "
    "unchanged. Return one opaque 1024x1024 photograph on the exact same pixel grid."
)

RING_PROMPT = ("Continue the same panoramic photograph into the masked strip. Follow the nearest "
               "sky gradient, facade lines, horizon and ground perspective. Continuous natural "
               "light and exposure, realistic material and fine texture.")
RING_NEGATIVE = ("black border, dark shadow wedge, vignette, frame, blur, dark corners, "
                 "duplicated buildings, mirrored pattern, invented objects, text, watermark")


def _valid(mask):
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty, single-channel uint8 valid_mask")
    return mask != 0


def largest_inscribed_rectangle(valid_mask):
    """Largest all-valid axis-aligned rectangle as (x, y, width, height).

    Exact O(HW) histogram/monotone-stack search, including interior holes.
    Equal-height histogram runs are coalesced before visiting the stack.
    """
    valid = _valid(valid_mask)
    h, w = valid.shape
    if valid.all():
        return 0, 0, w, h
    hist = np.zeros(w + 1, np.int32)  # terminal zero flushes the stack
    best_area, best = 0, (0, 0, 0, 0)
    for y, row in enumerate(valid):
        hist[:-1] += 1
        hist[:-1] *= row
        changes = np.flatnonzero(hist[1:] != hist[:-1]) + 1
        stack = [(0, int(hist[0]))] if hist[0] else []
        for x, height in zip(changes.tolist(), hist[changes].tolist()):
            left = x
            while stack and stack[-1][1] > height:
                left, tall = stack.pop()
                area = tall * (x-left)
                if area > best_area:
                    best_area, best = area, (left, y+1-tall, x-left, tall)
            if height and (not stack or height > stack[-1][1]):
                stack.append((left, height))
    return best


def _extension(photo, valid):
    """Reflect real texture about nearest interior support; never sample a void."""
    support = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if not support.any():
        support = valid
    missing = ~valid
    # Only the outer shell can be nearest to a point outside support.
    # Labeling every interior pixel wastes hundreds of MB on large panoramas.
    border = support & ~cv2.erode(support.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    _, labels = cv2.distanceTransformWithLabels((~border).astype(np.uint8), cv2.DIST_L2, 5,
                                               labelType=cv2.DIST_LABEL_PIXEL)
    sy, sx = np.nonzero(border)
    # Do not assume a particular OpenCV scan/label order.
    ylut = np.empty(int(labels.max())+1, np.int32)
    xlut = np.empty_like(ylut)
    ylut[labels[sy, sx]], xlut[labels[sy, sx]] = sy, sx
    iy, ix = np.nonzero(missing)
    ny, nx = ylut[labels[iy, ix]], xlut[labels[iy, ix]]
    ry = np.clip(2*ny-iy, 0, valid.shape[0]-1)
    rx = np.clip(2*nx-ix, 0, valid.shape[1]-1)
    good = support[ry, rx]
    out = photo.copy()
    out[iy, ix] = photo[np.where(good, ry, ny), np.where(good, rx, nx)]
    # Mild smoothing suppresses nearest-normal stair steps along ragged borders.
    blurred = cv2.GaussianBlur(out, (5, 5), 1.3)
    out[iy, ix] = cv2.addWeighted(out[iy, ix], .65, blurred[iy, ix], .35, 0).reshape(-1, 3)
    return out


def _positions(length, side, overlap):
    if length <= side:
        return [0]
    count = 1 + (length-side + side-overlap-1)//(side-overlap)
    return np.linspace(0, length-side, count, dtype=int).tolist()


def _check_cancel(cancelled):
    if cancelled and cancelled():
        raise CancelledError("已取消全景补边。")


def _cloud(image, alpha, prompt, cancelled, *, confirmed_rejection_only=False):
    # The pinned project client enforces connect/read timeouts and sanitizes status errors.
    # Only bounded retries for known transient conditions; never retry auth/validation failures.
    for attempt in range(3):
        _check_cancel(cancelled)
        try:
            return project_edit(image, alpha, prompt)
        except RuntimeError as exc:
            # A timed-out POST or failed download may already have generated
            # a billable image. Clone erasure retries only pre-submission
            # failures or an explicit rejection of the edit POST itself.
            if (confirmed_rejection_only and "edit not sent" not in str(exc)
                    and not getattr(exc, "edit_not_accepted", False)):
                raise
            retry = re.search(r"HTTP (?:408|429|500|502|503|504)\b|ConnectionError|Timeout|ChunkedEncodingError", str(exc))
            if not retry or attempt == 2:
                raise
            sleep(2 ** (attempt+1))


def _tile_edit(image, alpha, editor, prompt, namespace, directory, *, reject_black_void=True):
    path = None
    if directory is not None:
        digest = hashlib.sha256(namespace.encode())
        digest.update(prompt.encode())
        digest.update(memoryview(np.ascontiguousarray(image)))
        digest.update(memoryview(np.ascontiguousarray(alpha)))
        path = Path(directory) / (digest.hexdigest()+".png")
        if path.is_file():
            buf = np.fromfile(path, np.uint8)
            cached = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
            if cached is not None and cached.shape == image.shape:
                return cached, True
    generated = editor(image, alpha, prompt)
    if (not isinstance(generated, np.ndarray) or generated.dtype != np.uint8
            or generated.shape != (SIZE, SIZE, 3)):
        raise ValueError("Editor must return an opaque native-grid uint8 BGR square")
    if reject_black_void and not generated[alpha == 0].any() and image[alpha != 0].any():
        raise ValueError("Editor returned only black pixels throughout the requested area")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, png = cv2.imencode(".png", generated)
        if not ok:
            raise OSError("Unable to encode tile checkpoint")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fh:
            temp = Path(fh.name)
        try:
            png.tofile(temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return generated, False


def _request_region(raw, valid, x, y, side):
    h, w = valid.shape
    # Enlarge windows containing *only* a void until they also contain real context.
    left, top = x, y
    while True:
        right, bottom = min(left+side, w), min(top+side, h)
        v = valid[top:bottom, left:right]
        if v.any():
            break
        left, top = max(0, left-side//2), max(0, top-side//2)
        side *= 2
    ph, pw = v.shape
    pad_t, pad_l = (side-ph)//2, (side-pw)//2
    pad = (pad_t, side-ph-pad_t, pad_l, side-pw-pad_l)
    if side > 2048:
        # Never allocate a side² canvas on a 32000x128 panorama. Project only
        # the actual camera intersection, then pad at the bounded model size.
        mw, mh = max(1, round(pw*SIZE/side)), max(1, round(ph*SIZE/side))
        ml, mt = (SIZE-mw)//2, (SIZE-mh)//2
        model_pad = (mt, SIZE-mh-mt, ml, SIZE-mw-ml)
        im = cv2.resize(raw[top:bottom, left:right], (mw, mh), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(v.astype(np.uint8)*255, (mw, mh), interpolation=cv2.INTER_NEAREST_EXACT)
        img = cv2.copyMakeBorder(im, *model_pad, cv2.BORDER_REPLICATE)
        alpha = cv2.copyMakeBorder(mask, *model_pad, cv2.BORDER_CONSTANT, value=0)
        if not np.any(alpha) or not np.any(alpha == 0):
            raise ValueError("Real context or edit vanished at request resolution")
        return img, alpha, (left, top, side, pad_l, pad_t)
    src = cv2.copyMakeBorder(raw[top:bottom, left:right], *pad, cv2.BORDER_REPLICATE)
    # Off-canvas context is not a protected part of the photograph.
    support = cv2.copyMakeBorder(v.astype(np.uint8)*255, *pad, cv2.BORDER_CONSTANT, value=0)
    img = cv2.resize(src, (SIZE, SIZE), interpolation=cv2.INTER_AREA if side>SIZE else cv2.INTER_LINEAR)
    alpha = cv2.resize(support, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST_EXACT)
    if not np.any(alpha == 0) or not np.any(alpha):
        raise ValueError("Insufficient context or edit mask vanished at request resolution")
    return img, alpha, (left, top, side, pad_l, pad_t)


def _join_tile(canvas, covered, tile, x, y):
    """Join independently synthesized views without averaging duplicate contours."""
    h, w = tile.shape[:2]
    target = np.s_[y:y+h, x:x+w]
    if not covered[target].any():
        canvas[target] = tile
    else:
        from .optimal_seam import optimal_seam
        # Include a strip of the previous tile outside this footprint to anchor
        # the side labels. A graph cut avoids bisecting displaced architectural
        # lines; multiband blending softens low frequencies, not fine texture.
        top, left = max(0,y-24), max(0,x-24)
        roi = np.s_[top:y+h+24, left:x+w+24]
        old, old_mask = canvas[roi], covered[roi]
        new = np.zeros_like(old)
        new_mask = np.zeros(old.shape[:2], np.uint8)
        r = np.s_[y-top:y-top+h,x-left:x-left+w]
        new[r], new_mask[r] = tile, 1
        owns_new, _, _ = optimal_seam(new, old, new_mask, old_mask, max_size=384)
        blend = multiband_blend(new, old, new_mask, old_mask, owns_new, levels=5)
        cv2.copyTo(blend, new_mask | old_mask, canvas[roi])
    covered[target] = 1


def _match_border_tone(candidate, reference, valid):
    """Continue measured local exposure/contrast from the real camera boundary.

    Fit a local affine colour map on the camera/void interface *before* the
    short-range multiband join. A gradually relaxing field instead of a narrow
    feather prevents a long straight skyline turning into a visible colour step.
    Only low-frequency means and variances are transferred, not mirrored texture.
    """
    h, w = valid.shape
    v = valid.astype(np.uint8)
    edge = (v == 0) & (cv2.dilate(v, np.ones((3, 3), np.uint8)) != 0)
    if not edge.any():
        return candidate
    # The lookup holds low spatial frequencies. Cap its dimensions for big
    # panoramas and use normalized area samples so thin edges survive reduction.
    scale = min(.5, 1800/max(h,w))
    size = max(1, round(w*scale)), max(1, round(h*scale))
    resize = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    small_ref = resize(reference).astype(np.float32)
    small_gen = resize(candidate).astype(np.float32)
    edge = resize(edge.astype(np.float32)) > 0
    d, labels = cv2.distanceTransformWithLabels((~edge).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    by, bx = np.nonzero(edge)
    lookup = np.zeros(len(by)+1, np.float32)
    # Sub-quadratic convergence to zero with zero first derivative at both ends.
    # Delay the decay across the first few pixels, where an exposure jump is
    # easiest to perceive against a straight camera boundary.
    t = np.clip((d/scale-3)/190, 0, 1)
    strength = (1-t*t*(3-2*t)).astype(np.float32)
    def expand(samples):
        lookup[labels[by,bx]] = samples
        field = lookup[labels]
        # Smooth away the nearest-boundary Voronoi spokes more strongly as we
        # move away from the camera, without smearing the near-edge constraints.
        local, wide = (cv2.GaussianBlur(field, (0,0), max(.6, r*scale)) for r in (12, 55))
        mix = np.minimum(1, d/(12*scale))
        local = field+(local-field)*mix
        mix = np.clip((d-6*scale)/(75*scale), 0, 1)
        return (local+(wide-local)*mix)*strength

    out = candidate.copy()
    for ch in range(3):
        ref, gen = small_ref[...,ch], small_gen[...,ch]
        blur = lambda p: cv2.GaussianBlur(p, (0,0), max(1., 7*scale))
        mu_r, mu_g = blur(ref), blur(gen)
        sd_r = np.sqrt(np.maximum(0, blur(ref*ref)-mu_r*mu_r))
        sd_g = np.sqrt(np.maximum(0, blur(gen*gen)-mu_g*mu_g))
        g = np.clip((sd_r[by,bx]+4)/(sd_g[by,bx]+4), .26, 1.4)-1
        gain = expand(g)
        offset = expand(mu_r[by,bx]-mu_g[by,bx]*(1+g))
        gain = cv2.resize(gain, (w,h), interpolation=cv2.INTER_LINEAR)
        offset = cv2.resize(offset, (w,h), interpolation=cv2.INTER_LINEAR)
        out[...,ch] = np.clip(np.rint(candidate[...,ch]*(1+gain)+offset),0,255).astype(np.uint8)
    return out


def _attach_boundary(blend, original, valid):
    """Preserve short-scale generated gradients up to locked camera pixels.

    The pyramid crosses the split on *both* sides; truncating it on the camera
    side can introduce a one-pixel jump. Relax its remaining signed residual
    into the first few outside pixels with fixed Dirichlet data. Haloed tiles
    keep the stencil identical to a full-frame solve with bounded float scratch.
    """
    kernel = np.float32([[0,.25,0], [.25,0,.25], [0,.25,0]])
    h, w = valid.shape
    step, iters = 512, 8
    # Differences on all protected samples must refer to the unmodified blend.
    for y in range(0,h,step):
        for x in range(0,w,step):
            ys, xs = max(0,y-iters), max(0,x-iters)
            r, b = min(w,x+step), min(h,y+step)
            sl = np.s_[ys:b+iters,xs:r+iters]
            obs = valid[sl]
            if obs.all() or not obs.any() or valid[y:b,x:r].all():
                continue
            cur = blend[sl]
            residual = cv2.subtract(original[sl], cur, dtype=cv2.CV_32F)
            residual[~obs] = 0
            fixed = residual.copy()
            for _ in range(iters):
                residual = cv2.filter2D(residual, -1, kernel)
                cv2.copyTo(fixed, obs.view(np.uint8), residual)
            sub = np.s_[y-ys:b-ys,x-xs:r-xs]
            # Do not change observed pixels here: later halo reads need their
            # original differences. The caller performs the absolute lock once.
            correction = residual[sub]
            correction[valid[y:b,x:r]] = 0
            blend[y:b,x:r] = np.clip(np.rint(blend[y:b,x:r]+correction),0,255).astype(np.uint8)


def _protect_novel_contours(composite, generated, source, valid):
    # Measure local compatibility *only against observed camera pixels*. An edit
    # can legitimately place sky or siding above cropped balcony openings: a
    # mirrored preview is not colour evidence for this new object/background.
    h, w = valid.shape
    scale = min(.5, 1800/max(h, w))
    size = (max(1,round(w*scale)), max(1,round(h*scale)))
    v=valid.astype(np.float32)
    down=lambda a:cv2.resize(a,size,interpolation=cv2.INTER_AREA)
    blur=lambda a:cv2.GaussianBlur(a,(0,0),max(.8, 6*scale))
    mass=blur(down(v)); e=(mass>.03)&(mass<.97)
    if not e.any():return composite
    _,labels=cv2.distanceTransformWithLabels(np.uint8(~e),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    ly,lx=np.nonzero(e)
    lookup=np.empty(len(ly)+1,np.float32)
    measured=[]
    for ch in range(3):
        obs=(blur(down(source[...,ch].astype(np.float32)*v))/np.maximum(.001,mass))
        lookup[labels[ly,lx]]=obs[ly,lx]
        measured.append(blur(lookup[labels]))
    target=np.stack(measured,axis=2)
    synth=blur(down(generated).astype(np.float32))
    # Saturated-vs-neutral and large one-sided luminance differences indicate
    # an unsupported surface; avoid dragging the silhouette into that surface.
    delta=synth-target
    l=np.mean(delta,axis=2)
    chroma=np.max(np.abs(delta-l[...,None]),axis=2)
    novelty=np.maximum((chroma-17)/28,(np.abs(l)-35)/54)
    t=np.clip(novelty,0,1)
    # Intervene only where a low-detail generated surface is being stained:
    # if this is textured paving/foliage, colour shifts can be justified.
    g=cv2.cvtColor(generated,cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu=blur(down(g)); std=np.sqrt(np.maximum(0,blur(down(g*g))-mu*mu))
    flat=np.clip((16-std)/10,0,1)
    # Keep a narrow gradient handoff at the physical footprint. This is not a
    # request to force a large hard edge exactly along the polygon boundary.
    depth=cv2.resize(cv2.distanceTransform(np.uint8(~valid),cv2.DIST_L2,5),size)
    strength=np.clip((depth-1)/5,0,1)*flat
    gate=cv2.resize(1-strength*t*t*(3-2*t),(w,h),interpolation=cv2.INTER_LINEAR)
    for ch in range(3):
        donor = generated[...,ch]
        delta = composite[...,ch].astype(np.float32)-donor
        composite[...,ch] = np.clip(np.rint(donor+gate*delta),0,255).astype(np.uint8)
    return composite


def _tiles(photo, valid, prefill, options):
    editor, namespace, local = options["editor"], options["mode"], None
    local_stats = {}
    cancelled = options["cancelled"]
    if editor is not None:
        namespace += ":custom"
    elif namespace == "cloud_gpt26":
        namespace += ":"+MODEL
        def editor(im, alpha, prompt):
            return _cloud(im, alpha, prompt, cancelled)
    else:
        from .sdxl_inpainting import SquareDiffusionInpainter
        opts = dict(options["sdxl_options"] or {})
        opts.update(family="sdxl", local_files_only=True, cpu_offload=True, variant="fp16")
        local = SquareDiffusionInpainter(opts)
        namespace += json.dumps(local.config, sort_keys=True, default=str)
        def editor(im, alpha, prompt):
            local.load()
            generated, metrics = local._generate(im, 255-alpha, prompt, options["progress"], cancelled)
            local_stats.update(metrics)
            return generated

    h, w = valid.shape
    side, ov = options["tile_size"], options["overlap"]
    # For narrow panoramas use one native tile height rather than wasting most
    # of each square on padding; retain an economical minimum field of view.
    side = min(side, max(min(h, w), side//2))
    ov = min(ov, side//3)
    coords = [(x, y) for y in _positions(h, side, ov) for x in _positions(w, side, ov)
              if not valid[y:y+side, x:x+side].all()]
    candidate = prefill.copy()
    covered = np.zeros(valid.shape, np.uint8)
    records = []
    prompt = PROMPT + (" Scene: "+options["hint"] if options["hint"] else "")
    # Canonical editor input removes any invalid pixel values from the source.
    raw = photo.copy()
    raw[~valid] = 0
    try:
        for i, (x, y) in enumerate(coords):
            _check_cancel(cancelled)
            if options["progress"]:
                options["progress"](f"全景补边 {i+1}/{len(coords)}", 75 + 20*i//len(coords))
            start = perf_counter()
            image, alpha, (left, top, req_side, pl, pt) = _request_region(raw, valid, x, y, side)
            local_stats.clear()
            gen, cached = _tile_edit(image, alpha, editor, prompt, namespace, options["checkpoint_dir"])
            _check_cancel(cancelled)
            gen, alignment = align_generated_tile(image, alpha, gen)
            target = np.s_[y:y+side, x:x+side]
            vh, vw = valid[target].shape
            # Anchor against real context even when the target ROI itself has none.
            real = valid[top:top+req_side, left:left+req_side]
            rh, rw = real.shape
            if req_side > 2048:
                model, anchor = lab_anchor(image, gen, alpha == 0, alpha != 0,
                                           radius=max(2, round(24*SIZE/req_side)))
                mw, mh = max(1, round(rw*SIZE/req_side)), max(1, round(rh*SIZE/req_side))
                ml, mt = (SIZE-mw)//2, (SIZE-mh)//2
                scale_x, scale_y = mw/rw, mh/rh
                # Sample *only* the target tile, never expand the model frame
                # to a potentially enormous native square in memory.
                affine = np.float32([[scale_x, 0, ml+(x-left+.5)*scale_x-.5],
                                     [0, scale_y, mt+(y-top+.5)*scale_y-.5]])
                native = cv2.warpAffine(model, affine, (vw, vh),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            else:
                orig = photo[top:top+rh, left:left+rw]
                native = cv2.resize(gen, (req_side, req_side), interpolation=cv2.INTER_LINEAR)[pt:pt+rh, pl:pl+rw]
                native, anchor = lab_anchor(orig, native, (~real).astype(np.uint8), real)
                native = native[y-top:y-top+vh, x-left:x-left+vw]
            _join_tile(candidate, covered, native, x, y)
            records.append(dict(xywh=[x, y, vw, vh], cached=cached, anchor=anchor, alignment=alignment,
                                seconds=round(perf_counter()-start, 4)))
            if local_stats:
                records[-1]["sdxl"] = dict(local_stats)
    finally:
        if local is not None:
            local.close()
    if not np.all(covered[~valid]):
        raise RuntimeError("Incomplete tile coverage")
    full = np.ones(valid.shape, np.uint8)
    unadjusted = candidate
    candidate = _match_border_tone(candidate, prefill, valid)
    out = multiband_blend(candidate, prefill, full, full, ~valid, levels=5)
    _attach_boundary(out, photo, valid)
    _protect_novel_contours(out, unadjusted, photo, valid)
    out[valid] = photo[valid]
    return out, records


def _progressive_outpaint(photo, valid_mask, *, editor, hint, sdxl_options, ring_width, progress, cancelled):
    """Map each native shell to one bounded aspect-preserving SDXL grid.

    Area/max coverage preserves disconnected and sub-pixel targets when scaling
    down; projecting the result back through the *native* ring keeps the camera
    pixels exact. Unlike the old square editor we do not expose an empty black
    canvas, composite resized RGB over a valid pixel, or cache a synthetic pass.
    """
    from .offline_sdxl_outpaint_v2 import run_progressive_ring_outpaint
    from .sdxl_inpainting import SquareDiffusionInpainter

    h, w = valid_mask.shape
    scale = SIZE / max(h, w)
    model_size = tuple(max(8, 8 * round(dim * scale / 8)) for dim in (w, h))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    opts = dict(sdxl_options or {})
    if opts.get("use_lcm", False):
        raise ValueError("Progressive rings use the SDXL inpaint model without LCM")
    opts.update(family="sdxl", local_files_only=True, cpu_offload=True, variant="fp16",
                vae_tiling=True, vae_slicing=True, negative_prompt=RING_NEGATIVE)
    opts.setdefault("strength", .95)
    if not isinstance(opts["strength"], (int, float)) or not .90 <= opts["strength"] <= .98:
        raise ValueError("Progressive rings require strength in [0.90, 0.98]")
    local = None if editor is not None else SquareDiffusionInpainter(opts)
    seed = int(opts.get("seed", 2026))
    prompt = (hint.strip() + ". " if hint.strip() else "") + RING_PROMPT
    passes = []

    def infer(canvas, ring, index):
        _check_cancel(cancelled)
        if progress:
            progress(f"全景渐进补边 · 第 {index+1} 环", 75)
        frame = cv2.resize(canvas, model_size, interpolation=interpolation)
        # Float area support: even a single true sample in a reduced pixel
        # remains nonzero; uint8 interpolation could round it away.
        if scale < 1:
            coverage = cv2.resize(ring.astype(np.float32), model_size, interpolation=cv2.INTER_AREA)
        else:
            coverage = cv2.resize(ring.astype(np.uint8), model_size, interpolation=cv2.INTER_NEAREST_EXACT)
        edit = np.uint8(coverage > 0) * 255
        if editor is not None:
            generated = editor(frame, 255 - edit, prompt)
        else:
            generated, diag = local.generate_outpaint_ring(frame, edit, prompt, seed=seed + index,
                                                          progress=progress, cancelled=cancelled)
            passes.append(diag)
        _check_cancel(cancelled)
        if not isinstance(generated, np.ndarray) or generated.shape != frame.shape or generated.dtype != np.uint8:
            raise ValueError("Ring editor must return the supplied uint8 BGR model grid")
        return cv2.resize(generated, (w, h), interpolation=cv2.INTER_LINEAR)

    try:
        out, audit = run_progressive_ring_outpaint(photo, valid_mask, infer, ring_width=ring_width, seed=seed)
    finally:
        if local is not None:
            local.close()
    audit.update(sdxl_passes=passes, model_grid=list(model_size), editor="custom" if editor else "offline_sdxl",
                 model_load_seconds=sum(p.get("model_load_seconds", 0.) for p in passes),
                 peak_vram_mib=max((max(p["peak_vram_mb"], p.get("model_load_peak_mib", 0.))
                                    for p in passes), default=None),
                 peak_reserved_vram_mib=max((max(p["peak_reserved_vram_mb"], p.get("model_load_reserved_peak_mib", 0.))
                                             for p in passes), default=None))
    return out, audit


def outpaint_borders(pano_bgr, valid_mask, mode="fast_local", *, editor=None, checkpoint_dir=None,
                     tile_size=1024, overlap=128, hint="", sdxl_options=None, progress=None, cancelled=None,
                     ring_width=128):
    """Return a full-frame uint8 photograph plus JSON-compatible source-relative audit.

    remaining_black_pixels counts RGB zeroes *only in the supplied void*, not black
    objects in the real photo. Boundary jump is a 4-neighbor mean BGR step (0–255).
    """
    start = perf_counter()
    valid = _valid(valid_mask)
    if (not isinstance(pano_bgr, np.ndarray) or pano_bgr.dtype != np.uint8 or
            pano_bgr.shape != (*valid.shape, 3)):
        raise ValueError("Expected uint8 BGR panorama matching valid_mask")
    count = int(valid.sum())
    if not count:
        raise ValueError("No real photo context in valid_mask")
    if mode not in ("fast_local", "local_sdxl", "local_sdxl_v2", "cloud_gpt26"):
        raise ValueError("Unknown outpainting mode")
    if mode in ("local_sdxl", "local_sdxl_v2") and (sdxl_options or {}).get("preset", "baseline") != "baseline":
        raise ValueError("Advanced seam presets require a seam repair mask, not an outpaint void")
    if type(tile_size) is not int or not 2 <= tile_size <= 4096 or type(overlap) is not int or not 0 <= overlap < tile_size:
        raise ValueError("Require tile_size in [2,4096] and 0 <= overlap < tile_size")
    _check_cancel(cancelled)
    if mode in ("local_sdxl", "local_sdxl_v2") and editor is None and not valid.all():
        from .local_gpu_runtime import external_requested
        if external_requested():
            from .local_gpu_runtime import run_external
            return run_external("outpaint", {"base": pano_bgr, "mask": valid_mask}, dict(
                tile_size=tile_size, overlap=overlap, sdxl_options=sdxl_options, hint=hint,
                checkpoint_dir=str(checkpoint_dir) if checkpoint_dir else None,
                **({"mode": mode, "ring_width": ring_width} if mode == "local_sdxl_v2" else {}),
            ), progress=progress, cancelled=cancelled)
    rect = largest_inscribed_rectangle(valid_mask)
    records = []
    if mode == "local_sdxl_v2":
        if checkpoint_dir is not None:
            raise ValueError("Progressive ring outpainting does not support the legacy square tile cache")
        out, ring_audit = _progressive_outpaint(pano_bgr, valid_mask, editor=editor, hint=hint,
                                                sdxl_options=sdxl_options, ring_width=ring_width,
                                                progress=progress, cancelled=cancelled)
        ring_audit.update(mode=mode, crop_xywh=list(rect), valid_pixels=count,
                          width=valid.shape[1], height=valid.shape[0],
                          traditional_crop_loss_pct=100*(count-rect[2]*rect[3])/count,
                          outpainted_area_pct=100*(valid.size-count)/valid.size,
                          elapsed_seconds=round(perf_counter()-start, 4), tiles=[])
        return out, ring_audit
    elif valid.all():
        out = pano_bgr.copy()
    else:
        out = _extension(pano_bgr, valid)
        if mode != "fast_local":
            out, records = _tiles(pano_bgr, valid, out, dict(editor=editor, mode=mode, cancelled=cancelled,
                progress=progress, hint=hint, sdxl_options=sdxl_options, tile_size=tile_size,
                overlap=overlap, checkpoint_dir=checkpoint_dir))
        # Fill isolated, fully black output pixels from their photometric neighbors.
        # Do not manufacture near-black sentinel values or touch legitimate black subjects.
        zeros = (~valid) & ~np.any(out, axis=2)
        if zeros.any() and np.any(out):
            repaired = cv2.inpaint(out, zeros.astype(np.uint8), 3, cv2.INPAINT_TELEA)
            out[zeros] = repaired[zeros]
            # Telea can round a deep-shadow estimate back to pure black. Copy a
            # nearby actual colour vector rather than adding a fake 1-DN floor.
            # Only label the donor shell, not every pixel of a large panorama.
            nonblack = np.any(out, axis=2)
            remain = zeros & ~nonblack
            if remain.any() and nonblack.any():
                shell = nonblack & ~cv2.erode(nonblack.astype(np.uint8), np.ones((3,3), np.uint8)).astype(bool)
                _, labels = cv2.distanceTransformWithLabels((~shell).astype(np.uint8), cv2.DIST_L2, 5,
                                                            labelType=cv2.DIST_LABEL_PIXEL)
                colors = np.empty((int(labels.max())+1,3), np.uint8)
                colors[labels[shell]] = out[shell]
                out[remain] = colors[labels[remain]]
    core = cv2.erode(valid.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
    changed = np.any(out != pano_bgr, axis=2)
    return out, dict(mode=mode, crop_xywh=list(rect), valid_pixels=count, width=valid.shape[1],
        height=valid.shape[0], traditional_crop_loss_pct=100*(count-rect[2]*rect[3])/count,
        outpainted_area_pct=100*(valid.size-count)/valid.size,
        remaining_black_pixels=int(np.count_nonzero(~valid & ~np.any(out, axis=2))),
        core_valid_changed_pixels=int(np.count_nonzero(core & changed)),
        valid_changed_pixels=int(np.count_nonzero(valid & changed)),
        boundary_jump=boundary_jump(out, valid) if not valid.all() else 0.,
        elapsed_seconds=round(perf_counter()-start, 4), tiles=records)
