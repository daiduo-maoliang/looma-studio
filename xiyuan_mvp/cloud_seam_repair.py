"""Single-window, mask-locked cloud seam repair. Arrays are native uint8 BGR.

The editor receives only the square base crop and its separate PNG alpha plane.
Coordinates in metrics are pixel-edge xyxy (exclusive right and bottom).
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .multiband import multiband_blend
from .seam_attachment import attach_endpoints, match_context_sharpness, match_flank_detail


SIZE = 1024
MODEL = "gpt-image-2.6-sunburst"
PROMPT = (
    "Retouch this stitched photograph in place. Only transparent pixels of the separate "
    "mask may be redrawn. Seamlessly continue real physical texture, architectural lines, "
    "lighting and color temperature from BOTH sides of the narrow break. Connect each "
    "broken edge to its actual continuation with one coherent contour and its original "
    "perspective, thickness and fine detail. Preserve the exact geometry, colors and "
    "positions of all unmasked content. No new objects, global relighting or change to "
    "overall brightness, composition, crop, perspective or scale. Return one opaque "
    "1024x1024 photograph with identical framing."
)


def _photo(im, shape=None):
    if (not isinstance(im, np.ndarray) or im.dtype != np.uint8 or im.ndim != 3 or
            im.shape[2] != 3 or not im.size or (shape is not None and im.shape != shape)):
        raise ValueError("Expected nonempty uint8 BGR photo on the requested grid.")


def _hard(mask, shape):
    if mask.shape != shape or mask.dtype not in (np.bool_, np.uint8):
        raise ValueError("Expected a bool/binary uint8 seam mask matching the photo.")
    values = np.unique(mask)
    if not (np.isin(values, [0, 1]).all() or np.isin(values, [0, 255]).all()):
        raise ValueError("Hard mask must be binary.")
    return (mask != 0).astype(np.uint8)


def project_edit(photo, alpha, prompt, *, response_info=None):
    """Send exactly one edit using the project profile; never persist transport metadata."""
    from gpt_fusion_mvp.core import PROJECT_SOURCE
    from gpt_fusion_mvp.local_provider import PROFILE_ID
    from gpt_fusion_mvp.project_image_api import post_edit, post_studio_edit
    from .engine_settings import provider_for_edit

    _photo(photo, (SIZE, SIZE, 3))
    if (alpha.shape != photo.shape[:2] or alpha.dtype != np.uint8 or
            not np.array_equal(np.unique(alpha), [0, 255])):
        raise ValueError("A separate binary PNG alpha plane is required.")
    p = provider_for_edit()
    studio = p.id == "looma-local" and p.source == "Looma Studio"
    if not studio and (p.id != PROFILE_ID or p.source != PROJECT_SOURCE):
        raise ValueError("需要可信的本机图像引擎配置。")
    files = []
    for name, image in (("image[]", photo), ("mask", np.dstack([np.full_like(photo, 255), alpha]))):
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Could not encode image input.")
        files.append((name, ("base.png" if name == "image[]" else "mask.png", encoded.tobytes(), "image/png")))
    model = getattr(p, "image_model", MODEL)
    form = dict(model=model, quality="high", size="1024x1024", n="1", response_format="b64_json", prompt=prompt)
    if studio and (model.startswith("gpt-image-1") or p.base_url == "https://api.openai.com/v1"):
        form.pop("response_format")  # GPT Image returns inline image bytes by default.
    raw, status, payload, item = post_studio_edit(p, files, form) if studio else post_edit(p, files, form, preflight=True)
    if response_info is not None:
        echoed = item.get("model", payload.get("model"))
        response_info.update(http_status=int(status), requested_model=model,
                             response_model_matches=None if echoed is None else echoed == model)
    with Image.open(BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as im:
        if im.size != (SIZE, SIZE) or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Unexpected returned dimensions/frame count.")
        rgba = im.convert("RGBA")
        if rgba.getchannel("A").getextrema() != (255, 255):
            raise ValueError("Expected opaque returned photograph.")
        return cv2.cvtColor(np.asarray(rgba), cv2.COLOR_RGBA2BGR)


@dataclass(frozen=True)
class Square:
    x: int
    y: int
    side: int
    w: int
    h: int

    @property
    def valid(self):
        return max(0, self.x), max(0, self.y), min(self.w, self.x+self.side), min(self.h, self.y+self.side)

    @property
    def pad(self):
        x, y, r, b = self.valid
        return x-self.x, y-self.y, self.x+self.side-r, self.y+self.side-b

    def cut(self, im, *, reflect=False):
        x, y, r, b = self.valid
        l, t, pr, pb = self.pad
        return cv2.copyMakeBorder(im[y:b, x:r], t, pb, l, pr,
                                  cv2.BORDER_REFLECT_101 if reflect else cv2.BORDER_CONSTANT, value=0)

    def interior(self, im):
        l, t, pr, pb = self.pad
        return im[t:self.side-pb, l:self.side-pr]

    def describe(self):
        return dict(xyxy=[self.x, self.y, self.x+self.side, self.y+self.side], side=self.side,
                    valid_xyxy=list(self.valid), pad_ltrb=list(self.pad))


def square_window(hard):
    """Center a square on the seam bbox; never truncate wide/tall masks to fit a preset."""
    x, y, w, h = cv2.boundingRect(hard)
    if not w:
        raise ValueError("Empty seam.")
    span = max(w, h)
    needed = span + 2 * max(64, (span+5)//6)
    side = next((s for s in (512, 768, 1024) if s >= needed), ((needed+63)//64)*64)
    if side > 4096:
        raise ValueError("Local edit too large for one window; select a smaller breakpoint ROI.")
    return Square(x-(side-w)//2, y-(side-h)//2, side, hard.shape[1], hard.shape[0])


def lab_anchor(base, candidate, hard, valid, radius=24):
    """Affine adjustment in signed float Lab using paired real context, not reflected padding."""
    outer = cv2.distanceTransform((hard == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (outer > 0) & (outer <= radius) & (valid != 0)
    if not ring.any():
        raise ValueError("No real protected context available for color anchoring.")
    if np.array_equal(base, candidate):
        return candidate.copy(), dict(ring_pixels=int(ring.sum()), radius_px=radius, gain=[1.]*3,
                                      mean_delta_lab=[0.]*3)
    to_lab = lambda a: cv2.cvtColor(a.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    ref, gen = to_lab(base[ring, None, :])[:, 0], to_lab(candidate)
    ctx = gen[ring]
    mu_g, mu_b = ctx.mean(0, dtype=np.float64), ref.mean(0, dtype=np.float64)
    # A noise floor prevents amplification of channel noise in nearly flat sky/walls.
    gain = np.clip((ref.std(0, dtype=np.float64)+2)/(ctx.std(0, dtype=np.float64)+2), .85, 1.18)
    gen -= mu_g.astype(np.float32)
    gen *= gain.astype(np.float32)
    gen += mu_b.astype(np.float32)
    corrected = np.rint(255 * cv2.cvtColor(gen, cv2.COLOR_LAB2BGR)).clip(0, 255).astype(np.uint8)
    return corrected, dict(ring_pixels=int(ring.sum()), radius_px=radius, gain=gain.tolist(),
                           mean_delta_lab=(mu_b-mu_g).tolist())


def local_color_guard(base, candidate, hard, radius=24):
    """Reject colors unsupported anywhere near the seam, without moving edges.

    A model can preserve the entire outside ring but tint *only* the hole.
    Apply a local extrema envelope, independently in Lab, not a per-pixel
    match to the (broken) base geometry. A moved mortar line can still use
    the colors of any neighboring brick/mortar, not just the original pixel.
    """
    if np.array_equal(base, candidate):
        return candidate, 0
    orig = cv2.cvtColor(base.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    lab = cv2.cvtColor(candidate.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2*radius+1, 2*radius+1))
    # Allow moderate native intensity/detail variation and smaller chroma variation.
    slack = np.array([3., 2., 2.], np.float32)
    lo = cv2.erode(orig, kernel)-slack
    hi = cv2.dilate(orig, kernel)+slack
    safe = np.clip(lab, lo, hi)
    from .seam_flatfield import neutral_flatfield_lab
    safe = neutral_flatfield_lab(orig, safe, hard)
    changed = (hard != 0) & np.any(np.abs(safe-lab) > 0.01, axis=2)
    if not changed.any():
        return candidate, 0
    result = candidate.copy()
    pixels = cv2.cvtColor(safe[changed,None,:], cv2.COLOR_LAB2BGR)[:,0]
    result[changed] = np.rint(pixels*255).clip(0,255).astype(np.uint8)
    return result, int(changed.sum())


def boundary_jump(photo, mask):
    """Mean absolute per-channel step across 4-neighbor hard-mask boundary (pixel levels)."""
    total, edges = 0, 0
    for axis in (0, 1):
        a = np.swapaxes(photo, 0, axis)
        m = np.swapaxes(mask, 0, axis)
        crosses = m[:-1] != m[1:]
        d = np.abs(a[:-1][crosses].astype(np.int16) - a[1:][crosses])
        edges += len(d)
        total += int(d.sum())
    if not edges:
        raise ValueError("No editable/protected boundary.")
    return float(total / (3 * edges))


def repair_seam(base, seam_hard, seam_soft=None, *, hint="", editor=None, precropped=False):
    """Return a BGR result and JSON-compatible diagnostics. Images never include truth data.

    Native hard mask: nonzero editable. Soft mask: uint8 [0,255] fixed blend weights,
    or an 8-pixel inward ramp when omitted. API alpha: 0 editable, 255 protected.
    precropped=True means the caller has already frozen the complete native square.
    It must not be centered/cropped a second time (e.g. real-scene benchmarks).
    """
    _photo(base)
    hard = _hard(seam_hard, base.shape[:2])
    if precropped:
        h, w = hard.shape
        if w != h or not 0 < w <= 4096:
            raise ValueError("Expected a complete native square for a precropped edit.")
        win = Square(0, 0, w, w, h)
    else:
        win = square_window(hard)
    hcut = win.cut(hard)
    src = win.cut(base, reflect=True)
    valid = np.zeros_like(hcut)
    win.interior(valid)[:] = 1
    if not ((hcut == 0) & (valid != 0)).any():
        raise ValueError("Local edit must include real protected context.")
    if seam_soft is None:
        dist = cv2.distanceTransform(hcut, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        weight = np.rint(np.minimum(1, dist/8) * 255).astype(np.uint8)
    else:
        if seam_soft.dtype != np.uint8 or seam_soft.shape != hard.shape:
            raise ValueError("Soft mask must be uint8 on the native grid.")
        weight = win.cut(seam_soft)
    if not np.any(weight & (hcut * 255)):
        raise ValueError("No positive weights inside the seam.")
    size = (SIZE, SIZE)
    image = cv2.resize(src, size, interpolation=cv2.INTER_LANCZOS4)
    alpha = cv2.resize((1-hcut)*255, size, interpolation=cv2.INTER_NEAREST_EXACT)
    if not np.array_equal(np.unique(alpha), [0, 255]):
        raise ValueError("Edit vanished at request resolution.")
    t = perf_counter()
    edited = (editor or project_edit)(image, alpha, PROMPT + (" Scene detail: "+hint if hint else ""))
    elapsed = perf_counter() - t
    _photo(edited, (SIZE, SIZE, 3))
    native = cv2.resize(edited, (win.side, win.side), interpolation=cv2.INTER_LANCZOS4)
    native, geometry = attach_endpoints(src, native, hcut, valid)
    native, sharpness = match_context_sharpness(src, native, hcut, valid)
    anchor, stats = lab_anchor(src, native, hcut, valid)
    anchor, sharpness["flank_bands"] = match_flank_detail(src, anchor, hcut, valid)
    anchor, stats["local_envelope_pixels"] = local_color_guard(src, anchor, hcut)
    full = np.ones_like(hcut)
    blended = multiband_blend(anchor, src, full, full, hcut, levels=5)
    w = weight.astype(np.float32)[..., None] / 255
    merged = np.clip(np.rint(src + w * (blended.astype(np.float32)-src)), 0, 255).astype(np.uint8)
    # Hard mask defines the edit; the soft mask is only a weight and can never expand the edit.
    merged[(weight == 0) | (hcut == 0)] = src[(weight == 0) | (hcut == 0)]
    x, y, r, b = win.valid
    out = base.copy()
    out[y:b, x:r] = win.interior(merged)
    protect = hard == 0
    if seam_soft is not None:
        protect |= seam_soft == 0
    out[protect] = base[protect]
    changed = np.any(out[y:b, x:r] != base[y:b, x:r], axis=2)
    return out, dict(window=win.describe(), api_elapsed_s=round(elapsed, 3), api_size=[SIZE, SIZE],
                     anchor=stats, geometry=geometry, sharpness=sharpness, protected_changed_pixels=int(np.count_nonzero(changed & protect[y:b, x:r])),
                     editable_changed_pixels=int(np.count_nonzero(changed)),
                     boundary_before=boundary_jump(base[y:b,x:r], hard[y:b,x:r]),
                     boundary_after=boundary_jump(out[y:b,x:r], hard[y:b,x:r]),
                     boundary_metric="Mean absolute BGR step across 4-neighbor hard-mask edges, 0-255")
