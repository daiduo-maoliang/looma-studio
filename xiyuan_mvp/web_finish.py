"""Non-destructive pair finishing and in-memory partial Photo Sphere export."""
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np

from .pano_postprocess import COLOR_PRESETS, apply_color_preset, inject_gpano_xmp_jpeg
from .upright_geometry import analyze_vertical_tilt, auto_upright_perspective


def validated_finish(options):
    if not isinstance(options, dict) or options.keys() - {"upright_mode", "color_preset", "intensity"}:
        raise ValueError("Invalid finishing options")
    mode = options.get("upright_mode", "none")
    preset = options.get("color_preset", "natural")
    intensity = options.get("intensity", 1.)
    if (mode not in ("none", "level_only", "auto_full") or preset not in COLOR_PRESETS
            or type(intensity) not in (float, int) or not 0 <= intensity <= 1):
        raise ValueError("Invalid finishing options")
    return dict(upright_mode=mode, color_preset=preset, intensity=float(intensity))


def finish_pair(source, options):
    start = perf_counter()
    mode = options["upright_mode"]
    if mode == "none":
        before = after = analyze_vertical_tilt(source)["vertical_mean_deg"]
        corrected = source
        geometry = dict(applied=False, roll_correction_deg=0., retained_fraction=1., reason="disabled")
    else:
        corrected, report = auto_upright_perspective(source, mode=mode)
        before, after = (report[k]["vertical_mean_deg"] for k in ("before", "after"))
        geometry = {k: report[k] for k in ("applied", "reason", "roll_correction_deg", "retained_fraction")}
    image = apply_color_preset(corrected, options["color_preset"], options["intensity"])
    return image, dict(**options, **geometry, before_deg=before, after_deg=after,
                       elapsed_ms=round((perf_counter()-start)*1000, 2))


def gpano_crop(image):
    """Project the planar canvas onto an actual cropped equirectangular grid.

    A stitched pair has no measured focal length or heading. Use a nominal
    90° horizontal view, centred on the virtual equator. Restrict latitude
    to the rectangle supported at both longitudinal edges; never clone poles
    or declare the photograph to be a full 360° capture.
    """
    h, w = image.shape[:2]
    f = max(1., (w-1) / 2)
    virtual_w = 4 * w
    pixels_per_rad = virtual_w / (2*np.pi)
    max_lat = np.arctan((h-1)*np.cos(np.pi/4) / (2*f))
    rows = max(1, int(2*max_lat*pixels_per_rad))
    # Keep the exported pixel count bounded even on narrow portrait crops.
    rows = min(h, rows)
    left, top = (virtual_w-w)//2, (virtual_w//2-rows)//2
    lon = (np.arange(w, dtype=float)+left+.5-virtual_w/2) / pixels_per_rad
    x = ((w-1)/2 + f*np.tan(lon)).astype(np.float32)
    lat = (np.arange(rows, dtype=float)+top+.5-virtual_w/4) / pixels_per_rad
    y = ((h-1)/2 + f*np.tan(lat[:, None])/np.cos(lon)).astype(np.float32)
    crop = cv2.remap(image, np.broadcast_to(x, y.shape).copy(), y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    ok, raw = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("JPEG encoding failed")
    stream = BytesIO()
    inject_gpano_xmp_jpeg(raw.tobytes(), stream, full_width=virtual_w, full_height=virtual_w//2,
                          left=left, top=top, extra_fields={"StitchingSoftware": "Xiyuan Web Studio",
                                                          "SourcePhotosCount": 2})
    return stream.getvalue()
