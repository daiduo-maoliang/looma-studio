"""Offline video sweep to native-resolution panorama. Frame numbers are zero-based.

    result = stitch_video_panorama("pan.mov", "outputs/pan")
    print(result.selection.indices, result.final_image.shape)

The acquisition mask (on result.stitch_result) distinguishes unobserved border
pixels from real black objects. No AI model is needed for the default path.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable

import cv2
import numpy as np

from ._video_keyframes import DecodeBudget, KeyframeSelection, MemoryClip, extract_panorama_keyframes
from .config import load_config
from .errors import CancelledError, StitchError
from .image_io import write_image
from .multi_stitch import stitch_many
from .run_io import write_json
from .types import StitchResult

__all__ = ["KeyframeSelection", "VideoPanoramaResult", "extract_panorama_keyframes",
           "stitch_video_panorama"]


@dataclass
class VideoPanoramaResult:
    selection: KeyframeSelection
    stitch_result: StitchResult
    report: dict

    @property
    def final_image(self) -> np.ndarray:
        return self.stitch_result.final_image


_BG = (37, 28, 21)
_FG = (239, 235, 225)
_MUTED = (187, 167, 143)
_MINT = (156, 225, 66)
_BLUR = (107, 118, 254)


def _text(canvas, message, at, scale=.57, color=_FG, thickness=1):
    cv2.putText(canvas, message, at, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def _keyframes_strip(selection):
    thumbs = []
    for image in selection.frames:
        h, w = image.shape[:2]
        scale = min(280 / w, 176 / h)
        thumbs.append(cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                                 interpolation=cv2.INTER_AREA))
    tw = max(128, max(im.shape[1] for im in thumbs))
    th = max(im.shape[0] for im in thumbs)
    gap = 8
    out = np.full((th + 68, gap + len(thumbs)*(tw+gap), 3), _BG, np.uint8)
    _text(out, "SELECTED KEYFRAMES", (gap, 23), .54, _MINT)
    for i, (idx, im) in enumerate(zip(selection.indices, thumbs)):
        x = gap + i*(tw+gap) + (tw-im.shape[1])//2
        out[33:33+im.shape[0], x:x+im.shape[1]] = im
        _text(out, f"{i+1:02d}  /  #{idx}", (x, th+55), .55)
    return out


def _selection_chart(d):
    """Render three aligned axes without starting a GUI or importing matplotlib."""
    out = np.full((580, 1240, 3), _BG, np.uint8)
    indices = np.asarray(d["selected_indices"], dtype=int)
    n = d["frame_count"]
    xs = np.rint(np.linspace(87, 1208, n)).astype(np.int32)
    _text(out, "FRAME SELECTION  /  SWEEP TELEMETRY", (24, 37), .81, _FG, 2)
    _text(out, f"{n} decoded    {len(indices)} kept    {d['rejected_blur_count']} blur rejected",
          (26, 69), .58, _MUTED)
    _text(out, "o  selected", (880, 68), .55, _MINT)
    _text(out, "x  blurred", (1045, 68), .55, _BLUR)

    def panel(top, label, values, low, high, fmt, band=None, blur=False):
        h = 84
        def y(v):
            return np.int32(np.rint(top+h-h*(np.asarray(v)-low)/max(1e-9, high-low)))
        _text(out, label, (26, top-13), .57)
        if band is not None:
            cv2.rectangle(out, (xs[0], y(band[1])), (xs[-1], y(band[0])), (72, 67, 30), -1)
        for v in (low, (low+high)*.5, high):
            cv2.line(out, (xs[0], y(v)), (xs[-1], y(v)), (72, 60, 49))
            _text(out, fmt(v), (15, y(v)+5), .43, _MUTED)
        ys = y(values)
        cv2.polylines(out, [np.column_stack((xs, ys))], False, (224, 171, 79), 1, cv2.LINE_AA)
        if blur:
            for i in d["rejected_blur_indices"]:
                cv2.drawMarker(out, (xs[i], ys[i]), _BLUR, cv2.MARKER_TILTED_CROSS, 6, 1)
        for i in indices:
            cv2.circle(out, (xs[i], ys[i]), 4, _MINT, -1, cv2.LINE_AA)

    sharp = np.asarray(d["sharpness_curve"])
    dx = np.asarray(d["displacement_curve"])
    dy = np.asarray(d["displacement_y_curve"])
    panel(118, "SHARPNESS SCORE", sharp, 0, max(1, sharp.max()), lambda v: f"{v:.0f}", blur=True)
    axis, motion = (("HORIZONTAL", dx) if np.ptp(dx) >= np.ptp(dy) else ("VERTICAL", dy))
    panel(263, f"{axis} CAMERA DISPLACEMENT  /  source pixels", motion,
          min(0, motion.min()), max(1, motion.max()), lambda v: f"{v:.0f}")
    panel(410, "OVERLAP WITH PREVIOUS KEYFRAME  /  shaded target interval",
          d["overlap_curve"], 0, 1, lambda v: f"{v:.0%}", band=d["overlap_range"])
    for i in np.linspace(0, n-1, 6, dtype=int):
        _text(out, str(i), (xs[i]-9, 521), .46, _MUTED)
    _text(out, "FRAME INDEX  /  decode order", (87, 554), .48, _MUTED)
    return out


def stitch_video_panorama(video_path: str | Path | MemoryClip, output_dir: str | Path | None, *,
                          target_overlap: float | None = None, reject_blur: bool | None = None,
                          outpaint_mode: str | None = None, config: dict | None = None,
                          straighten: bool | None = None, cloud_confirmed: bool = False,
                          progress: Callable[[str, int], None] | None = None,
                          cancelled: Callable[[], bool] | None = None,
                          on_keyframe: Callable[[int, np.ndarray], None] | None = None,
                          decode_budget: DecodeBudget | None = None,
                          ) -> VideoPanoramaResult:
    """Select native BGR frames, stitch once, and export PNGs plus a JSON receipt.

    'off' crops to supported pixels; 'fast_local' retains the acquisition extent.
    'local_sdxl' and explicitly confirmed 'cloud_gpt26' delegate to the existing
    border editors. Source images are never inferred from or reduced to thumbnails.
    The callable on_keyframe receives (zero-based decode index, native BGR frame).
    Unspecified options use config.video_panorama. With hdr_color_harmony,
    exposure-aware multiband fusion uses the original warped keyframe codes.
    """
    start = perf_counter()
    cfg = load_config(overrides=config)
    defaults = cfg["video_panorama"]
    target_overlap = defaults["target_overlap"] if target_overlap is None else target_overlap
    reject_blur = defaults["reject_blur"] if reject_blur is None else reject_blur
    straighten = defaults["straighten"] if straighten is None else straighten
    outpaint_mode = defaults["outpaint_mode"] if outpaint_mode is None else outpaint_mode
    cfg["multi_stitch"]["straighten"] = straighten
    if outpaint_mode not in ("off", "fast_local", "local_sdxl", "cloud_gpt26"):
        raise ValueError(f"未知去黑边模式：{outpaint_mode}")
    if outpaint_mode == "cloud_gpt26" and not cloud_confirmed:
        raise StitchError("云端去黑边需单次确认（CLI: --allow-cloud）；未发送图片。")
    cfg["outpainting"]["mode"] = outpaint_mode
    last_percent = 0

    def check():
        if cancelled and cancelled():
            raise CancelledError("已取消视频全景。")

    def report(msg, percent):
        nonlocal last_percent
        if progress:
            last_percent = max(last_percent, int(percent))
            progress(msg, last_percent)

    check()
    selected = extract_panorama_keyframes(
        video_path, target_overlap=target_overlap, reject_blur=reject_blur,
        progress=lambda m, p: report(m, .45*p), cancel=cancelled, on_keyframe=on_keyframe,
        decode_budget=decode_budget)
    extraction_seconds = perf_counter()-start
    check()
    stitched = stitch_many(
        selected.frames, cfg, native_video=True, cancelled=cancelled,
        cloud_confirmed=cloud_confirmed, progress=lambda m, p: report(m, 45+.47*p))
    check()
    report("导出原尺寸全景与抽帧诊断", 94)
    names = {"panorama": "panorama.png", "keyframes": "keyframes_strip.png",
             "diagnostics": "keyframe_selection_chart.png"}
    h, w = stitched.final_image.shape[:2]
    receipt = {
        "schema_version": 1, "video": "memory" if isinstance(video_path, MemoryClip) else str(Path(video_path)),
        "panorama_size": [w, h],
        "options": {"target_overlap": target_overlap, "reject_blur": reject_blur,
                    "straighten": straighten, "outpaint_mode": outpaint_mode,
                    "hdr_color_harmony": cfg["hdr_color_harmony"]},
        "selection": selected.diagnostics, "stitch": stitched.metrics,
        "extraction_seconds": extraction_seconds, "artifacts": names if output_dir is not None else {},
    }
    if output_dir is None:
        receipt["total_seconds"] = perf_counter()-start
        return VideoPanoramaResult(selected, stitched, receipt)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Stage inside the requested output directory. Never publish a success receipt
    # for partially encoded PNGs, including when an earlier run used this folder.
    with TemporaryDirectory(prefix=".video-", dir=out) as scratch:
        stage = Path(scratch)
        write_image(stage/names["panorama"], stitched.final_image)
        write_image(stage/names["keyframes"], _keyframes_strip(selected))
        write_image(stage/names["diagnostics"], _selection_chart(selected.diagnostics))
        receipt["total_seconds"] = perf_counter()-start
        write_json(stage/"video_run.json", receipt)
        check()
        (out/"video_run.json").unlink(missing_ok=True)
        for name in (*names.values(), "video_run.json"):
            (stage/name).replace(out/name)
    report("视频全景导出完成", 100)
    return VideoPanoramaResult(selected, stitched, receipt)
