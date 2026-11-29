"""Bounded, offline adapters for studio jobs; independent of HTTP and session state."""
from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from . import web_demos
from .config import load_config
from .errors import StitchError
from .mosaic_2d import stitch_mosaic_2d
from .multi_stitch import stitch_many
from .pano_quality_audit import audit_panorama
from .pano_quality_report import build_audit_card, build_audit_report_html, build_hotspot_preview
from .pano_viewer_export import build_spherical_viewer_html
from .project_io import MAX_IMAGE_BYTES, checked_size, decode_image, png_bytes
from .spherical_pano import stitch_spherical_360
from .video_panorama import DecodeBudget, stitch_video_panorama
from .web_codec import decode_b64, encode_b64


MAX_TOTAL_PIXELS = 16_000_000
MAX_CANVAS_PIXELS = 4_000_000
MAX_VIDEO_BYTES = 32 << 20
VIDEO_BUDGET = DecodeBudget(frame_pixels=2_100_000, frames=1200, total_pixels=400_000_000)
_LOCAL_OPTIONS = {
    "multi_stitch": {"max_canvas_side": 8192, "max_canvas_pixels": MAX_CANVAS_PIXELS,
                     "max_warp_pixels": MAX_TOTAL_PIXELS},
    "registration": {"method": "sift", "max_feature_size": 1000},
    "outpainting": {"mode": "off"},
    "perf_engine": {"tiled_multiband": True},
}


@dataclass
class WorkflowResult:
    image: np.ndarray | None
    response: dict
    viewer: bytes | None = None
    certificate: bytes | None = None


def _validate_source(payload, field, *, options=()):
    if type(payload) is not dict or payload.keys() - {field, "use_demo", *options}:
        raise ValueError("Unexpected request fields")
    demo = payload.get("use_demo", False)
    if type(demo) is not bool or demo == (field in payload):
        raise ValueError("Choose exactly one input source")
    return demo


def _photos(encoded, lo, hi):
    if not isinstance(encoded, list) or not lo <= len(encoded) <= hi:
        raise ValueError("Incorrect number of source images")
    # Inspect *all* claimed dimensions before inflating the first raster.
    originals, pixels = [], 0
    for item in encoded:
        raw = decode_b64(item, MAX_IMAGE_BYTES)
        try:
            with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as image:
                w, h = checked_size(image.size)
                if min(w, h) < 16:
                    raise ValueError("Input too small")
        except (OSError, Image.DecompressionBombError) as err:
            raise ValueError("Invalid image header") from err
        pixels += w*h
        if pixels > MAX_TOTAL_PIXELS:
            raise ValueError("Combined raster budget exceeded")
        originals.append(raw)
    return [decode_image(raw) for raw in originals]


def _exposure_residual(images, edges):
    """Median absolute luma difference at verified homologous landmarks (digital numbers)."""
    luma = [cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 1.3) for im in images]
    def sample(idx, points):
        x, y = np.rint(points).astype(int).T
        h, w = luma[idx].shape
        return luma[idx][y.clip(0, h-1), x.clip(0, w-1)].astype(np.int16)
    errors = [np.abs(sample(e.i, e.points_i)-sample(e.j, e.points_j)) for e in edges]
    return float(np.median(np.concatenate(errors))) if errors else None


def _auto_pro(payload):
    # Independent delivery, not a replayable H/APAP brush project. Keep
    # immutable artifacts separate so a diagnostic run never replaces edits.
    from .smart_auto_pro import diagnose_and_stitch_auto_pro
    from .interactive_seam import MAX_PIXELS, MAX_SIDE
    if set(payload) != {"images_b64"}:
        raise ValueError("Expected exactly two source photos")
    left, right = _photos(payload["images_b64"], 2, 2)
    delivery = diagnose_and_stitch_auto_pro(left, right, allow_cloud_ai=False,
                                            canvas_limits=(MAX_PIXELS, MAX_SIDE))
    return WorkflowResult(delivery.final_image, {"auto_pro": delivery.to_report()})


def _multi(payload):
    demo = _validate_source(payload, "images_b64", options=("mode",))
    mode = payload.get("mode", "panorama")
    if mode not in ("panorama", "spherical_360"):
        raise ValueError("Unknown panorama mode")
    spherical = mode == "spherical_360"
    images = web_demos.demo_views(spherical) if demo else _photos(payload["images_b64"], 3, 12)
    metrics = dict(image_count=len(images), loop_error_deg=None)
    if not spherical:
        result = stitch_many(images, load_config(overrides=_LOCAL_OPTIONS), max_sources=12)
        metrics.update(exposure_residual_dn=float(result.metrics["exposure_dn_after"]),
                       projection=result.metrics["sequence_projection"])
        viewer = build_spherical_viewer_html(result.final_image, "宽幅全景", {
            "输入视点": len(images), "投影": metrics["projection"], "查看方式": "平面平移与缩放，不伪作 360°",
        }, flat_only=True)
        return WorkflowResult(result.final_image, dict(mode=mode, metrics=metrics), viewer=viewer.encode("utf-8"))
    result = stitch_spherical_360(images, width=1536, planet_size=768, levels=4)
    diagnostics = result.metrics
    metrics.update(loop_error_deg=diagnostics["after"]["loop_error_deg"],
                   reprojection_rmse_px=diagnostics["after"]["reprojection_rmse_px"],
                   coverage_fraction=diagnostics["coverage_fraction"],
                   equator_coverage_deg=diagnostics["equator_coverage_deg"],
                   exposure_residual_dn=_exposure_residual(images, result.edges),
                   projection="equirectangular")
    viewer = build_spherical_viewer_html(result.equirectangular, "球面环视", {
        "输入视点": len(images), "球面覆盖率": f"{metrics['coverage_fraction']:.1%}",
        "赤道覆盖": f"{metrics['equator_coverage_deg']:.1f}°", "未观测区域": "黑色保留，不补画",
    }).encode("utf-8")
    return WorkflowResult(result.equirectangular,
                          dict(mode=mode, metrics=metrics, planet_b64=encode_b64(png_bytes(result.tiny_planet))),
                          viewer=viewer)


def _mosaic(payload):
    demo = _validate_source(payload, "images_b64")
    images = web_demos.demo_mosaic() if demo else _photos(payload["images_b64"], 4, 9)
    result = stitch_mosaic_2d(images, max_canvas_pixels=MAX_CANVAS_PIXELS)
    edges = [{k: e[k] for k in ("i", "j", "inliers")} for e in result.tile_graph["edges"]]
    return WorkflowResult(result.mosaic_bgr, {
        "edges": edges, "metrics": dict(image_count=len(images), edge_count=len(edges),
            cycle_count=result.metrics["cycle_rank"], junction_rmse_px=result.metrics["global_junction_rmse_px"]),
    })


def _validate_mp4(raw):
    """Only a self-contained ISO BMFF movie; no external data references or playlists.

    Walk box headers only (including 64-bit sizes). Never scan inside compressed
    samples for magic substrings or trust uploaded filenames/extensions.
    """
    boxes = 0
    def entries(start, stop):
        nonlocal boxes
        while start < stop:
            boxes += 1
            if boxes > 4096 or stop-start < 8:
                raise ValueError("Invalid MP4 boxes")
            size, tag = int.from_bytes(raw[start:start+4], "big"), raw[start+4:start+8]
            header = 8
            if size == 1:
                size, header = int.from_bytes(raw[start+8:start+16], "big"), 16
            elif size == 0:
                size = stop-start
            if size < header or size > stop-start:
                raise ValueError("Invalid MP4 bounds")
            yield tag, start+header, start+size
            start += size
    def children(region, tag):
        return [(a, b) for kind, a, b in entries(*region) if kind == tag]
    def only(region, tag):
        matches = children(region, tag)
        if len(matches) != 1:
            raise ValueError("Missing or duplicate MP4 track table")
        return matches[0]
    def table(region, tag):
        a, b = only(region, tag)
        if b-a < 8:
            raise ValueError("Invalid MP4 table header")
        rows = list(entries(a+8, b))
        if not rows or len(rows) != int.from_bytes(raw[a+4:a+8], "big"):
            raise ValueError("Invalid MP4 table count")
        return rows
    if raw[4:8] != b"ftyp":
        raise ValueError("Expected an MP4 file")
    headers = list(entries(0, len(raw)))
    if not any(t == b"mdat" and hi > lo for t, lo, hi in headers):
        raise ValueError("Missing movie samples")
    movies = [(lo, hi) for t, lo, hi in headers if t == b"moov"]
    if len(movies) != 1:
        raise ValueError("Expected one movie")
    tracks = children(movies[0], b"trak")
    if not 1 <= len(tracks) <= 8 or children(movies[0], b"rmra"):
        raise ValueError("Expected a bounded, self-contained movie")
    found_video = False
    for track in tracks:
        media = only(track, b"mdia")
        a, b = only(media, b"hdlr")
        if b-a < 12:
            raise ValueError("Invalid MP4 handler")
        video = raw[a+8:a+12] == b"vide"
        found_video |= video
        info = only(media, b"minf")
        refs = table(only(info, b"dinf"), b"dref")
        for t, lo, hi in refs:
            if t != b"url " or hi-lo != 4 or raw[lo:hi] != b"\x00\x00\x00\x01":
                raise ValueError("External MP4 references are unsupported")
        stbl = only(info, b"stbl")
        for _, lo, hi in table(stbl, b"stsd"):
            if hi-lo < 8 or not 1 <= int.from_bytes(raw[lo+6:lo+8], "big") <= len(refs):
                raise ValueError("Invalid MP4 sample reference")
            if video:
                # ISO VisualSampleEntry's stored sample width/height; the movie's
                # presentation/track size is NOT a safe limit on the decoded raster.
                if hi-lo < 78:
                    raise ValueError("Invalid MP4 video sample header")
                w = int.from_bytes(raw[lo+24:lo+26], "big")
                h = int.from_bytes(raw[lo+26:lo+28], "big")
                VIDEO_BUDGET.check(w, h, 1)
        if video:
            for lo, hi in children(stbl, b"stsz") + children(stbl, b"stz2"):
                if hi-lo < 12 or int.from_bytes(raw[lo+8:lo+12], "big") > VIDEO_BUDGET.frames:
                    raise ValueError("Video exceeds sample-count limit")
    if not found_video:
        raise ValueError("No MP4 video track")


def _video(payload):
    demo = _validate_source(payload, "video_b64")
    def render(source):
        return stitch_video_panorama(source, None, config=_LOCAL_OPTIONS, outpaint_mode="off",
                                     decode_budget=VIDEO_BUDGET)
    if demo:
        result = render(web_demos.demo_sweep())
    else:
        raw = decode_b64(payload["video_b64"], MAX_VIDEO_BYTES)
        _validate_mp4(raw)
        # OpenCV's native codec requires a seekable filename for its two passes.
        # Private directory, constant filename, no user-specified path; cleanup on failure too.
        with TemporaryDirectory(prefix="xiyuan-clip-") as directory:
            path = Path(directory) / "input.mp4"
            path.write_bytes(raw)
            del raw
            result = render(path)
    selected = result.selection
    keyframes = []
    for idx, frame in zip(selected.indices, selected.frames):
        h, w = frame.shape[:2]
        scale = min(1., 256/max(w,h))
        small = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise ValueError("Could not encode thumbnail")
        keyframes.append(dict(index=idx, thumbnail_b64=encode_b64(jpg)))
    return WorkflowResult(result.final_image, dict(keyframes=keyframes, metrics=dict(
        total_frames=selected.diagnostics["frame_count"], rejected_blur_count=selected.diagnostics["rejected_blur_count"],
        keyframe_count=len(keyframes), fps=selected.diagnostics["fps"])))


def _audit(payload, source):
    if set(payload) == {"image_b64"}:
        image = decode_image(decode_b64(payload["image_b64"], MAX_IMAGE_BYTES))
    elif set(payload) == {"session_id"} and source is not None:
        image = source
    else:
        raise ValueError("Expected an image or a completed session")
    report = audit_panorama(image)
    png, jpg = io.BytesIO(), io.BytesIO()
    build_audit_card(image, report).save(png, format="PNG", dpi=(180, 180))
    build_hotspot_preview(image, report).save(jpg, format="JPEG", quality=91)
    card_png = png.getvalue()
    response = {k: report[k] for k in ("scores", "overall_score", "grade", "recommendations",
                                       "defects", "limited_dimensions", "image_size")}
    response.update(card_b64=encode_b64(card_png), hotspot_b64=encode_b64(jpg.getvalue()))
    return WorkflowResult(None, response, certificate=build_audit_report_html(report, card_png).encode("utf-8"))


def run_workflow(route, payload, *, source=None) -> WorkflowResult:
    """Perform one job. Only lookup/commit of immutable output belongs in the HTTP layer."""
    started = perf_counter()
    try:
        if route == "/api/audit":
            result = _audit(payload, source)
        else:
            handler = {"/api/auto-pro": _auto_pro, "/api/multi-stitch": _multi, "/api/mosaic-2d": _mosaic, "/api/video-pano": _video}[route]
            result = handler(payload)
    except (StitchError, np.linalg.LinAlgError) as err:
        # Underlying codec/feature errors may contain local paths. Do not echo them.
        raise ValueError("Inputs did not support a connected panorama") from err
    result.response.setdefault("metrics", {})["elapsed_ms"] = round((perf_counter()-started)*1000, 1)
    return result
