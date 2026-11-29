"""Read/write .looma and legacy .xiyuan projects using their shared v1 format.

No archive member is extracted to disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import os
import stat
import struct
import tempfile
import zipfile
import zlib

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .interactive_seam import UserBrushConstraints

FORMAT_VERSION = 1
MASK_NAMES = ("keep_left", "keep_right", "avoid_seam")
MAX_PIXELS = 4_000_000
MAX_AXIS = 8192
MAX_IMAGE_BYTES = 18 << 20
MAX_ARCHIVE_BYTES = 48 << 20
MAX_MANIFEST_BYTES = 128 << 10
RENDERER = {"seam": "guided_dp_v1", "outpaint": "disabled"}


@dataclass
class XiyuanProject:
    left_bgr: np.ndarray
    right_bgr: np.ndarray
    registration: dict
    constraints: UserBrushConstraints = field(default_factory=UserBrushConstraints)
    parameters: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    preview_bgr: np.ndarray | None = None
    # API uploads preserve exact original PNG/JPEG bytes. Array-only projects
    # use a lossless PNG representation of the original BGR samples instead.
    source_bytes: tuple[bytes, bytes] | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finish: dict = field(default_factory=dict)


def checked_size(size):
    if (not isinstance(size, (list, tuple)) or len(size) != 2 or
            any(type(n) is not int or not 1 <= n <= MAX_AXIS for n in size) or
            size[0] * size[1] > MAX_PIXELS):
        raise ValueError("Image or canvas dimensions exceed limits")
    return tuple(size)


def png_bytes(array):
    ok, data = cv2.imencode(".png", array, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("Cannot encode PNG")
    return data.tobytes()


def decode_image(raw, *, mask=False, size=None):
    """Inspect dimensions/type before decoding; masks are binary black/white PNG."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_IMAGE_BYTES:
        raise ValueError("Invalid image size")
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG",) if mask else ("JPEG", "PNG")) as im:
            dims = checked_size(im.size)
            if size is not None and tuple(size) != dims:
                raise ValueError("Unexpected image dimensions")
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError("Expected a single-frame image")
            if mask:
                # Canvas exports opaque RGBA PNG even for monochrome layers.
                if im.mode in ("1", "L"):
                    arr = np.array(im.convert("L"))
                else:
                    rgba = np.asarray(im.convert("RGBA"))
                    if not (np.all(rgba[:, :, 3] == 255) and
                            np.array_equal(rgba[:, :, 0], rgba[:, :, 1]) and
                            np.array_equal(rgba[:, :, 0], rgba[:, :, 2])):
                        raise ValueError("Masks must be opaque black/white PNGs")
                    arr = rgba[:, :, 0].copy()
                if np.any((arr != 0) & (arr != 255)):
                    raise ValueError("Expected binary mask values")
                return arr
            return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, Image.DecompressionBombError, UnidentifiedImageError, SyntaxError, OverflowError) as exc:
        raise ValueError("Invalid or unsupported image") from exc


def validated_parameters(value):
    if not isinstance(value, dict) or set(value) - {"max_feature_size", "apap", "hdr", "local_flow_align"}:
        raise ValueError("Unsupported registration parameter")
    if any(type(value[k]) is not bool for k in ("apap", "hdr", "local_flow_align") if k in value):
        raise ValueError("Alignment and HDR flags must be boolean")
    n = value.get("max_feature_size", 1200)
    if type(n) is not int or not 128 <= n <= 1600:
        raise ValueError("max_feature_size must be in [128,1600]")
    return dict(value)


def _registration(value):
    if not isinstance(value, dict):
        raise ValueError("Invalid registration")
    dims = checked_size(value.get("canvas_size"))
    for key in ("homography_b_to_a", "canvas_transform"):
        matrix = np.asarray(value.get(key))
        if (matrix.shape != (3, 3) or matrix.dtype.kind not in "fiu" or
                not np.isfinite(matrix).all() or np.max(np.abs(matrix.astype(float))) > 1e8 or
                np.linalg.matrix_rank(matrix) != 3):
            raise ValueError("Invalid registration matrix")
    return dims


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _dict(value):
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def _json(raw):
    def reject(_):
        raise ValueError("Invalid JSON number")

    def unique(pairs):
        result = {}
        for key, val in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = val
        return result

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("Invalid JSON number")
        return value
    return _dict(json.loads(raw.decode("utf-8"), parse_constant=reject,
                            parse_float=finite, object_pairs_hook=unique))


def _manifest_and_files(project):
    w, h = _registration(project.registration)
    params = validated_parameters(project.parameters)
    if not isinstance(project.created_at, str):
        raise ValueError("Invalid creation time")
    datetime.fromisoformat(project.created_at)
    if project.source_bytes is not None and len(project.source_bytes) != 2:
        raise ValueError("Expected exactly two original images")
    manifest = dict(version=FORMAT_VERSION, created_at=project.created_at, parameters=params,
                    renderer=RENDERER, registration=project.registration, images={}, brushes={},
                    metrics=_dict(project.metrics))
    if project.finish:
        from .web_finish import validated_finish
        manifest["finish"] = validated_finish(project.finish)
    files = {}
    for i, (side, array) in enumerate(zip(("left", "right"), (project.left_bgr, project.right_bgr))):
        if not isinstance(array, np.ndarray) or array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Expected uint8 BGR source")
        width, height = checked_size(array.shape[1::-1])
        if project.source_bytes is None:
            raw = png_bytes(array)
        else:
            raw = project.source_bytes[i]
            if not np.array_equal(decode_image(raw), array):
                raise ValueError("Original bytes do not match source pixels")
        ext = "png" if raw.startswith(b"\x89PNG") else "jpg"
        path = f"images/{side}.{ext}"
        files[path] = raw
        manifest["images"][side] = dict(path=path, sha256=_digest(raw), width=width, height=height)
    for name in MASK_NAMES:
        arr = getattr(project.constraints, name + "_mask")
        if arr is None:
            arr = np.zeros((h, w), np.uint8)
        if arr.shape != (h, w) or arr.dtype != np.uint8 or np.any((arr != 0) & (arr != 255)):
            raise ValueError("Invalid brush mask")
        path = f"masks/{name}.png"
        files[path] = png_bytes(arr)
        manifest["brushes"][name] = dict(path=path, pixels=int(np.count_nonzero(arr)), sha256=_digest(files[path]))
    preview = project.preview_bgr
    if preview is None:
        from .interactive_seam import prepare_brush_cache, stitch_with_user_brushes
        cache = prepare_brush_cache(project.left_bgr, project.right_bgr,
                                    registration=project.registration, **params)
        preview = stitch_with_user_brushes(cache, project.constraints).stitched_bgr
    if (not isinstance(preview, np.ndarray) or preview.dtype != np.uint8 or
            preview.ndim != 3 or preview.shape[2] != 3):
        raise ValueError("Invalid preview")
    pw, ph = checked_size(preview.shape[1::-1])
    scale = min(1, 800 / max(ph, pw))
    if scale < 1:
        preview = cv2.resize(preview, (max(1, round(pw*scale)), max(1, round(ph*scale))), interpolation=cv2.INTER_AREA)
    files["preview.png"] = png_bytes(preview)
    files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(files["manifest.json"]) > MAX_MANIFEST_BYTES:
        raise ValueError("Manifest too large")
    # Stored ZIP with no extra data or comments. The writer and reader share
    # the very same limit, including local/central headers and end record.
    if (22 + sum(76 + 2*len(name) + len(raw) for name, raw in files.items()) > MAX_ARCHIVE_BYTES or
            any(len(raw) > MAX_IMAGE_BYTES for raw in files.values())):
        raise ValueError("Project exceeds archive limits")
    return files


def save_xiyuan_project(path, project):
    """Write to a binary stream, or atomically replace a named project."""
    files = _manifest_and_files(project)

    def write(stream):
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, raw in files.items():
                archive.writestr(name, raw)

    if hasattr(path, "write"):
        path.seek(0)
        path.truncate()
        write(path)
        return
    target = Path(path)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".looma-", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        write(tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _load(stream):
    stream.seek(0, 2)
    length = stream.tell()
    if not 22 <= length <= MAX_ARCHIVE_BYTES:
        raise ValueError("Project size exceeds limits")
    # Preflight before ZipFile materializes central-directory entries. V1
    # writers never need ZIP64, multi-disk, comments, or large extra fields.
    stream.seek(-22, 2)
    sig, disk, cd_disk, count, total_count, cd_size, cd_offset, comment = struct.unpack(
        "<4s4H2LH", stream.read(22))
    if (sig != b"PK\x05\x06" or disk or cd_disk or count != 7 or total_count != 7 or
            cd_size > 65536 or cd_offset + cd_size != length - 22 or comment):
        raise ValueError("Invalid or unsupported ZIP directory")
    stream.seek(0)
    with zipfile.ZipFile(stream) as archive:
        entries = archive.infolist()
        if len(entries) != 7:
            raise ValueError("Expected exactly seven archive members")
        named = set()
        total = 0
        allowed = {"manifest.json", "preview.png", *(f"masks/{k}.png" for k in MASK_NAMES),
                   *(f"images/{s}.{e}" for s in ("left", "right") for e in ("jpg", "png"))}
        for entry in entries:
            name = entry.orig_filename
            if (name not in allowed or name in named or entry.flag_bits & 1 or
                    stat.S_ISLNK(entry.external_attr >> 16) or
                    entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                raise ValueError("Unsafe, duplicate or unsupported project member")
            limit = MAX_MANIFEST_BYTES if name == "manifest.json" else MAX_IMAGE_BYTES
            if not 0 < entry.file_size <= limit:
                raise ValueError("Project member too large or empty")
            named.add(name)
            total += entry.file_size
        if total > MAX_ARCHIVE_BYTES:
            raise ValueError("Project expansion exceeds limits")
        m = _json(archive.read("manifest.json"))
        if type(m.get("version")) is not int or m["version"] != FORMAT_VERSION or m.get("renderer") != RENDERER:
            raise ValueError("Unsupported project version or renderer")
        created_at = m["created_at"]
        datetime.fromisoformat(created_at)
        dims = _registration(m["registration"])
        params = validated_parameters(m["parameters"])
        sources, originals, masks = [], [], []
        for side in ("left", "right"):
            meta = m["images"][side]
            path = meta["path"]
            if path not in (f"images/{side}.png", f"images/{side}.jpg"):
                raise ValueError("Unsafe image path")
            raw = archive.read(path)
            signature = b"\x89PNG\r\n\x1a\n" if path.endswith(".png") else b"\xff\xd8"
            if meta["sha256"] != _digest(raw) or not raw.startswith(signature):
                raise ValueError("Source checksum mismatch")
            sources.append(decode_image(raw, size=checked_size([meta["width"], meta["height"]])))
            originals.append(raw)
        for name in MASK_NAMES:
            path = f"masks/{name}.png"
            meta = m["brushes"][name]
            raw = archive.read(path)
            if meta["path"] != path or meta["sha256"] != _digest(raw):
                raise ValueError("Invalid brush record")
            arr = decode_image(raw, mask=True, size=dims)
            if meta["pixels"] != np.count_nonzero(arr):
                raise ValueError("Brush pixel count mismatch")
            masks.append(arr)
        raw_preview = archive.read("preview.png")
        if not raw_preview.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Preview must be PNG")
        preview = decode_image(raw_preview)
        if max(preview.shape[:2]) > 800:
            raise ValueError("Invalid preview size")
        finish = {}
        if "finish" in m:
            from .web_finish import validated_finish
            finish = validated_finish(m["finish"])
        return XiyuanProject(*sources, m["registration"], UserBrushConstraints(*masks),
                             params, _dict(m["metrics"]), preview, tuple(originals), created_at, finish)


def load_xiyuan_project(path):
    """Load embedded images only; paths in the manifest are never opened."""
    try:
        if hasattr(path, "read"):
            return _load(path)
        with open(path, "rb") as stream:
            return _load(stream)
    except (IndexError, KeyError, TypeError, RecursionError, EOFError, OverflowError, zipfile.BadZipFile,
            NotImplementedError, zlib.error, np.linalg.LinAlgError) as exc:
        raise ValueError("Malformed or incomplete panorama project") from exc

# Both file extensions use exactly the same validated archive. Keep the original
# Python names for existing integrations (including serialized class references).
LoomaProject = XiyuanProject
save_looma_project = save_xiyuan_project
load_looma_project = load_xiyuan_project
