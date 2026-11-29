"""Bound decoded sequence memory before allocating even the first source raster."""
from pathlib import Path
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps

from .errors import CancelledError, StitchError
from .image_io import read_image


MAX_SOURCE_PIXELS = 80_000_000
MAX_TOTAL_PIXELS = 240_000_000
MAX_SOURCE_SIDE = 32760
# read_image holds the encoded file in memory during imdecode. A small declared
# raster with a huge trailer must not bypass the raster budget.
MAX_FILE_BYTES = 384 << 20
_FORMATS = ("JPEG", "PNG", "TIFF", "BMP", "WEBP", "JPEG2000", "PPM")


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise CancelledError("已取消多图拼接。")


def _header(path):
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise StitchError(f"全景输入文件超出读取预算：{path.name}")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path, formats=_FORMATS) as photo:
                return photo.size  # Header only. Never call load/convert/transpose here.
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise StitchError(f"全景单张图片尺寸超出预算：{path.name}") from exc
    except (OSError, ValueError) as exc:
        raise StitchError(f"无法读取全景图片头：{path.name}") from exc


def _shape(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise StitchError("全景输入必须是 8 位灰度、BGR 或 BGRA 图像。")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise StitchError("不支持的全景输入通道数。")
    return image.shape[1], image.shape[0]


def validate_sources(items, cancelled=None, *, allow_pair=False, max_sources=8):
    """Return header (width, height) pairs after checking the *entire* sequence."""
    if max_sources not in (8, 12):
        raise ValueError("Invalid source-count limit")
    if not (allow_pair and len(items) == 2) and not 3 <= len(items) <= max_sources:
        raise StitchError(f"多图全景需要 3–{max_sources} 张有重叠的照片。")
    headers, total = [], 0
    for item in items:
        _check_cancel(cancelled)
        w, h = _header(Path(item)) if isinstance(item, (str, Path)) else _shape(item)
        if min(w, h) < 16 or max(w, h) > MAX_SOURCE_SIDE or w * h > MAX_SOURCE_PIXELS:
            raise StitchError(f"全景单张图片尺寸超出预算：{w}×{h}（上限 80 MP，最长边 {MAX_SOURCE_SIDE}）。")
        total += w * h
        if total > MAX_TOTAL_PIXELS:
            raise StitchError("全景输入总像素超出 240 MP 预算；请缩小原图后重试。")
        headers.append((w, h))
    return headers


def read_sources(items, cancelled=None, *, allow_pair=False, max_sources=8):
    items = list(items)
    headers = validate_sources(items, cancelled, allow_pair=allow_pair, max_sources=max_sources)
    sources = []
    for item, size in zip(items, headers):
        _check_cancel(cancelled)
        image = read_image(item) if isinstance(item, (str, Path)) else item
        # OpenCV may rotate EXIF portrait JPEGs. Pixel budget is unchanged.
        actual = _shape(image)
        if actual not in (size, size[::-1]):
            raise StitchError("全景图片尺寸与预检不符，请重新导入。")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        sources.append(image)
    _check_cancel(cancelled)
    return sources


def sequence_preview(path, max_side=1200):
    """Small eager workbench preview after preflight; defer large undraftable images to the worker."""
    with Image.open(path, formats=_FORMATS) as src:
        src.draft("RGB", (max_side, max_side))  # JPEG DCT-scale reduction, before decoding.
        if src.width * src.height > 4_000_000:
            return None
        src.thumbnail((max_side, max_side))
        thumbnail = ImageOps.exif_transpose(src).convert("RGB")
        return cv2.cvtColor(np.asarray(thumbnail), cv2.COLOR_RGB2BGR)
