"""Export a panorama as an offline, standalone WebGL/Canvas viewer."""
from __future__ import annotations

import base64
import html
from importlib.resources import files
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any, Mapping

import cv2
import numpy as np
from PIL import Image


def build_spherical_viewer_html(
    equirect_bgr: np.ndarray,
    title: str = "Looma Studio · 织幕 — 球面全景",
    metadata: Mapping[str, Any] | None = None,
    *, flat_only: bool = False,
) -> str:
    """Embed BGR pixels as a quality-96, 4:4:4 JPEG (no source EXIF or paths).

    The caller supplies a full-sphere equirectangular grid; missing coverage
    must already be marked in the image. Only explicitly supplied JSON metadata
    is embedded; it is treated as untrusted *text*, not executable markup.
    flat_only displays a planar image without joining its left and right edges.
    """
    if (not isinstance(equirect_bgr, np.ndarray) or equirect_bgr.ndim != 3
            or equirect_bgr.shape[2] != 3 or equirect_bgr.dtype != np.uint8
            or min(equirect_bgr.shape[:2]) < 2):
        raise ValueError("Viewer requires a nonempty uint8 H×W×3 BGR panorama")
    # Keep full chroma resolution for fine architectural or vegetation detail.
    # Pillow exposes subsampling on all supported project versions.
    encoded = BytesIO()
    Image.fromarray(cv2.cvtColor(equirect_bgr, cv2.COLOR_BGR2RGB)).save(
        encoded, format="JPEG", quality=96, subsampling=0)
    template = files("xiyuan_mvp").joinpath("spherical_viewer.html").read_text(encoding="utf-8")
    values = {
        "TITLE": html.escape(str(title)),
        "KIND": "flat" if flat_only else "sphere",
        "IMAGE": "data:image/jpeg;base64," + base64.b64encode(encoded.getbuffer()).decode("ascii"),
        "METADATA": html.escape(json.dumps(dict(metadata or {}), ensure_ascii=False,
                                           indent=2, allow_nan=False)),
    }
    # One substitution pass: marker-looking or script-looking strings in metadata
    # are never reinterpreted. Raw data URI bytes are only inserted into img.src.
    return re.sub(r"@@(TITLE|IMAGE|METADATA|KIND)@@", lambda m: values[m[1]], template)


def export_spherical_viewer_html(
    equirect_bgr: np.ndarray, output_html: str | Path, title: str = "Looma Studio · 织幕 — 球面全景",
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write the same offline viewer served by Web Studio to a standalone file."""
    document = build_spherical_viewer_html(equirect_bgr, title, metadata)
    path = Path(output_html)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Stable file digest across Windows, POSIX and Git's LF checkout.
    path.write_text(document, encoding="utf-8", newline="\n")
    return path
