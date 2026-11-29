"""Lossless standard-XMP JPEG editing and deterministic, display-referred BGR looks.

GPano uses the Google Photo Sphere schema:
https://developers.google.com/streetview/spherical-metadata
Tagging does not change the projection of a photograph.
"""
from __future__ import annotations

import math
import re
import struct
from numbers import Integral, Real
from pathlib import Path
from typing import BinaryIO
from xml.dom import Node, minidom
from xml.parsers.expat import ExpatError

import cv2
import numpy as np


_XMP = b"http://ns.adobe.com/xap/1.0/\x00"
_EXTENDED_XMP = b"http://ns.adobe.com/xmp/extension/\x00"
_GP = "http://ns.google.com/photos/1.0/panorama/"
_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
# 0xFF00 is a stuffed data byte; restart markers are part of a scan.
_END_SCAN = re.compile(b"\xff[^\xff\x00\xd0-\xd7]")
_GEOM = ("FullPanoWidthPixels", "FullPanoHeightPixels", "CroppedAreaImageWidthPixels",
         "CroppedAreaImageHeightPixels", "CroppedAreaLeftPixels", "CroppedAreaTopPixels")
_BOOLS = {"UsePanoramaViewer", "ExposureLockUsed"}
_INTS = set(_GEOM) | {"SourcePhotosCount", "InitialViewHeadingDegrees",
                      "InitialViewPitchDegrees", "InitialViewRollDegrees"}
_REALS = {"PoseHeadingDegrees", "PosePitchDegrees", "PoseRollDegrees", "InitialHorizontalFOVDegrees",
          "InitialVerticalFOVDegrees", "InitialCameraDolly"}
_STRINGS = {"CaptureSoftware", "StitchingSoftware", "FirstPhotoDate", "LastPhotoDate", "ProjectionType"}
_JPEG_INPUT = str | Path | bytes | bytearray | memoryview


def _jpeg_data(source: _JPEG_INPUT) -> bytes:
    return bytes(source) if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()


def _jpeg_layout(data: bytes):
    """Walk marker boundaries, including all progressive scans, without decoding pixels."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("not a JPEG (missing SOI)")
    pos = insert = 2
    size, packet = None, None
    saw_scan = extended = False
    while pos < len(data):
        start = pos
        if data[pos] != 255:
            raise ValueError("invalid JPEG marker")
        while pos < len(data) and data[pos] == 255:
            pos += 1
        if pos == len(data):
            break
        marker = data[pos]
        pos += 1
        if marker == 0xD9 and size and saw_scan:
            return size, packet, insert, extended
        if marker in (0, 0xD9, 0xD8) or 0xD0 <= marker <= 0xD7:
            raise ValueError("unexpected JPEG marker")
        if marker == 0x01:  # TEM has no length field
            continue
        if pos + 2 > len(data):
            break
        length = int.from_bytes(data[pos:pos + 2], "big")
        end, body = pos + length, pos + 2
        if length < 2 or end > len(data):
            raise ValueError("bad JPEG segment length")
        if marker in _SOF:
            if size or length < 11 or length != 8 + 3 * data[body + 5]:
                raise ValueError("invalid/unsupported JPEG frame")
            h, w = struct.unpack_from(">HH", data, body + 1)
            if not w or not h:
                raise ValueError("empty JPEG frame")
            size = (w, h)
        if marker == 0xE1 and data.startswith(_XMP, body, end):
            if packet is not None:
                raise ValueError("multiple standard XMP packets")
            packet = (start, end, data[body + len(_XMP):end])
        if marker == 0xE1 and data.startswith(_EXTENDED_XMP, body, end):
            extended = True
        if not saw_scan and (marker == 0xE0 or (marker == 0xE1 and data.startswith(b"Exif\0\0", body, end))):
            insert = end  # leave JFIF and Exif in front of XMP
        pos = end
        if marker == 0xDA:
            if size is None or length < 8 or length != 6 + 2 * data[body]:
                raise ValueError("invalid JPEG scan header")
            saw_scan = True
            next_marker = _END_SCAN.search(data, pos)
            if next_marker is None:
                break
            pos = next_marker.start()
    raise ValueError("incomplete JPEG (missing frame, scan or EOI)")


def _document(raw: bytes | None):
    if raw is None:
        raw = (f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="{_RDF}"/>'
               '</x:xmpmeta>').encode()
    # JPEG standard XMP is UTF-8. XMP never needs a DTD or entity declarations.
    try:
        xml = raw.decode("utf-8-sig")
        if "<!DOCTYPE" in xml or "<!ENTITY" in xml or "\0" in xml:
            raise ValueError("DTD/entities/NUL not allowed in XMP")
        doc = minidom.parseString(xml)
    except (ExpatError, UnicodeError) as exc:
        raise ValueError("invalid XMP XML") from exc
    rdf = doc.getElementsByTagNameNS(_RDF, "RDF")
    if len(rdf) != 1:
        raise ValueError("expected one rdf:RDF container")
    return doc, rdf[0]


def _descriptions(rdf):
    return (node for node in rdf.childNodes
            if node.namespaceURI == _RDF and node.localName == "Description")


def _number_or_string(key, value):
    if key in _BOOLS:
        if value in ("True", "true", "1"):
            return True
        if value in ("False", "false", "0"):
            return False
        raise ValueError(f"invalid boolean: {key}")
    if key in _INTS:
        if not re.fullmatch(r"[+-]?[0-9]+(?:\.0+)?", value):
            raise ValueError(f"invalid integer: {key}")
        return int(value.split(".")[0])
    if key in _REALS:
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"invalid real: {key}")
        return x
    return value


def _read_fields(rdf):
    result = {}
    for desc in _descriptions(rdf):
        attrs = list(desc.attributes.values())
        for item in attrs + list(desc.childNodes):
            if item.namespaceURI != _GP:
                continue
            if item.nodeType == Node.ATTRIBUTE_NODE:
                val = item.value
            else:
                if any(n.nodeType == Node.ELEMENT_NODE for n in item.childNodes):
                    raise ValueError("GPano fields must be simple properties")
                val = "".join(n.data for n in item.childNodes
                              if n.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE))
            key = item.localName
            if key in result:
                raise ValueError(f"duplicate GPano property: {key}")
            result[key] = _number_or_string(key, val if key not in _INTS | _REALS | _BOOLS else val.strip())
    return result


def read_gpano_xmp_jpeg(jpeg_path: _JPEG_INPUT) -> dict:
    """Read the standard APP1 XMP properties (native numbers/bools); {} if absent.

    Reads compact RDF attributes and element syntax, independent of namespace prefix.
    Extended XMP is explicitly unsupported rather than returning incomplete metadata.
    """
    _, packet, _, extended = _jpeg_layout(_jpeg_data(jpeg_path))
    if extended:
        raise ValueError("extended XMP is not supported")
    if not packet:
        return {}
    _, rdf = _document(packet[2])
    return _read_fields(rdf)


def _positive_geometry(values, size):
    if any(not isinstance(v, Integral) or isinstance(v, bool) for v in values):
        raise ValueError("GPano pixel geometry must use integers")
    fw, fh, w, h, left, top = map(int, values)
    if min(fw, fh, w, h) <= 0 or min(left, top) < 0:
        raise ValueError("invalid GPano pixel geometry")
    if fw != 2 * fh:
        raise ValueError("full equirectangular sphere must be 2:1; supply its virtual canvas for a crop")
    if (w, h) != size or left + w > fw or top + h > fh:
        raise ValueError("GPano crop must match encoded pixels and fit the full sphere")
    return dict(zip(_GEOM, (fw, fh, w, h, left, top)))


def inject_gpano_xmp_jpeg(
    jpeg_bytes_or_path: _JPEG_INPUT, output_path: str | Path | BinaryIO,
    projection="equirectangular", full_width=None, full_height=None,
    cropped_width=None, cropped_height=None, left=0, top=0, *,
    use_panorama_viewer=True, extra_fields=None,
) -> dict:
    """Set the GPano property set; preserve other RDF metadata and JPEG image bytes.

    Full dimensions default to the actual frame (only correct for a full sphere);
    pass both virtual sphere dimensions for a partial panorama. No heading, capture
    date or other unmeasured property is invented. Pass optional schema properties
    such as StitchingSoftware or PoseHeadingDegrees in extra_fields.
    """
    data = _jpeg_data(jpeg_bytes_or_path)
    (w, h), packet, insert, extended = _jpeg_layout(data)
    if extended:
        raise ValueError("cannot safely update an extended XMP packet")
    if projection != "equirectangular":
        raise ValueError("only equirectangular Photo Spheres are supported")
    values = (w if full_width is None else full_width, h if full_height is None else full_height,
              w if cropped_width is None else cropped_width, h if cropped_height is None else cropped_height,
              left, top)
    fields = _positive_geometry(values, (w, h))
    if not isinstance(use_panorama_viewer, bool):
        raise ValueError("use_panorama_viewer must be boolean")
    fields.update(ProjectionType=projection, UsePanoramaViewer=use_panorama_viewer)
    for key, value in (extra_fields or {}).items():
        if key in fields or key not in _STRINGS | _INTS | _REALS | _BOOLS:
            raise ValueError(f"unexpected or reserved GPano property: {key}")
        if key in _BOOLS and not isinstance(value, bool):
            raise ValueError(f"expected boolean: {key}")
        if key in _STRINGS and not isinstance(value, str):
            raise ValueError(f"expected string: {key}")
        fields[key] = _number_or_string(key, str(value))
    for key, predicate in {
        "PoseHeadingDegrees": lambda x: 0 <= x < 360,
        "PosePitchDegrees": lambda x: -90 <= x <= 90,
        "PoseRollDegrees": lambda x: -180 < x <= 180,
        "SourcePhotosCount": lambda x: x > 0,
    }.items():
        if key in fields and not predicate(fields[key]):
            raise ValueError(f"out of range: {key}")
    doc, rdf = _document(packet[2] if packet else None)
    # Preserve existing prefixes (including QName-valued properties), PIs, and
    # unrelated XMP descriptions. Only properties in the GPano namespace are reset.
    for desc in list(_descriptions(rdf)):
        for attr in list(desc.attributes.values()):
            if attr.namespaceURI == _GP:
                desc.removeAttributeNode(attr)
        for node in list(desc.childNodes):
            if node.namespaceURI == _GP:
                desc.removeChild(node)
    # Reuse our own (now empty) description on reinjection; otherwise append one.
    desc = next((node for node in _descriptions(rdf)
                 if node.getAttribute("xmlns:GPano") == _GP
                 and not node.getAttributeNS(_RDF, "about") and not node.childNodes), None)
    if desc is None:
        desc = doc.createElementNS(_RDF, "rdf:Description")
        desc.setAttribute("xmlns:rdf", _RDF)
        desc.setAttribute("xmlns:GPano", _GP)
        desc.setAttributeNS(_RDF, "rdf:about", "")
        rdf.appendChild(desc)
    for key, val in fields.items():
        desc.setAttributeNS(_GP, "GPano:" + key, str(val))
    xml = b"".join(n.toxml().encode("utf-8") for n in doc.childNodes)
    if len(_XMP) + len(xml) > 65533:
        raise ValueError("standard XMP does not fit in a single JPEG APP1 segment")
    # Includes XML control character/encoding validation before replacing any file.
    _, checked = _document(xml)
    if _read_fields(checked) != fields:
        raise ValueError("GPano serialization did not round-trip")
    seg = b"\xff\xe1" + struct.pack(">H", len(_XMP) + len(xml) + 2) + _XMP + xml
    start, end = packet[:2] if packet else (insert, insert)
    encoded = data[:start] + seg + data[end:]
    if hasattr(output_path, "write"):
        output_path.write(encoded)
    else:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(encoded)
    return fields


def export_photo_sphere(bgr: np.ndarray, path: str | Path, **fields) -> dict:
    """Encode a user-identified, full equirectangular image exactly once."""
    if Path(path).suffix.lower() not in (".jpg", ".jpeg"):
        raise ValueError("Photo Sphere 需要 .jpg 或 .jpeg 文件名。")
    if bgr.shape[1] != 2 * bgr.shape[0]:
        raise ValueError("完整球面需要 2:1 等距柱状图；普通拼接请选 PNG 或 JPEG。")
    ok, encoded = cv2.imencode(".jpg", bgr)
    if not ok:
        raise ValueError("JPEG 编码失败。")
    return inject_gpano_xmp_jpeg(encoded.tobytes(), path, extra_fields=fields)


COLOR_PRESETS = ("natural", "cinematic_teal_orange", "classic_chrome",
                 "architectural_crisp", "monochrome_fine")


def _tone(x, k):
    """Monotone endpoint-preserving cubic shoulder/toe; x in [0,1]."""
    return x + k * x * (1 - x) * (2 * x - 1)


def _grade(source, preset):
    c = source.astype(np.float32) / 255.0
    if preset == "monochrome_fine":
        # Panchromatic filter, display-referred mixing (B, G, R).
        y = _tone(c @ np.array([.11, .59, .30], np.float32), .76)
        out = np.repeat(y[:, :, None], 3, axis=2)
    else:
        lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
        L = lab[..., 0] / 100
        if preset == "cinematic_teal_orange":
            # Opponent-axis split toning; taper at both endpoints to retain ink/white.
            dark = (1 - L)**2 * np.minimum(10 * L, 1)
            light = L**2 * np.minimum(10 * (1 - L), 1)
            lab[..., 1] += 10 * light - 12 * dark
            lab[..., 2] += 22 * light - 14 * dark
            lab[..., 0] = 100 * _tone(L, .52)
        elif preset == "classic_chrome":
            lab[..., 1:] *= .70
            warm = L * L * (1 - L) * 5
            lab[..., 1] += 3 * warm
            lab[..., 2] += 10 * warm
            lab[..., 0] = 100 * _tone(L, .79)
        else:
            # Local luminance contrast at one fixed spatial scale. A bounded
            # blue-selective chroma lift deepens skies without tinting grey stone.
            blur = cv2.GaussianBlur(L, (13, 13), 2.2, borderType=cv2.BORDER_REFLECT_101)
            lab[..., 0] = 100 * np.clip(_tone(L, .32) + .46 * np.clip(L - blur, -.12, .12), 0, 1)
            blue = np.clip((c[..., 0] - c[..., 2]) * 2.5, 0, 1)
            lab[..., 1:] *= (1 + .10 * blue)[..., None]
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)


def apply_color_preset(bgr: np.ndarray, preset_name: str, intensity: float = 1.0) -> np.ndarray:
    """Return a new uint8 BGR image. Intensity interpolates original and full look in code values."""
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError("expected a nonempty uint8 HxWx3 BGR image")
    if preset_name not in COLOR_PRESETS:
        raise ValueError(f"unknown color preset: {preset_name}")
    if not isinstance(intensity, Real) or not 0 <= intensity <= 1:
        raise ValueError("intensity must be in [0, 1]")
    if intensity == 0 or preset_name == "natural":
        return bgr.copy()
    # Strip processing keeps float working buffers bounded on large panoramas.
    # 6-pixel halo exactly covers the 13-tap local-contrast kernel.
    dst = np.empty_like(bgr)
    h, w = bgr.shape[:2]
    rows = max(1, 1_000_000 // w)
    halo = 6 if preset_name == "architectural_crisp" else 0
    for y in range(0, h, rows):
        stop = min(h, y + rows)
        lo, hi = max(0, y - halo), min(h, stop + halo)
        tile = _grade(bgr[lo:hi], preset_name)[y-lo:stop-lo]
        if intensity != 1:
            tile = cv2.addWeighted(bgr[y:stop], 1 - float(intensity), tile, float(intensity), 0)
        dst[y:stop] = tile
    return dst
