"""Order 23: byte-preserving GPano and display-referred photographic grades (offline)."""
from io import BytesIO
import struct
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image
import pytest

from xiyuan_mvp.pano_postprocess import (
    COLOR_PRESETS, apply_color_preset, inject_gpano_xmp_jpeg, read_gpano_xmp_jpeg,
)


XMP = b"http://ns.adobe.com/xap/1.0/\0"
GP = "http://ns.google.com/photos/1.0/panorama/"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"


@pytest.fixture
def bgr():
    y, x = np.mgrid[:40, :80].astype(np.int32)
    return np.dstack((3*x, 6*y, (x*y) % 249)).astype(np.uint8)


def jpeg(bgr, **save_args):
    stream = BytesIO()
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(stream, "JPEG", **save_args)
    return stream.getvalue()


def segment(marker, payload):
    return bytes([255, marker]) + struct.pack(">H", len(payload) + 2) + payload


def xmp_xml(body):
    return (f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><R:RDF xmlns:R="{RDF}">'
            f'<R:Description R:about="" xmlns:p="{GP}" {body}'
            '</R:RDF></x:xmpmeta>').encode()


def test_partial_sphere_roundtrip_bytes_and_filepath(bgr, tmp_path):
    src = tmp_path / "实拍.jpg"
    src.write_bytes(jpeg(bgr))
    dest = tmp_path / "带元数据.jpg"
    fields = inject_gpano_xmp_jpeg(src, dest, full_width=160, full_height=80, left=34, top=12,
                                  extra_fields={"StitchingSoftware": "曦源 & Studio",
                                                "PoseHeadingDegrees": 359.25, "ExposureLockUsed": False})
    assert fields == read_gpano_xmp_jpeg(dest.read_bytes()) == {
        "StitchingSoftware": "曦源 & Studio", "PoseHeadingDegrees": 359.25,
        "ExposureLockUsed": False, "ProjectionType": "equirectangular", "UsePanoramaViewer": True,
        "FullPanoWidthPixels": 160, "FullPanoHeightPixels": 80, "CroppedAreaImageWidthPixels": 80,
        "CroppedAreaImageHeightPixels": 40, "CroppedAreaLeftPixels": 34, "CroppedAreaTopPixels": 12,
    }


@pytest.mark.parametrize("progressive", [True, False])
def test_lossless_and_preserves_jpeg_segments(bgr, tmp_path, progressive):
    exif = Image.Exif()
    exif[0x010e] = "keep description"
    raw = jpeg(bgr, progressive=progressive, exif=exif)
    # Contains marker-like bytes; never look for markers inside segment payloads.
    app = segment(0xE2, b"ICC_PROFILE\x00\x01\x01" + b"foo\xff\xd9bar") + segment(0xFE, b"art credit")
    raw = raw[:2] + app + raw[2:] + b"trailer"
    dest = tmp_path / "demo.jpg"
    inject_gpano_xmp_jpeg(raw, dest)
    data = dest.read_bytes()
    header = data.index(XMP)
    assert data[header-4:header-2] == b"\xff\xe1"
    length = int.from_bytes(data[header-2:header], "big")
    assert data[:header-4] + data[header-2 + length:] == raw
    assert np.array_equal(np.asarray(Image.open(BytesIO(raw))), np.asarray(Image.open(dest)))
    assert np.array_equal(cv2.imdecode(np.frombuffer(raw, "u1"), 1), cv2.imdecode(np.frombuffer(data, "u1"), 1))
    assert Image.open(dest).getexif()[0x010e] == "keep description"


def test_reinject_same_path_updates_gpano_not_unrelated_xml(bgr, tmp_path):
    raw = jpeg(bgr)
    xml = xmp_xml('xmlns:dc="http://purl.org/dc/elements/1.1/" p:ProjectionType="stale">'
                  '<dc:title>Title &amp; subtitle</dc:title><p:ExposureLockUsed>0</p:ExposureLockUsed></R:Description>')
    dest = tmp_path / "same.jpg"
    dest.write_bytes(raw[:2] + segment(0xe1, XMP + xml) + raw[2:])
    assert read_gpano_xmp_jpeg(dest) == {"ProjectionType": "stale", "ExposureLockUsed": False}
    inject_gpano_xmp_jpeg(dest, dest)
    once = dest.read_bytes()
    inject_gpano_xmp_jpeg(dest, dest)
    twice = dest.read_bytes()
    assert twice == once and twice.count(XMP) == 1
    assert read_gpano_xmp_jpeg(twice)["ProjectionType"] == "equirectangular"
    assert "ExposureLockUsed" not in read_gpano_xmp_jpeg(twice)
    header = twice.index(XMP)
    length = int.from_bytes(twice[header-2:header], "big")
    root = ET.fromstring(twice[header + len(XMP):header - 2 + length])
    assert root.find(".//{http://purl.org/dc/elements/1.1/}title").text == "Title & subtitle"


def test_google_element_syntax_and_no_metadata(bgr):
    raw = jpeg(bgr)
    assert read_gpano_xmp_jpeg(raw) == {}
    xml = xmp_xml('><p:InitialViewHeadingDegrees>90.0</p:InitialViewHeadingDegrees>'
                  '<p:UsePanoramaViewer>True</p:UsePanoramaViewer></R:Description>')
    assert read_gpano_xmp_jpeg(raw[:2] + segment(0xe1, XMP + xml) + raw[2:]) == {
        "InitialViewHeadingDegrees": 90, "UsePanoramaViewer": True}


@pytest.mark.parametrize("bad", [b"not jpeg", b"\xff\xd8\xff\xd9", b"\xff\xd8\xff\xe1\0\1",
                                  b"\xff\xd8\xff\xe1\x10\0short"])
def test_malformed_jpeg_refused_before_write(tmp_path, bad):
    dest = tmp_path / "output.jpg"
    dest.write_bytes(b"sentinel")
    with pytest.raises(ValueError):
        inject_gpano_xmp_jpeg(bad, dest)
    with pytest.raises(ValueError):
        read_gpano_xmp_jpeg(bad)
    assert dest.read_bytes() == b"sentinel"


def test_truncated_entropy_scan_rejected(bgr):
    with pytest.raises(ValueError, match="EOI"):
        read_gpano_xmp_jpeg(jpeg(bgr)[:-2])


@pytest.mark.parametrize("xml", [
    b"<unclosed", b"<!DOCTYPE a><a/>", b"<not-rdf/>",
    xmp_xml('p:UsePanoramaViewer="nonsense"></R:Description>'),
    xmp_xml('p:PoseRollDegrees="nan"></R:Description>'),
    xmp_xml('p:FullPanoWidthPixels="100"><p:FullPanoWidthPixels>100</p:FullPanoWidthPixels></R:Description>'),
])
def test_invalid_or_ambiguous_xmp_rejected(bgr, xml):
    raw = jpeg(bgr)
    with pytest.raises(ValueError):
        read_gpano_xmp_jpeg(raw[:2] + segment(0xe1, XMP + xml) + raw[2:])


@pytest.mark.parametrize("args", [
    {"left": 1}, {"top": -1}, {"cropped_width": 79}, {"full_width": 100}, {"full_height": 90.5},
    {"projection": "rectilinear"}, {"extra_fields": {"PoseHeadingDegrees": 360}},
    {"extra_fields": {"OtherField": "bad"}}, {"extra_fields": {"FullPanoWidthPixels": "override"}},
    {"extra_fields": {"StitchingSoftware": "bad\x00value"}},
    {"extra_fields": {"StitchingSoftware": "a" * 65536}},
])
def test_invalid_gpano_geometry_or_optional_fields(bgr, tmp_path, args):
    with pytest.raises(ValueError):
        inject_gpano_xmp_jpeg(jpeg(bgr), tmp_path / "invalid.jpg", **args)
    assert not (tmp_path / "invalid.jpg").exists()


def test_extended_xmp_not_silently_lost(bgr, tmp_path):
    raw = jpeg(bgr)
    raw = raw[:2] + segment(0xe1, b"http://ns.adobe.com/xmp/extension/\0" + b"opaque") + raw[2:]
    with pytest.raises(ValueError, match="extended"):
        inject_gpano_xmp_jpeg(raw, tmp_path / "output.jpg")


@pytest.mark.parametrize("preset", COLOR_PRESETS)
def test_preset_endpoints_and_linear_mix(bgr, preset):
    original = bgr.copy()
    zero = apply_color_preset(bgr, preset, 0)
    full = apply_color_preset(bgr, preset)
    mid = apply_color_preset(bgr, preset, .375)
    assert np.array_equal(bgr, original) and np.array_equal(zero, bgr)
    assert not np.shares_memory(zero, bgr)
    assert full.shape == bgr.shape and full.dtype == np.uint8
    assert full.min() >= 0 and full.max() <= 255
    assert np.array_equal(full, bgr) == (preset == "natural")
    expected = .625*bgr + .375*full
    assert np.max(np.abs(mid.astype(float) - expected)) <= .50001


def test_monochrome_channel_equivalence_and_weights():
    primaries = np.eye(3, dtype=np.uint8)[None] * 255
    full = apply_color_preset(primaries, "monochrome_fine")
    assert np.array_equal(full[..., 0], full[..., 1]) and np.array_equal(full[..., 1], full[..., 2])
    blue, green, red = full[0, :, 0]
    assert blue < red < green


def test_split_tone_has_opposite_shadow_highlight_hues():
    ramp = np.tile(np.arange(256, dtype="u1")[None, :, None], (5, 1, 3))
    full = apply_color_preset(ramp, "cinematic_teal_orange")
    assert full[2, 50, 0] > full[2, 50, 2] and full[2, 205, 2] > full[2, 205, 0]


@pytest.mark.parametrize("strength", [-1, 1.01, np.nan, np.inf])
def test_invalid_preset_strength(bgr, strength):
    with pytest.raises(ValueError):
        apply_color_preset(bgr, "natural", strength)


def test_reject_unsupported_raster_and_unknown_preset(bgr):
    for bad in (bgr[:,:,0], bgr.astype(np.float32), bgr[:0], np.dstack([bgr, bgr[:,:,0]])):
        with pytest.raises(ValueError):
            apply_color_preset(bad, "natural")
    with pytest.raises(ValueError):
        apply_color_preset(bgr, "typo", 0)
