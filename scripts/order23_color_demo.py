"""Order 23C: a genuine 2:1 sphere, independent APP1 round-trip and five color looks."""
from __future__ import annotations

import hashlib
from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xiyuan_mvp.pano_postprocess import (
    COLOR_PRESETS, apply_color_preset, inject_gpano_xmp_jpeg, read_gpano_xmp_jpeg,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("data/order23/urban_courtyard_3k.jpg")
LABELS = {
    "natural": ("Natural", "Original BGR pixels; no color transform."),
    "cinematic_teal_orange": ("Cinematic teal / orange", "Cool shadows and amber highlights on the Lab opponent axes."),
    "classic_chrome": ("Classic chrome", "Reduced chroma, dense shadows and warm highlights."),
    "architectural_crisp": ("Architectural crisp", "Local luminance contrast with selective blue-sky chroma."),
    "monochrome_fine": ("Monochrome fine", "Panchromatic channel weighting with a cubic S-curve."),
}


def _font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _changed(a, b):
    if a.shape != b.shape:
        raise AssertionError("decoders disagree on image shape")
    return int(np.count_nonzero((a != b).any(axis=2)))


def _unwrap_xmp(tagged):
    """Independently locate the standard APP1 signature in pre-scan segment data."""
    offset = 2
    while offset < len(tagged) and tagged[offset] == 255:
        while tagged[offset + 1] == 255:
            offset += 1
        code = tagged[offset + 1]
        if code == 0xda:
            break
        length = int.from_bytes(tagged[offset + 2:offset + 4], "big")
        end = offset + 2 + length
        if code == 0xe1 and tagged[offset + 4:end].startswith(b"http://ns.adobe.com/xap/1.0/\0"):
            return tagged[:offset] + tagged[end:]
        offset = end
    raise AssertionError("standard XMP APP1 not found in metadata header")


def _gallery_base(w, h):
    plate = Image.new("RGB", (w, h), "#f2f1ec")
    d = ImageDraw.Draw(plate)
    d.rectangle((0, 0, w, 158), fill="#162722")
    d.rectangle((40, 31, 49, 121), fill="#e1c477")
    d.text((67, 24), "XIYUAN    /    POSTPROCESS LAB       •       STUDY 23C", font=_font(21, True), fill="#b9d5c9")
    d.text((65, 56), "Five looks, one photo sphere", font=_font(52, True), fill="#fafaf5")
    d.text((w-40, 39), "SPHERICAL COLOR PROOFS", font=_font(20, True), fill="#f0e3bb", anchor="ra")
    d.text((w-40, 82), "Full intensity   /   Identical uncropped views", font=_font(22), fill="#d2ddd4", anchor="ra")
    return plate


def _card(plate, i, img=None, stats=None, receipt=None):
    cw, iw, ih = 964, 928, 464
    x, y = 40 + (i % 2) * 988, 186 + (i // 2) * 626
    dark, subtle = "#183329", "#4c6056"
    draw = ImageDraw.Draw(plate)
    draw.rounded_rectangle((x, y, x+cw, y+601), 12, fill="#ffffff", outline="#cbd2c8", width=2)
    if img is not None:
        key = stats["preset"]
        title, subtitle = LABELS[key]
        thumb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        thumb.thumbnail((iw, ih), Image.Resampling.LANCZOS)
        plate.paste(thumb, (x + (cw - thumb.width)//2, y + 17 + (ih-thumb.height)//2))
        draw.text((x+18, y+501), f"0{i+1}", font=_font(22, True), fill="#678574")
        draw.text((x+66, y+493), title, font=_font(32, True), fill=dark)
        draw.text((x+19, y+548), subtitle, font=_font(21), fill=subtle)
        delta = stats["mean_abs_channel_delta_0_255"]
        draw.text((x+cw-18, y+506), f"Mean |Δ|   {delta:.2f} / 255",
                  font=_font(19), fill=subtle, anchor="ra")
        return
    fw, fh = receipt["dimensions_wh"]
    x0, y0 = x+28, y+24
    draw.rounded_rectangle((x0, y0, x0+334, y0+45), 20, fill="#dcecd8")
    draw.text((x0+21, y0+9), "PASS   /   LOCAL VERIFICATION", font=_font(19, True), fill="#284b31")
    draw.text((x0, y0+73), "GPano  /  validation receipt", font=_font(40, True), fill=dark)
    draw.text((x0, y0+141), "One standard Adobe XMP APP1; unchanged photographic image data.",
              font=_font(22), fill=subtle)
    rows = [
        ("EQUIRECTANGULAR FRAME", f"{fw} × {fh}    •    full 360° × 180°"),
        ("GPANO FIELDS MATCH", f'{len(receipt["readback_fields"])} / {len(receipt["expected_fields"])}'),
        ("PILLOW  /  OPENCV", f'{receipt["pillow_changed_pixels"]} px   /   {receipt["opencv_changed_pixels"]} px changed'),
        ("JPEG AFTER APP1 REMOVAL", "Byte-identical to source"),
        ("EXPORT", "demo_gpano_360.jpg"),
    ]
    for j, (name, value) in enumerate(rows):
        yy = y0+220 + j*58
        draw.line((x0, yy-11, x+cw-28, yy-11), fill="#dde2d9", width=1)
        draw.text((x0, yy), name, font=_font(17, True), fill=subtle)
        draw.text((x+cw-28, yy-3), value, font=_font(22), fill=dark, anchor="ra")
    draw.text((x0, y0+533), "Tests validate the file, not any particular gallery application's viewing policy.",
              font=_font(18), fill=subtle)


def run_color_demo(out_dir: Path) -> dict:
    """Write the sphere and proof sheet; return JSON-ready independent measurements."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = (ROOT / SOURCE).read_bytes()
    src = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = src.shape[:2]
    if w != 2*h:
        raise ValueError("full-sphere fixture must retain its original 2:1 aspect")
    out_jpg = out_dir / "demo_gpano_360.jpg"
    # This is a photographed third-party sphere; do not invent capture/stitching
    # software, camera pose, or date. Only assert the geometry of the known asset.
    expected = {
        "ProjectionType": "equirectangular", "UsePanoramaViewer": True,
        "FullPanoWidthPixels": w, "FullPanoHeightPixels": h,
        "CroppedAreaImageWidthPixels": w, "CroppedAreaImageHeightPixels": h,
        "CroppedAreaLeftPixels": 0, "CroppedAreaTopPixels": 0,
    }
    inject_gpano_xmp_jpeg(raw, out_jpg, full_width=w, full_height=h)
    tagged = out_jpg.read_bytes()
    decoded = cv2.imdecode(np.frombuffer(tagged, dtype=np.uint8), cv2.IMREAD_COLOR)
    with Image.open(BytesIO(raw)) as before, Image.open(BytesIO(tagged)) as after:
        pil_delta = _changed(np.asarray(before.convert("RGB")), np.asarray(after.convert("RGB")))
    fields = read_gpano_xmp_jpeg(tagged)
    receipt = {
        "source": SOURCE.as_posix(), "dimensions_wh": [w, h], "coverage": "full 360 x 180",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "gpano_jpeg": out_jpg.name, "tagged_sha256": hashlib.sha256(tagged).hexdigest(),
        "expected_fields": expected, "readback_fields": fields, "all_fields_match": expected == fields,
        "stripped_app1_byte_identical": _unwrap_xmp(tagged) == raw,
        "pillow_changed_pixels": pil_delta, "opencv_changed_pixels": _changed(src, decoded),
        "decoder_comparison": "Each decoder reads input and output independently; counts compare like to like.",
        "preset_delta_definition": "absdiff from input, averaged over all original full-size BGR sample values (0..255)",
        "presets": [], "gallery": "color_presets_gallery.png",
    }
    if not (receipt["all_fields_match"] and receipt["stripped_app1_byte_identical"]
            and pil_delta == 0 and receipt["opencv_changed_pixels"] == 0):
        raise AssertionError("GPano round-trip validation failed")

    plate = _gallery_base(2032, 2122)
    for idx, name in enumerate(COLOR_PRESETS):
        graded = apply_color_preset(src, name)
        diff = cv2.absdiff(src, graded)
        rec = {
            "preset": name, "full_strength_changed_pixels": int(np.count_nonzero(diff.any(axis=2))),
            "zero_strength_changed_pixels": _changed(src, apply_color_preset(src, name, 0)),
            "mean_abs_channel_delta_0_255": float(diff.mean()),
            "max_abs_channel_delta_0_255": int(diff.max()),
        }
        if rec["zero_strength_changed_pixels"] or (name == "natural" and rec["full_strength_changed_pixels"]):
            raise AssertionError("identity look was not bit-exact")
        receipt["presets"].append(rec)
        _card(plate, idx, img=graded, stats=rec)
    _card(plate, 5, receipt=receipt)
    draw = ImageDraw.Draw(plate)
    draw.text((40, 2075), "Urban Courtyard / Greg Zaal / Poly Haven, CC0",
              font=_font(20), fill="#46574d")
    draw.text((1992, 2075), "Same display-referred BGR input   •   No synthetic content", font=_font(20),
              fill="#46574d", anchor="ra")
    plate.save(out_dir / receipt["gallery"], compress_level=6)
    return receipt
