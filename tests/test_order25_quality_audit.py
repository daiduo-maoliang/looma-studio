"""Controlled counterfactuals; no benchmark images, LPIPS tables or model weights."""
from html.parser import HTMLParser
import json
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

from xiyuan_mvp.image_io import write_image
from xiyuan_mvp.pano_quality_audit import (
    audit_panorama, audit_panorama_pair, export_audit_report_html, render_audit_card_png,
)

AXES = {"structural_continuity", "ghost_free", "photometric_uniformity",
        "sharpness_consistency", "geometric_uprightness", "border_integrity"}


@pytest.fixture(scope="module")
def facade():
    # Evenly focused texture, isolated sharp window frames, upright supports.
    rng = np.random.default_rng(25)
    gray = np.uint8(np.clip(142 + cv2.GaussianBlur(rng.normal(0, 24, (240, 440)), (3, 3), .65), 0, 255))
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for x in (31, 108, 211, 302, 391):
        cv2.rectangle(img, (x, 27), (x+22, 209), (58, 64, 72), -1)
    return img


def test_intact_benchmark_is_healthy(facade):
    r = audit_panorama(facade)
    assert set(r["scores"]) == AXES and set(r["details"]) == AXES
    assert sum(r["weights"].values()) == pytest.approx(1)
    assert r["overall_score"] == pytest.approx(sum(r["weights"][k]*r["scores"][k] for k in AXES), abs=.0001)
    assert 85 <= r["overall_score"] <= 100
    assert r["grade"] in {"S", "A", "B"}
    assert all(0 <= v <= 100 for v in r["scores"].values())
    json.dumps(r, allow_nan=False)


def assert_worse(base, damaged, dimension, **kwargs):
    a, b = (audit_panorama(im, **kwargs) for im in (base, damaged))
    assert b["scores"][dimension] < a["scores"][dimension], (a["scores"], b["scores"])
    return b


def test_structural_hard_step_at_seam(facade):
    damaged = facade.copy()
    x = 263
    damaged[:, x:] = cv2.add(damaged[:, x:], (62, 62, 62, 0))
    seam = np.zeros(facade.shape[:2], np.uint8)
    seam[:, x] = 255
    r = assert_worse(facade, damaged, "structural_continuity", seam_mask=seam)
    assert any(d["dimension"] == "structural_continuity" and
               d["box"][0] <= x < d["box"][0]+d["box"][2] for d in r["defects"])


def test_ghost_offset_decreases_purity(facade):
    echo = cv2.copyMakeBorder(facade, 0, 0, 7, 0, cv2.BORDER_REFLECT)[:, :facade.shape[1]]
    damaged = cv2.addWeighted(facade, .56, echo, .44, 0)
    assert_worse(facade, damaged, "ghost_free")


@pytest.mark.parametrize("supply_seam", [False, True])
def test_broken_contours_without_exposure_change(supply_seam):
    wall = np.full((240, 440, 3), 140, np.uint8)
    for y in (30, 88, 136, 210):
        cv2.line(wall, (0, y-8), (439, y+8), (38, 48, 58), 4)
    step = wall.copy()
    step[:, 220:] = np.roll(wall[:, 220:], 9, axis=0)
    band = np.zeros(wall.shape[:2], np.uint8)
    band[:, 220] = 255
    assert_worse(wall, step, "structural_continuity", seam_mask=band if supply_seam else None)


def test_exposure_step_decreases_uniformity(facade):
    damaged = facade.copy()
    damaged[:, 232:] = np.uint8(.58 * damaged[:, 232:])
    r = assert_worse(facade, damaged, "photometric_uniformity")
    assert r["recommendations"]


def test_chroma_shift_without_black_padding(facade):
    lab = cv2.cvtColor(facade, cv2.COLOR_BGR2LAB)
    lab[:, 238:, 1] += 22
    shifted = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    assert_worse(facade, shifted, "photometric_uniformity")


def test_unilateral_defocus_decreases_focus_balance(facade):
    damaged = facade.copy()
    damaged[:, 220:] = cv2.GaussianBlur(facade, (21, 21), 5)[:, 220:]
    assert_worse(facade, damaged, "sharpness_consistency")


def test_unobservable_features_not_reported_as_perfect():
    flat = np.full((80, 171, 3), 167, np.uint8)
    r = audit_panorama(flat)
    for dim in ("ghost_free", "geometric_uprightness", "sharpness_consistency"):
        assert dim in r["limited_dimensions"]
        assert r["scores"][dim] < 85
        assert r["details"][dim]["recommendation"] in r["recommendations"]


def test_roll_without_corner_fill_decreases_uprightness(facade):
    h, w = facade.shape[:2]
    rolled = cv2.warpAffine(facade, cv2.getRotationMatrix2D((w/2, h/2), 9, 1), (w, h),
                            borderMode=cv2.BORDER_REFLECT_101)
    assert_worse(facade, rolled, "geometric_uprightness")


def test_two_levels_of_connected_padding(facade):
    scores = []
    for width in (0, 11, 32):
        im = facade.copy()
        im[:width] = 0
        scores.append(audit_panorama(im)["scores"]["border_integrity"])
    assert scores[0] > scores[1] > scores[2]


def test_black_object_is_not_an_unobserved_border(facade):
    im = facade.copy()
    im[65:83, 102:143] = 0
    assert audit_panorama(im)["scores"]["border_integrity"] == audit_panorama(facade)["scores"]["border_integrity"]


def test_mask_can_preserve_dark_foreground_at_canvas_edge(facade):
    im = facade.copy()
    im[:, :25] = 0
    r = audit_panorama(im, valid_mask=np.ones(im.shape[:2], bool))
    assert r["scores"]["border_integrity"] == 100 > audit_panorama(im)["scores"]["border_integrity"]


def test_mask_can_exclude_nonblack_padding(facade):
    mask = np.ones(facade.shape[:2], np.uint8)
    mask[:20] = 0
    result = audit_panorama(facade, valid_mask=mask)
    border = result["details"]["border_integrity"]
    assert border["frame_connected_dark_pixels"] == 0
    assert border["valid_pixels"] == np.count_nonzero(mask)
    assert border["missing_fraction"] == pytest.approx(20/facade.shape[0])
    assert result["scores"]["border_integrity"] < 100


def test_boundary_wave_is_detected_without_architectural_lines():
    im = np.full((160, 360, 3), 113, np.uint8)
    y, x = np.indices(im.shape[:2])
    flat = y >= 21
    wave = y >= 21 + np.rint(14*np.sin(2*np.pi*x/180))
    before = audit_panorama(im, valid_mask=flat)
    after = audit_panorama(im, valid_mask=wave)
    assert after["scores"]["geometric_uprightness"] < before["scores"]["geometric_uprightness"]


def test_completely_invalid_or_empty_seam_is_not_a_clean_result(facade):
    empty = np.zeros(facade.shape[:2], np.uint8)
    r = audit_panorama(facade, valid_mask=empty)
    assert r["overall_score"] == 0 and r["grade"] == "D"
    with pytest.raises(ValueError):
        audit_panorama(facade, seam_mask=empty)


def test_defect_boxes_in_original_coordinates(facade):
    im = cv2.resize(facade, (1803, 467))
    im[:, -305:] = 0
    h, w = im.shape[:2]
    boxes = audit_panorama(im)["defects"]
    assert any(d["dimension"] == "border_integrity" and d["box"][0]+d["box"][2] > w-305 for d in boxes)
    for d in boxes:
        x, y, bw, bh = d["box"]
        assert x >= 0 and y >= 0 and bw > 0 and bh > 0 and x+bw <= w and y+bh <= h
        assert 0 <= d["severity"] <= 1


def test_determinism_and_immutable_inputs(facade):
    orig = facade.copy()
    mask = np.ones(orig.shape[:2], np.uint8)
    saved = mask.copy()
    first = audit_panorama(orig, valid_mask=mask)
    assert first == audit_panorama(orig, valid_mask=mask)
    np.testing.assert_array_equal(orig, facade)
    np.testing.assert_array_equal(mask, saved)


@pytest.mark.parametrize("kw", ["valid_mask", "seam_mask"])
def test_mask_shape_mismatch_fails(kw, facade):
    with pytest.raises(ValueError):
        audit_panorama(facade, **{kw: np.ones((32, 32), np.uint8)})


def test_rejects_unscaled_float_input(facade):
    with pytest.raises((TypeError, ValueError)):
        audit_panorama(facade.astype(np.float32)/255)


def test_pair_delta_is_after_minus_before_with_distinct_masks(facade):
    mask = np.ones(facade.shape[:2], bool)
    mask[:39] = False
    pair = audit_panorama_pair(facade, facade, before_valid_mask=mask, after_valid_mask=~np.zeros_like(mask))
    assert pair["deltas"]["border_integrity"] > 0
    for dim in AXES:
        assert pair["deltas"][dim] == pytest.approx(pair["after"]["scores"][dim]-pair["before"]["scores"][dim], abs=.001)


def test_png_is_high_resolution_and_has_rendered_content(tmp_path, facade):
    path = tmp_path/"测试.png"
    render_audit_card_png(facade, audit_panorama(facade), path)
    with Image.open(path) as im:
        assert im.format == "PNG" and min(im.size) >= 700
        assert np.std(np.asarray(im.convert("RGB"))) > 15


class Resources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images, self.urls, self.details = [], [], 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            self.images.append(attrs["src"])
        self.urls.extend(attrs[a] for a in ("href", "src", "action") if a in attrs)
        self.details += tag == "details"


def test_self_contained_certificate_has_interactive_evidence(tmp_path, facade):
    path = tmp_path/"证书.html"
    export_audit_report_html(facade, audit_panorama(facade), path)
    doc = path.read_text("utf-8")
    parser = Resources()
    parser.feed(doc)
    assert parser.details >= 6 and parser.images
    assert all(u.startswith(("data:image/", "#")) for u in parser.urls)
    assert "@import" not in doc and "@media print" in doc


def test_audit_cli_offline_end_to_end_unicode(tmp_path, facade):
    src, target = tmp_path/"实拍.png", tmp_path/"报告"
    write_image(src, facade)
    argv = [sys.executable, "-m", "xiyuan_mvp", "audit", str(src), "--output-dir", str(target)]
    subprocess.run(argv, check=True, capture_output=True)
    saved = json.loads((target/"quality_audit.json").read_text("utf-8"))
    assert saved == audit_panorama(facade)
    assert {p.suffix for p in target.iterdir()} == {".json", ".html", ".png"}
    assert subprocess.run(argv, capture_output=True).returncode == 2
    assert str(tmp_path) not in (target/"quality_audit.json").read_text("utf-8")


def test_audit_cli_rejects_empty_raster_without_publishing_certificate(tmp_path):
    from xiyuan_mvp.cli import main
    src, out = tmp_path/"truncated.png", tmp_path/"report"
    src.touch()
    assert main(["audit", str(src), "--output-dir", str(out)]) == 2
    assert not list(out.iterdir())
