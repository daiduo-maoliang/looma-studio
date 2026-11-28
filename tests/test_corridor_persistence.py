"""Procedural native-pixel tests (no reference photos or outcome data)."""
import cv2
import numpy as np

from xiyuan_mvp.auto_seam_router import (
    _corridor_evidence, detect_seam_defects, route_seam_repair,
)


def _texture():
    gray = np.random.default_rng(97).integers(40, 211, (360, 210), dtype=np.uint8)
    clean = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    selected = clean.copy()
    selected[100:260, 90:122] = cv2.GaussianBlur(clean, (0, 0), 3.8)[100:260, 90:122]
    line = np.zeros_like(gray)
    line[:, 106] = 255
    return clean, selected, line


def test_sustained_sharpness_loss_in_selected_source_is_not_vetoed():
    clean, soft, line = _texture()
    report = detect_seam_defects(soft, soft, clean, line)
    assert report["subscores"]["sharpness_drop"] > report["high_thresh"]
    assert report["subscores"]["source_conflict"] == 0
    assert route_seam_repair(report, cloud_available=True) == "CLOUD_GPT26"
    mask = report["auto_repair_mask"]
    assert mask[140:220, 106].all() and not mask[:70].any()
    # Same geometry, unaltered high-frequency content from the selected owner.
    good = detect_seam_defects(clean, clean, np.roll(clean, 7, axis=0), line)
    assert route_seam_repair(good, cloud_available=True) == "SKIP_KEEP_SEAM"


def test_absent_source_halo_cannot_read_padding_or_invalidate_base_flanks():
    clean, soft, line = _texture()
    edit = cv2.dilate(line, np.ones((3, 9), np.uint8))
    # Only 1px of paired source support; no source derivative has valid input.
    kwargs = dict(overlap_mask=edit, source_overlap_mask=line, base_valid_mask=np.ones_like(line))
    other = np.random.default_rng(22).integers(0, 256, clean.shape, dtype=np.uint8)
    other[line != 0] = clean[line != 0]
    r = detect_seam_defects(soft, soft, clean, line, **kwargs)
    s = detect_seam_defects(soft, soft, other, line, **kwargs)
    assert r["defect_score"] == s["defect_score"] >= r["high_thresh"]
    assert s["subscores"] == r["subscores"] and r["subscores"]["source_conflict"] == 0
    np.testing.assert_array_equal(s["auto_repair_mask"], r["auto_repair_mask"])
    assert r["auto_repair_mask"].any() and not r["auto_repair_mask"][edit == 0].any()
    # With no *base* negative controls it must not use the same padding as evidence.
    r = detect_seam_defects(soft, seam_mask=line, base_valid_mask=edit)
    assert r["windows"] == 0 and r["persistence"]["rejected_windows"] > 0
    assert not r["defect_score"] and not r["auto_repair_mask"].any()


def test_spatial_consensus_not_peak_or_aggregate_of_scattered_peaks():
    def inspect(scores):
        centers = [(100, 12*i, 1., 0., 1.) for i in range(len(scores))]
        score, _, _, details = _corridor_evidence(centers, [[v]*4 for v in scores],
                                                   scores, 12, 64, .45, .72)
        return route_seam_repair({"defect_score": score}, cloud_available=True), details

    peak = [0.]*30
    peak[20] = 1.
    assert inspect(peak)[0] == "SKIP_KEEP_SEAM"
    assert inspect([.9, 0.]*15)[1]["confirmed_windows"] == 0
    short, brief = inspect([0.]*10+[.82]*3+[0.]*17)
    assert short == "LOCAL_SDXL" and not brief["sustained"]
    long, sustained = inspect([.56]*30)
    assert long == "CLOUD_GPT26" and sustained["confirmed_fraction"] == 1.
