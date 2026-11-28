"""Order 17: native-pixel invariants, independent references and pipeline opt-in."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage.metrics import structural_similarity

from xiyuan_mvp.config import load_config
from xiyuan_mvp.errors import StitchError
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.perf_engine import (
    StageProfiler, fast_hierarchical_optimal_seam, full_canvas_multiband_blend,
    full_resolution_optimal_seam, parallel_extract_features, tiled_multiband_blend,
)
from xiyuan_mvp.pipeline import StitchPipeline
from xiyuan_mvp.seam_detail_enhancer import enhance_warped_overlap_detail, region_sharpness
from xiyuan_mvp.types import RegistrationResult


SOURCE = Path(__file__).resolve().parents[1] / "data/benchmark/sources/brick.png"


def pair(h=551, w=1083):
    a = cv2.resize(read_image(SOURCE), (w, h))
    b = cv2.add(a, (2, 4, 6, 0))
    # A large displaced contrasting contour in the nominal seam corridor.
    cv2.rectangle(b, (w//2-22, h//3), (w//2+22, h*2//3), (16, 215, 75), -1)
    ma = np.zeros((h, w), np.uint8)
    mb = ma.copy()
    ma[:, :5*w//6] = 255
    mb[:, w//6:] = 255
    return a, b, ma, mb


def test_native_refinement_avoids_displaced_object_and_matches_full():
    a, b, ma, mb = pair()
    oa, ob, seam = fast_hierarchical_optimal_seam(a, b, ma, mb)
    other = full_resolution_optimal_seam(a, b, ma, mb)[0]
    assert seam.any()
    h, w = ma.shape
    assert not seam[h//3:2*h//3, w//2-22:w//2+23].any()
    assert not (oa & ob).any() and np.array_equal(oa | ob, (ma | mb) != 0)
    reference = tiled_multiband_blend(a, b, ma, mb, other)
    actual = tiled_multiband_blend(a, b, ma, mb, oa)
    assert structural_similarity(reference, actual, channel_axis=-1, data_range=255) >= .99


def test_large_native_dp_speed(tmp_path):
    args = pair(1536, 3072)
    profiler = StageProfiler()
    for f in (full_resolution_optimal_seam, fast_hierarchical_optimal_seam,
              fast_hierarchical_optimal_seam, full_resolution_optimal_seam):
        with profiler.stage(f.__name__):
            f(*args)
    (tmp_path/"timings.json").write_text(json.dumps(profiler.records), encoding="utf-8")
    full, fast, fast2, full2 = (r["elapsed_ms"] for r in profiler.records)
    # CI guard, not a promised speed across hardware. 8K ratios are in the report.
    assert min(full, full2) > 1.20 * min(fast, fast2)


@pytest.mark.parametrize("swap", [False, True])
def test_vertical_stack_and_reversed_ownership(swap):
    args = pair(119, 257)
    a, b, ma, mb = (np.ascontiguousarray(x.swapaxes(0, 1)) for x in args)
    if swap:
        a, b, ma, mb = b, a, mb, ma
    oa, ob, seam = fast_hierarchical_optimal_seam(a, b, ma, mb)
    assert oa[ma > mb].all() and ob[mb > ma].all()
    assert ((ma & mb)[seam] != 0).all() and seam.any()
    assert oa[:10].all() if not swap else ob[:10].all()


def test_disjoint_and_contained_seam():
    a, b, ma, mb = pair(115, 293)
    ma[:, 40:] = 0
    oa, ob, seam = fast_hierarchical_optimal_seam(a, b, ma, mb)
    assert np.array_equal(oa, ma != 0) and np.array_equal(ob, mb != 0) and not seam.any()
    ma[:] = 255
    oa, ob, seam = fast_hierarchical_optimal_seam(a, b, ma, mb)
    assert oa.all() and not ob.any() and not seam.any()


def test_irregular_cropped_support_with_missing_rows():
    # Non-monotone footprint: there is no DP path through both islands.
    # Neither the graph fallback nor final ownership may authorize the hole.
    a, b, ma, mb = pair(241, 459)
    mb[109:131] = 0
    ma[60:72, 161:175] = 0
    oa, ob, seam = fast_hierarchical_optimal_seam(a, b, ma, mb)
    assert not (oa & ob).any()
    assert np.array_equal(oa | ob, (ma | mb) != 0)
    assert oa[ma > mb].all() and ob[mb > ma].all()
    assert np.any(seam) and not np.any(seam[(ma & mb) == 0])


@pytest.mark.parametrize("levels", [4, 5, 6])
def test_odd_tiles_with_holes_agree_and_preserve_exclusives(levels):
    a, b, ma, mb = pair(275, 373)
    ma[29:65, :139] = 0
    mb[71:98, 79:143] = 0
    yy, xx = np.ogrid[:275, :373]
    owner = (xx % 111 < 55) ^ (yy % 89 > 41)
    args = a, b, ma, mb, owner, levels
    tiled = tiled_multiband_blend(*args, tile_size=79)
    full = full_canvas_multiband_blend(*args)
    diff = cv2.absdiff(tiled, full)
    assert diff.mean() < 1 and (diff.astype(np.float32)**2).mean() < 255**2 * 10**-4.5
    assert np.array_equal(tiled[ma > mb], a[ma > mb])
    assert np.array_equal(tiled[mb > ma], b[mb > ma])
    assert not tiled[(ma | mb) == 0].any()


@pytest.mark.parametrize("h,w", [(2048, 4096), (4096, 8192)])
def test_large_native_seam_and_blend_smoke(h, w):
    # Genuine full-sized output and active pyramid across every tile row.
    ma = np.zeros((h, w), np.uint8)
    mb = ma.copy()
    ma[:, :3*w//4] = 1
    mb[:, w//4:] = 1
    a = np.full((h, w, 3), 80, np.uint8)
    b = np.full_like(a, 110)
    owner, right, seam = fast_hierarchical_optimal_seam(a, b, ma, mb)
    x = np.flatnonzero(seam[h//2])[0]
    del right, seam
    result = tiled_multiband_blend(a, b, ma, mb, owner)
    assert result.shape == (h, w, 3) and result.dtype == np.uint8
    assert np.all(result[:, 0] == 80) and np.all(result[:, -1] == 110)
    assert 80 < result[h//2, x, 0] < 110


@pytest.mark.parametrize("method", ["ORB", "SIFT"])
def test_parallel_keypoints_and_descriptor_bytes(method):
    images = list(pair(309, 553)[:2]) + [np.zeros((77, 95), np.uint8)]
    def freeze(features):
        return [([(k.pt, k.size, k.angle, k.response, k.octave, k.class_id) for k in kp],
                 None if d is None else (d.shape, d.dtype, d.tobytes())) for kp, d in features]
    serial = freeze(parallel_extract_features(images, method, max_workers=1))
    assert serial[0][0] and serial[1][0] and not serial[-1][0]
    assert serial == freeze(parallel_extract_features(images, method, max_workers=3))


def detail_scene(blur=True):
    sample = cv2.resize(read_image(SOURCE), (224, 191))
    other = cv2.GaussianBlur(sample, (5, 5), .9) if blur else sample
    im = np.hstack((sample, other))
    a = np.zeros(im.shape[:2], np.uint8)
    a[:, :224] = 1
    return im, a, 1-a


def test_blur_compensation_rises_but_never_overshoots():
    im, a, b = detail_scene()
    result, audit = enhance_warped_overlap_detail(im, a, b, a & b, return_info=True)
    assert audit["gain"] > 0
    after = region_sharpness(result, b)
    assert after["tenengrad"] > audit["warped"]["tenengrad"]
    assert after["lap_var"] > audit["warped"]["lap_var"]
    kernel = np.ones((3, 3), np.uint8)
    assert np.all(result >= cv2.erode(im, kernel)) and np.all(result <= cv2.dilate(im, kernel))


def test_anchor_lock_precedes_overlap_and_feather_starts_at_zero():
    im, a, b = detail_scene()
    result = enhance_warped_overlap_detail(im, a, b, np.ones_like(a))
    assert np.array_equal(im[:, :225], result[:, :225])  # includes first editable column
    diff = cv2.absdiff(result, im)
    assert diff[:, 225:227].max() <= 1 and diff[:, 244:].max() > 1


def test_equal_sharpness_has_zero_gain_and_no_changes():
    im, a, b = detail_scene(False)
    result, audit = enhance_warped_overlap_detail(im, a, b, a & b, return_info=True)
    assert audit["gain"] == 0 and np.array_equal(result, im)


def test_empty_masks_and_flat_image_no_texture_created():
    im = np.full((111, 177, 3), 80, np.uint8)
    a = np.zeros(im.shape[:2], np.uint8)
    for masks in ((a, a, a), (a, 1-a, a)):
        assert np.array_equal(im, enhance_warped_overlap_detail(im, *masks))


def test_profiler_records_real_memory_and_exception(tmp_path):
    profiler = StageProfiler(interval_ms=1.)
    with pytest.raises(ValueError), profiler.stage("work"):
        buf = np.full(3*1024**2, 155, np.uint8)
        time.sleep(.012)
        assert buf.sum() > 0
        raise ValueError()
    record, = profiler.records
    (tmp_path/"rss.json").write_text(json.dumps(record), encoding="utf-8")
    assert record["elapsed_ms"] > 0 and record["peak_rss_mib"] >= record["start_rss_mib"] > 0
    assert record["process_peak_rss_mib"] >= record["peak_rss_mib"]


def test_pipeline_opt_in_and_prepared_reuse(monkeypatch):
    a, b, ma, mb = pair(191, 357)
    reg = RegistrationResult(a, b, a, b, ma, mb, ma & mb, np.eye(3), np.eye(3), a)
    monkeypatch.setattr("xiyuan_mvp.pipeline.register_images", lambda *args, **kwargs: reg)
    cfg = load_config()
    assert not any(cfg["perf_engine"].values())
    cfg["perf_engine"] = dict.fromkeys(cfg["perf_engine"], True)
    pipe = StitchPipeline(cfg)
    r = pipe.run(a, b)
    assert r.metrics["perf_engine_flags"] == sorted(cfg["perf_engine"])
    assert r.metrics["clear_fusion_method"] == "optimal_multiband" and "gain" in r.metrics["clear_detail"]
    assert np.array_equal(r.final_image[ma > mb], a[ma > mb])
    assert np.array_equal(pipe.run(a, b, prepared=r).final_image, r.final_image)
    pipe.config["perf_engine"]["detail_enhance_warped"] = False
    with pytest.raises(StitchError, match="重新生成"):
        pipe.run(a, b, prepared=r)


def test_benchmark_striped_quality_matches_independent_reference():
    from scripts.run_order17_perf_superres import quality
    a, b, _, _ = pair(397, 655)
    q = quality(a, b)
    ay, by = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (a, b))
    reference = structural_similarity(ay, by, data_range=255)
    assert q["ssim_y"] == pytest.approx(reference, abs=1.e-9)
    assert q["psnr_db"] == pytest.approx(cv2.PSNR(a, b))
    assert q["mae_dn"] == pytest.approx(cv2.absdiff(a, b).mean())


@pytest.mark.parametrize("key", ["fast_hierarchical_seam", "tiled_multiband", "detail_enhance_warped"])
def test_flags_reject_truthy_strings(key):
    with pytest.raises(ValueError, match=key):
        load_config(overrides={"perf_engine": {key: "false"}})
