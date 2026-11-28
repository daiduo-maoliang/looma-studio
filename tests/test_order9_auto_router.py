"""Reference-free tests: construct defects at known coordinates, never read benchmark images."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from xiyuan_mvp.auto_seam_router import detect_seam_defects, route_seam_repair, verify_repaired_seam
from xiyuan_mvp.cli import main
from xiyuan_mvp.config import load_config
from xiyuan_mvp.gui import MainWindow
from xiyuan_mvp.image_io import write_image
from xiyuan_mvp.run_io import load_run


def scene():
    texture = np.random.default_rng(123).integers(45, 211, (400, 288), dtype=np.uint8)
    base = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    cut = np.zeros(texture.shape, np.uint8)
    cut[:, 144] = 255
    return base, cut


@pytest.mark.parametrize("texture", [False, True])
def test_seamless_texture_and_flat_field_skip(texture):
    base, line = scene()
    if not texture:
        base[:] = 111
    before = base.copy()
    r = detect_seam_defects(base, base, base, line)
    assert route_seam_repair(r, cloud_available=True) == "SKIP_KEEP_SEAM"
    assert not r["auto_repair_mask"].any()
    np.testing.assert_array_equal(before, base)


@pytest.mark.parametrize("kind,turn", [("blur", 0), ("blur", 1), ("break", 0)])
def test_local_anomaly_map_coordinates_and_support(kind, turn):
    base, line = scene()
    if kind == "blur":
        base[150:250, 129:160] = cv2.GaussianBlur(base, (0, 0), 4)[150:250, 129:160]
    else:
        base.fill(80)
        base[150:250, 145:] = (220, 235, 245)
    region = np.zeros(line.shape, bool)
    region[125:275, 114:175] = True
    base, line, region = (np.ascontiguousarray(np.rot90(a, turn)) for a in (base, line, region))
    r = detect_seam_defects(base, seam_mask=line)
    heat, mask = r["defect_heatmap"], r["auto_repair_mask"] != 0
    assert heat.shape == line.shape and heat.dtype == np.float32 and 0 <= heat.min() <= heat.max() <= 1
    assert r["defect_overlay"].shape == base.shape
    assert route_seam_repair(r, cloud_available=True) != "SKIP_KEEP_SEAM"
    assert r["boxes"] and len(r["subscores"]) >= 4
    assert region[np.unravel_index(heat.argmax(), heat.shape)]
    assert mask[region & (line > 0)].mean() > .25
    assert mask[region].sum() / mask.sum() > .8
    assert np.any(r["defect_overlay"][region] != base[region])


def test_no_overlap_excludes_visible_defect():
    base, line = scene()
    base[:, 145:] = 230
    r = detect_seam_defects(base, seam_mask=line, overlap_mask=line * 0)
    assert r["defect_score"] == 0 and not r["auto_repair_mask"].any()


def test_crossing_line_phase_discontinuity_without_source_images():
    base, line = scene()
    base.fill(100)
    for y in range(20, 382, 13):
        cv2.line(base, (0, y), (287, y), (12, 12, 12), 2)
    clean = detect_seam_defects(base, seam_mask=line)
    assert route_seam_repair(clean, cloud_available=True) == "SKIP_KEEP_SEAM"
    base[150:250, 145:] = np.roll(base[150:250, 145:], 5, axis=0)
    r = detect_seam_defects(base, seam_mask=line)
    assert r["subscores"]["edge_break"] > r["high_thresh"]
    assert r["auto_repair_mask"][160:240, 144].mean() > 200
    assert not r["auto_repair_mask"][:100].any()


@pytest.mark.parametrize("score,policy,cloud,expected", [
    (.29, "hybrid_auto", True, "SKIP_KEEP_SEAM"),
    (.31, "hybrid_auto", True, "LOCAL_SDXL"),
    (.85, "hybrid_auto", True, "CLOUD_GPT26"),
    (.85, "hybrid_auto", False, "LOCAL_SDXL"),
    (.85, "local_only", True, "LOCAL_SDXL"),
])
def test_policy_tiers(score, policy, cloud, expected):
    report = dict(defect_score=score, low_thresh=.30, high_thresh=.70)
    assert route_seam_repair(report, policy, cloud_available=cloud) == expected


def test_guard_rejects_color_block_and_accepts_unchanged_candidate():
    base, _ = scene()
    mask = np.zeros(base.shape[:2], np.uint8)
    mask[162:234, 125:165] = 255
    bad = base.copy()
    bad[mask > 0] = (245, 15, 245)
    rejected = verify_repaired_seam(base, bad, mask)
    assert not rejected["accepted"] and rejected["reasons"]
    np.testing.assert_array_equal(rejected["image"], base)
    good = verify_repaired_seam(base, base.copy(), mask)
    assert good["accepted"]
    np.testing.assert_array_equal(good["image"], base)


def test_guard_accepts_context_matched_sharpness_recovery_and_locks_exterior():
    clean, _ = scene()
    mask = np.zeros(clean.shape[:2], np.uint8)
    mask[150:250, 129:160] = 255
    base = clean.copy()
    base[mask > 0] = cv2.GaussianBlur(clean, (0, 0), 4)[mask > 0]
    candidate = clean.copy()
    candidate[mask == 0] = 0  # An editor may have modified protected context.
    r = verify_repaired_seam(base, candidate, mask)
    assert r["accepted"]
    np.testing.assert_array_equal(r["image"], clean)


@pytest.mark.parametrize("policy,confirmed,key,expected", [
    ("local_only", True, True, "LOCAL_SDXL"),
    ("hybrid_auto", False, True, "LOCAL_SDXL"),
    ("hybrid_auto", True, False, "LOCAL_SDXL"),
    ("hybrid_auto", True, True, "CLOUD_GPT26"),
])
def test_live_dispatch_mask_lock_and_qc(monkeypatch, policy, confirmed, key, expected):
    from tests.test_order1_pipeline import rig
    from xiyuan_mvp.types import RegistrationResult

    _, pipe = rig(monkeypatch)
    base, line = scene()
    a, b = base.copy(), base.copy()
    base[150:250, 129:160] = cv2.GaussianBlur(a, (0, 0), 4)[150:250, 129:160]
    ma = np.zeros(line.shape, np.uint8)
    ma[1:-1, 1:-1] = 255
    reg = RegistrationResult(a, b, a, b, ma, ma, ma, np.eye(3), np.eye(3), a)
    monkeypatch.setattr("xiyuan_mvp.pipeline.register_images", lambda *args, **kw: reg)
    monkeypatch.setattr("xiyuan_mvp.clear_fusion.fuse_optimal", lambda *args: (base, line, {"method": "optimal_multiband"}))
    monkeypatch.setattr("xiyuan_mvp.auto_seam_router._project_cloud_available", lambda: key)
    calls = []

    def fake_generate(engine, original, hard, soft):
        assert np.any(hard) and not np.any(soft[hard == 0])
        assert np.any(hard[155:240]) and not np.any(hard[:100])
        calls.append(engine)
        candidate = original.copy()
        candidate[hard != 0] = (255, 0, 255)
        return candidate, {"protected_changed_pixels": 0}

    monkeypatch.setattr("xiyuan_mvp.cloud_seam_repair.repair_seam", lambda *a: fake_generate("CLOUD_GPT26", *a))
    monkeypatch.setattr("xiyuan_mvp.sdxl_inpainting.SquareDiffusionInpainter.repair",
                        lambda self, *a, **kw: fake_generate("LOCAL_SDXL", *a))
    pipe.config["auto_router"].update(enabled=True, policy=policy)
    r = pipe.run(a, b, use_ai=True, cloud_confirmed=confirmed)
    assert calls == [expected] and r.metrics["auto_router_decision"] == expected
    assert not r.metrics["auto_router_guard"]["accepted"]
    np.testing.assert_array_equal(base, r.final_image)


def test_cli_auto_skip_does_not_initialize_generator_and_round_trips(tmp_path, monkeypatch):
    from tests.test_order1_pipeline import rig

    reg, _ = rig(monkeypatch)
    reg.canvas_b = reg.canvas_a.copy()
    def no_generator(*args, **kwargs):
        pytest.fail("SKIP must not initialize a model or call cloud")
    monkeypatch.setattr("xiyuan_mvp.sdxl_inpainting.SquareDiffusionInpainter", no_generator)
    monkeypatch.setattr("xiyuan_mvp.cloud_seam_repair.repair_seam", no_generator)
    a, b, out = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "run"
    write_image(a, reg.canvas_a)
    write_image(b, reg.canvas_b)
    assert main([str(a), str(b), "--auto-router", "--router-policy", "local_only",
                 "--defect-overlay", "--output-dir", str(out)]) == 0
    result, report = load_run(out)
    assert result.metrics["auto_router_decision"] == "SKIP_KEEP_SEAM"
    assert result.metrics["ai_seconds"] == 0 and result.metrics["clear_fusion_method"] == "optimal_multiband"
    assert report["config"]["auto_router"]["enabled"] and (out / "defect_overlay.png").is_file()
    np.testing.assert_array_equal(result.final_image, result.repair_base_image)
    assert not result.auto_repair_mask.any()


def test_gui_controls_and_cached_preview_do_not_change_result(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from tests.test_order1_pipeline import rig

    app = QApplication.instance() or QApplication([])
    w = MainWindow(output_root=tmp_path)
    try:
        reg, _ = rig(monkeypatch)
        w.auto_router.setChecked(True)
        w.router_policy.setCurrentIndex(w.router_policy.findData("local_only"))
        w.defect_preview.setChecked(True)
        w._sync_config()
        assert w.config["auto_router"]["policy"] == "local_only" and w.config["auto_router"]["enabled"]
        assert not w.repair_engine.isEnabled() and w.fusion_mode.currentData() == "optimal_multiband"
        w.config["registration"]["cross_check"] = False
        r = w.pipeline.run(reg.image_a, reg.image_b)
        w._on_result(r)
        assert w.tabs.currentWidget() is w.defect_view
        np.testing.assert_array_equal(w.defect_view._image, r.defect_overlay)
        w.defect_preview.setChecked(False)
        assert w.tabs.indexOf(w.defect_view) == -1
        np.testing.assert_array_equal(w.initial_view._image, r.repair_base_image)
        assert w.result is r and app is not None
    finally:
        w.close()


def test_unknown_router_policy_rejected():
    with pytest.raises(ValueError):
        load_config(overrides={"auto_router": {"policy": "always_cloud"}})


@pytest.mark.parametrize("turn", [0, 1])
def test_clipped_endpoints_are_not_interior_corridor_evidence(turn):
    base, cut = scene()
    # Two isolated high-contrast acquisition boundary artefacts.
    base[:12, 136:152] = (0, 0, 255)
    base[-13:, 136:152] = (255, 255, 255)
    base, cut = (np.ascontiguousarray(np.rot90(im, turn)) for im in (base, cut))
    r = detect_seam_defects(base, seam_mask=cut)
    assert route_seam_repair(r, cloud_available=True) == "SKIP_KEEP_SEAM"
    assert not r["auto_repair_mask"].any()


def test_sustained_partial_texture_loss_routes_cloud_with_or_without_donors():
    rng = np.random.default_rng(76039)
    luma = rng.normal(112, 18, (512, 300)).astype(np.float32)
    y, x = np.indices(luma.shape)
    luma += 18*np.cos(.47*x+.15*y) + 9*np.sin(.32*y-.23*x)
    sharp = cv2.cvtColor(np.uint8(np.clip(luma, 0, 255)), cv2.COLOR_GRAY2BGR)
    cut = np.zeros(luma.shape, np.uint8)
    cut[:, 149:151] = 255
    base = sharp.copy()
    soften = cv2.addWeighted(sharp, .37, cv2.GaussianBlur(sharp, (0, 0), 3), .63, 0)
    base[100:405, 137:163] = soften[100:405, 137:163]
    for sources in ((None, None), (sharp, sharp)):
        r = detect_seam_defects(base, *sources, seam_mask=cut)
        assert route_seam_repair(r, cloud_available=True) == "CLOUD_GPT26"
        assert r["auto_repair_mask"][135:370, 150].mean() > 220
        assert not r["auto_repair_mask"][:55].any()


def test_registration_padding_is_neither_disagreement_nor_flank_texture():
    base, cut = scene()
    valid = np.zeros(cut.shape, np.uint8)
    valid[:, 141:149] = 255  # much narrower than the inspection window
    a, b = base.copy(), base.copy()
    a[valid == 0] = 0
    b[valid == 0] = 255
    r = detect_seam_defects(base, a, b, cut, base_valid_mask=np.full_like(valid, 255),
                            source_overlap_mask=valid)
    assert r["subscores"]["source_conflict"] == 0
    assert route_seam_repair(r, cloud_available=True) == "SKIP_KEEP_SEAM"


def test_multi_source_atlas_uses_registered_pairs_not_black_padding_or_third_view():
    from xiyuan_mvp.multi_photometry import Patch
    from xiyuan_mvp.multi_stitch import _router_source_pair
    patches = [Patch(offset, 0, np.full((40, 90, 3), color, np.uint8),
                     np.full((40, 90), 255, np.uint8))
               for offset, color in ((0, 60), (32, 100), (68, 160))]
    a, b, valid = _router_source_pair(patches, (8, 4, 150, 36))
    for x, pair in ((20, None), (45, (60, 100)), (74, None), (102, (100, 160)), (134, None)):
        if pair is None:
            assert not valid[16, x-8]
        else:
            assert valid[16, x-8] and (a[16, x-8, 0], b[16, x-8, 0]) == pair


def test_multi_run_retains_geometry_matched_donors_for_rescan(tmp_path):
    from xiyuan_mvp.pipeline import StitchPipeline
    from xiyuan_mvp.run_io import save_run
    rng = np.random.default_rng(1463)
    strip = rng.integers(0, 255, (210, 590, 3), dtype=np.uint8)
    frames = [strip[:, x:x+300].copy() for x in (0, 140, 275)]
    cfg = load_config(overrides={"multi_stitch": {"projection": "planar"},
                                 "auto_router": {"enabled": True, "policy": "local_only"}})
    pipe = StitchPipeline(cfg)
    r = pipe.run_many(frames, use_ai=False)
    assert r.metrics["auto_router_source_mode"] == "registered_pair_mosaic"
    assert r.router_source_pair[2].shape == r.final_image.shape[:2] and r.router_source_pair[2].any()
    save_run(tmp_path, r, cfg)
    restored, _ = load_run(tmp_path)
    for expected, actual in zip(r.router_source_pair, restored.router_source_pair, strict=True):
        np.testing.assert_array_equal(expected, actual)
    r2 = pipe.run(frames[0], frames[-1], prepared=restored)
    assert r2.metrics["auto_router_decision"] == r.metrics["auto_router_decision"]
    np.testing.assert_array_equal(r2.defect_heatmap, r.defect_heatmap)
