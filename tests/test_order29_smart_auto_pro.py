"""Image-level contracts for the opt-in controller (no provider or downloads)."""
import json

import cv2
import numpy as np
import pytest

from xiyuan_mvp import smart_auto_pro as pro
from xiyuan_mvp.auto_pro_appearance import diagnose_focus, diagnose_light
from xiyuan_mvp.errors import CancelledError, RegistrationError, StitchError
from xiyuan_mvp.image_io import write_image
from xiyuan_mvp.lens_undistort import distort_image_radial
from xiyuan_mvp.pipeline import StitchPipeline


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(63821)
    im = np.full((356, 558, 3), 118.)
    for step, spread in ((19, 27), (7, 29), (3, 12)):
        noise = rng.normal(0, spread, (356//step, 558//step, 3))
        im += cv2.resize(noise, im.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    return im.clip(16, 234).astype("uint8")


def pair(scene):
    return scene[:, :414].copy(), scene[:, 116:530].copy()


def entry(result, module):
    return next(item for item in result.decision_trace if item["module"] == module)


@pytest.fixture(scope="module")
def ordinary(scene):
    return pro.diagnose_and_stitch_auto_pro(*pair(scene))


def test_normal_path_is_pixel_identical_to_default_and_has_no_optional_engines(scene, ordinary):
    baseline = StitchPipeline().run(*pair(scene))
    assert ordinary.plan.enabled_modules == []
    np.testing.assert_array_equal(baseline.final_image, ordinary.final_image)
    np.testing.assert_array_equal(baseline.registration.mask_b, ordinary.stitch_result.registration.mask_b)
    assert ordinary.plan.warp_mode == "homography"


def test_chinese_ledger_covers_every_stage_and_actual_action(ordinary):
    trace = ordinary.to_report()["decision_trace"]
    expected = {"extreme_matching", "auto_lens_undistort", "global_homography", "apap",
                "layered_parallax", "hdr_color_harmony", "dynamic_ghost_cleaner", "fast_hierarchical_seam",
                "tiled_multiband", "detail_enhance_warped", "cloud_seam_repair", "auto_seam_router", "audit_panorama"}
    assert len(trace) == len(expected) and {d["module"] for d in trace} == expected
    assert [d["stage"] for d in trace] == sorted(d["stage"] for d in trace)
    for row in trace:
        assert row["status"] == ("已启用" if row["enabled"] else "已跳过")
        assert row["evidence"] and any("\u4e00" <= c <= "\u9fff" for c in row["reason"])
    report = json.loads(json.dumps(ordinary.stitch_result.metrics["auto_pro"], allow_nan=False))
    assert report == json.loads(json.dumps(ordinary.to_report()))


def test_audit_describes_delivered_pixels_and_true_acquisition_support(ordinary):
    assert pro.audit_stitch(ordinary.stitch_result) == ordinary.audit
    assert len(ordinary.audit["scores"]) == 6
    assert ordinary.audit["details"]["border_integrity"]["valid_pixels"] == cv2.countNonZero(
        ordinary.stitch_result.valid_mask)


def test_file_names_do_not_steer_decisions_or_enter_report(tmp_path, scene, ordinary):
    files = [tmp_path/"night_hdr_secret.png", tmp_path/"barrel_person_private.png"]
    for path, image in zip(files, pair(scene), strict=True):
        write_image(path, image)
    other = pro.diagnose_and_stitch_auto_pro(*files)
    assert ordinary.plan.enabled_modules == other.plan.enabled_modules
    np.testing.assert_array_equal(other.final_image, ordinary.final_image)
    text = json.dumps(other.to_report())
    assert not any(p.stem in text for p in files)


def test_extreme_dark_recovered_with_known_displacement(scene):
    a, b = pair(scene)
    result = pro.diagnose_and_stitch_auto_pro((a*.08).astype("B"), (b*.08).astype("B"))
    rescue = entry(result, "extreme_matching")
    assert rescue["enabled"] and rescue["evidence"]["selected_stage"] >= 2
    points = np.float64([[[10, 10]], [[250, 270]], [[200, 75]]])
    projected = cv2.perspectiveTransform(points, result.stitch_result.registration.homography_b_to_a)
    np.testing.assert_allclose(projected, points+[116, 0], atol=1)


def test_two_camera_barrel_requires_large_reduction_in_held_out_error(scene):
    a, b = (distort_image_radial(im, -.26) for im in pair(scene))
    result = pro.diagnose_and_stitch_auto_pro(a, b)
    lens = entry(result, "auto_lens_undistort")
    assert lens["enabled"] and lens["evidence"]["after_rmse"] < .65*lens["evidence"]["before_rmse"]
    assert result.stitch_result.registration.metrics["radial_distortion"]["accepted"]
    assert not entry(result, "apap")["enabled"]  # don't correct the same error twice


def test_exposure_and_color_compensation_reduces_measured_final_color_step(scene):
    a, b = pair(scene)
    a = (a*np.array([.62, .70, .82])).astype("B")
    b = np.clip(b*np.array([1.25, 1.10, 1.02]), 0, 255).astype("B")
    result = pro.diagnose_and_stitch_auto_pro(a, b)
    assert entry(result, "hdr_color_harmony")["enabled"]
    assert not entry(result, "dynamic_ghost_cleaner")["enabled"]
    def step(stitch):
        reg = stitch.registration
        lab = cv2.cvtColor(stitch.final_image.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
        exclusive = [(one > 0) & (other == 0) for one, other in
                     ((reg.mask_a, reg.mask_b), (reg.mask_b, reg.mask_a))]
        return np.linalg.norm(np.median(lab[exclusive[0]], axis=0)-np.median(lab[exclusive[1]], axis=0))
    assert step(result.stitch_result) < .70*step(StitchPipeline().run(a, b))


def test_motion_is_localized_and_never_authorizes_clone_erasure(scene):
    a, b = pair(scene)
    cv2.rectangle(a, (174, 128), (208, 198), (12, 45, 210), -1)
    cv2.rectangle(b, (119, 128), (153, 198), (12, 45, 210), -1)
    r = pro.diagnose_and_stitch_auto_pro(a, b)
    motion = entry(r, "dynamic_ghost_cleaner")
    assert motion["enabled"] and motion["evidence"]["protected_pixels"] >= 35*70
    assert not entry(r, "hdr_color_harmony")["enabled"]
    assert r.stitch_result.clone_mask is None and r.stitch_result.seam_mask is not None
    assert not r.stitch_result.metrics["use_ai"]


def test_clipped_black_overlap_is_not_evidence_of_camera_response(ordinary):
    from dataclasses import replace
    reg = ordinary.stitch_result.registration
    hdr, info = diagnose_light(replace(reg, canvas_b=np.zeros_like(reg.canvas_b)))
    assert not hdr and info["usable"] == 0 and info["delta_L"] is None


def test_focus_compares_same_coordinates_and_ignores_motion(ordinary):
    from dataclasses import replace
    reg = ordinary.stitch_result.registration
    reg = replace(reg, canvas_b=cv2.GaussianBlur(reg.canvas_b, (9, 9), 1.8))
    assert diagnose_focus(reg, None)[0]
    selected, info = diagnose_focus(reg, reg.overlap_mask)
    assert not selected and info["textured_patches"] == 0


def test_detail_restoration_changes_only_warped_owner_pixels(scene):
    from xiyuan_mvp.clear_fusion import fuse_optimal
    from xiyuan_mvp.config import load_config
    from xiyuan_mvp.optimal_seam import registered_ownership
    a, b = pair(scene)
    r = pro.diagnose_and_stitch_auto_pro(a, cv2.GaussianBlur(b, (9, 9), 1.65))
    assert entry(r, "detail_enhance_warped")["enabled"]
    reg = r.stitch_result.registration
    before, _, _ = fuse_optimal(reg, load_config()["clear_fusion"])
    owner_a, _, _ = registered_ownership(reg)
    np.testing.assert_array_equal(before[owner_a], r.final_image[owner_a])
    assert np.any(before[~owner_a] != r.final_image[~owner_a])


def test_physical_large_canvas_selects_real_hierarchical_and_tiled_backends(scene):
    # Full-sized images, real geometry and real native blend (not a cfg flag test).
    wide = cv2.resize(scene, (2360, 1540), interpolation=cv2.INTER_CUBIC)
    r = pro.diagnose_and_stitch_auto_pro(wide[:, :1740], wide[:, 665:])
    assert 3_500_000 < r.final_image.shape[0]*r.final_image.shape[1]
    assert entry(r, "fast_hierarchical_seam")["evidence"]["backend"] == "fast_hierarchical"
    assert entry(r, "tiled_multiband")["evidence"]["backend"] == "tiled_multiband"
    assert r.stitch_result.seam_mask is not None


def test_blank_pair_fails_closed_without_manufacturing_a_panorama():
    blank = np.full((128, 160, 3), 128, "B")
    with pytest.raises(RegistrationError):
        pro.diagnose_and_stitch_auto_pro(blank, blank)


def test_cancelled_before_decoding_does_not_touch_inputs():
    with pytest.raises(CancelledError):
        pro.diagnose_and_stitch_auto_pro(None, None, cancelled=lambda: True)


def test_cloud_consent_must_be_boolean(scene):
    with pytest.raises(ValueError, match="allow_cloud_ai"):
        pro.diagnose_and_stitch_auto_pro(*pair(scene), allow_cloud_ai="false")


def test_invalid_input_is_rejected_without_opencv_assertion(scene):
    with pytest.raises(StitchError, match="uint8 BGR"):
        pro.diagnose_and_stitch_auto_pro(scene.astype(float), scene)


@pytest.mark.parametrize("consent,available", [(False, True), (True, False), (True, True)])
def test_router_requires_consent_and_availability_never_exports_exterior(
        ordinary, monkeypatch, consent, available):
    from xiyuan_mvp import auto_seam_router, cloud_seam_repair
    from xiyuan_mvp.config import load_config
    stitch = ordinary.stitch_result
    reg = stitch.registration
    roi = np.zeros_like(reg.mask_a)
    roi[120:150, 190:210] = 255
    scan = dict(auto_repair_mask=roi, boxes=[(190, 120, 20, 30)], windows=6,
                persistence={"sustained": True}, subscores={"edge_break": .90}, defect_score=.91)
    monkeypatch.setattr(pro, "detect_seam_defects", lambda *a, **k: scan)
    lookups, calls = [], []
    def lookup():
        lookups.append(True)
        return available
    def edit(base, mask):
        calls.append(True)
        # 48 px of authentic context on each side; not a full panorama even
        # when the provider uses a larger (padded/resampled) request format.
        assert base.shape[:2] == (30+96, 20+96)
        np.testing.assert_array_equal(mask, roi[72:198, 142:258])
        return np.clip(base.astype(int)+1, 0, 255).astype("B"), {}
    monkeypatch.setattr(auto_seam_router, "_project_cloud_available", lookup)
    monkeypatch.setattr(cloud_seam_repair, "repair_seam", edit)
    plan = pro.AutoProPlan()
    final, _, accepted = pro._route(reg, stitch.final_image, stitch.mask, None, stitch.valid_mask,
                                    load_config()["auto_router"], consent, plan.record, lambda *a: None)
    assert bool(lookups) == consent and bool(calls) == (consent and available)
    assert accepted == (consent and available)
    np.testing.assert_array_equal(final[roi == 0], stitch.final_image[roi == 0])
    assert plan.decision_trace[0]["evidence"]["boxes_xywh"] == [[190, 120, 20, 30]]


def test_disconnected_distant_defects_do_not_authorize_whole_photo(ordinary, monkeypatch):
    from xiyuan_mvp import auto_seam_router
    from xiyuan_mvp.config import load_config
    stitch = ordinary.stitch_result
    hard = np.zeros_like(stitch.valid_mask)
    boxes = [(150, 48, 8, 12), (365, 288, 8, 12)]
    for x, y, w, h in boxes:
        hard[y:y+h, x:x+w] = 255
    monkeypatch.setattr(pro, "detect_seam_defects", lambda *a, **k: dict(
        auto_repair_mask=hard, boxes=boxes, windows=28, persistence={"sustained": True},
        subscores={"edge_break": .93}, defect_score=.91))
    monkeypatch.setattr(auto_seam_router, "_project_cloud_available",
                        lambda: pytest.fail("a nonlocal edit must not even probe cloud credentials"))
    plan = pro.AutoProPlan()
    out, _, accepted = pro._route(stitch.registration, stitch.final_image, stitch.mask, None,
                                  stitch.valid_mask, load_config()["auto_router"], True,
                                  plan.record, lambda *a: None)
    assert not accepted and np.array_equal(out, stitch.final_image)
    assert len(plan.decision_trace[0]["evidence"]["boxes_xywh"]) == 2
    assert not plan.decision_trace[-1]["evidence"]["attempted"]


def test_published_receipts_cross_check_actual_arms_and_denominators():
    # No external originals / downloads required to verify the published ledger.
    import csv
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "outputs/order29-smart-auto-pro-20261129"
    report = json.loads((root/"auto_pro_report.json").read_text("utf-8"))
    with (root/"auto_pro_metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["case"], r["method"]): r for r in csv.DictReader(f)}
    assert len(rows) == 20 and len({r["id"] for r in report["cases"]}) == 10
    tp = fp = fn = 0
    for case in report["cases"]:
        for method in ("baseline", "auto_pro"):
            arm = case[method]
            table = rows[case["id"], method]
            assert (table["registered"] == "True") == arm["success"]
            assert float(table["seconds"]) == arm["seconds"] >= 0
            if arm["success"]:
                assert len(arm["audit"]["scores"]) == 6
                assert float(table["overall_score"]) == arm["audit"]["overall_score"]
                assert (root/arm["preview"]).is_file()
            else:
                assert arm["audit"] is None and table["overall_score"] == ""
        auto = case["auto_pro"]
        predicted = {"parallax" if k in ("layered_parallax", "apap") else k for k in auto["enabled_modules"]}
        expected = set(case["decisions"]["expected_families"])
        tp += len(predicted & expected)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
        if auto["success"]:
            assert auto["enabled_modules"] == [
                d["module"] for d in auto["decision_trace"] if d["enabled"] and d["module"] not in
                {"global_homography", "auto_seam_router", "audit_panorama"}]
        if case["pixel_identical"]:
            assert auto["final_bgr_sha256"] == case["baseline"]["final_bgr_sha256"]
    summary = report["summary"]
    assert (tp, fp, fn) == (summary["tp"], summary["fp"], summary["fn"])
    assert summary["precision"] == pytest.approx(tp/(tp+fp))
    assert summary["recall"] == pytest.approx(tp/(tp+fn))
