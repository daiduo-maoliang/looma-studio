"""Public v2.1 contracts: exercise combinations, not just isolated feature flags."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import yaml

from xiyuan_mvp import cli
from xiyuan_mvp.config import load_config, validate_config
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.pipeline import StitchPipeline
from xiyuan_mvp.run_io import load_run, save_run
from xiyuan_mvp.types import RegistrationResult


ROOT = Path(__file__).resolve().parents[1]


def test_packaged_and_documented_defaults_cover_all_three_features():
    path = ROOT / "configs/default.yaml"
    # Check the shipped *document* too: load_config silently inherits missing
    # sections from the package, which could hide a stale sample config.
    document = yaml.safe_load(path.read_text("utf-8"))
    cfg = load_config(path)
    packaged = load_config()
    validate_config(cfg)
    expected = {
        "dynamic_ghost": {"motion_aware_seam": False, "engine": "fast_local", "checkpoint_dir": None},
        "video_panorama": {"target_overlap": .57, "reject_blur": True, "straighten": True,
                           "outpaint_mode": "fast_local"},
        "hdr_color_harmony": False,
    }
    layered = {"ransac_threshold": 3., "min_secondary": 12, "grid_rows": 32, "grid_cols": 32}
    for config in (document, cfg, packaged):
        for key, value in expected.items():
            assert config[key] == value
        assert config["registration"]["layered_parallax"] == layered
        assert config["registration"]["warp_mode"] == "homography"


@pytest.fixture
def registered(monkeypatch):
    # Constant vertical illumination pattern repeated across the scene; thus
    # any horizontal brightness jump is introduced by the rendering pipeline.
    h, w = 124, 276
    y, x = np.indices((h, w))
    luma = 106 + 23*np.sin(y/5) + 5*np.cos(y/3)
    neutral = np.dstack((luma, luma, luma))
    a, b = [np.uint8(np.clip(np.rint(neutral * gains), 0, 255))
            for gains in ([1.65, 1.47, 1.34], [.58, .67, .75])]
    # Complementary clipped sky in the overlap, with independent good texture
    # in B. Keep the central measurement strip unclipped.
    a[:25] = 255
    ma, mb = [np.uint8(mask)*255 for mask in (x < 213, x >= 62)]
    a[ma == 0] = b[mb == 0] = 0
    reg = RegistrationResult(a, b, a, b, ma, mb, ma & mb, np.eye(3), np.eye(3), a.copy())
    monkeypatch.setattr("xiyuan_mvp.pipeline.register_images", lambda *args, **kwargs: reg)
    return reg


def _optimal(**overrides):
    return load_config(overrides={"clear_fusion": {"mode": "optimal_multiband", "multiband_levels": 4},
                                  **overrides})


def test_extreme_exposure_and_temperature_with_optimal_cut_has_no_step(registered):
    reg = registered
    cfg = _optimal(hdr_color_harmony=True)
    result = StitchPipeline(cfg).run(reg.image_a, reg.image_b)
    assert result.metrics["clear_fusion_method"] == "hdr_exposure_fusion"
    assert result.metrics["clear_bands"] == 4
    assert result.seam_mask.any() and not result.seam_mask[reg.overlap_mask == 0].any()
    # Same underlying wall on both sides. Measure on exclusive support, not a
    # metadata field or a point conveniently far from the ownership boundary.
    raw_gap = reg.canvas_a[40:110, 20:30].mean((0, 1)) - reg.canvas_b[40:110, -30:-20].mean((0, 1))
    strip = result.final_image[40:110].astype(float)
    residual = strip[:, 20:30].mean((0, 1)) - strip[:, -30:-20].mean((0, 1))
    assert raw_gap.min() > 50 and np.abs(residual).max() < .16 * raw_gap.max()
    assert np.abs(np.diff(strip.mean(axis=0), axis=0)).max() < 7
    assert strip[:, 100, 1].std() > 10  # no uniform-fill false pass


def test_prepared_reuse_rebuilds_motion_and_hdr_without_stale_pixels(registered):
    reg = registered
    cfg = _optimal()
    pipe = StitchPipeline(cfg)
    plain = pipe.run(reg.image_a, reg.image_b)
    cfg["hdr_color_harmony"] = True
    cfg["dynamic_ghost"]["motion_aware_seam"] = True
    enhanced = pipe.run(reg.image_a, reg.image_b, prepared=plain)
    assert enhanced.registration is plain.registration
    assert enhanced.metrics["clear_motion_aware"] and enhanced.metrics["hdr_color_harmony"]
    assert not np.array_equal(plain.final_image, enhanced.final_image)
    cfg["dynamic_ghost"]["motion_aware_seam"] = False
    hdr_only = pipe.run(reg.image_a, reg.image_b, prepared=enhanced)
    assert not hdr_only.metrics.get("clear_motion_aware")
    cfg["hdr_color_harmony"] = False
    restored = pipe.run(reg.image_a, reg.image_b, prepared=hdr_only)
    assert restored.metrics["clear_fusion_method"] == "optimal_multiband"
    np.testing.assert_array_equal(restored.final_image, plain.final_image)
    np.testing.assert_array_equal(restored.seam_mask, plain.seam_mask)


def test_default_pair_never_dispatches_optional_processing(registered, monkeypatch):
    from xiyuan_mvp.clear_fusion import fuse

    def unexpected(*args, **kwargs):
        pytest.fail("opt-in processing ran in the default path")

    for method in ("hdr_exposure_fusion.fuse_hdr_pair", "dynamic_ghost_cleaner.detect_moving_objects",
                   "layered_parallax.warp_layered_parallax", "auto_seam_router.detect_seam_defects"):
        monkeypatch.setattr("xiyuan_mvp." + method, unexpected)
    reg = registered
    cfg = load_config()
    result = StitchPipeline(cfg).run(reg.image_a, reg.image_b)
    # Legacy default base (adaptive detail); no optional synthesis of new
    # pixels and no change of byte representation for default users.
    reference, _ = fuse(reg, cfg["clear_fusion"])
    np.testing.assert_array_equal(result.final_image, reference)
    assert result.seam_mask is None and not result.has_processed_output


def test_two_plane_hdr_routes_measured_motion_before_border_fill(monkeypatch):
    from xiyuan_mvp import layered_parallax, registration

    # Supply deterministic correspondences instead of relying on a particular
    # OpenCV feature detector. RANSAC, mesh rendering, cut, HDR, routing and
    # outpainting all run on their real implementations.
    def grid(xs, ys):
        return np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)

    far = grid(np.arange(20, 375, 18), np.arange(18, 123, 14))
    near = grid(np.arange(72, 278, 17), np.arange(192, 280, 16))
    b_pts = np.vstack((far, near))
    a_pts = np.vstack((far + [24, 9], near + [79, 14]))

    def kps(p):
        return [cv2.KeyPoint(float(x), float(y), 1.) for x, y in p]

    matches = [cv2.DMatch(i, i, 0.) for i in range(len(b_pts))]
    monkeypatch.setattr(registration, "_detect_matches",
                        lambda *a, **k: (kps(a_pts), kps(b_pts), matches, "SIFT"))
    masks = []
    cut = layered_parallax._layered_cut

    def observe(*args, **kwargs):
        masks.append(kwargs.get("motion_mask"))
        return cut(*args, **kwargs)

    monkeypatch.setattr(layered_parallax, "_layered_cut", observe)
    a = np.full((320, 440, 3), 102, np.uint8)
    b = np.full_like(a, 114)
    a[45:88, 159:180] = (20, 45, 213)
    b[35:78, 224:245] = (20, 45, 213)
    cfg = _optimal(hdr_color_harmony=True, registration={"warp_mode": "layered_parallax"},
                   dynamic_ghost={"motion_aware_seam": True}, outpainting={"mode": "fast_local"},
                   auto_router={"enabled": True, "policy": "local_only"})
    result = StitchPipeline(cfg).run(a, b, use_ai=False)
    m = result.metrics
    assert m["warp_mode_applied"] == "layered_parallax" and m["folded_cells"] == 0
    assert len(masks) == 1 and masks[0] is not None
    assert np.count_nonzero(masks[0]) == m["clear_motion_pixels"] > 100
    assert m["clear_fusion_method"] == "hdr_exposure_fusion" and m["clear_motion_aware"]
    assert m["auto_router_source_mode"] == "registered_pair" and not m["auto_router_executed"]
    assert not result.auto_repair_mask[result.registration.overlap_mask == 0].any()
    assert m["outpainting"]["valid_changed_pixels"] == 0 and m["outpainting"]["outpainted_area_pct"] > 0
    valid = result.valid_mask != 0
    np.testing.assert_array_equal(result.final_image[valid], result.repair_base_image[valid])


def test_hdr_donor_recovery_cannot_overrule_motion_ownership():
    from xiyuan_mvp.hdr_exposure_fusion import fuse_exposure_mertens_overlap

    # A clipped geometric owner and an otherwise excellent donor. Inside
    # the marked moving foreground the donor is a different instant, so HDR
    # must not take its texture; away from that mark it still should.
    y, x = np.indices((115, 220))
    good = np.uint8(np.rint(143 + 22*np.cos(x/7+y/8)))
    b = cv2.cvtColor(good, cv2.COLOR_GRAY2BGR)
    a = np.full_like(b, 255)
    owner = np.ones(good.shape, bool)
    valid = np.full_like(good, 255)
    motion = np.zeros_like(good)
    motion[25:90, 20:90] = 255
    free, free_owner = fuse_exposure_mertens_overlap(a, b, valid, valid, owner, return_owner=True)
    kept, kept_owner = fuse_exposure_mertens_overlap(a, b, valid, valid, owner,
                                                     protected_mask=motion, return_owner=True)
    protected = np.s_[38:76, 35:74]
    clear = np.s_[30:81, 144:192]
    assert not free_owner[protected].any() and kept_owner[protected].all()
    assert not kept_owner[clear].any()
    assert np.mean(kept[protected]) > np.mean(free[protected]) + 65
    np.testing.assert_allclose(kept[clear], b[clear], atol=2)


def test_clone_after_hdr_keeps_protected_pixels_and_reopens_losslessly(registered, tmp_path):
    reg = registered
    # Separate poses of the same actor; explicit mask requests removal of
    # only the second, outside the overlap (not a repair-mask operation).
    reg.canvas_a[45:85, 12:28] = (22, 44, 216)
    reg.canvas_b[45:85, 244:260] = (22, 44, 216)
    cfg = _optimal(hdr_color_harmony=True, dynamic_ghost={"motion_aware_seam": True})
    pipe = StitchPipeline(cfg)
    original = pipe.run(reg.image_a, reg.image_b)
    mask = np.zeros_like(reg.mask_a)
    mask[43:87, 242:262] = 255
    edited = pipe.erase_clone(original, mask)
    np.testing.assert_array_equal(edited.final_image[mask == 0], original.final_image[mask == 0])
    assert np.any(edited.final_image[mask != 0] != original.final_image[mask != 0])
    save_run(tmp_path, edited, cfg)
    reopened, report = load_run(tmp_path)
    np.testing.assert_array_equal(reopened.clone_mask, mask)
    np.testing.assert_array_equal(reopened.final_image, edited.final_image)
    assert report["config"]["hdr_color_harmony"] and report["metrics"]["clear_motion_aware"]
    assert report["metrics"]["dynamic_clone"]["protected_changed_pixels"] == 0


def _scene(height, width):
    rng = np.random.default_rng(1921)
    gray = cv2.GaussianBlur(rng.integers(34, 196, (height, width), np.uint8), (3, 3), .68)
    for _ in range(width // 2):
        x, y = map(int, rng.integers([0, 0], [width, height]))
        cv2.rectangle(gray, (x, y), (x+13, y+17), int(rng.integers(35, 195)), -1)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    w, h, distance = 320, 180, 390
    scene = _scene(h, w + distance)
    path = tmp_path_factory.mktemp("sweep-hdr") / "sweep.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
    assert writer.isOpened(), "The desktop release needs an MP4 writer/reader"
    try:
        for t in np.linspace(0, 1, 66):
            x = round(t*distance)
            # Gradual sun/shade transition and color cast, not a spatial
            # gradient in the scene. Preserve unclipped common references.
            gains = np.array([1.4-.68*t, 1.28-.60*t, 1.17-.42*t])
            frame = np.uint8(np.clip(np.rint(scene[:, x:x+w]*gains), 0, 255))
            writer.write(frame)
    finally:
        writer.release()
    return path, scene


def test_mp4_drifting_exposure_to_hdr_multiband_panorama(video, tmp_path):
    from xiyuan_mvp.video_panorama import stitch_video_panorama

    path, truth = video
    cfg = _optimal(hdr_color_harmony=True)
    result = stitch_video_panorama(path, tmp_path, config=cfg, outpaint_mode="off")
    receipt = json.loads((tmp_path/"video_run.json").read_text("utf-8"))
    m = receipt["stitch"]
    assert receipt["options"]["hdr_color_harmony"] and m["hdr_color_harmony"]
    assert m["clear_fusion_method"] == "hdr_exposure_fusion" and m["clear_bands"] == 4
    assert len(result.selection.frames) >= 3 and m["sequence_scale"] == 1
    output = read_image(tmp_path/"panorama.png")
    np.testing.assert_array_equal(output, result.final_image)
    h, w = output.shape[:2]
    assert w >= truth.shape[1]*.95 and result.stitch_result.valid_mask.all()
    # Match against pre-encode ground truth *at* the ownership boundaries.
    # NCC checks structure, and independent patch means measure drift: a
    # seam can have perfect NCC despite a jump in exposure.
    pg, gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (output, truth)]
    cuts = np.flatnonzero(result.stitch_result.seam_mask[h//2])
    assert len(cuts) >= 2
    offsets, gains = [], []
    cols = np.r_[40, cuts[::max(1, len(cuts)//8)], w-40]
    for c in cols:
        left = int(np.clip(c - 32, 0, w-64))
        patch = pg[h//2-24:h//2+24, left:left+64]
        _, ncc, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED))
        assert ncc > .88
        offsets.append(x-left)
        gains.append(patch.mean()/gray[y:y+48, x:x+64].mean())
    assert np.ptp(offsets) <= 3 and np.ptp(gains) < .19


def test_cli_help_and_video_photo_exclusion(capsys):
    with pytest.raises(SystemExit) as status:
        cli.main(["--help"])
    assert status.value.code == 0
    help_text = capsys.readouterr().out
    for name in ("image_a", "image_b", "more_images", "--video", "--no-deblur", "--hdr-color-harmony",
                 "--motion-aware-seam", "--optimal-seam", "--clone-mask", "layered_parallax", "--projection"):
        assert name in help_text
    with pytest.raises(SystemExit) as error:
        cli.main(["left.png", "right.png", "--video", "sweep.mp4", "--hdr-color-harmony"])
    assert error.value.code == 2


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("v21-photos")
    world = _scene(180, 590)
    paths = []
    for i, offset in enumerate((0, 135, 270)):
        path = folder / f"{i}.png"
        write_image(path, world[:, offset:offset+320])
        paths.append(str(path))
    return paths


def test_cli_pair_feature_flags_reach_registration_and_render(photos, tmp_path):
    args = [photos[0], "--motion-aware-seam", photos[1], "--warp-mode", "layered_parallax",
            "--optimal-seam", "--hdr-color-harmony", "--output-dir", str(tmp_path)]
    assert cli.main(args) == 0
    result, report = load_run(tmp_path)
    assert report["metrics"]["warp_mode_requested"] == "layered_parallax"
    assert result.metrics["clear_fusion_method"] == "hdr_exposure_fusion" and result.metrics["clear_motion_aware"]
    assert result.final_image.shape[1] >= 450 and result.seam_mask.any()


def test_cli_multi_preserves_native_sequence_and_hdr(photos, tmp_path):
    assert cli.main([*photos, "--projection", "planar", "--hdr-color-harmony",
                     "--output-dir", str(tmp_path)]) == 0
    result, report = load_run(tmp_path)
    assert report["config"]["hdr_color_harmony"] and result.metrics["sequence_count"] == len(photos)
    assert result.metrics["clear_fusion_method"] == "hdr_exposure_fusion"
    assert result.final_image.shape[1] >= 577 and result.seam_mask.any()


def test_offscreen_workspace_round_trip_and_video_hdr_handoff(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from xiyuan_mvp.gui import XiyuanStudio

    app = QApplication.instance() or QApplication([])
    window = XiyuanStudio(output_root=tmp_path)
    try:
        window.show()
        window.hdr_color_harmony.setChecked(True)
        window.motion_aware.setChecked(True)
        window.warp_mode.setCurrentIndex(window.warp_mode.findData("layered_parallax"))
        for name in ("multi", "batch", "pair", "video"):
            idx = window.work_mode.findData(name)
            assert idx >= 0
            window.work_mode.setCurrentIndex(idx)
            app.processEvents()
            assert window.work_mode.currentData() == name
        dialog = window.video_dialog
        assert dialog.isVisible() and dialog.hdr_color_harmony.isChecked()
        dialog.close()
        app.processEvents()
        assert window.work_mode.currentData() == "pair"
        window._sync_config()
        assert window.config["hdr_color_harmony"] and window.config["dynamic_ghost"]["motion_aware_seam"]
        assert window.config["registration"]["warp_mode"] == "layered_parallax"
    finally:
        window.close()


def test_offline_studio_self_check_is_an_executable_acceptance_test(tmp_path):
    dest = tmp_path / "studio.json"
    proc = subprocess.run([sys.executable, "-m", "xiyuan_mvp.studio_self_check", "--output", str(dest)],
                          cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT),
                                             "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1"},
                          capture_output=True, timeout=90)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    report = json.loads(dest.read_text("utf-8"))
    assert report["status"] == "passed" and report["qt_platform"] == "offscreen" and report["network_guard"]
    assert set(report["workspaces"]) == {"pair", "multi", "batch", "video"}
    assert report["seam_pixels"] > 0 and read_image(dest.parent / report["panorama_png"]).std() > 12
