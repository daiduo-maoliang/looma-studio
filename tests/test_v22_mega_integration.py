"""Release acceptance at the boundaries between the v2.2 engines (offline)."""
import base64
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Thread

import cv2
import numpy as np
import pytest
import yaml

from xiyuan_mvp import __version__, cli
from xiyuan_mvp.config import load_config, validate_config
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.pipeline import StitchPipeline
from xiyuan_mvp.types import RegistrationResult


ROOT = Path(__file__).resolve().parents[1]
PERF = dict(fast_hierarchical_seam=True, tiled_multiband=True, detail_enhance_warped=True)
MODULES = {"dynamic_ghost_cleaner", "layered_parallax", "video_panorama", "hdr_exposure_fusion",
           "spherical_pano", "perf_engine", "seam_detail_enhancer", "interactive_seam",
           "project_io", "web_studio"}


def test_release_ships_all_six_engine_defaults_in_both_yamls():
    path = ROOT / "configs/default.yaml"
    for cfg in (yaml.safe_load(path.read_text("utf-8")), load_config(path), load_config()):
        assert cfg["registration"]["warp_mode"] == "homography"
        assert cfg["registration"]["layered_parallax"] == {
            "ransac_threshold": 3., "min_secondary": 12, "grid_rows": 32, "grid_cols": 32}
        assert cfg["dynamic_ghost"] == dict(motion_aware_seam=False, engine="fast_local", checkpoint_dir=None)
        assert cfg["video_panorama"] == dict(target_overlap=.57, reject_blur=True, straighten=True,
                                             outpaint_mode="fast_local")
        assert cfg["hdr_color_harmony"] is False
        assert cfg["perf_engine"] == dict.fromkeys(PERF, False)
        assert cfg["spherical_360"]["fov_deg"] is None and cfg["spherical_360"]["width"] is None
        assert cfg["web_studio"] == {"host": "127.0.0.1", "port": 8765}
    validate_config(load_config(path))


def _texture(height, width):
    rng = np.random.default_rng(2216)
    grid = rng.integers(36, 191, (height, width), dtype=np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(grid, (3, 3), .64), cv2.COLOR_GRAY2BGR)


@pytest.fixture
def reg(monkeypatch):
    # Registration is known; all seam/photometric/fusion code executes. B is
    # deliberately softer and darker so a no-op detail or HDR path cannot pass.
    h, w = 137, 731
    scene = _texture(h, w)
    a = np.uint8(scene.astype(float) * 1.25)
    b = np.uint8(cv2.GaussianBlur(scene, (5, 5), .92).astype(float) * .76)
    ma = np.zeros((h, w), np.uint8)
    mb = np.zeros_like(ma)
    ma[:, :520] = mb[:, 197:] = 255
    a[ma == 0] = b[mb == 0] = 0
    rr = RegistrationResult(a, b, a, b, ma, mb, ma & mb, np.eye(3), np.eye(3), a.copy())
    monkeypatch.setattr("xiyuan_mvp.pipeline.register_images", lambda *args, **kwargs: rr)
    return rr


def mega_config(**overrides):
    return load_config(overrides={"hdr_color_harmony": True, "perf_engine": PERF, **overrides})


def test_hdr_fast_seam_tiled_blend_and_detail_preserve_anchor(reg):
    full = StitchPipeline(mega_config()).run(reg.image_a, reg.image_b)
    plain = StitchPipeline(mega_config(perf_engine={**PERF, "detail_enhance_warped": False})).run(
        reg.image_a, reg.image_b)
    a_only, b_only = reg.mask_a > reg.mask_b, reg.mask_b > reg.mask_a
    assert full.metrics["perf_engine_flags"] == sorted(PERF)
    assert full.metrics["clear_fusion_method"] == "hdr_exposure_fusion"
    assert full.metrics["clear_seam_backend"] == "fast_hierarchical"
    assert full.metrics["clear_blend_backend"] == "tiled_multiband"
    assert full.metrics["clear_detail"]["gain"] > 0 and full.seam_mask.any()
    assert not full.seam_mask[reg.overlap_mask == 0].any()
    # HDR legitimately changes BOTH sources. The detail-stage lock must be
    # evaluated against *harmonized*, not raw, anchor pixels.
    np.testing.assert_array_equal(full.final_image[a_only], plain.final_image[a_only])
    assert np.any(full.final_image[b_only] != plain.final_image[b_only])
    before = abs(reg.canvas_a[a_only].mean() - reg.canvas_b[b_only].mean())
    after = abs(full.final_image[a_only].mean() - full.final_image[b_only].mean())
    assert before > 40 and after < .25 * before


def test_motion_ownership_survives_tiled_hdr_and_detail(reg):
    # Two asynchronous positions of one actor in the overlap.
    cv2.rectangle(reg.canvas_a, (285, 41), (305, 96), (18, 37, 238), -1)
    cv2.rectangle(reg.canvas_b, (335, 41), (355, 96), (18, 37, 238), -1)
    cfg = mega_config(dynamic_ghost={"motion_aware_seam": True})
    r = StitchPipeline(cfg).run(reg.image_a, reg.image_b)
    m = r.metrics
    assert m["clear_motion_aware"] and m["clear_motion_pixels"] > 300
    assert m["clear_seam_backend"] == "protected_graphcut" and m["clear_blend_backend"] == "tiled_multiband"
    assert m["hdr_color_harmony"] and np.any(r.seam_mask[reg.overlap_mask != 0])


def test_prepared_hdr_toggle_with_performance_kernels_matches_fresh(reg):
    pipe = StitchPipeline(mega_config())
    hdr = pipe.run(reg.image_a, reg.image_b)
    pipe.config["hdr_color_harmony"] = False
    replay = pipe.run(reg.image_a, reg.image_b, prepared=hdr)
    fresh = pipe.run(reg.image_a, reg.image_b)
    assert replay.registration is hdr.registration
    assert replay.metrics["clear_fusion_method"] == "optimal_multiband"
    assert np.any(hdr.final_image != replay.final_image)
    np.testing.assert_array_equal(replay.final_image, fresh.final_image)
    np.testing.assert_array_equal(replay.seam_mask, fresh.seam_mask)


@pytest.fixture(scope="module")
def sphere(tmp_path_factory):
    from scripts.order16_sources import virtual_ring

    root = tmp_path_factory.mktemp("v22-ring")
    chart = np.random.default_rng(1618).integers(32, 222, (160, 420, 3), np.uint8)
    views, truth = virtual_ring(cv2.resize(chart, (1500, 620), interpolation=cv2.INTER_CUBIC),
                                8, 2216, frame_wh=(320, 250), hfov=94., noise_dn=.5)
    files = [root / f"view{i}.png" for i in range(len(views))]
    for path, frame in zip(files, views):
        write_image(path, frame)
    config = root / "sphere.yaml"
    config.write_text(yaml.safe_dump({"spherical_360": {"fov_deg": truth["hfov_deg"], "width": 320}}),
                      encoding="utf-8")
    out = root / "artifacts"
    assert cli.main([str(files[0]), "--spherical-360", *map(str, files[1:]), "--config", str(config),
                     "--pano-width", "480", "--export-viewer-html", str(out / "viewer.html"),
                     "--export-tiny-planet", str(out / "planet.png"), "--output-dir", str(out)]) == 0
    return out


def _viewer_pixels(path):
    html = path.read_text("utf-8")
    assert "gl_FragColor" in html and not re.search(r"https?://", html, re.I)
    data, = re.findall(r'data:image/jpeg;base64,([A-Za-z0-9+/=]+)', html)
    return cv2.imdecode(np.frombuffer(base64.b64decode(data, validate=True), np.uint8), cv2.IMREAD_COLOR)


def test_spherical_cli_closed_loop_to_offline_viewer_and_planet(sphere):
    pano = read_image(sphere / "equirectangular.png")
    assert pano.shape == (240, 480, 3)  # explicit CLI width overrides config
    receipt = json.loads((sphere / "spherical.json").read_text("utf-8"))
    m = receipt["metrics"]
    assert m["focal_mode"] == "supplied" and m["bundle_adjust"] and m["observed_endpoint_overlap"]
    assert m["equator_coverage_deg"] == 360 and len(receipt["cameras"]) == 8
    assert read_image(sphere / "planet.png").std() > 20
    assert cv2.absdiff(_viewer_pixels(sphere / "viewer.html"), pano).mean() < 8


def test_sphere_chart_brush_recut_project_reopen_and_redisplay(sphere, tmp_path):
    from xiyuan_mvp.interactive_seam import UserBrushConstraints, prepare_brush_cache, stitch_with_user_brushes
    from xiyuan_mvp.pano_viewer_export import export_spherical_viewer_html
    from xiyuan_mvp.project_io import XiyuanProject, load_xiyuan_project, save_xiyuan_project

    # A .xiyuan stores a registered pair, not spherical camera poses. Edit two
    # overlapping longitude panels of the *actual* 2:1 output in chart space.
    pano = read_image(sphere / "equirectangular.png")
    h, w = pano.shape[:2]
    offset = w // 3
    left, right = pano[:, :w-offset].copy(), pano[:, offset:].copy()
    right[h//2-16:h//2+17] = cv2.add(right[h//2-16:h//2+17], (27, 18, 12, 0))
    transform = {"homography_b_to_a": [[1, 0, offset], [0, 1, 0], [0, 0, 1]],
                 "canvas_transform": np.eye(3).tolist(), "canvas_size": [w, h]}
    cache = prepare_brush_cache(left, right, registration=transform)
    initial = stitch_with_user_brushes(cache)
    path = initial.old_path
    x = int(np.median(path[path[:, 1] == h//2, 0]))
    keep = np.zeros((h, w), np.uint8)
    cv2.circle(keep, (x, h//2), 10, 255, -1)
    constraints = UserBrushConstraints(keep_right_mask=keep)
    painted = stitch_with_user_brushes(cache, constraints)
    assert painted.metrics["keep_right_compliance"] == 1 and not np.array_equal(painted.new_path, path)
    np.testing.assert_array_equal(painted.stitched_bgr[keep > 0], cache.canvas_b[keep > 0])
    assert np.any(painted.stitched_bgr[keep > 0] != initial.stitched_bgr[keep > 0])

    name = tmp_path / "retouched.xiyuan"
    save_xiyuan_project(name, XiyuanProject(left, right, cache.registration, constraints,
                                            metrics=painted.metrics, preview_bgr=painted.stitched_bgr))
    doc = load_xiyuan_project(name)
    assert doc.registration == cache.registration
    reopened = stitch_with_user_brushes(prepare_brush_cache(doc.left_bgr, doc.right_bgr,
                                                             registration=doc.registration), doc.constraints)
    np.testing.assert_array_equal(doc.constraints.keep_right_mask, keep)
    np.testing.assert_array_equal(reopened.new_path, painted.new_path)
    np.testing.assert_array_equal(reopened.stitched_bgr, painted.stitched_bgr)
    html = export_spherical_viewer_html(reopened.stitched_bgr, tmp_path / "reopened.html")
    assert cv2.absdiff(_viewer_pixels(html), painted.stitched_bgr).mean() < 8


def test_health_reports_live_package_version_and_all_six_engines(monkeypatch):
    import xiyuan_mvp
    from xiyuan_mvp.web_server import create_server

    def health(address):
        con = HTTPConnection(*address, timeout=8)
        try:
            con.request("GET", "/api/health")
            res = con.getresponse()
            assert res.status == 200
            return json.loads(res.read())
        finally:
            con.close()

    with create_server(port=0) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        worker.start()
        try:
            report = health(server.server_address)
            assert report["status"] == "ok" and report["version"] == __version__ == "2.2.0"
            assert MODULES <= report["modules"].keys() and all(report["modules"].values())
            # Guard against both a hard-coded literal and a stale module-level snapshot.
            monkeypatch.setattr(xiyuan_mvp, "__version__", "acceptance-probe")
            assert health(server.server_address)["version"] == "acceptance-probe"
        finally:
            server.shutdown()
            worker.join(5)


def test_cli_pair_perf_hdr_overlay_outpaint_round_trip(tmp_path):
    from xiyuan_mvp.run_io import load_run

    # Stagger the second frame in both dimensions: the valid-area-preserving
    # border fill now has a nonempty void to fill.
    world = _texture(195, 530)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    write_image(a, world[:160, :320])
    write_image(b, world[26:186, 160:480])
    out = tmp_path / "pair"
    assert cli.main([str(a), "--hdr-color-harmony", str(b), "--fast-hierarchical-seam",
                     "--tiled-multiband", "--detail-enhance-warped", "--defect-overlay",
                     "--outpaint", "fast_local", "--output-dir", str(out)]) == 0
    r, report = load_run(out)
    assert report["config"]["perf_engine"] == PERF and r.metrics["hdr_color_harmony"]
    assert r.defect_overlay is not None and r.seam_mask.any() and np.any(r.valid_mask == 0)
    assert r.metrics["outpainting"]["valid_changed_pixels"] == 0
    np.testing.assert_array_equal(r.final_image[r.valid_mask != 0], r.repair_base_image[r.valid_mask != 0])


def test_cli_video_route_with_hdr_not_spherical_or_web(monkeypatch, tmp_path):
    from xiyuan_mvp import video_panorama

    calls = []
    monkeypatch.setattr(video_panorama, "stitch_video_panorama", lambda *a, **kw: calls.append((a, kw)))
    out = tmp_path / "video"
    assert cli.main(["--video", "sweep.mp4", "--hdr-color-harmony", "--no-deblur",
                     "--target-overlap", ".63", "--no-straighten", "--output-dir", str(out)]) == 0
    (args, kw), = calls
    assert args == ("sweep.mp4", out) and kw["config"]["hdr_color_harmony"]
    assert kw["target_overlap"] == .63 and not kw["reject_blur"] and not kw["straighten"]
    assert not kw["cloud_confirmed"]


def test_cli_serve_loads_web_settings_without_entering_photo_parser(monkeypatch, tmp_path):
    from xiyuan_mvp import web_server

    cfg = tmp_path / "studio.yaml"
    cfg.write_text("web_studio: {host: localhost, port: 4401}", encoding="utf-8")
    seen = []
    monkeypatch.setattr(web_server, "serve", lambda *args: seen.append(args))
    assert cli.main(["serve", "--config", str(cfg)]) == 0
    assert cli.main(["serve", "--config", str(cfg), "--host", "127.0.0.1", "--port", "8765"]) == 0
    assert seen == [("localhost", 4401), ("127.0.0.1", 8765)]


def test_release_offscreen_desktop_self_check_reports_all_workspaces(tmp_path):
    report_path = tmp_path / "desktop.json"
    proc = subprocess.run([sys.executable, "-m", "xiyuan_mvp.studio_self_check", "--output", str(report_path)],
                          cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT),
                                             "QT_QPA_PLATFORM": "offscreen", "PYTHONUTF8": "1"},
                          capture_output=True, timeout=90)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    report = json.loads(report_path.read_text("utf-8"))
    assert report["version"] == __version__ and report["status"] == "passed" and report["network_guard"]
    assert report["qt_platform"] == "offscreen" and set(report["workspaces"]) == {"pair", "multi", "batch", "video"}
    assert report["outpainting"]["valid_changed_pixels"] == 0 and report["seam_pixels"] > 0
    assert list(read_image(tmp_path / report["panorama_png"]).shape) == report["image_shape"]
