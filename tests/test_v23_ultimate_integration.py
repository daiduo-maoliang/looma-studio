"""v2.3 acceptance through public entry points, using only generated local captures."""
import base64
from html import unescape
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
from xiyuan_mvp.config import load_config
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.run_io import load_run


ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("fast_hierarchical_seam", "tiled_multiband", "detail_enhance_warped")
MODULES = {
    "dynamic_ghost_cleaner", "layered_parallax", "video_panorama", "hdr_exposure_fusion",
    "spherical_pano", "perf_engine", "seam_detail_enhancer", "interactive_seam", "project_io",
    "web_studio", "lens_undistort", "extreme_matching", "mosaic_2d", "upright_geometry",
    "smart_eraser", "pano_postprocess",
}


def _json(path):
    return json.loads(path.read_text("utf-8"))


def test_packaged_and_example_yaml_describe_every_engine():
    example = ROOT / "configs/default.yaml"
    yaml_files = [example, ROOT / "xiyuan_mvp/default.yaml"]
    # Inspect both raw files. load_config(example) merges packaged defaults and
    # by itself would conceal a missing example section.
    for path in yaml_files:
        cfg = yaml.safe_load(path.read_text("utf-8"))
        assert cfg["registration"]["warp_mode"] == "homography"
        assert cfg["registration"]["layered_parallax"]["min_secondary"] > 0
        assert cfg["registration"]["auto_lens_undistort"] is cfg["registration"]["extreme_matching"] is False
        assert cfg["dynamic_ghost"]["motion_aware_seam"] is False
        assert cfg["video_panorama"]["outpaint_mode"] == "fast_local"
        assert cfg["hdr_color_harmony"] is False and cfg["spherical_360"]["width"] is None
        assert cfg["perf_engine"] == dict.fromkeys(FLAGS, False)
        assert cfg["web_studio"] == {"host": "127.0.0.1", "port": 8765}
        assert cfg["mosaic_2d"]["model"] == "auto"
        assert cfg["postprocess"]["upright_mode"] == "off" and cfg["postprocess"]["color_preset"] == "natural"
    assert yaml_files[0].read_bytes() == yaml_files[1].read_bytes()
    assert load_config(example) == load_config()


def _field(h, w):
    rng = np.random.default_rng(202624)
    lum = np.full((h, w), 115.)
    for step, weight in ((15, .41), (6, .61), (2, .27)):
        noise = rng.normal(0, 85, (h//step, w//step))
        lum += cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC) * weight
    return cv2.cvtColor(lum.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def dark_pair(tmp_path_factory):
    from xiyuan_mvp.lens_undistort import distort_image_radial

    root = tmp_path_factory.mktemp("v23-night")
    world = _field(384, 576)
    left, right = world[:, :438], world[:, 117:555]
    # Shifted optical centers induce non-projective distortion even in the
    # overlap. A soft, underexposed donor exercises the detail/HDR stages.
    right = cv2.GaussianBlur(right, (3, 3), .76)
    a = distort_image_radial(left, -.24)
    b = distort_image_radial(np.rint(right*.31).astype(np.uint8), -.24)
    files = [root / "left.png", root / "night.png"]
    for path, img in zip(files, (a, b)):
        write_image(path, img)
    out = root / "result"
    assert cli.main([str(files[0]), "--auto-lens-undistort", str(files[1]), "--extreme-matching",
                     "--hdr-color-harmony", "--fast-hierarchical-seam", "--tiled-multiband",
                     "--detail-enhance-warped", "--output-dir", str(out)]) == 0
    return load_run(out)


def test_chain_a_lens_and_night_matcher_have_independent_evidence(dark_pair):
    result, _ = dark_pair
    m = result.metrics
    lens = m["radial_distortion"]
    assert lens["accepted"] and lens["after_rmse"] < lens["before_rmse"]
    assert lens["k1"] == pytest.approx(-.24, abs=.06)
    match = m["extreme_matching"]
    assert m["feature_method"] == "RootSIFT" and match["stages_run"] >= 2
    assert match["success"] and match["stage"] >= 2 and match["inliers"] > match["stages"][0]["inliers"]


def test_chain_a_archived_hdr_uses_fast_seam_and_tiled_blending(dark_pair):
    r, report = dark_pair
    assert report["config"]["perf_engine"] == dict.fromkeys(FLAGS, True)
    assert r.metrics["clear_fusion_method"] == "hdr_exposure_fusion"
    assert r.metrics["clear_seam_backend"] == "fast_hierarchical"
    assert r.metrics["clear_blend_backend"] == "tiled_multiband"
    assert np.any(r.seam_mask) and not np.any(r.seam_mask[r.registration.overlap_mask == 0])


def test_chain_a_detail_changes_donor_but_zero_drift_on_hdr_anchor(dark_pair, monkeypatch):
    from xiyuan_mvp import hdr_exposure_fusion as hdr

    r, report = dark_pair
    reg = r.registration
    # HDR can change both sources: ablate ONLY the detail stage using the same
    # measured geometry, not an invalid raw-vs-HDR pixel baseline.
    no_detail = {**report["config"]["perf_engine"], "detail_enhance_warped": False}
    # Observe the real radiometric winner in the overlap, not just A-only pixels.
    owners = []
    fuse = hdr.fuse_exposure_mertens_overlap
    def capture(*args, **kwargs):
        image, owner = fuse(*args, **kwargs)
        owners.append(owner)
        return image, owner
    monkeypatch.setattr(hdr, "fuse_exposure_mertens_overlap", capture)
    baseline, _, _ = hdr.fuse_hdr_pair(reg, report["config"]["clear_fusion"], perf=no_detail)
    photo_a, = owners
    anchor = (reg.mask_a != 0) & ((reg.mask_b == 0) | photo_a)
    donor = (reg.mask_b != 0) & ~anchor
    assert np.count_nonzero(anchor & (reg.overlap_mask != 0)) > 1000 and donor.sum() > 1000
    np.testing.assert_array_equal(r.final_image[anchor], baseline[anchor])
    assert r.metrics["clear_detail"]["gain"] > 0 and np.any(r.final_image[donor] != baseline[donor])


@pytest.fixture(scope="module")
def facade(tmp_path_factory):
    """Random window details keep the repeated architecture matchable."""
    from xiyuan_mvp.upright_geometry import auto_upright_perspective

    root = tmp_path_factory.mktemp("v23-grid")
    h, w = 430, 560
    wall = cv2.addWeighted(_field(h, w), .43, np.full((h, w, 3), 222, np.uint8), .57, 0)
    for x in range(25, w, 48):
        cv2.line(wall, (x, 0), (x, h-1), (39, 58, 55), 4, cv2.LINE_AA)
    for y in range(18, h, 55):
        cv2.line(wall, (0, y), (w-1, y), (87, 73, 66), 3, cv2.LINE_AA)
    wall = cv2.warpAffine(wall, cv2.getRotationMatrix2D((w/2, h/2), 6., 1.),
                          (w, h), borderMode=cv2.BORDER_REFLECT_101)
    origins = [(212, 164), (0, 0), (0, 164), (212, 0)]
    for i, (x, y) in enumerate(origins):
        write_image(root / "tiles" / f"img{i}.png", wall[y:y+266, x:x+348])
    out = root / "mosaic"
    settings = root / "flat.yaml"
    settings.write_text("mosaic_2d: {model: affine}", encoding="utf-8")
    assert cli.main(["--mosaic-2d", str(root / "tiles"), "--config", str(settings), "--output-dir", str(out)]) == 0
    stitched = read_image(out / "mosaic.png")
    upright, diag = auto_upright_perspective(stitched)
    return out, origins, upright, diag


def test_chain_b_unordered_graph_closes_in_two_dimensions(facade):
    out, origins, _, _ = facade
    report = _json(out / "mosaic.json")
    centers = np.array([n["center"] for n in report["tile_graph"]["nodes"]])
    np.testing.assert_allclose(centers - centers[0], np.array(origins) - origins[0], atol=1.)
    assert report["metrics"]["model"] == "affine"
    assert report["metrics"]["cycle_rank"] >= 1 and report["metrics"]["loop_match_count"] > 0


def test_chain_b_upright_corrects_tilt_after_global_stitch(facade):
    _, _, upright, diag = facade
    assert diag["applied"] and diag["before"]["vertical_mean_deg"] > 4
    assert diag["after"]["vertical_mean_deg"] < 1. and diag["retained_fraction"] > .6
    assert upright.shape[:2] == tuple(diag["crop_xywh"][3:1:-1])


def test_chain_b_eraser_pixel_lock_then_film_grade(facade, monkeypatch):
    from xiyuan_mvp import smart_eraser
    from xiyuan_mvp.pano_postprocess import apply_color_preset

    monkeypatch.setattr(smart_eraser, "project_edit", lambda *a, **kw: pytest.fail("unexpected cloud call"))
    _, _, clean, _ = facade
    dirty = clean.copy()
    y, x = np.array(clean.shape[:2]) // 2
    mask = np.zeros(clean.shape[:2], np.uint8)
    cv2.ellipse(mask, (x, y), (6, 15), 0, 0, 360, 255, -1)
    inside = mask != 0
    dirty[inside] = (240, 4, 246)
    erased, stats = smart_eraser.erase_object_in_panorama(dirty, mask, backend="offline")
    np.testing.assert_array_equal(erased[~inside], clean[~inside])
    assert stats["outside_changed_pixels"] == 0 and stats["editable_changed_pixels"] == inside.sum()
    assert cv2.absdiff(erased, clean)[inside].mean() < .6 * cv2.absdiff(dirty, clean)[inside].mean()
    film = apply_color_preset(erased, "cinematic_teal_orange")
    assert film.shape == clean.shape and np.any(film[inside] != erased[inside])
    np.testing.assert_array_equal(film[~inside], apply_color_preset(clean, "cinematic_teal_orange")[~inside])


@pytest.fixture(scope="module")
def sphere(tmp_path_factory):
    from scripts.order16_sources import virtual_ring

    root = tmp_path_factory.mktemp("v23-sphere")
    chart = np.random.default_rng(1623).integers(30, 229, (165, 448, 3), np.uint8)
    views, _ = virtual_ring(cv2.resize(chart, (1500, 620), interpolation=cv2.INTER_CUBIC),
                            8, 2216, frame_wh=(320, 250), hfov=94., noise_dn=.5)
    files = []
    for i, frame in enumerate(views):
        files.append(root / f"view{i}.png")
        write_image(files[-1], frame)
    out = root / "sphere"
    assert cli.main(["--spherical-360", *map(str, files), "--pano-width", "480", "--fov-deg", "94",
                     "--export-tiny-planet", str(out / "planet.png"), "--export-gpano-jpeg",
                     str(out / "photosphere.jpg"), "--export-viewer-html", str(out / "original.html"),
                     "--output-dir", str(out)]) == 0
    src = read_image(out / "equirectangular.png")
    plain, tagged = out / "panorama.jpg", out / "photosphere.jpg"
    write_image(plain, src)
    return out, plain, tagged


def test_chain_c_closed_sphere_to_lossless_gpano(sphere):
    from xiyuan_mvp.pano_postprocess import read_gpano_xmp_jpeg

    out, plain, tagged = sphere
    receipt = _json(out / "spherical.json")
    assert receipt["metrics"]["equator_coverage_deg"] == 360 and len(receipt["cameras"]) == 8
    assert read_image(out / "planet.png").std() > 20
    fields = read_gpano_xmp_jpeg(tagged)
    assert fields["SourcePhotosCount"] == 8 and fields["StitchingSoftware"].endswith(" 3.0.0")
    assert fields["ProjectionType"] == "equirectangular" and fields["UsePanoramaViewer"] is True
    h, w = read_image(plain).shape[:2]
    assert (fields["FullPanoWidthPixels"], fields["FullPanoHeightPixels"]) == (w, h) == (480, 240)
    assert fields["CroppedAreaLeftPixels"] == fields["CroppedAreaTopPixels"] == 0
    np.testing.assert_array_equal(read_image(tagged), read_image(plain))


def test_chain_c_tagged_jpeg_to_offline_webgl_with_metadata(sphere):
    from xiyuan_mvp.pano_postprocess import read_gpano_xmp_jpeg
    from xiyuan_mvp.pano_viewer_export import export_spherical_viewer_html

    out, _, tagged = sphere
    pixels = read_image(tagged)
    fields = read_gpano_xmp_jpeg(tagged)
    doc = export_spherical_viewer_html(pixels, out / "gpano.html", metadata=fields).read_text("utf-8")
    assert "gl_FragColor" in doc and not re.search(r"https?://", doc, re.I)
    assert '"FullPanoWidthPixels": 480' in unescape(doc) and fields["StitchingSoftware"] in doc
    encoded, = re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", doc)
    embedded = cv2.imdecode(np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8), 1)
    assert embedded.shape == pixels.shape and cv2.absdiff(embedded, pixels).mean() < 5


def test_cli_multi_images_still_dispatch_to_sequence_not_mosaic(tmp_path):
    world = _field(184, 575)
    paths = []
    for i, x in enumerate((125, 250, 0)):
        paths.append(tmp_path / f"frame{i}.png")
        write_image(paths[-1], world[:, x:x+312])
    out = tmp_path / "sequence"
    assert cli.main([*map(str, paths), "--projection", "planar", "--hdr-color-harmony",
                     "--output-dir", str(out)]) == 0
    result, _ = load_run(out)
    assert result.metrics["sequence_count"] == 3 and result.final_image.shape[1] > 500
    assert not (out / "mosaic.json").exists()


def test_cli_video_keeps_native_frames_and_hdr_settings(tmp_path):
    world = _field(180, 630)
    video = tmp_path / "sweep.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30., (320, 180))
    assert writer.isOpened()
    try:
        for x in range(0, 301, 5):
            writer.write(world[:, x:x+320])
    finally:
        writer.release()
    out = tmp_path / "video"
    assert cli.main(["--video", str(video), "--hdr-color-harmony", "--no-deblur", "--outpaint", "off",
                     "--output-dir", str(out)]) == 0
    receipt = _json(out / "video_run.json")
    assert receipt["options"]["hdr_color_harmony"] and not receipt["options"]["reject_blur"]
    assert receipt["selection"]["frame_count"] == 61 and len(receipt["selection"]["selected_indices"]) >= 2
    assert read_image(out / "panorama.png").shape[1] > 500


def test_cli_serve_reaches_live_nine_engine_health(monkeypatch):
    from xiyuan_mvp import web_server

    # Replace only the infinite serve loop. Real handler, socket and imports.
    def exercise(host, port):
        assert (host, port) == ("127.0.0.1", 0)
        with web_server.create_server(host, port) as server:
            t = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
            t.start()
            con = HTTPConnection(*server.server_address, timeout=10)
            try:
                con.request("GET", "/api/health")
                response = con.getresponse()
                info = json.loads(response.read())
                assert response.status == 200 and info["status"] == "ok"
                assert info["version"] == __version__ == "3.0.0"
                assert MODULES <= info["modules"].keys() and all(v is True for v in info["modules"].values())
            finally:
                con.close()
                server.shutdown()
                t.join(5)

    monkeypatch.setattr(web_server, "serve", exercise)
    assert cli.main(["serve", "--host", "127.0.0.1", "--port", "0"]) == 0


@pytest.mark.parametrize("module,extra", [("studio_self_check", []), ("gui", ["--self-check"])])
def test_desktop_entry_points_open_all_workspaces_offscreen(module, extra, tmp_path):
    report = tmp_path / "desktop.json"
    proc = subprocess.run([sys.executable, "-m", "xiyuan_mvp." + module, *extra, "--output", str(report)],
                          cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT),
                                             "PYTHONUTF8": "1", "QT_QPA_PLATFORM": "offscreen"},
                          capture_output=True, timeout=90)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    data = _json(report)
    assert data["status"] == "passed" and data["version"] == "3.0.0" and data["network_guard"]
    assert data["qt_platform"] == "offscreen" and data["workspaces"] == ["pair", "multi", "batch", "video"]
    assert data["quad_views"] == 4 and data["outpainting"]["valid_changed_pixels"] == 0
    assert list(read_image(tmp_path / data["panorama_png"]).shape) == data["image_shape"]


@pytest.mark.parametrize("extra", [["--mosaic-2d", "--extreme-matching"], ["--export-gpano-jpeg", "wrong.jpg"]])
def test_cli_incompatible_modes_fail_before_writing_images(extra, tmp_path):
    # Nonexistent inputs make it observable whether argument rejection ran before IO.
    out = tmp_path / "rejected"
    assert cli.main(["a.png", "b.png", *extra, "--output-dir", str(out)]) == 2
    failure = _json(out / "error.json")
    assert failure["error_type"] == "ValueError"
    assert "--mosaic-2d" in failure["error"] or "--spherical-360" in failure["error"]
    assert not list(out.glob("*.png")) and not (out / "run.json").exists()


def test_chain_b_cli_preserves_mask_coordinates_through_auto_crop(facade, tmp_path):
    from xiyuan_mvp.pano_postprocess import apply_color_preset
    from xiyuan_mvp.smart_eraser import erase_object_in_panorama

    grid, _, upright, diag = facade
    mosaic = read_image(grid / "mosaic.png")
    mask = np.zeros(mosaic.shape[:2], np.uint8)
    cv2.circle(mask, (mosaic.shape[1]//4, mosaic.shape[0]//3), 10, 255, -1)
    path = tmp_path / "mask.png"
    write_image(path, mask)
    out = tmp_path / "finished"
    assert cli.main(["postprocess", str(grid / "mosaic.png"), "--upright-mode", "auto_full",
                     "--erase-mask", str(path), "--color-preset", "classic_chrome",
                     "--output-dir", str(out)]) == 0
    receipt = _json(out / "postprocess.json")
    assert receipt["upright"]["applied"] and receipt["eraser"]["outside_changed_pixels"] == 0
    mapped = cv2.warpPerspective(mask, np.asarray(diag["homography"]), upright.shape[1::-1], flags=cv2.INTER_NEAREST)
    assert mapped.any() and mapped.shape != mask.shape
    expected, _ = erase_object_in_panorama(upright, mapped, "offline")
    np.testing.assert_array_equal(read_image(out / "finished.png"), apply_color_preset(expected, "classic_chrome"))


def test_desktop_lens_and_grade_controls_reach_export_without_editing_original(facade, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QFileDialog
    from xiyuan_mvp.gui import MainWindow
    from xiyuan_mvp.pano_postprocess import apply_color_preset, COLOR_PRESETS

    grid, _, upright, _ = facade
    original = (grid / "mosaic.png").read_bytes()
    app = QApplication.instance() or QApplication([])
    window = MainWindow(output_root=tmp_path / "gui")
    try:
        for widget in (window.auto_lens_undistort, window.extreme_matching):
            widget.setChecked(True)
        assert {window.color_preset.itemData(i) for i in range(window.color_preset.count())} == set(COLOR_PRESETS)
        window.color_preset.setCurrentIndex(window.color_preset.findData("monochrome_fine"))
        window.upright_mode.setCurrentIndex(window.upright_mode.findData("auto_full"))
        window._sync_config()
        assert window.config["registration"]["auto_lens_undistort"] and window.config["registration"]["extreme_matching"]
        assert window.config["postprocess"]["color_preset"] == "monochrome_fine"
        assert window.config["postprocess"]["upright_mode"] == "auto_full"
        export = tmp_path / "grade.png"
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(grid / "mosaic.png"), ""))
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(export), "PNG (*.png)"))
        monkeypatch.setattr(window, "_on_error", pytest.fail)
        window.external_export_button.click()
        app.processEvents()
        np.testing.assert_array_equal(read_image(export), apply_color_preset(upright, "monochrome_fine"))
        assert (grid / "mosaic.png").read_bytes() == original
    finally:
        window.close()
