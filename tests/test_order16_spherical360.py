"""Order 16 public API, rendered-ring, viewer and CLI regressions (no archive required).

Analytic Lie Jacobian/noisy-graph tests live in test_order16_pose.py; cylindrical
min-cut, periodic pyramid and stereographic invariants in test_order16_render.py.
These tests exercise independent image synthesis through the actual feature matcher.
"""
from __future__ import annotations

import base64
from html.parser import HTMLParser
import json
import re

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.order16_sources import virtual_ring
from scripts.run_order16_spherical360 import truth_scores
from xiyuan_mvp.cli import main
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.pano_viewer_export import export_spherical_viewer_html
from xiyuan_mvp.spherical_pano import stitch_spherical_360
from xiyuan_mvp.spherical_pose import estimate_pose_graph


@pytest.fixture(scope="module")
def fixture():
    rng = np.random.default_rng(202616)
    coarse = rng.integers(24, 228, (180, 430, 3), np.uint8)
    photo = cv2.resize(coarse, (1600, 650), interpolation=cv2.INTER_CUBIC)
    return virtual_ring(photo, 8, 116, frame_wh=(400, 330), hfov=94., noise_dn=.8)


@pytest.fixture(scope="module")
def result(fixture):
    images, _ = fixture
    return stitch_spherical_360(images, width=600, planet_size=151)


def test_estimated_calibration_from_pixels_not_supplied_focal(result, fixture):
    assert result.metrics["focal_mode"] == "estimated"
    np.testing.assert_allclose(result.focals, fixture[1]["focal_px"], rtol=.012)


def test_detects_real_endpoint_overlap_in_image_space(result):
    assert (0, 7) in {(e.i, e.j) for e in result.edges}
    assert result.metrics["after"]["loop_error_deg"] is not None
    assert result.metrics["after"]["positive_depth_matches"] == result.metrics["after"]["matches"]


def test_global_poses_predict_independent_overlap_samples(result, fixture):
    metrics = truth_scores(result, fixture[1])
    assert metrics["heldout_samples"] > 1000
    assert metrics["heldout_transfer_rmse_px"] < 1.
    assert metrics["truth_loop_deg"] < .3


def test_coverage_is_geometric_not_inferred_from_brightness(result):
    m = result.coverage_mask
    assert m.dtype == bool and m.shape == (300, 600)
    assert m[150].all() and not m[[0, -1]].any()
    assert (result.equirectangular[~m] == 0).all()
    assert result.metrics["longitude_coverage_deg"] == 360.
    assert result.metrics["coverage_fraction"] == pytest.approx(m.mean())


def test_returns_finite_exportable_cameras_and_timings(result):
    json.dumps({"cameras": result.cameras, "metrics": result.metrics}, allow_nan=False)
    for i, cam in enumerate(result.cameras):
        np.testing.assert_allclose(cam["R"], result.rotations[i])
        assert np.linalg.det(cam["R"]) == pytest.approx(1.)
        assert cam["f"] > 0
    t = result.metrics["seconds"]
    assert 0 < t["matching"] < t["total"]
    assert 0 < t["render_and_planet"] < t["total"]


def test_tiny_planet_nontrivial_finite_and_unobserved_nadir(result):
    planet = result.tiny_planet
    assert planet.dtype == np.uint8 and planet.shape == (151, 151, 3)
    assert np.isfinite(planet).all()
    assert .2 < planet.any(axis=2).mean() < .98
    assert not planet[75, 75].any()


def test_chain_mode_has_no_inferred_loop_or_hidden_nonadjacent_edges(fixture):
    imgs, meta = fixture
    seq = stitch_spherical_360(imgs[:3], width=256, planet_size=65, bundle_adjust=False,
                                level_horizon=False, focal_px=meta["focal_px"], blend="flat")
    assert [(e.i, e.j) for e in seq.edges] == [(0, 1), (1, 2)]
    assert seq.metrics["after"]["loop_error_deg"] is None
    assert seq.metrics["boundary_valid_rows"] == 0 and seq.metrics["boundary_luma_jump"] is None
    assert seq.metrics["longitude_coverage_deg"] < 200
    np.testing.assert_allclose(seq.rotations, seq.initial_rotations)
    np.testing.assert_array_equal(seq.focals, seq.initial_focals)


def test_cross_frame_geometry_is_discovered_not_assumed_from_order(fixture):
    imgs, meta = fixture
    permutation = [0, 4, 1, 5, 2, 6, 3, 7]
    edges, _, _ = estimate_pose_graph([imgs[i] for i in permutation], focal_px=meta["focal_px"])
    pairs = {(e.i, e.j) for e in edges}
    # Views 0 and 4 look in opposite directions; true neighbour 1 is now slot 2.
    assert (0, 1) not in pairs and (0, 2) in pairs and (0, 7) in pairs


def test_relative_rotation_invariant_under_chart_origin(fixture):
    imgs, meta = fixture
    kw = dict(width=240, planet_size=55, blend="flat", fov_deg=meta["hfov_deg"])
    a = stitch_spherical_360(imgs[:2], **kw)
    b = stitch_spherical_360(imgs[:2], seam_longitude_deg=-90., **kw)
    expected = Rotation.from_euler("y", -90, degrees=True).as_matrix() @ a.rotations
    np.testing.assert_allclose(expected, b.rotations, atol=1.e-9)
    np.testing.assert_array_equal(np.roll(a.coverage_mask, -60, axis=1), b.coverage_mask)
    # Boundary-free inside a single footprint has identical inverse samples.
    assert np.abs(np.roll(a.equirectangular, -60, axis=1).astype(float)-b.equirectangular).mean() < .15


def test_known_per_frame_focals_for_different_image_sizes(fixture):
    imgs, meta = fixture
    small = cv2.resize(imgs[1], (200, 165), interpolation=cv2.INTER_AREA)
    f = meta["focal_px"]
    e, rotations, fs = estimate_pose_graph([imgs[0], small], focal_px=[f, f/2])
    np.testing.assert_array_equal(fs, [f, f/2])
    gt = np.asarray(meta["camera_to_world_truth"])
    diff = Rotation.from_matrix(rotations[1].T @ gt[0].T @ gt[1]).magnitude()
    assert np.rad2deg(diff) < .5 and len(e) == 1


class _Sources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []

    def handle_starttag(self, tag, attrs):
        self.sources.extend(v for k, v in attrs if k in ("href", "src"))


def test_offline_viewer_jpeg_matches_input_and_has_no_external_fetches(result, tmp_path):
    html = export_spherical_viewer_html(result.equirectangular, tmp_path/"offline.html").read_text("utf-8")
    parser = _Sources()
    parser.feed(html)
    assert len(parser.sources) == 1 and parser.sources[0].startswith("data:image/jpeg;base64,")
    jpeg = base64.b64decode(parser.sources[0].split(",")[1], validate=True)
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == result.equirectangular.shape
    assert np.abs(image.astype(float)-result.equirectangular).mean() < 8
    assert "gl_FragColor" in html and "getContext('2d')" in html
    assert not re.search(r"https?://", html, re.I)


def test_embedded_metadata_and_title_are_text_not_executable(tmp_path):
    attack = '</script><img src="fixture" onerror="throw 1">'
    p = export_spherical_viewer_html(np.zeros((6, 12, 3), np.uint8), tmp_path/"x.html",
                                     title=attack, metadata={"field": attack})
    html = p.read_text("utf-8")
    assert attack not in html and "&lt;/script&gt;" in html
    parser = _Sources()
    parser.feed(html)
    assert len(parser.sources) == 1


def test_public_cli_exports_from_disk_and_rejects_overwrite(fixture, tmp_path):
    imgs, meta = fixture
    paths = [tmp_path/f"view-{i}.png" for i in range(3)]
    for p, im in zip(paths, imgs):
        write_image(p, im)
    folder = tmp_path/"out"
    args = [str(paths[0]), "--spherical-360", *map(str, paths[1:]), "--pano-width", "320",
            "--output-dir", str(folder), "--fov-deg", str(meta["hfov_deg"]),
            "--export-viewer-html", str(folder/"viewer.html"), "--export-tiny-planet", str(folder/"p.png")]
    assert main(args) == 0
    assert read_image(folder/"p.png").shape[:2] == (1024, 1024)
    assert read_image(folder/"equirectangular.png").shape[:2] == (160, 320)
    assert (folder/"viewer.html").is_file()
    assert set(np.unique(read_image(folder/"coverage.png"))) == {0, 255}
    j = json.loads((folder/"spherical.json").read_text("utf-8"))
    assert len(j["cameras"]) == 3 and j["metrics"]["focal_mode"] == "supplied"
    assert main(args) != 0


def test_cli_export_requires_spherical_not_silent_legacy_mode(tmp_path):
    assert main(["a", "b", "--output-dir", str(tmp_path/"out"),
                 "--export-viewer-html", str(tmp_path/"bad.html")]) != 0
    assert not (tmp_path/"bad.html").exists()


def test_reject_incompatible_intrinsics_before_feature_work(fixture):
    with pytest.raises(ValueError, match="only one"):
        stitch_spherical_360(fixture[0], focal_px=200., fov_deg=70.)


def test_reject_non_2to1_or_non_camera_inputs(fixture):
    with pytest.raises(ValueError, match="even"):
        stitch_spherical_360(fixture[0], width=255)
    with pytest.raises(ValueError, match="uint8"):
        stitch_spherical_360([np.ones((40, 40)), fixture[0][0]])
