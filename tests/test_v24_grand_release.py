"""Public v2.4 release contracts: no network, cached model or benchmark input needed."""
from __future__ import annotations

import ast
import base64
from html.parser import HTMLParser
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Thread
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
import pytest

from xiyuan_mvp import __version__
from xiyuan_mvp.config import load_config
from xiyuan_mvp.pano_quality_audit import audit_panorama, export_audit_report_html

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "deliverables" / "final-showcase"
VERSION = "3.0.0"
AXES = {"structural_continuity", "ghost_free", "photometric_uniformity",
        "sharpness_consistency", "geometric_uprightness", "border_integrity"}


def _child(args, cwd):
    proc = subprocess.run([sys.executable, *map(str, args)], cwd=cwd,
                          env={**os.environ, "PYTHONPATH": str(ROOT), "QT_QPA_PLATFORM": "offscreen"},
                          capture_output=True, timeout=90)
    assert proc.returncode == 0, proc.stderr.decode("utf8", "replace")
    return proc.stdout.decode("utf8").strip()


def test_public_package_and_cli_agree_on_release(tmp_path):
    # setuptools takes its version from this same module, not stale installed metadata.
    try:
        import tomllib
    except ImportError:  # Python 3.10
        import tomli as tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf8"))
    if "version" in project["project"].get("dynamic", []):
        assert project["tool"]["setuptools"]["dynamic"]["version"]["attr"] == "xiyuan_mvp.__version__"
    else:
        assert project["project"]["version"] == VERSION
    assert _child(["-m", "xiyuan_mvp", "--version"], tmp_path) == __version__ == VERSION


def test_desktop_entry_checks_the_versioned_window_and_four_workspaces(tmp_path):
    report = tmp_path / "desktop.json"
    _child([ROOT / "scripts/desktop_entry.py", "--self-check", "--output", report], tmp_path)
    evidence = json.loads(report.read_text("utf8"))
    assert evidence["version"] == VERSION and VERSION in evidence["window_title"]
    assert evidence["status"] == "passed" and evidence["qt_platform"] == "offscreen"
    assert evidence["workspaces"] == ["pair", "multi", "batch", "video"]


def test_live_web_health_probes_all_eleven_engine_families():
    from xiyuan_mvp.web_server import create_server

    required = {"sdxl_inpainting", "dynamic_ghost_cleaner", "layered_parallax", "video_panorama",
                "hdr_exposure_fusion", "spherical_pano", "perf_engine", "seam_detail_enhancer",
                "interactive_seam", "project_io", "web_studio", "lens_undistort", "extreme_matching",
                "mosaic_2d", "upright_geometry", "smart_eraser", "pano_postprocess", "pano_quality_audit"}
    with create_server("127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        conn = HTTPConnection(*server.server_address, timeout=10)
        try:
            conn.request("GET", "/api/health")
            response = conn.getresponse()
            payload = json.loads(response.read())
            assert response.status == 200 and payload["status"] == "ok"
            assert payload["version"] == VERSION
            assert required <= payload["modules"].keys()
            assert all(v is True for v in payload["modules"].values())
        finally:
            conn.close()
            server.shutdown()
            thread.join()


def test_offline_pro_overlay_preserves_every_nonoverridden_engine_setting():
    from xiyuan_mvp.sdxl_inpainting import resolved_options

    cfg = load_config(ROOT / "configs/sdxl-inpaint-pro.yaml")
    options = resolved_options(cfg["inpainting"]["sdxl"])
    assert options["preset"] == "sdxl_twopass_refine" and options["local_files_only"]
    assert cfg["inpainting"]["engine"] == "sdxl_inpaint" and cfg["inpainting"]["local_files_only"]
    default = load_config()
    for k in ("registration", "dynamic_ghost", "video_panorama", "hdr_color_harmony", "spherical_360",
              "perf_engine", "web_studio", "mosaic_2d", "postprocess", "outpainting", "auto_router"):
        assert cfg[k] == default[k]
    assert callable(audit_panorama)  # no dependency on GPU model availability


def _scene(h, w):
    # A nonrepeating, feature-rich plane; no private photos or model download.
    rng = np.random.default_rng(2426)
    return cv2.resize(rng.integers(16, 240, (h//2, w//2, 3), np.uint8),
                      (w, h), interpolation=cv2.INTER_CUBIC)


def _certify(image, mask, folder, seam=None):
    assert mask.shape == image.shape[:2] and np.any(mask)
    result = audit_panorama(image, valid_mask=mask, seam_mask=seam)
    assert set(result["scores"]) == set(result["details"]) == set(result["weights"]) == AXES
    assert result["image_size"] == list(image.shape[1::-1])
    assert result["details"]["border_integrity"]["valid_pixels"] == np.count_nonzero(mask)
    assert all(0 <= value <= 100 for value in result["scores"].values())
    assert result["overall_score"] == pytest.approx(
        sum(result["scores"][k]*result["weights"][k] for k in AXES), abs=.0001)
    json.dumps(result, allow_nan=False)
    html = export_audit_report_html(image, result, folder / "certificate.html").read_text("utf8")
    assert html.count("<details>") == 6 and f"{result['overall_score']:.2f}" in html
    png, = re.findall(r"data:image/png;base64,([a-zA-Z0-9+/=]+)", html)
    card = cv2.imdecode(np.frombuffer(base64.b64decode(png, validate=True), np.uint8), cv2.IMREAD_COLOR)
    assert card is not None and min(card.shape[:2]) >= 700


def test_pair_to_seam_aware_six_axis_certificate(tmp_path):
    from xiyuan_mvp.pipeline import StitchPipeline

    photo = _scene(220, 530)
    cfg = load_config(ROOT / "configs/sdxl-inpaint-pro.yaml")
    # Pro's production seam/ownership configuration, without requesting GPU repair.
    pair = StitchPipeline(cfg).run(photo[:, :338], photo[:, 180:], use_ai=False)
    assert pair.final_image.shape[1] > 510 and np.any(pair.seam_mask)
    valid = cv2.bitwise_or(pair.registration.mask_a, pair.registration.mask_b)
    _certify(pair.final_image, valid, tmp_path, seam=pair.seam_mask)


def test_unordered_grid_to_six_axis_certificate(tmp_path):
    from xiyuan_mvp.mosaic_2d import stitch_mosaic_2d

    photo = _scene(312, 408)
    grid = stitch_mosaic_2d([photo[y:y+216, x:x+254] for x, y in
                             ((154, 96), (0, 0), (0, 96), (154, 0))], model="affine")
    assert len(grid.tile_graph["nodes"]) == 4 and grid.metrics["cycle_rank"] > 0
    assert grid.mosaic_bgr.shape[0] >= 310 and grid.mosaic_bgr.shape[1] >= 406
    _certify(grid.mosaic_bgr, grid.valid_mask, tmp_path)


def test_closed_spherical_sweep_to_mask_aware_certificate(tmp_path):
    from scripts.order16_sources import virtual_ring
    from xiyuan_mvp.spherical_pano import stitch_spherical_360

    reference = cv2.resize(_scene(200, 600), (1500, 620), interpolation=cv2.INTER_CUBIC)
    frames, _ = virtual_ring(reference, 8, 2416, frame_wh=(320, 250), hfov=94., noise_dn=.5)
    pano = stitch_spherical_360(frames, fov_deg=94., width=480, planet_size=128)
    assert pano.metrics["equator_coverage_deg"] == 360 and pano.equirectangular.shape == (240, 480, 3)
    assert not np.all(pano.coverage_mask)  # the poles were not observed
    _certify(pano.equirectangular, pano.coverage_mask, tmp_path)


class _References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src", "poster", "data-full", "action"):
                self.urls.append(value)
            elif key == "srcset":
                self.urls.extend(src.split()[0] for src in value.split(","))


@pytest.mark.parametrize("page", ["interactive_showcase.html", "viewer_360.html", "quality_certificate.html"])
def test_pages_work_under_a_project_subpath_without_a_cdn(page):
    html = (SITE / page).read_text("utf8")
    parsed = _References()
    parsed.feed(html)
    assert parsed.urls
    assert not re.search(r"https?://|@import\s", html, re.I)
    # Include lazy, JS-selected classic comparisons and CSS backgrounds.
    urls = set(parsed.urls + re.findall(r"""["'](assets/[^"']+)["']""", html)
               + [u.strip("'\x22 ") for u in re.findall(r"url\(([^)]+)\)", html, re.I)])
    if page == "interactive_showcase.html":
        assert {"viewer_360.html", "quality_certificate.html"} <= urls
    for url in urls:
        if url.startswith(("data:image/", "#")):
            continue
        ref = urlsplit(url)
        assert not ref.scheme and not ref.netloc and not ref.path.startswith(("/", "\\")), url
        parts = Path(unquote(ref.path)).parts
        assert parts and ".." not in parts, url
        target = SITE
        for part in parts:
            # Pages is case-sensitive even when these tests run on Windows.
            assert part in {item.name for item in target.iterdir()}, url
            target /= part
        assert target.is_file(), url


def test_showcase_uses_verified_viewer_and_certificate_outputs():
    originals = {"viewer_360.html": "order16-spherical-360-20261128/viewer_demo.html",
                 "quality_certificate.html": "order25-quality-audit-20261128/sample_quality_certificate.html"}
    for copy, source in originals.items():
        assert (SITE / copy).read_bytes() == (ROOT / "outputs" / source).read_bytes()
    assert sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file()) < 25_000_000


def test_all_classic_comparisons_and_flagship_engines_are_exhibited():
    page = (SITE / "interactive_showcase.html").read_text("utf8")
    data = json.loads(re.search(r'<script id="exhibit-data" type="application/json">(.*?)</script>',
                                page, re.S)[1])
    # Count the *available* left/right combinations per sample, not just the number
    # of files: the atlases contain multiple frames, and CMU has no SDXL comparison.
    pairs = ast.literal_eval(re.search(r"const pairs\s*=\s*(\[.*?\]);", page, re.S)[1])
    groups = [*data["groups"], [], data["apap"]]
    counts = [sum(left in sample["paths"] and right in sample["paths"]
                  for sample in group for left, right, _ in options)
              for group, options in zip(groups, pairs, strict=True)]
    assert counts == [10, 32, 13, 0, 2] and sum(counts) == 57
    cards = re.findall(r'<article\b[^>]*\bdata-order="(\d+)"[^>]*>(.*?)</article>', page, re.S)
    assert [int(n) for n, _ in cards] == [27, 28, 29, 30, 12, 13, 14, 15, 16, 17, 18, 20, 22, 23, 25]
    assert all(re.search(r'<img\b[^>]*src="assets/', body) for _, body in cards)
