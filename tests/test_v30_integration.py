"""Public release surfaces and the two opt-in pair routes introduced in Order 31."""
from base64 import b64decode, b64encode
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
from PIL import Image
import pytest

from scripts.audit_v23_release import Audit
from xiyuan_mvp import __version__
from xiyuan_mvp.web_server import create_server

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "deliverables/final-showcase"


@pytest.fixture(scope="module")
def api():
    with create_server(port=0) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        worker.start()

        def request(path, data=None, *, expected=200):
            conn = HTTPConnection(*server.server_address, timeout=60)
            try:
                conn.request("POST" if data is not None else "GET", path,
                             json.dumps(data) if data is not None else None,
                             {"Content-Type": "application/json"})
                response = conn.getresponse()
                body = response.read()
                assert response.status == expected, (path, response.status)
                return json.loads(body) if "json" in response.getheader("Content-Type") else body
            finally:
                conn.close()

        try:
            yield request
        finally:
            server.shutdown()
            worker.join()


@pytest.fixture(scope="module")
def photos():
    scene = np.random.default_rng(31).integers(32, 224, (192, 500, 3), dtype=np.uint8)
    return [b64encode(cv2.imencode(".png", im)[1]).decode() for im in (scene[:, :320], scene[:, 180:])]


def test_public_version_and_probes(api):
    health = api("/api/health")
    assert health["version"] == __version__ == "3.0.0"
    assert health["studio_version"] == "3.0"
    assert all(health["modules"][k] for k in (
        "web_studio", "smart_auto_pro", "local_flow_align", "offline_sdxl_outpaint_v2"))
    assert subprocess.check_output([sys.executable, "-m", "xiyuan_mvp", "--version"],
                                   text=True, cwd=ROOT).strip() == __version__


def test_all_workspaces_served_from_same_build(api):
    html = api("/").decode()
    assert all(f'id="panel-{name}"' in html for name in ("pair", "multi", "video", "quality"))
    assert 'id="auto_pro"' in html and 'id="local_flow_align"' in html


def test_flow_brush_project_saves_and_replays_corrected_canvas(api, photos):
    params = {"local_flow_align": True, "hdr": True}
    shot = api("/api/stitch", {"left_b64": photos[0], "right_b64": photos[1], "parameters": params})
    audit = shot["metrics"]["local_flow_audit"]
    assert audit["folded_pixels"] == 0 and audit["min_detJ"] > 0
    project = api("/api/project/save", {"session_id": shot["session_id"]})
    replay = api("/api/project/load", project)
    assert replay["parameters"] == params
    assert replay["stitched_b64"] == shot["stitched_b64"]


def test_independent_pro_delivery_routes_to_download_and_audit(api, photos):
    result = api("/api/auto-pro", {"images_b64": photos})
    report = result["auto_pro"]
    assert report["plan"]["warp_mode"] == "homography"
    assert report["status"] == "success" and len(report["audit"]["scores"]) == 6
    assert any(row["module"] == "audit_panorama" and row["enabled"] for row in report["decision_trace"])
    assert api(result["download_url"]) == b64decode(result["stitched_b64"])
    assert len(api("/api/audit", {"session_id": result["session_id"]})["scores"]) == 6


def test_web_pro_cannot_enable_cloud(api, photos):
    api("/api/auto-pro", {"allow_cloud_ai": True, "images_b64": photos}, expected=400)


def test_web_flow_is_strictly_opt_in(api, photos):
    api("/api/stitch", {"left_b64": photos[0], "right_b64": photos[1],
                        "parameters": {"local_flow_align": "false"}}, expected=400)


def test_auto_pro_server_limit_precedes_dense_warp(monkeypatch):
    from xiyuan_mvp import auto_pro_geometry as geometry
    from xiyuan_mvp.errors import RegistrationError
    from xiyuan_mvp.smart_auto_pro import diagnose_and_stitch_auto_pro
    image = np.random.default_rng(7).integers(0, 255, (200, 260, 3), np.uint8)
    monkeypatch.setattr(geometry, "warp_registration", lambda *a: pytest.fail("oversized warp"))
    with pytest.raises(RegistrationError):
        diagnose_and_stitch_auto_pro(image, image, canvas_limits=(2000, 8192))


def test_homepage_plates_are_linked_decodable_and_lightweight():
    readme = (ROOT / "README.md").read_text("utf8")
    refs = set(re.findall(r"docs/assets/[\w./-]+\.(?:webp|png|jpg|jpeg)", readme, re.I))
    required = {"readme-hero-v3", *("showcase-" + name for name in (
        "blind5-flow", "brush-upright", "outpaint-hdr", "360-mosaic-8k", "auto-pro", "web-studio-v3"))}
    assert required <= {Path(ref).stem for ref in refs}
    for ref in refs:
        path = ROOT / ref
        assert path.resolve().is_relative_to(ROOT / "docs/assets")
        assert 0 < path.stat().st_size < 1_200_000
        with Image.open(path) as im:
            if path.stem == "readme-hero-v3":
                assert im.size == (1600, 520)
            im.verify()


def test_homepage_public_text_passes_release_privacy_rules():
    audit = Audit()
    audit.content("README.md", (ROOT / "README.md").read_bytes())
    assert not audit.result()["violation_count"]


def test_showcase_v3_has_local_images_and_fits_budget():
    page = (SITE / "interactive_showcase.html").read_text("utf8")
    assert not re.search(r"https?://|(?:src|href)\s*=\s*['\"]//", page, re.I)
    images = re.findall(r"""["'](assets/[^"']+\.(?:webp|png|jpe?g))["']""", page, re.I)
    assert images
    assert all((SITE / image).is_file() and (SITE / image).stat().st_size for image in images)
    assert sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file()) < 24_000_000


def test_versioned_studio_offline_pair_control(tmp_path):
    output = tmp_path / "check.json"
    subprocess.run([sys.executable, "-m", "xiyuan_mvp.studio_self_check", "--output", str(output)],
                   check=True, cwd=ROOT, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, timeout=90)
    report = json.loads(output.read_text("utf8"))
    assert report["version"] == __version__ and report["smart_auto_pro_pair_control"]
    assert report["network_guard"] and report["status"] == "passed"
