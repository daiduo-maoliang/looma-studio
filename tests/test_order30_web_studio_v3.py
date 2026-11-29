"""Web Studio v3 contract tests, over real loopback HTTP and real image codecs."""
from __future__ import annotations

from base64 import b64decode, b64encode
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from html.parser import HTMLParser
from http.client import HTTPConnection
import json
import os
import re
import sys
from threading import Thread

import cv2
import numpy as np
import pytest

from xiyuan_mvp.pano_postprocess import COLOR_PRESETS, apply_color_preset, read_gpano_xmp_jpeg
from xiyuan_mvp.pano_quality_audit import audit_panorama
from xiyuan_mvp.web_server import create_server


@contextmanager
def listening(**kwargs):
    with create_server(port=0, **kwargs) as srv:
        thread = Thread(target=srv.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        try:
            yield srv.server_address
        finally:
            srv.shutdown()
            thread.join()


@pytest.fixture(scope="module")
def addr():
    with listening() as address:
        yield address


def request(addr, path, payload=None, headers=None):
    con = HTTPConnection(*addr, timeout=120)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        con.request("GET" if body is None else "POST", path, body,
                    {"Content-Type": "application/json", **(headers or {})})
        res = con.getresponse()
        data = res.read()
        if res.getheader("Content-Type", "").startswith("application/json"):
            data = json.loads(data)
        return res.status, data
    finally:
        con.close()


def success(addr, path, payload=None):
    status, data = request(addr, path, payload)
    assert status == 200, (path, status, data if isinstance(data, dict) else "")
    return data


def encode(image):
    ok, raw = cv2.imencode(".png", image)
    assert ok
    return b64encode(raw).decode()


def decode(field):
    raw = np.frombuffer(b64decode(field, validate=True), np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    assert image is not None
    return image


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(30)
    # Common features survive MP4 quantization and overlap boundaries.
    field = rng.integers(25, 220, (104, 192, 3), np.uint8)
    return cv2.resize(field, (576, 312), interpolation=cv2.INTER_CUBIC)


@pytest.fixture(scope="module")
def pair(addr, scene):
    return success(addr, "/api/stitch", {"left_b64": encode(scene[:, :320]),
                                         "right_b64": encode(scene[:, 170:490])})


def test_zero_strength_is_lossless(addr, pair):
    result = success(addr, "/api/postprocess", {"session_id": pair["session_id"],
                     "intensity": 0, "color_preset": "classic_chrome"})
    np.testing.assert_array_equal(decode(result["stitched_b64"]), decode(pair["stitched_b64"]))
    assert result["metrics"]["elapsed_ms"] >= 0


@pytest.mark.parametrize("preset", COLOR_PRESETS)
def test_looks_always_render_from_last_seam_not_last_look(addr, pair, preset):
    result = success(addr, "/api/postprocess", {"session_id": pair["session_id"],
                     "color_preset": preset, "intensity": .76, "upright_mode": "none"})
    np.testing.assert_array_equal(decode(result["stitched_b64"]),
                                  apply_color_preset(decode(pair["stitched_b64"]), preset, .76))


def test_export_contains_consistent_standard_xmp_geometry(addr, pair):
    result = success(addr, "/api/postprocess", {"session_id": pair["session_id"],
                                               "export_gpano": True, "upright_mode": "auto_full"})
    pixels = decode(result["gpano_b64"])
    tags = read_gpano_xmp_jpeg(b64decode(result["gpano_b64"], validate=True))
    assert tags["ProjectionType"] == "equirectangular"
    assert tags["FullPanoWidthPixels"] == 2 * tags["FullPanoHeightPixels"]
    assert (tags["CroppedAreaImageWidthPixels"], tags["CroppedAreaImageHeightPixels"]) == pixels.shape[1::-1]
    assert {"before_deg", "after_deg", "retained_fraction"} <= result["metrics"].keys()


def test_same_session_concurrent_grades_return_complete_renders(addr, pair):
    base = decode(pair["stitched_b64"])
    presets = ["monochrome_fine", "classic_chrome", "cinematic_teal_orange", "natural"]
    def read(preset):
        data = success(addr, "/api/postprocess", {"session_id": pair["session_id"],
                                                  "color_preset": preset})
        return decode(data["stitched_b64"])
    with ThreadPoolExecutor(2) as ex:
        for preset, image in zip(presets, ex.map(read, presets)):
            np.testing.assert_array_equal(image, apply_color_preset(base, preset))


def test_audit_uses_current_postprocessed_pixels(addr, pair):
    result = success(addr, "/api/postprocess", {"session_id": pair["session_id"],
                                               "color_preset": "monochrome_fine"})
    actual = success(addr, "/api/audit", {"session_id": result["session_id"]})
    assert actual["scores"] == audit_panorama(decode(result["stitched_b64"]))["scores"]


def test_upload_three_distinct_overlapping_images(addr, scene):
    imgs = [encode(scene[:, x:x+288]) for x in (0, 120, 240)]
    data = success(addr, "/api/multi-stitch", {"mode": "panorama", "images_b64": imgs})
    assert data["metrics"]["image_count"] == 3
    assert decode(data["stitched_b64"]).shape[1] > 320
    assert success(addr, data["download_url"]) == b64decode(data["stitched_b64"])


def test_sphere_demo_serves_standalone_viewer_and_little_planet(addr):
    data = success(addr, "/api/multi-stitch", {"mode": "spherical_360", "use_demo": True})
    h, w = decode(data["stitched_b64"]).shape[:2]
    ph, pw = decode(data["planet_b64"]).shape[:2]
    assert w == 2*h and pw == ph and pw > 128
    assert data["metrics"]["loop_error_deg"] >= 0
    html = success(addr, data["viewer_url"])
    assert b"data:image/jpeg;base64," in html and b"webgl" in html.lower()
    assert not any_external_asset(html.decode("utf-8-sig"))
    # A job for one artifact type never doubles as a report or filesystem route.
    assert request(addr, "/api/audit-cert/" + data["job_id"])[0] == 404


def test_real_mp4_upload_returns_ordered_keyframes_and_download(addr, scene, tmp_path):
    path = tmp_path / "sweep.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (256, 160))
    try:
        assert writer.isOpened()
        for x in range(0, 289, 8):
            writer.write(np.ascontiguousarray(scene[:160, x:x+256]))
    finally:
        writer.release()
    data = success(addr, "/api/video-pano", {"video_b64": b64encode(path.read_bytes()).decode()})
    m, frames = data["metrics"], data["keyframes"]
    assert m["total_frames"] == 37 and 0 <= m["rejected_blur_count"] < 37
    assert len(frames) == m["keyframe_count"] >= 2
    indices = [f["index"] for f in frames]
    assert indices == sorted(set(indices)) and 0 <= indices[0] < indices[-1] < 37
    assert all(decode(f["thumbnail_b64"]).shape[1] > 32 for f in frames)
    assert decode(data["stitched_b64"]).shape[1] > 300
    assert success(addr, data["download_url"]) == b64decode(data["stitched_b64"])


def test_uploaded_shuffled_tiles_recover_cardinal_edges_and_auditable_image(addr, scene):
    positions = [(110, 110), (0, 0), (110, 0), (0, 110)]
    images = [encode(scene[y:y+200, x:x+200]) for y, x in positions]
    data = success(addr, "/api/mosaic-2d", {"images_b64": images})
    m = data["metrics"]
    edges = {tuple(sorted((e["i"], e["j"]))) for e in data["edges"]}
    assert {(0, 2), (0, 3), (1, 2), (1, 3)} <= edges
    assert m["edge_count"] == len(edges) and m["cycle_count"] >= 1
    assert 0 <= m["junction_rmse_px"] < 2
    img = decode(data["stitched_b64"])
    assert min(img.shape[:2]) >= 302
    audit = success(addr, "/api/audit", {"session_id": data["session_id"]})
    assert audit["scores"] == audit_panorama(img)["scores"]


def test_uploaded_audit_certificate_embeds_evidence_not_external_assets(addr, scene):
    damaged = scene.copy()
    damaged[:, :36] = 0
    actual = success(addr, "/api/audit", {"image_b64": encode(damaged)})
    reference = audit_panorama(damaged)
    assert len(actual["scores"]) == 6 and actual["scores"] == reference["scores"]
    assert actual["grade"] == reference["grade"] and actual["overall_score"] == reference["overall_score"]
    assert actual["defects"] and actual["recommendations"]
    assert min(decode(actual["card_b64"]).shape[:2]) >= 600
    assert min(decode(actual["hotspot_b64"]).shape[:2]) >= 100
    html = success(addr, actual["certificate_url"]).decode("utf-8-sig")
    assert "data:image/" in html and not any_external_asset(html)


def any_external_asset(html):
    class Assets(HTMLParser):
        external = False
        def handle_starttag(self, tag, attrs):
            for name, value in attrs:
                if name in {"src", "href", "srcset", "action"} and value:
                    self.external |= bool(re.match(r"(?:https?:)?//", value, re.I))
    parser = Assets()
    parser.feed(html)
    return parser.external or bool(re.search(r"@import|url\(\s*['\"]?(?:https?:)?//", html, re.I))


def test_four_real_tab_controls_inline_css_and_js(addr):
    html = success(addr, "/").decode("utf-8-sig")
    assert not any_external_asset(html)
    assert "<style" in html and "<script" in html
    assert all(token in html for token in ("tab-pair", "tab-multi", "tab-video", "tab-quality"))
    assert all(endpoint in html for endpoint in ("multi-stitch", "postprocess", "audit", "mosaic-2d", "video-pano"))


@pytest.mark.parametrize("path,body,code", [
    ("/api/postprocess", {"session_id": "a"*32}, 404),
    ("/api/audit", {"session_id": "b"*32}, 404),
    ("/api/multi-stitch", {"images_b64": ["AA=="]*2}, 400),
    ("/api/multi-stitch", {"images_b64": ["AA=="]*13}, 400),
    ("/api/multi-stitch", {"mode": "invalid", "use_demo": True}, 400),
    ("/api/video-pano", {"video_b64": b64encode(b"not a video").decode()}, 400),
    ("/api/video-pano", {"use_demo": "true"}, 400),
    ("/api/mosaic-2d", {"images_b64": ["AA=="]*10}, 400),
    ("/api/audit", {"image_b64": "not-base64"}, 400),
    ("/api/audit", {"path": "../image.jpg"}, 400),
    ("/api/viewer/../web_server.py", None, 404),
    ("/api/audit-cert/%2e%2e%2f", None, 404),
    ("/api/viewer/"+"0"*32, None, 404),
])
def test_failures_have_bounded_json_without_tracebacks(addr, path, body, code):
    status, data = request(addr, path, body)
    assert status == code and set(data) == {"error"}
    assert isinstance(data["error"], str) and "Traceback" not in data["error"]


@pytest.mark.parametrize("key,value", [("upright_mode", "rotate"), ("color_preset", "other"),
                                       ("intensity", -1), ("intensity", 1.1), ("export_gpano", 1)])
def test_invalid_postprocess_settings_rejected_before_mutation(addr, scene, key, value):
    # Use an independent session: the bounded cache may evict older fixtures.
    p = success(addr, "/api/stitch", {"left_b64": encode(scene[:, :320]), "right_b64": encode(scene[:, 150:])})
    assert request(addr, "/api/postprocess", {"session_id": p["session_id"], key: value})[0] == 400
    rerender = success(addr, "/api/postprocess", {"session_id": p["session_id"]})
    assert rerender["stitched_b64"] == p["stitched_b64"]


def test_oversize_and_cross_origin_rejected_before_media_decode():
    with listening(max_body_bytes=96) as addr:
        assert request(addr, "/api/video-pano", {"video_b64": "A" * 180})[0] == 413
        status, _ = request(addr, "/api/mosaic-2d", {"use_demo": True},
                            {"Origin": "https://untrusted.invalid"})
        assert status == 403

def test_apap_hdr_and_grade_survive_portable_project_round_trip(addr, scene):
    left = scene[:, :330]
    right = np.uint8(.75 * scene[:, 160:500])
    pair = success(addr, "/api/stitch", {"left_b64": encode(left), "right_b64": encode(right),
                                        "parameters": {"apap": True, "hdr": True}})
    assert pair["metrics"]["hdr_color_harmony"] is True
    # A nearly perfect planar scene may legitimately choose the stable global warp.
    assert pair["metrics"]["warp_mode_applied"] in {"homography", "apap"}
    sid = {"session_id": pair["session_id"]}
    finish = success(addr, "/api/postprocess", {**sid, "color_preset": "classic_chrome", "intensity": .52})
    blob = success(addr, "/api/project/save", sid)
    loaded = success(addr, "/api/project/load", blob)
    assert loaded["session_id"] != pair["session_id"]
    assert loaded["parameters"] == pair["parameters"]
    assert loaded["finished_b64"] == finish["stitched_b64"]
    assert loaded["stitched_b64"] == pair["stitched_b64"]
    assert loaded["finish_metrics"]["intensity"] == .52


@pytest.mark.parametrize("args", [["serve"], ["--cli", "serve"]])
def test_frozen_serve_selects_cpu_before_loading_the_cli(monkeypatch, args):
    # Do not let video selection probe optional vendor OpenCL drivers. This
    # applies only to the service, not the desktop/CLI GPU stitching workflows.
    from scripts import desktop_entry
    from xiyuan_mvp import cli
    observed = []
    monkeypatch.setenv("OPENCV_OPENCL_RUNTIME", "custom")
    monkeypatch.setattr(sys, "argv", ["XiyuanStudio.exe", *args])
    monkeypatch.setattr(cli, "main", lambda options: observed.append(
        (options, os.environ["OPENCV_OPENCL_RUNTIME"])))
    desktop_entry.main()
    assert observed == [(["serve"], "disabled")]
