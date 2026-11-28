"""Exercise the real loopback transport, document format, and CLI entry points."""
from base64 import b64decode, b64encode
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from html.parser import HTMLParser
from http.client import HTTPConnection
from io import BytesIO
import json
from threading import Thread
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from xiyuan_mvp import __version__, cli, web_server
from xiyuan_mvp.interactive_seam import prepare_brush_cache, stitch_with_user_brushes
from xiyuan_mvp.project_io import load_xiyuan_project


@contextmanager
def listening(**limits):
    with web_server.create_server(port=0, **limits) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .03})
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join(5)


def request(addr, path, body=None, *, headers=None):
    conn = HTTPConnection(*addr, timeout=20)
    try:
        raw = json.dumps(body).encode() if body is not None else None
        conn.request("POST" if raw is not None else "GET", path, body=raw,
                     headers={"Content-Type": "application/json", **(headers or {})})
        reply = conn.getresponse()
        data = reply.read()
        if "application/json" in reply.getheader("Content-Type", ""):
            data = json.loads(data)
        return reply.status, data
    finally:
        conn.close()


@pytest.fixture(scope="module")
def live():
    with listening() as addr:
        yield addr


def png(arr):
    ok, raw = cv2.imencode(".png", arr)
    assert ok
    return b64encode(raw).decode("ascii")


def decode(encoded):
    return cv2.imdecode(np.frombuffer(b64decode(encoded, validate=True), np.uint8), cv2.IMREAD_UNCHANGED)


@pytest.fixture(scope="module")
def stitched(live):
    world = np.random.default_rng(18).integers(10, 245, (155, 390, 3), np.uint8)
    a, b = world[:, :250].copy(), world[:, 137:].copy()
    cv2.circle(b, (60, 78), 16, (135, 20, 225), -1)
    payload = {"left_b64": png(a), "right_b64": png(b), "parameters": {"max_feature_size": 600}}
    status, d = request(live, "/api/stitch", payload)
    assert status == 200 and d["old_path"] == d["new_path"] and d["new_path"]
    assert decode(d["stitched_b64"]).shape == decode(d["overlap_b64"]).shape
    return d, payload


@pytest.fixture(scope="module")
def painted(stitched, live):
    original, payload = stitched
    w = decode(original["stitched_b64"]).shape[:2]
    mask = np.zeros(w, np.uint8)
    x, y = original["old_path"][len(original["old_path"])//2]
    cv2.circle(mask, (x, y), 12, 255, -1)
    status, d = request(live, "/api/seam-brush", {"session_id": original["session_id"],
                                                  "masks": {"keep_right": png(mask)}})
    assert status == 200 and d["old_path"] != d["new_path"]
    assert d["metrics"]["keep_right_compliance"] == 1.
    np.testing.assert_array_equal(decode(d["masks"]["keep_right"]), mask)
    status, result = request(live, "/api/project/save", {"session_id": d["session_id"]})
    assert status == 200
    return d, b64decode(result["project_b64"]), payload


def test_studio_is_a_single_local_document(live):
    class Links(HTMLParser):
        external = []
        canvas = False

        def handle_starttag(self, tag, attrs):
            self.canvas |= tag == "canvas"
            self.external.extend(v for k, v in attrs if k in {"href", "src"} and v)

    assert live[0] == "127.0.0.1"
    code, html = request(live, "/")
    links = Links()
    links.feed(html.decode("utf-8-sig"))
    assert code == 200 and links.canvas and not links.external
    assert b"@import" not in html and b"Xiyuan Web Studio" in html


def test_health_counts_real_session(live, stitched):
    code, d = request(live, "/api/health")
    assert code == 200 and d["active_sessions"] >= 1 and all(d["modules"].values())
    assert d["version"] == __version__


def test_save_embeds_exact_input_bytes_and_restores_render(painted):
    final, raw, payload = painted
    with ZipFile(BytesIO(raw)) as z:
        assert z.read("images/left.png") == b64decode(payload["left_b64"])
        assert z.read("images/right.png") == b64decode(payload["right_b64"])
        assert z.testzip() is None
    p = load_xiyuan_project(BytesIO(raw))
    assert p.parameters == payload["parameters"]
    cache = prepare_brush_cache(p.left_bgr, p.right_bgr, registration=p.registration)
    got = stitch_with_user_brushes(cache, p.constraints)
    np.testing.assert_array_equal(got.stitched_bgr, decode(final["stitched_b64"]))


def test_api_load_creates_independent_editable_session(live, painted):
    d, raw, _ = painted
    code, restored = request(live, "/api/project/load", {"project_b64": b64encode(raw).decode()})
    assert code == 200 and restored["session_id"] != d["session_id"]
    assert restored["stitched_b64"] == d["stitched_b64"] and restored["new_path"] == d["new_path"]
    for k, v in d["masks"].items():
        np.testing.assert_array_equal(decode(v), decode(restored["masks"][k]))
    code, cleared = request(live, "/api/seam-brush", {"session_id": restored["session_id"], "masks": {}})
    assert code == 200 and cleared["new_path"] == d["old_path"]


def rewrite(raw, modify):
    with ZipFile(BytesIO(raw)) as z:
        files = {i: z.read(i) for i in z.namelist()}
    m = json.loads(files["manifest.json"])
    modify(files, m)
    files["manifest.json"] = json.dumps(m).encode()
    b = BytesIO()
    with ZipFile(b, "w") as out:
        for n, v in files.items():
            out.writestr(n, v)
    return b.getvalue()


@pytest.mark.parametrize("alter", [
    lambda f, m: f.update({"../outside.png": f.pop("preview.png")}),
    lambda f, m: m["images"]["left"].update(path="../left.png"),
    lambda f, m: m.update(version=900),
    lambda f, m: m.pop("registration"),
    lambda f, m: m["images"]["left"].update(sha256="0" * 64),
    lambda f, m: m["brushes"]["keep_right"].update(pixels=-1),
    lambda f, m: m["registration"].update(canvas_size=[30000, 30000]),
])
def test_invalid_archive_rejected_without_extracting(live, painted, alter):
    raw = rewrite(painted[1], alter)
    with pytest.raises(ValueError):
        load_xiyuan_project(BytesIO(raw))
    status, _ = request(live, "/api/project/load", {"project_b64": b64encode(raw).decode()})
    assert status == 400


@pytest.mark.parametrize(("path", "body", "code"), [
    ("/api/nonexistent", None, 404), ("/api/no-post", {}, 404),
    ("/api/project/save", {"session_id": "a"*32}, 404),
    ("/api/stitch", {"left_b64": "?", "right_b64": "?"}, 400),
    ("/api/stitch", {"left_b64": "AA==", "right_b64": "AA==", "parameters": {"path": "."}}, 400),
    ("/api/project/load", {"project_b64": "AA=="}, 400),
])
def test_api_errors(live, path, body, code):
    status, d = request(live, path, body)
    assert status == code and set(d) == {"error"}


def test_invalid_mask_leaves_live_session_unchanged(live, painted):
    d, _, _ = painted
    status, _ = request(live, "/api/seam-brush", {"session_id": d["session_id"],
                                                  "masks": {"avoid_seam": png(np.ones((5, 4), np.uint8))}})
    assert status == 400
    status, saved = request(live, "/api/project/save", {"session_id": d["session_id"]})
    assert status == 200
    p = load_xiyuan_project(BytesIO(b64decode(saved["project_b64"])))
    np.testing.assert_array_equal(p.constraints.keep_right_mask, decode(d["masks"]["keep_right"]))


def test_body_limit_and_origin_guard():
    with listening(max_body_bytes=64) as addr:
        assert request(addr, "/api/project/load", {"project_b64": "a"*80})[0] == 413
        assert request(addr, "/api/health", headers={"Origin": "https://elsewhere.invalid"})[0] == 403
        assert request(addr, "/", headers={"Host": "elsewhere.invalid"})[0] == 403
        assert request(addr, "/api/stitch", {}, headers={"Content-Type": "text/plain"})[0] == 415


def test_concurrent_project_snapshots_are_complete(live, painted):
    d, _, _ = painted
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: request(live, "/api/project/save",
                                                  {"session_id": d["session_id"]}), range(6)))
    for status, resp in results:
        assert status == 200
        p = load_xiyuan_project(BytesIO(b64decode(resp["project_b64"])))
        assert p.metrics["keep_right_compliance"] == 1
        np.testing.assert_array_equal(p.constraints.keep_right_mask, decode(d["masks"]["keep_right"]))


@pytest.mark.parametrize("args,expected", [([], ("127.0.0.1", 8765)),
                                          (["--port", "0", "--host", "localhost"], ("localhost", 0))])
def test_serve_cli_delegates_without_starting_gui(monkeypatch, args, expected):
    calls = []
    monkeypatch.setattr(web_server, "serve", lambda *a: calls.append(a))
    assert cli.main(["serve", *args]) == 0
    assert calls == [expected]


def test_cli_rejects_bad_port():
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--port", "65536"])
    assert exc.value.code == 2
