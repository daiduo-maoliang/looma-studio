"""Public library, engine settings, and boundary tests. Never use a live provider."""
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from threading import Thread
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from xiyuan_mvp import builtin_demos as demos, engine_settings as settings
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.smart_auto_pro import diagnose_and_stitch_auto_pro


@pytest.mark.parametrize("scene,expected", [
    ("courtyard", None), ("brick", "local_flow"), ("hdr", "hdr_color_harmony"),
    ("pedestrian", "dynamic_ghost_cleaner"), ("wide", "auto_lens_undistort")])
def test_playable_pairs_deliver_demonstrated_effect(tmp_path, scene, expected):
    from xiyuan_mvp.config import load_config
    from xiyuan_mvp.pipeline import StitchPipeline
    assert len({d.id for d in demos.DEMOS if d.tag and d.description}) == 5
    pair = demos.write_demo_pair(tmp_path, scene)
    assert all(p.parent == tmp_path and p.is_file() for p in pair)
    left, right = map(read_image, pair)
    if scene == "brick":
        cfg = load_config()
        cfg["local_flow_align"] = True
        result = StitchPipeline(cfg).run(left, right)
        flow = result.metrics["local_flow_audit"]
        assert flow["accepted"] and flow["folded_pixels"] == 0
        assert flow["before"]["gradient_residual"] > flow["after"]["gradient_residual"]
        image = result.final_image
    else:
        result = diagnose_and_stitch_auto_pro(left, right)
        if expected:
            assert expected in result.plan.enabled_modules
        image = result.final_image
    assert image.shape[1] > left.shape[1] and image.std() > 10


@pytest.fixture
def profile(tmp_path, monkeypatch):
    root = tmp_path / "isolated-settings"
    root.mkdir()
    monkeypatch.setattr(settings, "config_dir", lambda: root)
    # Pytest can run --basetemp *inside* the checkout, which is deliberately
    # prohibited for user storage. Replace only the folder selector in tests.
    monkeypatch.setattr(settings, "_safe_folder", lambda: root)
    if os.name != "nt":
        from gpt_fusion_mvp import local_provider
        vault = {}
        def seal(key, origin):
            vault[origin] = key
            return "mock-sealed"
        monkeypatch.setattr(local_provider, "seal_key", seal)
        monkeypatch.setattr(local_provider, "unseal_key", lambda sealed, origin: vault[origin])
    return root


def test_settings_roundtrip_origin_binding_and_clear(profile, capsys):
    key = "unit-" + "example-fixture"
    base = "https://images.example.invalid/v1"
    assert not settings.snapshot()["configured"]
    public = settings.save_settings(base_url=base, model="gpt-image-1", api_key=key,
                                    export_format="JPG", output_dir=str(profile.parent))
    assert public["configured"] and public["export_format"] == "JPG"
    assert "api_key" not in public and key not in json.dumps(public)
    assert key.encode() not in (profile / "engine-settings.json").read_bytes()
    settings.save_settings(api_key="")
    p = settings.provider_for_edit()
    assert (p.api_key, p.image_model, p.base_url) == (key, "gpt-image-1", base)
    assert key not in repr(p)
    with pytest.raises(ValueError):
        settings.save_settings(base_url="https://other.example.invalid/v1", api_key="")
    assert key not in str(capsys.readouterr())
    assert not settings.clear_key()["configured"]
    assert settings.snapshot()["output_dir"] == str(profile.parent)
    assert not settings.cloud_available()


def test_reject_program_local_profile_before_writing(tmp_path, monkeypatch):
    forbidden = Path(settings.__file__).parent / ".must-never-exist"
    monkeypatch.setattr(settings, "config_dir", lambda: forbidden)
    with pytest.raises(ValueError):
        settings.save_settings(export_format="JPG")
    assert not forbidden.exists()


def test_stale_dialog_cannot_replace_or_clear_another_providers_key(profile):
    initial = settings.snapshot()["base_url"]
    next_base = "https://other.example.invalid/v1"
    settings.save_settings(base_url=next_base, api_key="unit-new")
    with pytest.raises(ValueError):
        settings.save_settings(api_key="unit-old", base_url=initial, expected_base_url=initial)
    with pytest.raises(ValueError):
        settings.clear_key(base_url=initial)
    p = settings.provider_for_edit()
    assert p.base_url == next_base and p.api_key == "unit-new"


def test_readonly_probe_does_not_follow_redirect_or_echo_errors(profile, monkeypatch):
    import requests
    transport = MagicMock()
    session = transport.return_value.__enter__.return_value
    reply = session.get.return_value.__enter__.return_value
    monkeypatch.setattr(requests, "Session", transport)
    key = "unit-" + "probe"
    base = "https://images.example.invalid/v1"
    settings.save_settings(base_url=base, api_key=key)
    assert not settings.test_connection("https://other.example.invalid/v1")["ok"]
    session.get.assert_not_called()
    for status in (200, 302, 401):
        reply.status_code = status
        result = settings.test_connection()
        assert result["ok"] is (status == 200) and key not in result["message"]
        args, kwargs = session.get.call_args
        assert args == (base + "/models",) and kwargs["allow_redirects"] is False
        assert kwargs["headers"]["Authorization"] == "Bearer " + key
    session.get.side_effect = requests.ConnectionError(key)
    assert key not in repr(settings.test_connection())
    session.post.assert_not_called()


def test_qt_settings_never_loads_saved_secret_into_field(profile):
    from PySide6.QtWidgets import QApplication, QLineEdit
    from xiyuan_mvp.desktop_settings import SettingsDialog
    app = QApplication.instance() or QApplication([])
    secret = "unit-" + "gui"
    settings.save_settings(api_key=secret)
    dialog = SettingsDialog()
    try:
        dialog.show()
        app.processEvents()
        assert dialog.tabs.count() == 3 and dialog.key_edit.echoMode() == QLineEdit.Password
        assert dialog.key_edit.text() == ""
        assert all(secret not in field.text() for field in dialog.findChildren(QLineEdit))
    finally:
        dialog.close()


def test_local_web_settings_and_five_demo_endpoints(profile):
    from xiyuan_mvp.web_server import create_server
    import base64
    with create_server("127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        def request(method, path, body=None, **headers):
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
            try:
                conn.request(method, path, json.dumps(body) if body is not None else None,
                             {"Content-Type": "application/json", **headers})
                reply = conn.getresponse()
                return reply.status, json.loads(reply.read())
            finally:
                conn.close()
        try:
            assert request("GET", "/api/settings")[1]["configured"] is False
            data = {"api_key": "unit-" + "web", "model": "gpt-image-1"}
            for headers in ({}, {"Origin": "null"}, {"Origin": "https://foreign.invalid"},
                            {"Origin": origin, "X-Forwarded-For": "127.0.0.1"}):
                assert request("POST", "/api/settings", data, **headers)[0] == 403
            status, result = request("POST", "/api/settings", data, Origin=origin)
            assert status == 200 and result["configured"] and data["api_key"] not in json.dumps(result)
            assert request("GET", "/api/settings", Host="foreign.invalid")[0] == 403
            assert request("POST", "/api/settings/clear-key", {}, Origin=origin)[1]["configured"] is False
            ids = [d["id"] for d in request("GET", "/api/demos")[1]["demos"]]
            assert ids == [d.id for d in demos.DEMOS]
            for demo in ids:
                status, pair = request("POST", "/api/demo", {"id":demo})
                assert status == 200
                for name in ("left_b64", "right_b64"):
                    raw = base64.b64decode(pair[name])
                    assert cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).size > 0
            assert request("POST", "/api/demo", {"id":"../outside"})[0] == 400
        finally:
            server.shutdown()
            thread.join(10)
