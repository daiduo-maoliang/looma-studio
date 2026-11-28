"""Offline integration tests for selection, isolated credentials and both local entry points."""
import ctypes
import json
import os
from pathlib import Path
import sqlite3
import sys
from unittest.mock import Mock

from PIL import Image
import pytest

from gpt_fusion_mvp import __main__ as cli
from gpt_fusion_mvp import core, local_provider as local, project_image_api as images, server


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    settings = {"id": local.PROFILE_ID, "name": "Xiyuan image", "base_url": local.ORIGIN,
                "image_model": local.IMAGE_MODELS[0], "mainline_model": "gpt-5.5", "route": "images"}
    core.write_json(local.profile_path(), settings)
    monkeypatch.setattr(local, "read_credential", Mock(return_value="unit-test-marker"))
    return settings


def legacy_db(tmp_path):
    path = tmp_path / ".cc-switch" / "cc-switch.db"
    path.parent.mkdir()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE providers(id TEXT,app_type TEXT,name TEXT,settings_config TEXT,is_current INTEGER)")
        configuration = {"auth": {"OPENAI_API_KEY": "test-legacy"},
                         "config": 'model="old"\nmodel_provider="x"\n[model_providers.x]\nbase_url="https://example.invalid"'}
        db.execute("INSERT INTO providers VALUES('previous', 'codex', 'First', ?, 1)", (json.dumps(configuration),))
    return path


def test_legacy_history_test_db_and_absent_profile(tmp_path, profile):
    path = legacy_db(tmp_path)
    assert core.load_provider("previous").id == "previous"
    assert core.load_provider(db_path=path).id == "previous"
    assert server.provider_state(guest=True)["model"] == core.MODEL
    local.read_credential.assert_not_called()
    local.profile_path().unlink()
    p = core.load_provider()
    assert (p.id, p.route, p.fusion_mainline, p.image_model) == ("previous", "responses", core.MAINLINE_MODEL, core.MODEL)
    with pytest.raises(ValueError):
        core.load_provider(local.PROFILE_ID)


@pytest.mark.parametrize("base", ["http://x.ailzd.com", "https://x.ailzd.com.evil.invalid",
                                 "https://x.ailzd.com@evil.invalid", local.ORIGIN + "/v1?a=b",
                                 local.ORIGIN + ":444", local.ORIGIN + "/elsewhere"])
def test_wrong_origin_fails_before_key_access_even_with_legacy_database(profile, tmp_path, base):
    legacy_db(tmp_path)
    core.write_json(local.profile_path(), {**profile, "base_url": base})
    with pytest.raises(ValueError, match="HTTPS"):
        core.load_provider()
    local.read_credential.assert_not_called()


def test_missing_project_credential_does_not_fall_back(profile, tmp_path):
    legacy_db(tmp_path)
    local.read_credential.side_effect = ValueError("missing test credential")
    with pytest.raises(ValueError, match="missing test credential"):
        core.load_provider()
    assert server.provider_state()["provider"]["configured"] is False


def test_cli_doctor_and_form_use_profile_defaults(profile, capsys, monkeypatch):
    core.write_json(local.profile_path(), {**profile, "base_url": local.ORIGIN + "/v1/"})
    p = core.load_provider(local.PROFILE_ID)
    assert p.base_url == local.ORIGIN + "/v1"
    monkeypatch.setattr(sys, "argv", ["gpt_fusion_mvp", "doctor"])
    cli.main()
    doctor = json.loads(capsys.readouterr().out)
    state = server.provider_state()
    assert (state["model"], state["mainline_model"], state["route"]) == (profile["image_model"], "gpt-5.5", "images")
    assert state["image_models"] == local.IMAGE_MODELS and state["provider"] == doctor["provider"]
    assert doctor["model"] == state["model"] and doctor["route"] == state["route"]
    assert p.api_key not in repr(p) + json.dumps(state) + json.dumps(doctor)


def test_project_dry_run_is_offline_and_real_run_uses_native_edits(profile, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(core, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(core, "artifact_root", lambda: tmp_path / "artifacts")
    monkeypatch.setattr(core.subprocess, "run", lambda *a, **k: pytest.fail("unexpected helper process"))
    monkeypatch.setattr(images, "generate", lambda *a, **k: pytest.fail("dry-run attempted to upload"))
    left, right = tmp_path / "left.png", tmp_path / "right.png"
    Image.new("RGB", (4, 4), "green").save(left)
    Image.new("RGB", (4, 4), "blue").save(right)
    monkeypatch.setattr(sys, "argv", ["gpt_fusion_mvp", "run", "--left", str(left), "--right", str(right), "--dry-run"])
    cli.main()
    run = json.loads(capsys.readouterr().out)
    assert (run["status"], run["model_requested"], run["route"]) == ("dry_run", profile["image_model"], "images")
    assert run["mainline_model_requested"] is None
    preview = json.loads((core.RUNS / run["id"] / "request-preview.json").read_text(encoding="utf-8"))
    assert preview["endpoint"].endswith("/images/edits") and len(preview["files"]) == 2
    assert local.read_credential.return_value not in json.dumps([run, preview])
    with pytest.raises(ValueError, match="图像模型"):
        core.run_fusion(left, right, model=core.MODEL, dry_run=True)

    def mocked_generate(provider, x, y, prompt, model, quality, size, output):
        assert x.read_bytes() == left.read_bytes() and y.read_bytes() == right.read_bytes()
        assert model == local.IMAGE_MODELS[1]
        output.write_bytes(x.read_bytes())
        return {"http_status": 200, "artifacts": [str(output)], "image_tool_metadata": [{"model": model}]}

    monkeypatch.setattr(images, "generate", mocked_generate)
    run = core.run_fusion(left, right, model=local.IMAGE_MODELS[1])
    assert run["status"] == "succeeded" and run["model_returned"] == local.IMAGE_MODELS[1]
    assert (core.RUNS / run["id"] / "result.png").read_bytes() == left.read_bytes()


@pytest.mark.skipif(os.name != "nt", reason="Win32 ABI")
@pytest.mark.parametrize("blob,valid", [("unit-marker".encode("utf-16-le"), True), (b"\x01", False)])
def test_win32_named_credential_decoded_and_freed_once(monkeypatch, blob, valid):
    memory = ctypes.create_string_buffer(blob)
    cred = local._Credential()
    cred.CredentialBlobSize = len(blob)
    cred.CredentialBlob = ctypes.cast(memory, ctypes.POINTER(local.wintypes.BYTE))

    def read(target, kind, flags, result):
        assert (target, kind, flags) == ("Xiyuan.Fusion/x.ailzd.com", 1, 0)
        ctypes.cast(result, ctypes.POINTER(ctypes.POINTER(local._Credential)))[0] = ctypes.pointer(cred)
        return True

    api = Mock()
    api.CredReadW.side_effect = read
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: api)
    if valid:
        assert local.read_credential() == "unit-marker"
    else:
        with pytest.raises(ValueError, match="格式"):
            local.read_credential()
    api.CredFree.assert_called_once()
