"""Last-mile handoffs: paid edits are pinned to consent, GPU jobs never inherit tokens."""
from io import BytesIO
import base64
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest

from gpt_fusion_mvp import local_provider
from xiyuan_mvp import cloud_seam_repair, engine_settings as settings, local_gpu_runtime as gpu


@pytest.fixture
def private_store(tmp_path, monkeypatch):
    folder = tmp_path / "test-profile"
    folder.mkdir(exist_ok=True)
    monkeypatch.setattr(settings, "config_dir", lambda: folder)
    monkeypatch.setattr(settings, "_safe_folder", lambda: folder)
    vault = {}
    def seal(key, base):
        vault[base] = key
        return "opaque-test-entry"
    monkeypatch.setattr(local_provider, "seal_key", seal)
    monkeypatch.setattr(local_provider, "unseal_key", lambda envelope, base: vault[base])
    return folder


def test_status_does_not_open_a_key_and_consent_checks_before_unlock(private_store, monkeypatch):
    base, model = "https://provider.example.invalid/v1", "gpt-image-1"
    settings.save_settings(base_url=base, model=model, api_key="unit-" + "seam")
    with settings.approved_provider(base, model):
        assert settings.provider_for_edit().image_model == model
        settings.save_settings(model="gpt-image-2.6-sunburst")
        monkeypatch.setattr(local_provider, "unseal_key", lambda *_: pytest.fail("unexpected secret lookup"))
        assert settings.snapshot()["configured"] and settings.preferences()["model"] != model
        with pytest.raises(ValueError, match="重新确认"):
            settings.provider_for_edit()


def test_confirmed_mask_edit_uses_saved_host_model_and_key(private_store, monkeypatch):
    import requests

    base, model = "https://images.example.invalid/custom/v1", "gpt-image-1"
    key = "unit-" + "transport"
    settings.save_settings(base_url=base, model=model, api_key=key)
    transport = MagicMock()
    session = transport.return_value.__enter__.return_value
    response = session.post.return_value.__enter__.return_value
    reply = BytesIO()
    Image.new("RGB", (1024, 1024), "white").save(reply, "PNG")
    response.headers = {}
    response.status_code = 200
    response.iter_content.return_value = [json.dumps({"data": [
        {"b64_json": base64.b64encode(reply.getvalue()).decode(), "model": model}
    ]}).encode()]
    monkeypatch.setattr(requests, "Session", transport)
    photo = np.zeros((1024, 1024, 3), dtype="uint8")
    alpha = np.full(photo.shape[:2], 255, dtype="uint8")
    alpha[100:200, 300:315] = 0
    receipt = {}
    with settings.approved_provider(base, model):
        result = cloud_seam_repair.project_edit(photo, alpha, "fill local seam", response_info=receipt)
    assert result.shape == photo.shape and result.min() == 255
    args, kwargs = session.post.call_args
    assert args == (base + "/images/edits",)
    assert kwargs["headers"]["Authorization"] == "Bearer " + key
    assert kwargs["data"]["model"] == model and kwargs["allow_redirects"] is False
    assert session.trust_env is False
    assert receipt == {"http_status": 200, "requested_model": model, "response_model_matches": True}
    session.get.assert_not_called()


def test_gpu_worker_receives_offline_model_options_not_parent_secrets(private_store, tmp_path, monkeypatch):
    # No GPU, model or third-party Python actually executes.
    import sys
    model_dir = tmp_path / "sdxl"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}", encoding="utf8")
    python = Path(sys.executable)
    settings.save_settings(python_path=str(python), model_dir=str(model_dir))
    monkeypatch.setenv("OPENAI_API_KEY", "unit-" + "gpu")
    observed = []
    def fake_popen(command, **kwargs):
        job = Path(command[-1])
        assert command[:4] == [str(python), "-I", "-m", "xiyuan_mvp.local_gpu_runtime"]
        assert "OPENAI_API_KEY" not in kwargs["env"] and kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        options = json.loads((job / "job.json").read_text("utf8"))["options"]["sdxl_options"]
        observed.append(options)
        np.save(job / "result.npy", np.load(job / "base.npy", allow_pickle=False), allow_pickle=False)
        (job / "metrics.json").write_text('{"mock": true}', encoding="utf8")
        proc = MagicMock()
        proc.__enter__.return_value = proc
        proc.poll.return_value = proc.returncode = 0
        return proc
    monkeypatch.setattr(gpu.subprocess, "Popen", fake_popen)
    im = np.zeros((16, 20, 3), np.uint8)
    result, meta = gpu.run_external("repair", {"base": im}, {"sdxl_options": {}})
    np.testing.assert_array_equal(result, im)
    assert meta["mock"] and observed == [{"model_id": str(model_dir), "cache_dir": str(model_dir),
                                           "local_files_only": True}]
