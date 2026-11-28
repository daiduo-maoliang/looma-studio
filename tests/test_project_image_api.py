"""Offline transport and artifact checks for project-scoped image editing."""
import base64
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image
import pytest

from gpt_fusion_mvp import project_image_api as api


def sample(fmt="PNG"):
    stream = BytesIO()
    Image.new("RGB", (8, 6), (9, 71, 241)).save(stream, format=fmt)
    return stream.getvalue()


def response(body, status=200):
    obj = MagicMock()
    obj.__enter__.return_value = obj
    obj.headers = {}
    obj.status_code = status
    obj.iter_content.return_value = [body[:17], body[17:]]
    return obj


@pytest.fixture
def rig(tmp_path, monkeypatch):
    session = MagicMock()
    session.__enter__.return_value = session
    monkeypatch.setattr(api.requests, "Session", lambda: session)
    left, right, output = [tmp_path / name for name in ("01.png", "02.PNG", "out.png")]
    left.write_bytes(sample())
    right.write_bytes(sample())
    provider = SimpleNamespace(base_url=api.ORIGIN + "/v1/", api_key="fake-offline-key")
    def run():
        return api.generate(provider, left, right, "两张图", "fixture-model", "high", "1024x1024", output)
    return session, provider, output, run


def reply(session, data, **fields):
    session.post.return_value = response(json.dumps({"data": [data], **fields}).encode())


def test_verified_edit_request_and_private_metadata(rig):
    session, provider, output, run = rig
    encoded = base64.b64encode(sample()).decode()
    reply(session, {"b64_json": encoded, "url": "https://external.invalid/ignored", "quality": "high"},
          usage={"total_tokens": 17, "upstream_debug": provider.api_key})
    meta = run()
    call = session.post.call_args
    assert session.post.call_count == 1 and call.args == ("https://x.ailzd.com/v1/images/edits",)
    assert call.kwargs["data"] == dict(model="fixture-model", prompt="两张图", quality="high", size="1024x1024", n="1", response_format="b64_json")
    assert [(name, file[0], file[2]) for name, file in call.kwargs["files"]] == [
        ("image[]", "left.png", "image/png"), ("image[]", "right.png", "image/png")]
    assert call.kwargs["headers"]["Authorization"] == "Bearer " + provider.api_key
    assert call.kwargs["verify"] is True and call.kwargs["allow_redirects"] is False and session.trust_env is False
    assert session.get.call_count == 0 and output.read_bytes() == sample()
    assert meta["http_status"] == 200 and meta["artifacts"] == [output.as_posix()]
    assert meta["usage"] == {"total_tokens": 17} and meta["image_tool_metadata"][0]["quality"] == "high"
    assert provider.api_key not in str(meta) and encoded not in str(meta)
    assert len(api.preview("fixture-model", "high", "1024x1024")["files"]) == 2


@pytest.mark.parametrize("url", ["http://x.ailzd.com", "https://x.ailzd.com.evil.invalid", "https://user@x.ailzd.com", api.ORIGIN+"/wrong"])
def test_wrong_provider_origin_never_contacts_network(rig, url):
    session, provider, output, run = rig
    provider.base_url = url
    with pytest.raises(ValueError):
        run()
    session.post.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("url", ["https://other.invalid/file.png?ticket=private",
                                  "https://x.ailzd.com@other.invalid/file", "//other.invalid/image"])
def test_reject_external_image_without_disclosing_url_or_key(rig, url):
    session, provider, output, run = rig
    reply(session, {"url": url})
    with pytest.raises(ValueError, match="非同源") as err:
        run()
    assert url not in str(err.value) and provider.api_key not in str(err.value)
    session.get.assert_not_called()
    assert not output.exists()


def test_same_origin_fetch_does_not_receive_bearer_or_follow_redirect(rig):
    session, _, output, run = rig
    url = api.ORIGIN + "/generated/image.webp"
    reply(session, {"url": url})
    session.get.return_value = response(sample("WEBP"))
    run()
    call = session.get.call_args
    assert call.args == (url,) and call.kwargs["allow_redirects"] is False and call.kwargs["verify"] is True
    assert not call.kwargs.get("headers") and "auth" not in call.kwargs
    with Image.open(output) as im:
        assert im.format == "PNG" and im.size == (8, 6)


@pytest.mark.parametrize("value", ["not valid!", base64.b64encode(b"not a picture").decode()])
def test_bad_payload_never_replaces_prior_artifact(rig, value):
    session, _, output, run = rig
    output.write_bytes(b"previous")
    reply(session, {"b64_json": value})
    with pytest.raises(ValueError):
        run()
    assert output.read_bytes() == b"previous"


def test_size_bound_and_redirect_no_second_attempt(rig, monkeypatch):
    session, _, output, run = rig
    session.post.return_value = response(b"do not expose diagnostic", 307)
    with pytest.raises(RuntimeError, match="307"):
        run()
    session.post.assert_called_once()
    session.get.assert_not_called()
    session.post.return_value = response(b"x" * 500)
    monkeypatch.setattr(api, "_MAX_JSON", 128)
    with pytest.raises(ValueError, match="大小"):
        run()
    assert not output.exists()


def test_anonymous_preflight_can_reconnect_without_resending_edit(rig):
    session, provider, _, _ = rig
    session.get.side_effect = [api.requests.exceptions.SSLError(), response(b"{}", 401)]
    reply(session, {"b64_json": base64.b64encode(sample()).decode()})
    raw, status, _, _ = api.post_edit(provider, [], {}, preflight=True)
    assert raw == sample() and status == 200
    assert session.post.call_count == 1 and session.get.call_count == 2
    for call in session.get.call_args_list:
        assert not call.kwargs.get("headers")
        assert call.kwargs["allow_redirects"] is False and call.kwargs["verify"] is True


def test_failed_preflight_never_submits_edit(rig):
    session, provider, _, _ = rig
    session.get.side_effect = api.requests.exceptions.ConnectTimeout()
    with pytest.raises(RuntimeError, match="preflight ConnectTimeout"):
        api.post_edit(provider, [], {}, preflight=True)
    assert session.get.call_count == 3
    session.post.assert_not_called()
