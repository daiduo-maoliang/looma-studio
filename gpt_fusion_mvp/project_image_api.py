"""Pinned, single-attempt multipart client for the optional project image provider."""
from __future__ import annotations

import base64
import binascii
from contextlib import ExitStack
from io import BytesIO
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

from PIL import Image, UnidentifiedImageError
import requests

from .local_provider import ORIGIN, validate_base

_ENDPOINT = ORIGIN + "/v1/images/edits"
_MAX_IMAGE = 30 * 1024 * 1024
_MAX_JSON = 4 * ((_MAX_IMAGE + 2) // 3) + 64 * 1024
_MAX_PIXELS = 40_000_000
_FORMATS = {"PNG": ("png", "image/png"), "JPEG": ("jpg", "image/jpeg"), "WEBP": ("webp", "image/webp")}


def preview(model: str, quality: str, size: str) -> dict:
    return {"method": "POST", "endpoint": "/images/edits", "content_type": "multipart/form-data",
            "model": model, "quality": quality, "size": size, "n": 1, "response_format": "b64_json",
            "files": [{"field": "image[]", "source": role} for role in ("left", "right")]}


def _bounded(response, limit):
    if response.headers.get("Content-Length", "").isdigit() and int(response.headers["Content-Length"]) > limit:
        raise ValueError("图像服务的响应超过大小上限。")
    data = bytearray()
    for chunk in response.iter_content(65536):
        if len(data) + len(chunk) > limit:
            raise ValueError("图像服务的响应超过大小上限。")
        data.extend(chunk)
    return data


class EditNotAcceptedError(RuntimeError):
    """The edit endpoint explicitly rejected this submission before generation."""
    edit_not_accepted = True


def _check_status(response, *, edit_post=False):
    # Do not embed upstream JSON, redirect targets, signed URLs, or image payloads in reports.
    if not 200 <= response.status_code < 300:
        failure = EditNotAcceptedError if edit_post and response.status_code in (408, 429) else RuntimeError
        raise failure(f"图像服务返回 HTTP {response.status_code}；未跟随跳转或自动重试。")


def _inspect(stream):
    try:
        with Image.open(stream, formats=list(_FORMATS)) as im:
            if im.width * im.height > _MAX_PIXELS or getattr(im, "n_frames", 1) != 1:
                raise ValueError("图片尺寸过大或包含多个帧。")
            fmt = im.format
            im.verify()
        return fmt
    except (OSError, Image.DecompressionBombError, UnidentifiedImageError) as exc:
        raise ValueError("输入或返回的数据不是有效的 PNG/JPEG/WebP 图片。") from exc


def _image_bytes(session, item, *, inline_only=False):
    encoded = item.get("b64_json")
    if isinstance(encoded, str) and encoded:
        if len(encoded) > 4 * ((_MAX_IMAGE + 2) // 3):
            raise ValueError("返回图片超过大小上限。")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("图像服务返回无效的 b64_json。") from None
        if len(raw) > _MAX_IMAGE:
            raise ValueError("返回图片超过大小上限。")
        return raw
    url = item.get("url")
    if inline_only:
        raise ValueError("请让兼容服务返回内联图片（b64_json）；不会访问返回的外部链接。")
    if not isinstance(url, str) or not url:
        raise ValueError("图像服务没有返回 b64_json 或图片地址。")
    if not url.startswith(ORIGIN + "/") or not url.isascii() or any(ord(c) <= 32 or ord(c) == 127 or c == chr(92) for c in url):
        raise ValueError("图像服务返回非同源或无效下载地址；请选择内联 b64_json。")
    parts = urlsplit(url)
    if parts.netloc != urlsplit(ORIGIN).netloc or parts.fragment:
        raise ValueError("图像服务返回非同源或无效下载地址。")
    # Do not reuse Authorization from POST; only same-origin, non-redirecting HTTPS downloads.
    with session.get(url, stream=True, allow_redirects=False, verify=True, timeout=(15, 120)) as image:
        _check_status(image)
        return _bounded(image, _MAX_IMAGE)


def _usage(value):
    # Allow token counts only; an upstream server could put sensitive strings in arbitrary fields.
    if not isinstance(value, dict):
        return None
    result = {k: value[k] for k in ("input_tokens", "output_tokens", "total_tokens", "prompt_tokens",
                                      "completion_tokens") if type(value.get(k)) is int and value[k] >= 0}
    for k in ("input_tokens_details", "output_tokens_details"):
        if isinstance(value.get(k), dict):
            result[k] = {f: value[k][f] for f in ("image_tokens", "text_tokens", "cached_tokens")
                         if type(value[k].get(f)) is int and value[k][f] >= 0}
    return result or None


def post_edit(provider, files, form, *, preflight=False):
    """One pinned multipart exchange; never log request or response contents."""
    validate_base(provider.base_url)
    return _send_edit(provider, files, form, base=ORIGIN + "/v1", preflight=preflight)


def post_studio_edit(provider, files, form):
    """A different, user-entered credential. Never relax the historical pinned route."""
    from xiyuan_mvp.engine_settings import normalized_base
    if provider.id != "looma-local" or provider.source != "Looma Studio":
        raise ValueError("需要此接口专属的本机密钥。")
    return _send_edit(provider, files, form, base=normalized_base(provider.base_url),
                      preflight=False, inline_only=True)


def _send_edit(provider, files, form, *, base, preflight, inline_only=False):
    with requests.Session() as session:
        session.trust_env = False  # No implicit proxy, .netrc credentials, or alternate CA bundle.
        if preflight:
            # Warm the verified TLS connection without sending any credential or
            # edit. On an unstable link retry the idempotent anonymous probe ONLY.
            for i in range(3):
                try:
                    with session.get(ORIGIN + "/v1/models", allow_redirects=False, verify=True,
                                     timeout=(12, 15), stream=True) as health:
                        if health.status_code not in (200, 401, 403, 405):
                            raise RuntimeError(f"Project preflight HTTP {health.status_code}; edit not sent.")
                        _bounded(health, 1024 * 1024)
                    break
                except requests.RequestException as exc:
                    if i == 2:
                        raise RuntimeError(f"Project preflight {type(exc).__name__}; edit not sent.") from None
        try:
            with session.post(base + "/images/edits", headers={"Authorization": "Bearer " + provider.api_key, "Accept": "application/json"},
                              files=files, data=form, stream=True, verify=True, allow_redirects=False, timeout=(20, 360)) as response:
                _check_status(response, edit_post=True)
                status = response.status_code
                try:
                    payload = json.loads(_bounded(response, _MAX_JSON))
                except (json.JSONDecodeError, UnicodeError):
                    raise ValueError("图像服务未返回有效 JSON。") from None
            items = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
                raise ValueError("图像服务没有返回所请求的单张图片。")
            raw = _image_bytes(session, items[0], inline_only=inline_only)
        except requests.RequestException as exc:
            raise RuntimeError(f"图像服务传输失败 ({type(exc).__name__})；未自动重试。") from None
    return raw, status, payload, items[0]


def generate(provider, left: Path, right: Path, prompt: str, model: str, quality: str, size: str, output: Path) -> dict:
    validate_base(provider.base_url)
    with ExitStack() as stack:
        files = []
        for role, path in (("left", left), ("right", right)):
            handle = stack.enter_context(path.open("rb"))
            if os.fstat(handle.fileno()).st_size > _MAX_IMAGE:
                raise ValueError("输入图片超过大小上限。")
            ext, mime = _FORMATS[_inspect(handle)]
            handle.seek(0)
            files.append(("image[]", (f"{role}.{ext}", handle, mime)))
        form = {"model": model, "prompt": prompt, "quality": quality, "size": size, "n": "1", "response_format": "b64_json"}
        raw, status, payload, item = post_edit(provider, files, form)
    fmt = _inspect(BytesIO(raw))
    # Decode before replacing any prior artifact: verify() alone does not detect every truncated image.
    with Image.open(BytesIO(raw), formats=[fmt]) as im:
        im.load()
        if fmt != "PNG":
            png = BytesIO()
            im.save(png, format="PNG")
            raw = png.getvalue()
    if len(raw) > _MAX_IMAGE:
        raise ValueError("输出图片超过大小上限。")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(raw)
        temp.replace(output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    metadata = {"output_format": fmt.lower()}
    for field in ("quality", "model", "size"):
        value = item.get(field, payload.get(field))
        if isinstance(value, str) and value != provider.api_key and re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", value):
            metadata[field] = value
    return {"artifacts": [output.as_posix()], "http_status": status, "usage": _usage(payload.get("usage")),
            "image_tool_metadata": [metadata]}
