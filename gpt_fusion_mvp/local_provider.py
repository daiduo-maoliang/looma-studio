"""Optional project provider: public settings on disk, secret in Windows Credential Manager."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path

PROFILE_ID = "xiyuan-ailzd"
ORIGIN = "https://x.ailzd.com"
CREDENTIAL_TARGET = "Xiyuan.Fusion/x.ailzd.com"
IMAGE_MODELS = ("gpt-image-2.6-sunburst", "gpt-image-2.6-flare")


def profile_path() -> Path | None:
    directory = os.environ.get("LOCALAPPDATA")
    return Path(directory) / "Xiyuan" / "fusion-provider.json" if directory else None


def validate_base(base: str) -> str:
    # Exact matches also exclude userinfo, ports, fragments, query strings,
    # alternate hosts, HTTP, and arbitrary paths before reading the credential.
    if base not in (ORIGIN, ORIGIN + "/", ORIGIN + "/v1", ORIGIN + "/v1/"):
        raise ValueError("项目服务商地址与本机凭据绑定的 HTTPS 地址不一致。")
    return base.rstrip("/")


def read_settings() -> dict | None:
    path = profile_path()
    if path is None:
        return None
    try:
        settings = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError("项目服务商配置读取失败，请检查 fusion-provider.json。") from exc
    fields = {"id", "name", "mainline_model", "image_model", "base_url", "route"}
    if (not isinstance(settings, dict) or settings.keys() != fields
            or not all(isinstance(value, str) and value.strip() for value in settings.values())
            or settings["id"] != PROFILE_ID or settings["image_model"] not in IMAGE_MODELS
            or settings["mainline_model"] != "gpt-5.5" or settings["route"] != "images"):
        raise ValueError("项目服务商配置字段或模型无效，请检查 fusion-provider.json。")
    settings["base_url"] = validate_base(settings["base_url"])
    return settings


class _Credential(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME), ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(wintypes.BYTE)), ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD), ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR), ("UserName", wintypes.LPWSTR),
    ]


def read_credential() -> str:
    if os.name != "nt":
        raise ValueError("项目服务商需要 Windows 凭据管理器。")
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    ptr = ctypes.POINTER(_Credential)()
    api.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(type(ptr))]
    api.CredReadW.restype = wintypes.BOOL
    api.CredFree.argtypes = [ctypes.c_void_p]
    api.CredFree.restype = None
    if not api.CredReadW(CREDENTIAL_TARGET, 1, 0, ctypes.byref(ptr)):  # CRED_TYPE_GENERIC
        raise ValueError("无法读取 Xiyuan.Fusion 的 Windows 通用凭据。")
    try:
        cred = ptr.contents
        if not cred.CredentialBlob or not (0 < cred.CredentialBlobSize <= 2560) or cred.CredentialBlobSize % 2:
            raise ValueError("项目服务商凭据格式无效。")
        try:
            key = ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize).decode("utf-16-le").rstrip("\0")
        except UnicodeDecodeError:
            raise ValueError("项目服务商凭据格式无效。") from None
        if not key or any(ord(char) < 33 or ord(char) > 126 for char in key):
            raise ValueError("项目服务商凭据格式无效。")
        return key
    finally:
        api.CredFree(ptr)
