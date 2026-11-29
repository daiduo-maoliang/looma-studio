"""Loopback-only settings operations, kept separate from shareable studio jobs."""
from __future__ import annotations

from ipaddress import ip_address

from . import engine_settings


ROOT = "/api/settings"
SAVE = {"base_url", "model", "api_key", "python_path", "model_dir", "output_dir", "export_format"}
ROUTES = {ROOT, ROOT + "/test", ROOT + "/clear-key", ROOT + "/gpu", ROOT + "/open-folder"}
PUBLIC = SAVE.difference({"api_key"}) | {"configured"}


def trusted_local_request(handler, *, write):
    """Do not expose local machine settings even when serving canvases on a LAN."""
    headers = handler.headers
    if not all(ip_address(address[0]).is_loopback for address in
               (handler.server.server_address, handler.client_address, handler.connection.getsockname())):
        return False
    if any(h.lower() == "forwarded" or h.lower().startswith("x-forwarded-") for h in headers):
        return False
    if headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
        return False
    # The transport already validated Host against the actual listening address.
    # Browser forms cannot send application/json; reject missing/null/foreign origins too.
    return not write or headers.get_all("Origin", []) == ["http://" + headers["Host"].lower()]


def public_snapshot(data):
    # Use an allowlist, not a blacklist: a future provider field is private by default.
    return {key: data[key] for key in PUBLIC}


def execute(path, data):
    allowed = {ROOT: SAVE | {"expected_base_url"}, ROOT + "/test": {"base_url", "api_key"},
               ROOT + "/clear-key": {"base_url"},
               ROOT + "/gpu": {"python_path", "model_dir"}}.get(path, set())
    if data.keys() - allowed or any(not isinstance(v, str) or len(v) > 4096 for v in data.values()):
        raise ValueError("Invalid settings fields")
    if path == ROOT:
        return public_snapshot(engine_settings.save_settings(**data))
    if path == ROOT + "/clear-key":
        return public_snapshot(engine_settings.clear_key(**data))
    if path == ROOT + "/test":
        result = engine_settings.test_connection(**data)
        return {"ok": result["ok"], "message": result["message"]}
    if path == ROOT + "/gpu":
        result = engine_settings.probe_gpu(**data)
        # Only the auto-detected path needs returning. A rejected input might
        # contain pasted private text; never reflect it through diagnostics.
        return {"ok": result["ok"], "message": result["message"],
                "python_path": "" if data.get("python_path") else result["python_path"]}
    if path == ROOT + "/open-folder":
        engine_settings.open_config_dir()
        return {"ok": True, "message": "已打开本机配置目录。"}
    raise ValueError("Unknown settings operation")
