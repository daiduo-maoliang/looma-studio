"""Local-only Studio preferences. Only the explicitly confirmed transport unwraps a key.

No lookup of environment API keys, CC-Switch databases, browser stores or .env files.
The fixed legacy provider is the only implicit compatibility profile.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from threading import RLock
from urllib.parse import urlsplit, urlunsplit

from gpt_fusion_mvp import local_provider as local


DEFAULTS = dict(base_url="https://api.openai.com/v1", model=local.IMAGE_MODELS[0],
                python_path="", model_dir="", output_dir="", export_format="PNG")
INSTALL = "pip install -r requirements/windows-gpu.txt"
_LOCK = RLock()
_CONSENT = ContextVar("looma_confirmed_image_service", default=None)
_KEY_LIKE = re.compile(r"(?:\bsk-(?:proj-)?[A-Za-z0-9_-]{12,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bhf_[A-Za-z0-9]{20,})")


def config_dir() -> Path:
    if os.name == "nt":
        return (Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming") / "LoomaStudio").resolve()
    return (Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "LoomaStudio").resolve()


def _safe_folder() -> Path:
    path = config_dir()
    roots = [Path(__file__).resolve().parents[1]]
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    if any(path.is_relative_to(root) for root in roots):
        raise ValueError("不能把本机配置保存在程序或项目目录中。")
    path.mkdir(exist_ok=True, parents=True, mode=0o700)
    return path


def open_config_dir():
    folder = _safe_folder()
    if os.name == "nt":
        os.startfile(folder)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def normalized_base(value: str) -> str:
    msg = "请使用 HTTPS 接口地址，不含密钥、查询参数、用户名或密码。"
    if not isinstance(value, str) or not value.isascii() or len(value) > 512 or re.search(r"[\s\\?#%]", value):
        raise ValueError(msg)
    try:
        p = urlsplit(value)
        host, port = p.hostname, p.port
    except ValueError:
        raise ValueError(msg) from None
    if (p.scheme != "https" or not host or p.username is not None or p.password is not None
            or not re.fullmatch(r"[A-Za-z0-9.-]+", host) or host.startswith(".") or host.endswith(".")
            or not re.fullmatch(r"(?:/[\w.-]+)*/?", p.path) or any(s in (".", "..") for s in p.path.split("/"))):
        raise ValueError(msg)
    return urlunsplit(("https", host + (f":{port}" if port not in (443, None) else ""),
                       p.path.rstrip("/") or "/v1", "", ""))


def _state(*, legacy_fallback=True):
    path = config_dir() / "engine-settings.json"
    try:
        if path.is_symlink() or path.stat().st_size > 48_000:
            raise ValueError
        data = json.loads(path.read_bytes())
        if (not isinstance(data, dict) or data.keys() - (DEFAULTS.keys() | {"sealed", "legacy"})
                or not all(isinstance(data.get(k), str) for k in DEFAULTS)
                or not isinstance(data.get("sealed", ""), str) or type(data.get("legacy", False)) != bool):
            raise ValueError
        data["base_url"] = normalized_base(data["base_url"])
        return data
    except FileNotFoundError:
        try:
            legacy = local.read_settings() if legacy_fallback else None
        except (ValueError, OSError):
            legacy = None
        return {**DEFAULTS, **(dict(base_url=normalized_base(legacy["base_url"]),
                                    model=legacy["image_model"], legacy=True) if legacy else {})}
    except (OSError, ValueError, TypeError):
        # Treat a corrupt store as unconfigured; an explicit save repairs it.
        return dict(DEFAULTS)


def _legacy(s):
    return s.get("legacy") and s["base_url"] == local.ORIGIN + "/v1"


def _key(s):
    if s.get("sealed"):
        return local.unseal_key(s["sealed"], s["base_url"])
    if _legacy(s):
        return local.read_credential()
    return ""


def _public(s):
    ready = bool(s.get("sealed") or (_legacy(s) and local.credential_present()))
    return {**{k: s[k] for k in DEFAULTS}, "configured": ready}


def snapshot():
    with _LOCK:
        return _public(_state())


def cloud_available():
    return snapshot()["configured"]


def _write(s):
    directory = _safe_folder()
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=directory, delete=False) as f:
            tmp = Path(f.name)
            json.dump(s, f, ensure_ascii=False)
        tmp.replace(directory / "engine-settings.json")
    except OSError:
        raise ValueError("无法保存本机配置，请检查用户配置目录权限。") from None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _validate_key(key):
    if not isinstance(key, str) or not re.fullmatch(r"[!-~]{1,2048}", key):
        raise ValueError("密钥不能包含空格、换行或非英文符号。")
    return key


def _validate_path(value, kind):
    if not value:
        return ""
    p = Path(value)
    if (not p.is_absolute() or str(p).startswith(("\\\\", "//"))
            or any(ord(c) < 32 for c in value) or ".." in p.parts):
        raise ValueError("请选择本机绝对路径，不支持网络共享路径。")
    if kind == "python_path" and (not re.fullmatch(r"python(?:3(?:\.\d+)?)?(?:\.exe)?", p.name.lower())
                                  or not p.is_file()):
        raise ValueError("请选择已安装的本机 Python 解释器。")
    if kind == "model_dir" and not p.is_dir():
        raise ValueError("请选择已存在的离线模型目录。")
    return str(p)


def _still_current(s, expected):
    if expected is not None and normalized_base(expected) != s["base_url"]:
        raise ValueError("接口已在另一个窗口中更改。请重新打开设置，再确认密钥对应的服务商。")


def save_settings(*, expected_base_url=None, **fields):
    if fields.keys() - (DEFAULTS.keys() | {"api_key"}) or any(not isinstance(v, str) for v in fields.values()):
        raise ValueError("配置字段无效。")
    with _LOCK:
        s = _state()
        _still_current(s, expected_base_url)
        key = fields.pop("api_key", "")
        if any(_KEY_LIKE.search(value) or (key and key in value) for value in fields.values()):
            raise ValueError("密钥只能填写在 API 密钥框中。")
        base = normalized_base(fields.pop("base_url", s["base_url"]).strip())
        if base != s["base_url"]:
            if not key and (s.get("sealed") or _legacy(s)):
                raise ValueError("更换接口地址时，请填写该服务自己的密钥，或先清空旧密钥。")
            s.pop("sealed", None)
            s.pop("legacy", None)
        if key:
            s["sealed"] = local.seal_key(_validate_key(key), base)
            s.pop("legacy", None)
        s["base_url"] = base
        for k, value in fields.items():
            value = value.strip()
            if k == "model" and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", value):
                raise ValueError("请填写服务商提供的有效模型名称。")
            if k == "export_format" and value not in ("PNG", "JPG"):
                raise ValueError("导出格式须为 PNG 或 JPG。")
            s[k] = _validate_path(value, k) if k in ("python_path", "model_dir", "output_dir") else value
        _write(s)
        return _public(s)


def clear_key(*, base_url=None):
    with _LOCK:
        s = _state()
        _still_current(s, base_url)
        if _legacy(s):
            local.delete_legacy_credential()
        s.pop("sealed", None)
        s.pop("legacy", None)
        _write(s)
        return _public(s)


def test_connection(base_url=None, api_key=""):
    import requests
    try:
        with _LOCK:
            s = _state()
            base = normalized_base(s["base_url"] if base_url is None else base_url.strip())
            if _KEY_LIKE.search(base) or (api_key and api_key in base):
                raise ValueError
            if not api_key and base != s["base_url"]:
                raise ValueError
            key = _validate_key(api_key) if api_key else _key(s)
        if not key:
            return dict(ok=False, message="尚未填写 API 密钥。")
        with requests.Session() as session:
            session.trust_env = False
            with session.get(base + "/models", headers={"Authorization": "Bearer " + key},
                             allow_redirects=False, timeout=(4, 8), stream=True) as reply:
                status = reply.status_code
                # Do not consume, display or log the provider's response body.
        if status == 200:
            return dict(ok=True, message="模型列表接口可达；未上传图片，未验证生图权限。")
        return dict(ok=False, message=f"模型列表返回 HTTP {int(status)}，请检查地址和权限；未发起生图。")
    except (OSError, ValueError, requests.RequestException):
        return dict(ok=False, message="连通性测试未通过。请检查 HTTPS 地址，并填写该服务自己的密钥。")


@contextmanager
def approved_provider(base_url, model):
    """Pin the exact service/model the user saw through all tiles of a worker."""
    token = _CONSENT.set((normalized_base(base_url), model))
    try:
        yield
    finally:
        _CONSENT.reset(token)


def provider_for_edit():
    """Resolve the key and its exact destination together, just before a confirmed edit."""
    from gpt_fusion_mvp.core import Provider, load_provider
    with _LOCK:
        s = _state()
        if _CONSENT.get() is not None and _CONSENT.get() != (s["base_url"], s["model"]):
            raise ValueError("云端接口或模型在确认后发生变化。操作已停止，请重新确认。")
        if s.get("sealed"):
            return Provider(id="looma-local", name="本机云端引擎", source="Looma Studio",
                            base_url=s["base_url"], image_model=s["model"], api_key=_key(s), route="images")
        if _legacy(s):
            return Provider(id=local.PROFILE_ID, name="本机云端引擎", source="项目本机配置",
                            base_url=s["base_url"], image_model=s["model"], api_key=_key(s), route="images")
        if _CONSENT.get() is None and not (config_dir() / "engine-settings.json").exists():
            # Pinned ID explicitly prevents any fallback to another store.
            return load_provider(local.PROFILE_ID)
        raise ValueError("请先在设置中保存此接口的 API 密钥。")


def gpu_preferences():
    """Reading hardware preferences must never open a credential or the legacy provider."""
    with _LOCK:
        s = _state(legacy_fallback=False)
        return s["python_path"], s["model_dir"]


def preferences():
    """Public settings only, without a credential lookup."""
    with _LOCK:
        s = _state()
        return {k: s[k] for k in DEFAULTS}


def find_python():
    saved, _ = gpu_preferences()
    for candidate in (saved, os.environ.get("LOOMA_SDXL_PYTHON"), os.environ.get("XIYUAN_SDXL_PYTHON"),
                      None if getattr(sys, "frozen", False) else sys.executable,
                      shutil.which("python.exe" if os.name == "nt" else "python3")):
        if candidate:
            try:
                if "windowsapps" not in (part.lower() for part in Path(candidate).parts):
                    return _validate_path(candidate, "python_path")
            except (ValueError, OSError, IndexError):
                pass
    return ""


def _nvidia_memory():
    if os.name == "nt":
        candidates = [Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/nvidia-smi.exe",
                      Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"]
    else:
        candidates = [Path("/usr/bin/nvidia-smi")]
    for executable in candidates:
        if executable.is_file():
            try:
                p = subprocess.run([str(executable), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                   capture_output=True, timeout=4, check=True,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                return max(int(x.strip()) for x in p.stdout.splitlines() if x.strip().isdigit())
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
    return 0


def probe_gpu(python_path=None, model_dir=None):
    """User-initiated probe. No installation, model download or untrusted stdout in UI."""
    from . import __version__
    from .local_gpu_runtime import child_env
    saved, weights = gpu_preferences()
    path = python_path or saved or find_python()
    model_dir = weights if model_dir is None else model_dir
    memory = _nvidia_memory()
    summary = f"NVIDIA 显存 {memory/1024:.1f} GB。" if memory else "未通过 nvidia-smi 检测到 NVIDIA 显卡。"
    verified_path = ""
    def result(ok, detail):
        return dict(ok=ok, message=summary + detail, python_path=verified_path)

    try:
        verified_path = _validate_path(path, "python_path")
        _validate_path(model_dir, "model_dir")
        if not path:
            return result(False, "请选择安装了 CUDA 版 PyTorch 的 Python；CPU 拼接不受影响。")
        code = ("import torch, diffusers, accelerate, transformers, peft, safetensors, xiyuan_mvp;"
                f"assert xiyuan_mvp.__version__ == {__version__!r};"
                "assert torch.cuda.is_available();print('LOOMA_CUDA',"
                "max(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count())))")
        p = subprocess.run([path, "-I", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           stdin=subprocess.DEVNULL, timeout=35, check=True, env=child_env(),
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        capacity = re.search(rb"^LOOMA_CUDA (\d+)\r?$", p.stdout, re.M)
        if capacity is None:
            return result(False, "未验证 PyTorch CUDA。")
        if int(capacity[1]) < 7.5 * 1024**3:
            return result(False, "CUDA 可用，但显存低于建议的 8 GB。")
        if not model_dir or not Path(model_dir).is_dir():
            return result(False, "CUDA 可用；请选择本地 SDXL 模型目录。")
        weights = Path(model_dir)
        if not ((weights / "model_index.json").is_file() or any(weights.glob(
                "models--diffusers--stable-diffusion-xl-1.0-inpainting-0.1/snapshots/*/model_index.json"))):
            return result(False, "CUDA 可用，但此目录未找到 SDXL 修复模型索引。")
        return result(True, "PyTorch CUDA 与本地模型索引已就绪（未加载权重）。")
    except (ValueError, OSError, subprocess.SubprocessError):
        return result(False, "未验证 CUDA 运行环境。请检查解释器、同版本 Looma 及 GPU 依赖；CPU 拼接不受影响。")
