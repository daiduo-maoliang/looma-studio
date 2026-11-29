"""Optional, explicit local CUDA runtime for the model-free Windows build.

Run one external interpreter per repair or panorama (not per tile). Only pixel
arrays and engine options cross the process boundary, never executable objects.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import __version__
from .errors import CancelledError, InpaintingUnavailableError


ENV = "LOOMA_SDXL_PYTHON"
LEGACY_ENV = "XIYUAN_SDXL_PYTHON"


def external_requested():
    from .engine_settings import gpu_preferences
    if os.environ.get("LOOMA_GPU_WORKER") == "1":
        return False
    return bool(getattr(sys, "frozen", False) or gpu_preferences()[0])


def child_env():
    # Never pass cloud keys, model tokens, proxy passwords or PyInstaller state.
    names = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "TEMP", "TMP", "USERPROFILE", "HOME",
             "LOCALAPPDATA", "APPDATA", "PROGRAMFILES", "PROGRAMDATA", "CUDA_PATH",
             "LD_LIBRARY_PATH", "LANG", "LC_ALL", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    return {**{k: os.environ[k] for k in names if k in os.environ},
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
            "LOOMA_GPU_WORKER": "1"}


def run_external(operation, arrays, options, *, progress=None, cancelled=None):
    import numpy as np

    from .engine_settings import gpu_preferences
    saved_python, model_dir = gpu_preferences()
    executable = Path(saved_python or os.environ.get(ENV) or os.environ.get(LEGACY_ENV, ""))
    if not executable.is_absolute() or not executable.is_file():
        raise InpaintingUnavailableError(
            "此免安装包不捆绑 GPU 运行时。请设置 LOOMA_SDXL_PYTHON（也兼容 XIYUAN_SDXL_PYTHON），指向已安装同版 Looma Studio [ai] 的 "
            "CUDA Python 解释器，或选择「极速本地」。")
    if operation not in ("repair", "outpaint", "clone"):
        raise ValueError("Unknown GPU operation")
    if model_dir:
        sdxl = dict(options.get("sdxl_options") or {}, local_files_only=True, cache_dir=model_dir)
        if (Path(model_dir) / "model_index.json").is_file():
            sdxl.update(model_id=model_dir)
        options = {**options, "sdxl_options": sdxl}
    if cancelled and cancelled():
        raise CancelledError("已取消本地 SDXL。")
    with TemporaryDirectory(prefix="xiyuan-gpu-") as temp:
        folder = Path(temp)
        for name, array in arrays.items():
            if array is not None:
                np.save(folder / (name + ".npy"), array, allow_pickle=False)
        (folder / "job.json").write_text(json.dumps(
            dict(version=__version__, operation=operation, options=options), ensure_ascii=False
        ), encoding="utf-8")
        if progress:
            progress("在本机 GPU 运行时处理（离线）", 75)
        env = child_env()
        with subprocess.Popen(
            [str(executable), "-I", "-m", "xiyuan_mvp.local_gpu_runtime", str(folder)],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            while proc.poll() is None:
                if cancelled and cancelled():
                    proc.kill()
                    raise CancelledError("已取消本地 SDXL。")
                try:
                    proc.wait(timeout=.15)
                except subprocess.TimeoutExpired:
                    continue
        if proc.returncode:
            raise InpaintingUnavailableError("本地 SDXL 未完成。请检查 GPU 环境中的 Looma Studio 版本、CUDA、"
                                           "扩散依赖、本地权重及可用显存。")
        image = np.load(folder / "result.npy", allow_pickle=False)
        if image.dtype != np.uint8 or image.shape != arrays["base"].shape:
            raise InpaintingUnavailableError("GPU 运行时返回的画幅或像素格式不符。")
        return image, json.loads((folder / "metrics.json").read_text(encoding="utf-8"))


def _run(folder):
    # Discard the frozen parent's inherited DLL search directory before
    # loading NumPy, OpenCV or CUDA in the user-selected interpreter.
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            raise RuntimeError("SDXL worker is offline")
    sys.addaudithook(offline)
    import numpy as np

    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    if job["version"] != __version__:
        raise ValueError("Mismatched studio/runtime versions")
    def load(key):
        return np.load(folder / (key + ".npy"), allow_pickle=False)
    options = job["options"]
    if job["operation"] == "repair":
        from .sdxl_inpainting import SquareDiffusionInpainter
        engine = SquareDiffusionInpainter({**options.pop("sdxl_options"), "local_files_only": True})
        grid = (load("grid"), load("editable")) if (folder / "grid.npy").is_file() else None
        result, metrics = engine.repair(load("base"), load("mask"),
                                       load("soft") if (folder / "soft.npy").is_file() else None,
                                       request_grid=grid, **options)
    elif job["operation"] == "outpaint":
        from .outpaint_borders import outpaint_borders
        mode = options.pop("mode", "local_sdxl")
        if mode not in ("local_sdxl", "local_sdxl_v2"):
            raise ValueError("External outpainting requires a local SDXL mode")
        result, metrics = outpaint_borders(load("base"), load("mask"), mode, **options)
    elif job["operation"] == "clone":
        from .dynamic_ghost_cleaner import erase_dynamic_clone
        result, metrics = erase_dynamic_clone(load("base"), load("mask"), "local_sdxl", **options)
    else:
        raise ValueError("Unknown GPU operation")
    np.save(folder / "result.npy", result, allow_pickle=False)
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    _run(Path(sys.argv[1]))
