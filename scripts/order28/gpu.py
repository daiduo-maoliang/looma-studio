"""Kaggle worker. The parent stages only the six sealed inputs, never a comparison image."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

SCENES = {
    "intersection_apap": "Historic urban intersection with red brick masonry, natural daylight and paved road.",
    "building": "Continue only the corresponding edges of the existing architecture, street or sky.",
    "santamaria": "Historic Italian church square. Match the actual paving, architecture and sky.",
}
# From the COMPLETE Order 12 v1 receipt, not from a newly staged weights job.
RUNTIME_SHA = "ad885e699625a9ec9234736f4748b0791de93ba5eeb7c48d9ac943d9dc00ae33"
MANIFEST_SHA = "a308d58bfde14ef1b8c2d3dcc4b5767cdac152d9ff472030215df7380fc9aa29"


def sha(p):
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def run(project):
    """Called by the network-disabled notebook; no resolver or download path."""
    start = time.perf_counter()
    inputs = Path("/kaggle/input")
    [receipt] = list(inputs.rglob("order12-runtime.json"))
    assert sha(receipt) == RUNTIME_SHA
    runtime = receipt.parent
    spec = json.loads(receipt.read_bytes())
    for name, expected in spec["files"].items():
        p = runtime / name
        assert p.resolve().is_relative_to(runtime.resolve()) and sha(p) == expected
    tmp = project.parent
    env = dict(os.environ, PYTHONPATH=str(project), PIP_NO_INDEX="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", DIFFUSERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HOME=str(tmp/"hf"), CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps",
                    "--find-links", str(runtime/"wheels"), *spec["deps"]], check=True, env=env)
    [bundle] = list(inputs.rglob("order12-fixtures.bundle"))
    box = tmp/"native"
    box.mkdir()
    with zipfile.ZipFile(bundle) as z:
        sealed = z.read("sealed.json")
        assert hashlib.sha256(sealed).hexdigest() == MANIFEST_SHA
        pinned = json.loads(sealed)["sha256"]
        for cid in SCENES:
            folder = box/cid
            folder.mkdir()
            for n in ("valid.png", "source.png"):
                rel = f"outpaint/{cid}/{n}"
                (folder/n).write_bytes(z.read(rel))
                assert sha(folder/n) == pinned[rel]
    subprocess.run([sys.executable, "-B", "-u", "-m", "scripts.order28.gpu", str(box),
                    str(runtime/"models/sdxl")], check=True, cwd=project, env=env)
    archive = Path("/kaggle/working/order28-native.zip")
    with zipfile.ZipFile(archive, "w") as z:
        for p in sorted(box.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(box).as_posix())
    dump(archive.with_name("order28-receipt.json"), dict(archive_sha256=sha(archive),
         size_bytes=archive.stat().st_size, manifest_sha256=MANIFEST_SHA, runtime_sha256=RUNTIME_SHA,
         worker_wall_seconds=time.perf_counter()-start))


def generate(box, model):
    from importlib.metadata import version
    import cv2
    import numpy as np
    import torch
    from xiyuan_mvp.outpaint_borders import outpaint_borders

    assert torch.cuda.is_available() and os.environ["HF_HUB_OFFLINE"] == "1"
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(2)
    for cid, hint in SCENES.items():
        d = box/cid
        photo = cv2.imread(str(d/"source.png"))
        valid = cv2.imread(str(d/"valid.png"), cv2.IMREAD_GRAYSCALE)
        assert valid.shape == photo.shape[:2] and not photo[valid == 0].any()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out, audit = outpaint_borders(photo, valid, mode="local_sdxl_v2", hint=hint, ring_width=160,
             sdxl_options={"model_id": str(model), "seed": 2026})
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        passes = audit["sdxl_passes"]
        assert len(passes) == audit["ring_count"] and all(
            r["device"] == "cuda" and r["completed_denoising_steps"] > 0 for r in passes)
        assert np.array_equal(photo[valid != 0], out[valid != 0])
        assert cv2.imwrite(str(d/"v2.png"), out)
        peak = max(audit["peak_vram_mib"], torch.cuda.max_memory_allocated()/2**20)
        reserved = max(torch.cuda.max_memory_reserved()/2**20, *(p["peak_reserved_vram_mb"] for p in passes))
        dump(d/"audit.json", dict(scene=cid, elapsed_seconds=elapsed, peak_vram_mib=peak,
             peak_reserved_mib=reserved, source_sha256=sha(d/"source.png"), mask_sha256=sha(d/"valid.png"),
             png_sha256=sha(d/"v2.png"), engine=audit))
        print(f"Order28 {cid}: {len(passes)} passes, {elapsed:.1f}s, {peak:.1f} MiB allocated", flush=True)
    dump(box/"device.json", dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
         cuda=torch.version.cuda, software={k:version(k) for k in ("diffusers","transformers","accelerate")}))


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))
