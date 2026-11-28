"""Notebook entry after reconstructing the small allow-listed source tree."""
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from importlib import metadata
from pathlib import Path


def run(project, expected_zip_sha, manifest_sha):
    import torch
    work = Path("/kaggle/working")
    scratch = project.parent
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    state = dict(gpu=torch.cuda.get_device_name(0), source=expected_zip_sha)

    def mark(stage):
        state.update(stage=stage, timestamp=time.time())
        (work / "run-status.json").write_text(json.dumps(state, indent=2))
        print(stage, flush=True)

    env = dict(os.environ, PYTHONPATH=str(project), TORCH_HOME=str(scratch / "torch"),
               HF_HOME=str(scratch / "huggingface"), HF_HUB_DISABLE_XET="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DOWNLOAD_TIMEOUT="180", HF_HUB_ETAG_TIMEOUT="45",
               OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
    mark("staging")
    archives = list(Path("/kaggle/input").rglob("fixtures.zip"))
    if archives:
        [archive] = archives
        with archive.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == expected_zip_sha
        fixtures = scratch / "fixtures"
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                assert (fixtures/m).resolve().is_relative_to(fixtures)
            z.extractall(fixtures)
    else:
        [manifest] = [p for p in Path("/kaggle/input").rglob("manifest.json")
                      if hashlib.sha256(p.read_bytes()).hexdigest() == manifest_sha]
        fixtures = manifest.parent
    assert hashlib.sha256((fixtures/"manifest.json").read_bytes()).hexdigest() == manifest_sha
    constraints = scratch / "platform-torch.txt"
    constraints.write_text("\n".join(f"{k}=={metadata.version(k)}" for k in ("torch", "torchvision")))
    mark("installing")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-c", str(constraints),
                    "diffusers==0.35.1", "transformers==4.56.2", "accelerate==1.10.1", "peft==0.17.1",
                    "huggingface-hub==0.35.3", "lpips==0.1.4", "scikit-image>=0.22,<0.27", "PyYAML>=6,<7"],
                   check=True, timeout=900)
    mark("weights")
    subprocess.run([sys.executable, "-u", str(project/"scripts/order5b/prefetch.py"), str(scratch),
                    str(work / "weights.json")], env=env, check=True, timeout=3600)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DIFFUSERS_OFFLINE="1")
    runner = [sys.executable, "-B", "-u", str(project / "scripts/order5b_gpu_eval.py"),
              "--fixtures", str(fixtures), "--out", str(work/"results")]
    model_args = [a for m in ["sd15", "sdxl", "lcm"] for a in ("--"+m, str(scratch/"models"/m))]
    mark("gpu_evaluation")
    subprocess.run(runner + model_args, cwd=project, env=env, check=True, timeout=12600)
    paths = sorted(p for p in (work/"results").rglob("*") if p.is_file())
    assert (work / "results/master_sdxl_comparison.csv") in paths and (work/"results/summary.json") in paths
    files = {p.relative_to(work).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (work/"result-sha256.json").write_text(json.dumps(files, indent=2))
    mark("complete")
