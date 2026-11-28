"""Private notebook entry: separate network setup from offline inference and verified results."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
from importlib import metadata


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(project, sealed_hash, zip_hash):
    import torch
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    work = Path("/kaggle/working")
    tmp = project.parent
    env = dict(os.environ, PYTHONPATH=str(project), HF_HUB_DISABLE_XET="1", TORCH_HOME=str(tmp/"torch"),
               HF_HOME=str(tmp/"huggingface"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DOWNLOAD_TIMEOUT="180", HF_HUB_ETAG_TIMEOUT="45", OMP_NUM_THREADS="2",
               CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
    print("Staging checksum-locked benchmark inputs.", flush=True)
    srcs = [p for p in Path("/kaggle/input").rglob("sealed.json") if sha(p)==sealed_hash]
    if srcs:
        [manifest] = srcs
        fixtures = manifest.parent
    else:
        [archive] = [p for p in Path("/kaggle/input").rglob("fixtures.zip") if sha(p)==zip_hash]
        fixtures = tmp/"fixtures"
        with zipfile.ZipFile(archive) as z:
            assert all((fixtures/k).resolve().is_relative_to(fixtures.resolve()) for k in z.namelist())
            z.extractall(fixtures)
    assert sha(fixtures/"sealed.json") == sealed_hash
    m = json.loads((fixtures/"sealed.json").read_text())
    arms = {a for c in m["cases"] for a in c["generate"]}
    constraints = tmp/"constraints.txt"
    constraints.write_text("\n".join(f"{k}=={metadata.version(k)}" for k in ("torch","torchvision")))
    deps = ["lpips==0.1.4", "diffusers==0.35.1", "transformers==4.56.2", "accelerate==1.10.1",
            "peft==0.17.1", "huggingface-hub==0.35.3"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                    "-c", str(constraints), *deps], check=True, env=env, timeout=900)
    # Only pinned public weights; no tokens, signed URLs or download exceptions in logs.
    prefetch = ("from pathlib import Path; from scripts.order5b import prefetch as p; "
                "import sys; p.MODELS={k:v for k,v in p.MODELS.items() if k in sys.argv[3:]}; "
                "p.main(Path(sys.argv[1]),Path(sys.argv[2]))")
    wanted = [k for a,k in (("sd15","sd15"),("sdxl25","sdxl")) if a in arms]
    subprocess.run([sys.executable,"-c",prefetch,str(tmp),str(work/"weights.json"),*wanted],
                   cwd=project, env=env, check=True, timeout=3600, stderr=subprocess.DEVNULL)
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",DIFFUSERS_OFFLINE="1")
    subprocess.run([sys.executable,"-u","-B","-m","scripts.order8.gpu_eval",str(fixtures),
                    str(tmp/"results"),str(tmp/"models")], env=env, cwd=project, check=True, timeout=14400)
    artifact = work/"order8-results.zip"
    with zipfile.ZipFile(artifact, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in sorted((tmp/"results").rglob("*")):
            if p.is_file():
                z.write(p,p.relative_to(tmp).as_posix())
    receipt = dict(status="complete",stage=m["stage"],manifest_sha256=sealed_hash,
                   archive_sha256=sha(artifact),size_bytes=artifact.stat().st_size)
    (work/"order8-receipt.json").write_text(json.dumps(receipt,indent=2))
    print("Finished",m["stage"],receipt["archive_sha256"], flush=True)

