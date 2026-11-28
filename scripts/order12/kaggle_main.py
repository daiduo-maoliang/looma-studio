"""Kaggle T4 bootstrap. Installs wheels only from the pinned, read-only CPU artifact."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run(project, archive_hash, manifest_hash):
    from scripts.order12.stage_runtime import DEPS, REV, WEIGHTS, ALEX
    inputs=Path("/kaggle/input")
    tmp=project.parent
    [runtime_receipt]=list(inputs.rglob("order12-runtime.json"))
    runtime=runtime_receipt.parent
    weights=json.loads(runtime_receipt.read_text())
    assert weights["revision"]==REV and weights["deps"]==list(DEPS)
    for rel,h in weights["files"].items():
        path=(runtime/rel).resolve()
        assert path.is_relative_to(runtime.resolve()) and sha(path)==h
    assert all(weights["files"]["models/sdxl/"+r]==h for r,h in WEIGHTS.items())
    assert weights["files"]["torch/hub/checkpoints/alexnet-owt-7be5be79.pth"]==ALEX
    env=dict(os.environ, PYTHONPATH=str(project),TORCH_HOME=str(runtime/"torch"),HF_HOME=str(tmp/"hf"),
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",DIFFUSERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
             PIP_NO_INDEX="1",CUDA_VISIBLE_DEVICES="0",OMP_NUM_THREADS="2",PYTHONUNBUFFERED="1")
    subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps",
                    "--find-links",str(runtime/"wheels"),*DEPS],env=env,check=True)
    [bundle]=list(inputs.rglob("order12-fixtures.bundle"))
    assert sha(bundle)==archive_hash
    out=tmp/"results"
    with zipfile.ZipFile(bundle) as z:
        for phase in ("generate","evaluate"):
            box=tmp/phase
            members=(("inputs/","outpaint/") if phase=="generate" else ("eval/",))
            names=[s for s in z.namelist() if s=="sealed.json" or s.startswith(members)]
            assert len(names)==(31 if phase=="generate" else 17)
            assert all((box/s).resolve().is_relative_to(box.resolve()) for s in names)
            z.extractall(box,names)
            assert sha(box/"sealed.json")==manifest_hash
            if phase=="generate":
                assert not (box/"eval").exists()
            else:
                assert json.loads((out/"run.json").read_text())["status"]=="frozen"
            print("Starting offline",phase,flush=True)
            subprocess.run([sys.executable,"-B","-u","-m","scripts.order12.gpu_eval",phase,str(box),str(out),
                            str(runtime/"models")],env=env,cwd=project,check=True)
    assert json.loads((out/"run.json").read_text())["status"]=="complete"
    work=Path("/kaggle/working")
    (out/"weights.json").write_text(json.dumps(weights,indent=2))
    archive=work/"order12-results.zip"
    with zipfile.ZipFile(archive,"w") as z:
        for p in sorted(out.rglob("*")):
            if p.is_file(): z.write(p,p.relative_to(tmp).as_posix())
    receipt=dict(status="complete",manifest_sha256=manifest_hash,archive_sha256=sha(archive),
                 size_bytes=archive.stat().st_size,runtime_sha256=sha(runtime_receipt))
    (work/"order12-receipt.json").write_text(json.dumps(receipt,indent=2))
    print("Verified run complete",receipt["archive_sha256"],flush=True)
