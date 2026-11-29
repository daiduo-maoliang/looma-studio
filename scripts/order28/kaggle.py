"""Build and verify the private Order 28 notebook. No model/fixtures are uploaded.

Use python -m scripts.order28.kaggle {submit,status,verify,fetch}; set KAGGLE_CLI
to the authenticated CLI executable. Its stdout (may contain signed URLs) is
never logged. The timeout is a worker limit, not an instruction to wait in queue.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time
import zipfile

from scripts.order28.gpu import MANIFEST_SHA, RUNTIME_SHA, SCENES, dump, sha

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT/".work/order28"
OUT = ROOT/"outputs/order28-offline-sdxl-outpaint-v2-20261129"
RECORD = OUT/"run.json"
KERNEL = "hunuunnn/xiyuan-order28-offline-sdxl-v2-20261129"
DATA = "hunuunnn/xiyuan-order12-fixtures-20261128"
RUNTIME = "hunuunnn/xiyuan-order12-runtime-20261128"
SOURCES = ["scripts/order28/gpu.py", *["xiyuan_mvp/"+s+".py" for s in
           ("__init__", "outpaint_borders", "offline_sdxl_outpaint_v2", "outpaint_alignment",
            "sdxl_inpainting", "cloud_seam_repair", "seam_attachment", "multiband", "errors")]]


def read(p):
    return json.loads(p.read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cli(*args, timeout=120):
    env = {k:v for k,v in os.environ.items() if k.upper() not in {"HTTP_PROXY","HTTPS_PROXY","ALL_PROXY"}}
    exe = env.get("KAGGLE_CLI", "kaggle")
    proc = subprocess.run([exe, *map(str, args)], capture_output=True,
                          env={**env, "PYTHONUTF8":"1"}, timeout=timeout)
    msg = (proc.stdout + proc.stderr).decode("utf8", errors="replace")
    if proc.returncode:
        kinds = re.findall(r"\b(?:401|403|404|429|5\d\d|Timeout|ConnectionError|SSLError|ProxyError)\b", msg)
        raise RuntimeError(f"Kaggle CLI exit {proc.returncode} ({', '.join(sorted(set(kinds))) or 'no status'})")
    return msg


def build(accelerator):
    folder = WORK/"notebook"
    folder.mkdir(parents=True, exist_ok=True)
    nb = folder/"order28.ipynb"
    source = ["from pathlib import Path\nimport sys,tempfile\nPath('/kaggle/temp').mkdir(exist_ok=True)\n"
              "project=Path(tempfile.mkdtemp(dir='/kaggle/temp'))/'project'\n"
              "def stage(name,src):\n p=project/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(src,encoding='utf8')"]
    for rel in SOURCES:
        code = (ROOT/rel).read_text("utf-8-sig")
        compile(code, rel, "exec")
        source.append(f"stage({rel!r},{code!r})")
    source.append("sys.path.insert(0,str(project))\nfrom scripts.order28.gpu import run\nrun(project)")
    cells = [dict(id=f"c{i}", cell_type="code", metadata={}, outputs=[], execution_count=None,
                  source=c.splitlines(True)) for i,c in enumerate(source)]
    dump(nb, dict(nbformat=4, nbformat_minor=5,
         metadata={"kernelspec":{"display_name":"Python 3","name":"python3","language":"python"}}, cells=cells))
    meta = dict(id=KERNEL, title="Xiyuan Order28 Offline SDXL V2 20261129", code_file=nb.name,
                language="python", kernel_type="notebook", is_private=True, enable_gpu=True,
                enable_tpu=False, enable_internet=False, machine_shape=accelerator,
                dataset_sources=[DATA], kernel_sources=[RUNTIME], competition_sources=[],model_sources=[])
    dump(folder/"kernel-metadata.json", meta)
    assert {p.name for p in folder.iterdir()} == {nb.name,"kernel-metadata.json"}
    return folder, dict(kernel=KERNEL, requested_accelerator=accelerator, private=True, enable_internet=False,
                dataset=DATA, runtime=RUNTIME, notebook_sha256=sha(nb),
                source_sha256={rel:sha(ROOT/rel) for rel in SOURCES})


def submit(accelerator):
    folder, record = build(accelerator)
    previous = read(RECORD) if RECORD.is_file() else None
    msg = cli("kernels", "push", "-p", folder, "-t", "900", "--accelerator", accelerator)
    m = re.search(r"version\s+(\d+)", msg, re.I)
    if not m or "success" not in msg.lower():
        raise RuntimeError("Submission not confirmed")
    OUT.mkdir(parents=True, exist_ok=True)
    if previous and previous["version"] != int(m[1]):
        # Record what was actually observed, not a claim that a queued version was cancelled.
        keys = ("version", "requested_accelerator", "submitted_at", "status", "observed_queued_at")
        record["previous_observations"] = [*previous.get("previous_observations", []),
            {**{k:previous[k] for k in keys if k in previous}, "checked_at":now()}]
    dump(RECORD, {**record, "version":int(m[1]), "submitted_at":now(), "status":"SUBMITTED"})
    print("Submitted v"+m[1], accelerator)


def status():
    rec = read(RECORD)
    m = re.search(r"KernelWorkerStatus\.(\w+)", cli("kernels","status",f"{KERNEL}/{rec['version']}"))
    if not m:
        raise RuntimeError("Kaggle returned no recognizable status")
    state = m[1].upper()
    if state != rec["status"]:
        dump(RECORD, {**rec, "status":state, **{f"observed_{state.lower()}_at":now()}})
    print(state)
    return state


def verify():
    rec = read(RECORD)
    folder = WORK/"remote"
    cli("kernels","pull",f"{KERNEL}/{rec['version']}","-p",folder,"-m")
    meta = read(folder/"kernel-metadata.json")
    assert meta["enable_internet"] is False and meta["is_private"] is True and meta["enable_gpu"] is True
    assert meta["id"] == KERNEL and meta["dataset_sources"] == [DATA] and meta["kernel_sources"] == [RUNTIME]
    def source(nb):
        return ["".join(c["source"]) for c in nb["cells"]]
    [remote] = folder.glob("*.ipynb")
    nb = WORK/"notebook/order28.ipynb"
    assert sha(nb) == rec["notebook_sha256"] and source(read(nb)) == source(read(remote))
    dump(RECORD, {**rec, "remote_metadata_verified":True, "submitted_cells_match":True})
    print("Verified private offline GPU version and source cells")


def monitor():
    """Bounded observation: queue age counts from submission, not from this command."""
    rec = read(RECORD)
    submitted = datetime.fromisoformat(rec["submitted_at"])
    while True:
        for attempt in range(3):
            try:
                state = status()
                break
            except (RuntimeError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
        if state == "COMPLETE":
            return
        if state not in {"QUEUED","RUNNING","PENDING","INITIALIZING"}:
            raise SystemExit("Terminal/unexpected Kaggle status: " + state)
        age = (datetime.now(timezone.utc) - submitted).total_seconds()
        if state != "RUNNING" and age >= 25*60:
            raise SystemExit("Queue exceeded 25 min; inspect status/logs before scheduling any alternative")
        if age > 45*60:
            raise SystemExit("Monitor deadline; inspect job rather than silently resubmitting")
        time.sleep(40)


def unpack():
    rec = read(RECORD)
    raw = WORK/"download"
    receipt = read(raw/"order28-receipt.json")
    archive = raw/"order28-native.zip"
    assert rec["remote_metadata_verified"] and rec["status"] == "COMPLETE"
    assert sha(archive) == receipt["archive_sha256"] and archive.stat().st_size == receipt["size_bytes"]
    assert receipt["manifest_sha256"] == MANIFEST_SHA and receipt["runtime_sha256"] == RUNTIME_SHA
    names = {f"{cid}/{n}" for cid in SCENES for n in ("source.png","valid.png","v2.png","audit.json")}
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == sorted(names | {"device.json"})
        assert sum(f.file_size for f in z.infolist()) <= 96 * 2**20
        z.extractall(WORK/"native")
    dump(RECORD, {**rec, "receipt":receipt, "device":read(WORK/"native/device.json")})
    print("Verified native files and run receipt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["submit","status","monitor","verify","fetch","unpack"])
    ap.add_argument("--accelerator", choices=["NvidiaTeslaT4","NvidiaTeslaP100"], default="NvidiaTeslaT4")
    a = ap.parse_args()
    if a.action == "submit":
        submit(a.accelerator)
    elif a.action == "status":
        status()
    elif a.action == "monitor":
        monitor()
    elif a.action == "verify":
        verify()
    else:
        if a.action == "fetch":
            assert status() == "COMPLETE"
            cli("kernels","output",f"{KERNEL}/{read(RECORD)['version']}", "-p", WORK/"download",
                "-q","--file-pattern",r"^order28-(receipt\.json|native\.zip)$",timeout=300)
        unpack()
