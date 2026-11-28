"""Build, submit, monitor and verify the private Order 8 T4 notebook; no secret output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order8.gpu_eval import GROUPS, TRUTH, REAL, checked, digest, read

WORK = ROOT/".work/order8-kaggle-20261128"
OUT = ROOT/"outputs/order8-mega-benchmark-20261128"
FX = OUT/"fixtures"
DATA = "hunuunnn/xiyuan-order8-fixtures-20261128"
KERNEL = "hunuunnn/xiyuan-order8-mega-20261128"
NB = WORK/"notebook"
UP = WORK/"upload"
CLI = ROOT/".work/kaggle-auth-env/Scripts/kaggle.exe"

def write(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")

def load(p):
    return json.loads(p.read_text("utf-8-sig"))

def build(stage):
    original = FX/"manifest.json"
    manifest_sha = digest(original)
    cases = load(original)["cases"]
    assert len(cases)==20 and len({c["sha256"][f'eval/{c["id"]}/reference.png'] for c in cases if c["group"]!="Real"})==12
    sealed = {"stage":stage,"fixture_manifest_sha256":manifest_sha,"cases":[]}
    entries = {}
    for c in cases:
        cid, group = c["id"], c["group"]
        assert cid in GROUPS[group]
        info = {"id":cid,"group":group,"generate":[],"sha256":{},"generation":{}}
        if group!="Real":
            info.update(eval_bbox=c["eval_bbox"],score_pixels=c["score_pixels"])
        def add(section, name, expected=None):
            rel=f"{section}/{cid}/{name}.png"
            p=FX/rel
            check = c["sha256"].get(rel) if expected is None else expected
            assert p.is_file() and check and check == digest(p), rel+" is not the frozen PNG"
            info["sha256"][rel]=check
            entries[rel]=p
        for k in ("base","hard","soft"):
            add("inputs",k)
        for k in (REAL if group=="Real" else TRUTH):
            rel=f"eval/{cid}/{k}.png"
            diff = OUT/"kaggle-generation/results/images"/cid/(k+".json")
            if k in ("sd15","sdxl25") and rel not in c["sha256"] and not diff.is_file():
                info["generate"].append(k)
                continue
            if k=="gpt26" and stage!="full":
                continue
            if stage!="full" and k not in ("sd15","sdxl25"):
                continue
            if k=="gpt26":
                cloud = OUT/"cloud"/cid/"result.json"
                if group=="Real" and not cloud.exists():
                    # The locally assembled photograph plate, not the truth-only scorer, consumes it.
                    continue
                r=load(cloud)
                assert all(r["input_sha256"][a] == info["sha256"][f"inputs/{cid}/{a}.png"] for a in ("base","hard","soft"))
                assert r["protected_changed_pixels"]==0 and r["editable_changed_pixels"]>0 and r["reference_sent"] is False
                add("eval",k,r["repair_sha256"])
                info["generation"][k]={"elapsed_s":r["elapsed_s"],"timing_scope":r["timing_scope"]}
            elif diff.is_file() and rel not in c["sha256"]:
                r=load(diff)
                assert all(r["input_sha256"][a]==info["sha256"][f"inputs/{cid}/{a}.png"] for a in ("base","hard","soft"))
                add("eval",k,r["sha256"])
                info["generation"][k]={t:r[t] for t in ("elapsed_s","peak_vram_mib")}
            else:
                add("eval",k)
                history={}
                if k in c.get("elapsed_s",{}):
                    history["elapsed_s"]=c["elapsed_s"][k]
                if k in c.get("peak_vram_mb",{}):
                    history["peak_vram_mib"]=c["peak_vram_mb"][k]
                history["timing_scope"]=("archived measured T4 warm inference + native composite" if k in ("sd15","sdxl25")
                                        else "measured local CPU baseline")
                info["generation"][k]=history
        if stage=="full" and group!="Real":
            for k in ("reference","score_mask"):
                add("eval",k)
        sealed["cases"].append(info)
    UP.mkdir(parents=True,exist_ok=True)
    NB.mkdir(parents=True,exist_ok=True)
    serial=WORK/"sealed.json"
    write(serial,sealed)
    with zipfile.ZipFile(UP/"fixtures.zip","w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        z.write(serial,"sealed.json")
        for rel,src in entries.items():
            z.write(src,rel)
    sha = digest(serial)
    archive_sha = digest(UP/"fixtures.zip")
    source=["scripts/order8/gpu_eval.py","scripts/order8/kaggle_main.py","scripts/order5b_gpu_eval.py",
            "scripts/order5b/prefetch.py",*["xiyuan_mvp/"+s+".py" for s in
            ("__init__","errors","sdxl_inpainting","cloud_seam_repair","multiband","seam_attachment","seam_flatfield")]]
    sources={k:(ROOT/k).read_text("utf-8-sig") for k in source}
    def cell(i,src):
        compile(src,i,"exec")
        return dict(cell_type="code",id=i,metadata={},outputs=[],execution_count=None,source=src.splitlines(True))
    cells=[cell("init","from pathlib import Path\nimport sys, tempfile\n"
                "Path('/kaggle/temp').mkdir(exist_ok=True)\n"
                "project=Path(tempfile.mkdtemp(prefix='order8-',dir='/kaggle/temp'))/'project'\n"
                "def stage(n,s):\n p=project/n; p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf8')\n")]
    for i,(k,v) in enumerate(sources.items()):
        compile(v,k,"exec")
        cells.append(cell(f"source-{i}",f"# {k}\nstage({k!r}, {v!r})"))
    cells.append(cell("run",f"sys.path.insert(0,str(project))\nfrom scripts.order8.kaggle_main import run\nrun(project,{sha!r},{archive_sha!r})"))
    notebook=NB/"order8.ipynb"
    write(notebook,dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},cells=cells))
    write(NB/"kernel-metadata.json",dict(id=KERNEL,title="Xiyuan Order8 Mega 20261128",code_file=notebook.name,
          kernel_type="notebook",language="python",is_private=True,enable_gpu=True,enable_tpu=False,
          enable_internet=True,machine_shape="NvidiaTeslaT4",dataset_sources=[DATA],kernel_sources=[],competition_sources=[],model_sources=[]))
    write(UP/"dataset-metadata.json",dict(id=DATA,title="Xiyuan Order8 Fixtures 20261128",licenses=[{"name":"other"}],
          description="Private, frozen research fixtures; truth is strictly for offline evaluation. Contains no credentials or model weights."))
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        tmp=Path(td)
        with zipfile.ZipFile(UP/"fixtures.zip") as z:
            z.extractall(tmp)
        assert checked(tmp)==sealed
        for c in sealed["cases"]:
            cid=c["id"]
            native=read(tmp/"inputs"/cid/"base.png")
            for rel in c["sha256"]:
                if "/gpt26.png" in rel or rel.endswith(("/sd15.png","/sdxl25.png")):
                    im=read(tmp/rel)
                    import numpy as np
                    h=read(tmp/"inputs"/cid/"hard.png", True)
                    s=read(tmp/"inputs"/cid/"soft.png", True)
                    assert np.array_equal(im[(h==0)|(s==0)],native[(h==0)|(s==0)]),rel+" lock"
    shutil.copyfile(serial,OUT/"kaggle-sealed.json")
    write(OUT/"kaggle-submission.json",dict(kernel=KERNEL,dataset=DATA,private=True,stage=stage,
        manifest_sha256=sha,dataset_archive_sha256=archive_sha,notebook_sha256=digest(notebook),device="NvidiaTeslaT4",
        generated_planned=sum(len(c["generate"]) for c in sealed["cases"]),preflight="pass"))
    print("Validated",stage,sha,"bytes", (UP/"fixtures.zip").stat().st_size,flush=True)

def cli(*args,timeout=90):
    env={k:v for k,v in os.environ.items() if k.upper() not in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY")}
    try:
        p=subprocess.run([str(CLI),*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                         env={**env,"PYTHONUTF8":"1"},timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124,"timeout"
    return p.returncode,p.stdout.decode("utf8","replace")

def status(args):
    rc,msg = cli(*args)
    for pattern in (r"KernelWorkerStatus\.(\w+)",r"status is \"?(ready|error|processing|pending|running)",
                    r"\b(ready|pending|complete|running|queued|processing)\b",r"\b(40[134]|429|50\d|timeout|SSLError|ProxyError|ConnectionError)\b"):
        m=re.search(pattern,msg,re.I)
        if m:
            return rc,m.group(1).upper()
    return rc,"NO_STATUS"

def operate(action):
    prep=load(OUT/"kaggle-submission.json")
    assert load(NB/"kernel-metadata.json")["is_private"] is True
    assert load(UP/"dataset-metadata.json")["id"]==DATA and digest(UP/"fixtures.zip")==prep["dataset_archive_sha256"]
    assert digest(NB/"order8.ipynb")==prep["notebook_sha256"]
    if action in ("create","version"):
        cmd=["datasets",action,"-p",UP,"-q"]
        if action=="version":
            cmd+=["-m","Verified frozen Order8 inputs"]
        rc,msg=cli(*cmd,timeout=900)
        ok=not rc and not re.search(r"error:",msg,re.I)
        print("dataset-upload",ok,flush=True)
        if not ok:
            print("upload class:",safe_reason(msg),flush=True)
            raise SystemExit(1)
        for _ in range(100):
            rc,s=status(("datasets","status",DATA))
            print("dataset",s,flush=True)
            if not rc and s=="READY":
                return
            if not rc and s=="ERROR": break
            time.sleep(12)
        raise SystemExit("Dataset readiness not confirmed")
    if action=="push":
        rc,msg=cli("kernels","push","-p",NB,"--accelerator","NvidiaTeslaT4","-t","18000",timeout=240)
        m=re.search(r"version\s+(\d+)",msg,re.I)
        if rc or not m or "success" not in msg.lower():
            raise SystemExit("kernel push not confirmed: "+safe_reason(msg))
        write(OUT/"kaggle-kernel.json",{**prep,"version":int(m[1]),"status":"SUBMITTED"})
        print("Submitted private notebook version",m[1],flush=True)
    if action=="monitor":
        for _ in range(1200):
            rc,s=status(("kernels","status",KERNEL))
            print(time.strftime("%H:%M:%S"),"kernel",s, flush=True)
            if not rc and s in ("ERROR","FAILED","CANCELLED","COMPLETE"):
                p=OUT/"kaggle-kernel.json"
                write(p,{**load(p),"status":s})
                if s!="COMPLETE":raise SystemExit("Kernel "+s)
                return
            time.sleep(24)
        raise SystemExit("Kernel poll timeout")
    if action=="fetch":
        dst=OUT/("kaggle-out" if prep["stage"]=="full" else "kaggle-generation")
        for _ in range(5):
            rc,msg=cli("kernels","output",KERNEL,"-p",dst,"--file-pattern",
                       r"^(order8-results\.zip|order8-receipt\.json|weights\.json)$","-q","-o",timeout=900)
            if not rc and (dst/"order8-receipt.json").exists():
                receipt=load(dst/"order8-receipt.json")
                if (receipt["manifest_sha256"]==prep["manifest_sha256"] and
                        (dst/"order8-results.zip").is_file() and digest(dst/"order8-results.zip")==receipt["archive_sha256"]):
                    break
            print("retry download",safe_reason(msg),flush=True)
            time.sleep(4)
        else: raise SystemExit("No matching, checksum-valid output")
        with zipfile.ZipFile(dst/"order8-results.zip") as z:
            assert all((dst/k).resolve().is_relative_to((dst/"results").resolve()) for k in z.namelist())
            z.extractall(dst)
        run=load(dst/"results/run.json")
        assert run["status"]=="complete" and run["manifest_sha256"]==prep["manifest_sha256"] and "T4" in run["device"]
        if prep["stage"]=="full":
            assert run["rows"]==72 and run["csv_sha256"]==digest(dst/"results/mega_metrics_12truth.csv")
        for png in (dst/"results/images").glob("*/*.png"):
            r=load(png.with_suffix(".json"))
            cid,arm=r["case_id"],r["method"]
            assert r["sha256"]==digest(png) and r["protected_changed_pixels"]==0 and 0<r["peak_vram_mib"]<8192
            assert all(digest(FX/"inputs"/cid/(k+".png"))==v for k,v in r["input_sha256"].items())
            target=FX/"eval"/cid/(arm+".png")
            assert not target.exists() or digest(target)==r["sha256"]
            shutil.copyfile(png,target)
        p=OUT/"kaggle-kernel.json"
        write(p,{**load(p),"device":run["device"],"status":"COMPLETE","archive_sha256":receipt["archive_sha256"],
                 "csv_sha256":run.get("csv_sha256"),"verified_generated":run["generated"]})
        print("Downloaded and verified",run["generated"],"generated and",run.get("rows",0),"scores.",flush=True)

def safe_reason(msg):
    types=re.findall(r"\b(?:40[134]|429|50\d|timeout|expired|SSLError|ProxyError|ConnectionError|permission denied|already exists|invalid argument)\b",msg,re.I)
    return ", ".join(dict.fromkeys(types)) or "CLI response unavailable"

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("build","create","version","push","monitor","fetch"))
    ap.add_argument("--stage",choices=("full","generate"),default="full")
    args=ap.parse_args()
    build(args.stage) if args.action=="build" else operate(args.action)

