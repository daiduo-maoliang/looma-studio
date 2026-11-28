"""Package and verify only allowlisted Order 12 inputs; submit private Kaggle jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_order8_kaggle import cli, status, safe_reason
from scripts.order12.stage_runtime import plan, DEPS

OUT = ROOT/"outputs/order12-offline-sdxl-pro-20261128"
WORK = ROOT/".work/order12-kaggle"
OWNER = "hunuunnn"
STAGE = OWNER+"/xiyuan-order12-runtime-20261128"
GPU = OWNER+"/xiyuan-order12-sdxl-pro-20261128"
DATA = OWNER+"/xiyuan-order12-fixtures-20261128"
O8 = ROOT/"outputs/order8-mega-benchmark-20261128"
O10 = ROOT/"outputs/order10-outpaint-20261128"
SCENES = ("intersection_apap","building","santamaria")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def put(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")


def read(p):
    return json.loads(p.read_text("utf-8-sig"))


def notebook(name, slug, title, cells, **resources):
    path = WORK/name
    def cell(i,code):
        compile(code,f"{name}-{i}","exec")
        return dict(id=f"cell-{i}",cell_type="code",metadata={},outputs=[],execution_count=None,source=code.splitlines(True))
    nb = path/(name+".ipynb")
    put(nb,dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
                cells=[cell(i,s) for i,s in enumerate(cells)]))
    put(path/"kernel-metadata.json",dict(id=slug,title=title,kernel_type="notebook",language="python",
        code_file=nb.name,is_private=True,enable_tpu=False,competition_sources=[],model_sources=[],**resources))
    return sha(nb)


def stage():
    assert len(plan())==19 and len(set(x[0] for x in plan()))==19 and len(DEPS)==7
    src=(ROOT/"scripts/order12/stage_runtime.py").read_text("utf-8-sig")
    h=notebook("stage",STAGE,"Xiyuan Order12 Runtime 20261128",[src],enable_gpu=False,enable_internet=True,
               dataset_sources=[],kernel_sources=[])
    put(OUT/"stage-submission.json",dict(kernel=STAGE,notebook_sha256=h,preflight="pass",private=True))


def push(name, slug):
    path=WORK/name
    nb=path/(name+".ipynb")
    record=OUT/(name+"-submission.json")
    audit=read(record)
    assert read(path/"kernel-metadata.json")["is_private"] is True and audit["notebook_sha256"]==sha(nb)
    args=["kernels","push","-p",path,"-t","18000"]
    if name=="gpu":
        assert read(OUT/"dataset-submission.json")["status"]=="READY"
        assert read(OUT/"stage-submission.json")["status"]=="COMPLETE"
        args+=["--accelerator","NvidiaTeslaT4"]
    rc,msg=cli(*args,timeout=240)
    version=re.search(r"version\s+(\d+)",msg,re.I)
    if rc or not version or "success" not in msg.lower(): raise RuntimeError(safe_reason(msg))
    put(record,{**audit,"version":int(version[1]),"status":"SUBMITTED"})
    print("Submitted:",slug,version[1],flush=True)




def fixtures():
    import cv2
    import numpy as np
    import tempfile
    from scripts.order12.gpu_eval import CASES, PANORAMAS, check_inputs
    from scripts.order5b_gpu_eval import read as png
    o8=read(O8/"kaggle-sealed.json")
    assert sha(O8/"kaggle-sealed.json")==read(O8/"kaggle-submission.json")["manifest_sha256"]
    m=dict(cases=[],sha256={},order8_seal=sha(O8/"kaggle-sealed.json"),order10_summary=sha(O10/"summary.json"))
    files={}
    def add(rel, path, expected):
        assert sha(path)==expected,rel
        files[rel]=path
        m["sha256"][rel]=expected
    for c in o8["cases"]:
        cid=c["id"]
        if cid not in CASES: continue
        assert c["group"]==CASES[cid]
        m["cases"].append({k:c[k] for k in ("id","group","eval_bbox","score_pixels")})
        for k in ("inputs/base","inputs/hard","inputs/soft","eval/reference","eval/score_mask"):
            d,name=k.split("/")
            rel=f"{d}/{cid}/{name}.png"
            add(rel,O8/"fixtures"/rel,c["sha256"][rel])
    for row in read(O10/"summary.json")["scenes"]:
        cid=row["scene"]
        if cid not in SCENES:continue
        for name,key in (("source","source_sha256"),("valid","mask_sha256")):
            add(f"outpaint/{cid}/{name}.png",O10/".resume"/cid/(name+".png"),row["source"][key])
        assert (row["width"],row["height"])==PANORAMAS[cid][:2]
    seal=WORK/"sealed.json"
    put(seal,m)
    files["sealed.json"]=seal
    assert len(files)==47
    up=WORK/"upload"
    up.mkdir(parents=True,exist_ok=True)
    artifact=up/"order12-fixtures.bundle"
    with zipfile.ZipFile(artifact,"w") as z:
        for rel,path in sorted(files.items()): z.write(path,rel)
    assert set(p.name for p in up.iterdir())<={"order12-fixtures.bundle","dataset-metadata.json"}
    with tempfile.TemporaryDirectory(dir=WORK) as td, zipfile.ZipFile(artifact) as z:
        box=Path(td)
        assert set(z.namelist())==set(files) and z.testzip() is None
        z.extractall(box)
        for phase in ("generate","evaluate"):check_inputs(box,read(box/"sealed.json"),phase)
        for cid in CASES:
            base=png(box/"inputs"/cid/"base.png")
            hard=png(box/"inputs"/cid/"hard.png",True)
            soft=png(box/"inputs"/cid/"soft.png",True)
            assert base.shape[:2]==hard.shape==soft.shape and np.any(hard & soft)
        for cid in SCENES:
            photo=png(box/"outpaint"/cid/"source.png")
            mask=png(box/"outpaint"/cid/"valid.png",True)
            assert mask.shape==photo.shape[:2] and mask.shape[::-1]==PANORAMAS[cid][:2]
            assert set(np.unique(mask))=={0,255} and not photo[mask==0].any()
    put(up/"dataset-metadata.json",dict(id=DATA,title="Xiyuan Order12 Fixtures 20261128",licenses=[{"name":"other"}],
        description="Private frozen A+C seams and three Order 10 panoramas; separate evaluation-only references."))
    put(OUT/"fixture-seal.json",m)
    put(OUT/"dataset-submission.json",dict(dataset=DATA,private=True,archive_sha256=sha(artifact),
        manifest_sha256=sha(seal),members=len(files),preflight="pass"))
    print("Offline fixture preflight:",len(files),"verified",flush=True)


def upload():
    prep=read(OUT/"dataset-submission.json")
    up=WORK/"upload"
    assert sha(up/"order12-fixtures.bundle")==prep["archive_sha256"]
    rc,msg=cli("datasets","create","-p",up,"-q",timeout=600)
    if rc or "error:" in msg.lower(): raise RuntimeError("Private dataset: "+safe_reason(msg))
    for _ in range(90):
        rc,s=status(("datasets","status",DATA))
        if not rc and s=="READY":
            put(OUT/"dataset-submission.json",{**prep,"status":"READY"})
            print("Private dataset ready")
            return
        time.sleep(5)
    raise RuntimeError("Dataset not ready")


def build_gpu():
    prep=read(OUT/"dataset-submission.json")
    src=["scripts/order12/gpu_eval.py","scripts/order12/kaggle_main.py","scripts/order12/stage_runtime.py",
         "scripts/order8/gpu_eval.py","scripts/order5b_gpu_eval.py",*["xiyuan_mvp/"+n+".py" for n in
         ("__init__","errors","sdxl_inpainting","outpaint_borders","outpaint_alignment","optimal_seam",
          "auto_seam_router","multiband","seam_attachment","seam_flatfield","cloud_seam_repair")]]
    cells=["from pathlib import Path\nimport sys,tempfile\nPath('/kaggle/temp').mkdir(exist_ok=True)\n"
           "project=Path(tempfile.mkdtemp(prefix='order12-',dir='/kaggle/temp'))/'project'\n"
           "def stage(n,s):\n p=project/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(s,encoding='utf8')"]
    for n in src:
        code=(ROOT/n).read_text("utf-8-sig")
        compile(code,n,"exec")
        cells.append(f"# {n}\nstage({n!r},{code!r})")
    cells.append("sys.path.insert(0,str(project))\nfrom scripts.order12.kaggle_main import run\n"
                 f"run(project,{prep['archive_sha256']!r},{prep['manifest_sha256']!r})")
    h=notebook("gpu",GPU,"Xiyuan Order12 SDXL Pro 20261128",cells,enable_gpu=True,enable_internet=False,
               machine_shape="NvidiaTeslaT4",dataset_sources=[DATA],kernel_sources=[STAGE])
    put(OUT/"gpu-submission.json",dict(kernel=GPU,notebook_sha256=h,manifest_sha256=prep["manifest_sha256"],
        runtime=STAGE,private=True,enable_internet=False,preflight="pass",source_sha256={k:sha(ROOT/k) for k in src}))


def monitor(name):
    slug=STAGE if name=="stage" else GPU
    record=OUT/(name+"-submission.json")
    for _ in range(1000):
        rc,s=status(("kernels","status",f"{slug}/{read(record)['version']}"))
        print(time.strftime("%H:%M:%S"),name,s,flush=True)
        if not rc and s in ("COMPLETE","ERROR","FAILED","CANCELLED"):
            put(record,{**read(record),"status":s})
            if s!="COMPLETE":raise RuntimeError(s)
            return
        time.sleep(25)
    raise RuntimeError("Monitor timeout")


def fetch():
    prep=read(OUT/"gpu-submission.json")
    assert prep["status"]=="COMPLETE"
    dst=OUT/"kaggle-out"
    dst.mkdir(exist_ok=True)
    for _ in range(3):
        rc,msg=cli("kernels","output",f"{GPU}/{prep['version']}","-p",dst,"-o","-q",timeout=1200)
        proof=dst/"order12-receipt.json"
        result=dst/"order12-results.zip"
        if rc==0 and proof.exists() and result.exists() and read(proof)["archive_sha256"]==sha(result):break
        print("Download retry",safe_reason(msg),flush=True)
    else:raise RuntimeError("Failed to receive verified archive")
    assert read(proof)["manifest_sha256"]==prep["manifest_sha256"]
    with zipfile.ZipFile(result) as z:
        assert all((dst/k).resolve().is_relative_to((dst/"results").resolve()) for k in z.namelist())
        z.extractall(dst)
    run=read(dst/"results/run.json")
    assert run["status"]=="complete" and run["manifest_sha256"]==prep["manifest_sha256"]
    print("Verified",run["inference_calls"],"inferences",flush=True)


if __name__=="__main__":
    actions={"stage":stage,"push-stage":lambda:push("stage",STAGE),"fixtures":fixtures,"upload":upload,
             "gpu":build_gpu,"push-gpu":lambda:push("gpu",GPU),"monitor-stage":lambda:monitor("stage"),
             "monitor-gpu":lambda:monitor("gpu"),"fetch":fetch}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=actions)
    actions[parser.parse_args().action]()
