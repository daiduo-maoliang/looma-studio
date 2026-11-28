"""Build a private GPU notebook with pinned fixture identity and inspectable source."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work/order5b-kaggle-20261128"
OUT = ROOT / "outputs/order5b-sdxl-eval-20261128"
KERNEL = "hunuunnn/xiyuan-order5b-sdxl-20261128"
DATASET = "hunuunnn/xiyuan-order5b-fixtures-20261128"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def build():
    source = ["scripts/order5b_gpu_eval.py", "scripts/order5b/prefetch.py", "scripts/order5b/kaggle_main.py",
              "xiyuan_mvp/default.yaml"]
    source += ["xiyuan_mvp/" + m + ".py" for m in (
        "__init__ errors config types inpainting sdxl_inpainting cloud_seam_repair blending seam_mask "
        "seam_attachment seam_flatfield multiband ai_guard").split()]
    sources = {k: (ROOT/k).read_text("utf-8-sig") for k in source}
    folder = WORK / "notebook"
    folder.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fixture = WORK / "upload/fixtures.zip"
    with zipfile.ZipFile(fixture) as z:
        sha_zip, sha_manifest = digest(fixture.read_bytes()), digest(z.read("manifest.json"))
    spec = json.loads((WORK/"upload/dataset-metadata.json").read_text("utf-8-sig"))
    assert spec["id"] == DATASET
    cell = lambda id, src: dict(cell_type="code", id=id, metadata={}, outputs=[], execution_count=None, source=src.splitlines(True))
    cells = [cell("init", "import tempfile, sys\nfrom pathlib import Path\nPath('/kaggle/temp').mkdir(exist_ok=True)\n"
                  "project = Path(tempfile.mkdtemp(prefix='order5b-', dir='/kaggle/temp')) / 'project'\n"
                  "def stage(name, source):\n    dst = project/name\n    dst.parent.mkdir(exist_ok=True, parents=True)\n"
                  "    dst.write_text(source, encoding='utf8')\n")]
    for i, (name, src) in enumerate(sources.items()):
        if name.endswith(".py"):
            compile(src, name, "exec")
        cells.append(cell(f"source-{i}", f"# {name}\nstage({name!r}, {src!r})"))
    cells.append(cell("run", f"sys.path.insert(0,str(project))\nfrom scripts.order5b.kaggle_main import run\nrun(project, {sha_zip!r}, {sha_manifest!r})"))
    nb = dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec": {"display_name": "Python 3", "language":"python", "name":"python3"}}, cells=cells)
    for c in cells:
        compile("".join(c["source"]), c["id"], "exec")
    # Execute preflight from the exact staged sources, not from the repository.
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        project = Path(tmp)/"project"
        for name, src in sources.items():
            dst = project/name
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_text(src, encoding="utf8")
        fx = Path(tmp)/"fixtures"
        with zipfile.ZipFile(fixture) as z:
            z.extractall(fx)
        subprocess.run([sys.executable, "-B", str(project/"scripts/order5b_gpu_eval.py"),
                        "--fixtures", str(fx), "--preflight"], check=True, cwd=project,
                       env=dict(os.environ, PYTHONPATH=str(project), HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES=""))
    write(folder/"order5b.ipynb", nb)
    write(folder/"kernel-metadata.json", dict(id=KERNEL, title="Xiyuan Order5B SDXL 20261128",
          code_file="order5b.ipynb", language="python", kernel_type="notebook",
          is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
          machine_shape="NvidiaTeslaT4", dataset_sources=[DATASET], kernel_sources=[], competition_sources=[], model_sources=[]))
    write(OUT/"submission.json", dict(kernel=KERNEL, dataset=DATASET, private=True, accelerator="NvidiaTeslaT4",
          zip_sha256=sha_zip, manifest_sha256=sha_manifest, notebook_sha256=digest((folder/"order5b.ipynb").read_bytes()),
          source_sha256={name:digest(src.encode()) for name,src in sources.items()}, staged_offline_preflight="pass"))
    print(folder)


if __name__ == "__main__":
    build()
