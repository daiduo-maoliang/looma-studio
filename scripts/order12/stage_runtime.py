"""CPU-only, public-source bootstrap for the *network-disabled* Order 12 T4.

No project images, accounts or third-party inference APIs are involved here.
The output is mounted read-only as a Kaggle kernel source.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
REV = "115134f363124c53c7d878647567d04daf26e41e"
ALEX = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
WEIGHTS = {
    "text_encoder/model.fp16.safetensors": "fc83cf401d930147807e7c44021c164bcc5508c9d4cc0ff35f4e354685ca9cd0",
    "text_encoder_2/model.fp16.safetensors": "a8622bd41f8d359df484fdf9de091edb9337a2fd747f0a5c9c320a62e24d1fd3",
    "unet/diffusion_pytorch_model.fp16.safetensors": "6470840731e98cc16713ddf3ac7ee458c9fdbcb881a98c6727cd4a938f227d3f",
    "vae/diffusion_pytorch_model.fp16.safetensors": "4ad62825e5c8b31eefb77355ba6693785619bf7d669d9b1a6fd9f19dec6d65b3",
}
DEPS = ("diffusers==0.35.1", "transformers==4.56.2", "huggingface-hub==0.35.3",
        "accelerate==1.10.1", "peft==0.17.1", "lpips==0.1.4", "tokenizers==0.22.2")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan():
    names = ["model_index.json", "scheduler/scheduler_config.json", *WEIGHTS,
             *(f"{d}/config.json" for d in ("vae", "unet", "text_encoder", "text_encoder_2")),
             *(f"{d}/{s}" for d in ("tokenizer", "tokenizer_2") for s in
               ("merges.txt", "vocab.json", "tokenizer_config.json", "special_tokens_map.json"))]
    jobs = [("models/sdxl/"+s, f"https://huggingface.co/{REPO}/resolve/{REV}/{s}", WEIGHTS.get(s)) for s in names]
    jobs.append(("torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
                 "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth", ALEX))
    return jobs


def run(where):
    wheels = where / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:",
                    "--dest", str(wheels), *DEPS], check=True)
    def fetch(item):
        name, url, expected = item
        dest = where / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        for n in range(4):
            rc = subprocess.run(["curl", "--silent", "--fail", "--location", "--retry", "2",
                                 "--connect-timeout", "45", "--max-time", "1200",
                                 "-o", str(dest), url], stderr=subprocess.DEVNULL).returncode
            if not rc and dest.stat().st_size and (expected is None or sha(dest) == expected):
                print("Staged", name, dest.stat().st_size, flush=True)
                return
            time.sleep(2+n)
        raise RuntimeError("Could not verify public artifact: "+name)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, plan()))
    paths = [p for p in where.rglob("*") if p.is_file()]
    receipt = dict(model=REPO, revision=REV, deps=DEPS, files={p.relative_to(where).as_posix():sha(p) for p in paths})
    (where/"order12-runtime.json").write_text(json.dumps(receipt, indent=2))
    print("CPU staging complete", len(paths), flush=True)


if __name__ == "__main__":
    run(Path("/kaggle/working/order12-runtime"))
