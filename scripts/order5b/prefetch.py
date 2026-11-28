"""Public pinned snapshots only. Run once before the network-disabled benchmark."""
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = {
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-inpainting", "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"),
    "sdxl": ("diffusers/stable-diffusion-xl-1.0-inpainting-0.1", "115134f363124c53c7d878647567d04daf26e41e"),
    "lcm": ("latent-consistency/lcm-lora-sdxl", "a18548dd4956b174ec5b0d78d340c8dae0a129cd"),
}


def retry(fn):
    for i in range(4):
        try:
            return fn()
        except Exception as e:
            # Exceptions from download libraries can contain signed storage URLs.
            print("Public weight download:", type(e).__name__, "attempt", i + 1, flush=True)
            if i == 3:
                raise RuntimeError("Public weight download failed: " + type(e).__name__) from None
            time.sleep(3 * (i + 1))


def main(scratch, report):
    import lpips
    import torch
    from torchvision.models import AlexNet_Weights

    store = scratch / "models"
    store.mkdir(exist_ok=True)
    details = {"packages": {k: version(k) for k in ("diffusers", "accelerate", "transformers", "huggingface-hub", "peft", "torch", "torchvision", "lpips")}, "models": {}}
    for name, (repo, commit) in MODELS.items():
        want = ["model_index.json", "scheduler/*.json", "tokenizer/*", "text_encoder/config.json",
                "text_encoder/model.fp16.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
                "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"]
        if name == "sdxl":
            want += ["text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors", "tokenizer_2/*"]
        elif name == "sd15":
            want += ["feature_extractor/*.json", "safety_checker/config.json", "safety_checker/model.fp16.safetensors"]
        else:
            want = ["pytorch_lora_weights.safetensors"]
        print("Prefetch", repo, commit, flush=True)
        path = Path(retry(lambda: snapshot_download(repo, revision=commit, allow_patterns=want,
                         cache_dir=str(scratch / "hub"), max_workers=3, token=False)))
        assert path.name == commit and all(any(p.is_file() for p in path.glob(pat)) for pat in want)
        (store / name).symlink_to(path, target_is_directory=True)
        details["models"][name] = {"repo": repo, "commit": commit, "bytes": sum(p.stat().st_size for p in path.rglob("*") if p.is_file())}
    url = AlexNet_Weights.IMAGENET1K_V1.url
    alex = Path(torch.hub.get_dir()) / "checkpoints" / url.split("/")[-1]
    alex.parent.mkdir(parents=True, exist_ok=True)
    retry(lambda: torch.hub.download_url_to_file(url, str(alex), hash_prefix="7be5be79", progress=False))
    with alex.open("rb") as file:
        details["alexnet_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    assert details["alexnet_sha256"].startswith("7be5be79")
    details["calibration_sha256"] = hashlib.sha256((Path(lpips.__file__).parent / "weights/v0.1/alex.pth").read_bytes()).hexdigest()
    report.write_text(json.dumps(details, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
