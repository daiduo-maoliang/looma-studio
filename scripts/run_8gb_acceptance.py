"""Offline Order 4 GPU acceptance: one overlapping image pair, native PNG export.

CPU-only preflight:
    python scripts/run_8gb_acceptance.py --dry-run
CUDA execution (same inputs/cache/profile):
    python scripts/run_8gb_acceptance.py

Install the project with its [ai,loftr] extras on a CUDA PyTorch machine. To
stage the public weights on a connected machine, run the dry-run and pass its
generated profile.yaml to python -m xiyuan_mvp.model_setup --config ... .
Copy that hub cache and the LoFTR checkpoint to the GPU host. Acceptance
itself never downloads models. Use --help to override their locations.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xiyuan_mvp.config import load_config
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.inpainting import CONTROLNET_MODELS

GIB8 = 8 * 1024**3
EXAMPLE = ROOT / "examples/brick_wall_005_local_11"


def make_config(args):
    return load_config(overrides={
        "registration": {"method": "loftr", "loftr_device": "cuda",
                         "loftr_weights": str(args.loftr_weights.resolve())},
        "clear_fusion": {"enabled": True, "mode": "optimal_multiband"},
        "refinement": {"enabled": False},
        "inpainting": {"engine": "diffusion", "device": "cuda", "allow_cpu": False,
                       "cache_dir": str(args.cache_dir.resolve()), "local_files_only": True,
                       "patch_layout": "native_tiled", "patch_size": 512, "tile_overlap": 128,
                       "controlnet": args.controlnet, "use_lcm": True, "steps": 8,
                       "strength": 1.0, "guidance_scale": 1.0, "reset_peak_per_patch": False},
        "blend": {"ai_boundary_guard": True},
    })


def inspect_cache(config):
    """Check the actual files (including broken HF cache symlinks), not just cache dirs."""
    ai = config["inpainting"]
    hub = Path(ai["cache_dir"])
    control, rev, safe = CONTROLNET_MODELS[ai["controlnet"]]
    missing = []

    def check(path):
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(str(path))

    check(Path(config["registration"]["loftr_weights"]))
    for model, revision, files in (
        (ai["model_id"], ai["revision"], [
            "model_index.json", "feature_extractor/preprocessor_config.json",
            "scheduler/scheduler_config.json", "tokenizer/merges.txt", "tokenizer/vocab.json",
            "tokenizer/tokenizer_config.json", "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
            "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
            "safety_checker/config.json", "safety_checker/model.fp16.safetensors"]),
        (control, rev, ["config.json", "diffusion_pytorch_model.fp16.safetensors" if safe
                        else "diffusion_pytorch_model.bin"]),
        (ai["lcm_model_id"], ai["lcm_revision"], ["pytorch_lora_weights.safetensors"]),
    ):
        folder = hub / ("models--" + model.replace("/", "--")) / "snapshots" / revision
        for name in files:
            check(folder / name)
    return {"present": not missing, "missing": missing}


class BoardMemory:
    """Sample the whole CUDA card, not GPU 0 of a potentially different device ordering."""
    def __init__(self, properties):
        self.command = shutil.which("nvidia-smi")
        self.uuid = str(getattr(properties, "uuid", "") or "")
        self.stop = threading.Event()
        self.thread = None
        self.values = []
        self.reason = None

    def query(self):
        try:
            # Without a CUDA-reported UUID only a single visible physical card is unambiguous.
            args = [self.command, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"]
            out = subprocess.run(args, capture_output=True, text=True, check=True, timeout=3,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            rows = [line.split(",") for line in out.stdout.strip().splitlines()]
            def uid(s):
                return s.strip().lower().removeprefix("gpu-")
            if self.uuid and len(rows) != 1:
                rows = [r for r in rows if uid(r[0]) == uid(self.uuid)]
            if len(rows) != 1:
                raise ValueError("CUDA device / nvidia-smi UUID not uniquely matched")
            self.values.append(int(rows[0][1].strip()))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
            self.reason = type(exc).__name__ + ": " + str(exc)

    def __enter__(self):
        if not self.command:
            self.reason = "nvidia-smi not found"
            return self
        self.query()
        if self.values:
            def poll():
                while not self.stop.wait(0.25):
                    self.query()
            self.thread = threading.Thread(target=poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread:
            self.thread.join()
            self.query()

    def report(self):
        return {"unit": "MiB", "scope": "whole card; sampled, includes other processes",
                "poll_interval_seconds": 0.25, "sample_count": len(self.values),
                "initial_mib": self.values[0] if self.values else None,
                "peak_sampled_mib": max(self.values, default=None), "sampling_error": self.reason}


def cuda_run(images, config, report, output):
    import torch
    from xiyuan_mvp import loftr
    from xiyuan_mvp.pipeline import StitchPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a CUDA PyTorch build and an NVIDIA GPU.")
    if not report["model_cache"]["present"]:
        raise FileNotFoundError("Offline model files missing: see model_cache.missing. "
                                "Stage weights with python -m xiyuan_mvp.model_setup --config profile.yaml "
                                "and supply --loftr-weights if necessary.")
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1.0, GIB8 / prop.total_memory), 0)
    torch.cuda.reset_peak_memory_stats(0)
    report["device"] = {"name": prop.name, "physical_vram_bytes": prop.total_memory,
                        "allocator_budget_bytes": min(GIB8, prop.total_memory),
                        "hardware_class": "8GiB-class" if abs(prop.total_memory - GIB8) <= 512 * 1024**2
                        else "other capacity (not native 8GiB evidence)",
                        "torch": str(torch.__version__), "cuda": torch.version.cuda}
    pipe = StitchPipeline(config)
    timings = report["stage_seconds"]
    board = BoardMemory(prop)
    try:
        with board:
            report["cuda_executed"] = True
            report["stage"] = "LoFTR + optimal_multiband"
            t = time.perf_counter()
            base = pipe.run(*images)
            torch.cuda.synchronize()
            timings["prepare_total"] = time.perf_counter() - t
            m = base.metrics
            if m["feature_method"] != "LoFTR" or m.get("clear_fusion_method") != "optimal_multiband":
                raise RuntimeError("Registration or fusion did not use the requested implementation")
            timings.update(loftr=m["registration_seconds"], seam=m["clear_seam_seconds"],
                           multiband=m["clear_fusion_seconds"] - m["clear_seam_seconds"],
                           feather_baseline=m["feather_seconds"], poisson_baseline=m["poisson_seconds"])
            # The cached matcher is no longer needed; release it before loading SD.
            loftr._model.cache_clear()
            gc.collect()
            torch.cuda.empty_cache()
            report["stage"] = "SD1.5 + ControlNet + LCM"
            t = time.perf_counter()
            result = pipe.run(*images, prepared=base, use_ai=True)
            torch.cuda.synchronize()
            timings["local_repair_total"] = time.perf_counter() - t
            m = result.metrics
            observed_steps = [tile["completed_denoising_steps"] for tile in m.get("tile_records", [])
                              if not tile.get("inference_skipped")]
            if not (m["diffusion_executed"] and m.get("device") == "cuda" and m.get("use_lcm")
                    and m.get("scheduler") == "LCMScheduler"
                    and m.get("controlnet") == config["inpainting"]["controlnet"]
                    and m.get("patch_layout") == "native_tiled" and m.get("patch_scale") == 1.0
                    and len(observed_steps) == m.get("generated_tile_count")
                    and observed_steps and all(steps == 8 for steps in observed_steps)):
                raise RuntimeError("Native tiled CUDA diffusion was skipped or profile did not match")
            timings.update(model_load=m["model_load_seconds"], tile_inference=m["inference_seconds"])
            report["runtime"] = {k: m[k] for k in ("feature_method", "inliers", "overlap_ratio",
                "clear_fusion_method", "model_revision", "controlnet_revision", "lcm_revision",
                "generated_tile_count", "tile_count", "scheduler", "patch_scale", "ai_boundary_guard_triggered")}
            report["runtime"]["completed_steps_per_generated_tile"] = observed_steps
            report["stage"] = "native PNG export"
            t = time.perf_counter()
            canvas_hw = (m["canvas_height"], m["canvas_width"])
            outside = result.mask.soft_mask == 0
            if result.final_image.shape[:2] != canvas_hw or not np.array_equal(
                    result.final_image[outside], base.final_image[outside]):
                raise RuntimeError("Native canvas dimensions or protected pixels changed")
            image_path = output / "panorama.png"
            write_image(image_path, result.final_image)
            if not np.array_equal(read_image(image_path), result.final_image):
                raise RuntimeError("PNG export failed lossless round trip")
            timings["png_export_and_verify"] = time.perf_counter() - t
            report["export"] = {"path": image_path.name, "width": canvas_hw[1], "height": canvas_hw[0],
                                "outside_mask_pixel_lock": True, "lossless_verified": True}
    finally:
        report["torch_cuda_max_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
        report["torch_cuda_max_memory_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
        report["nvidia_smi"] = board.report()
    if report["torch_cuda_max_memory_allocated_bytes"] > GIB8 or (
            board.values and max(board.values) > GIB8 // (1024**2)):
        raise RuntimeError("8 GiB budget exceeded (see allocator and whole-board measurements)")
    report["stage"] = "complete"
    report["status"] = "passed"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="inspect inputs, config, cache and output; no GPU calls")
    ap.add_argument("--output-dir", "--output", type=Path, default=ROOT / "outputs/order4-8gb-acceptance")
    ap.add_argument("--image-a", type=Path, default=EXAMPLE / "a.png")
    ap.add_argument("--image-b", type=Path, default=EXAMPLE / "b.png")
    ap.add_argument("--controlnet", choices=("tile", "canny"), default="tile")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "models/hub", help="HF hub cache with pinned snapshots")
    ap.add_argument("--loftr-weights", type=Path, default=ROOT / "models/torch/hub/checkpoints/loftr_outdoor.ckpt")
    args = ap.parse_args(argv)
    output = args.output_dir.resolve()
    dest = output / ("dry_run.json" if args.dry_run else "acceptance.json")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    report = {"status": "failed", "stage": "preflight", "dry_run": args.dry_run,
              "cuda_executed": False, "samples": [], "stage_seconds": {}}
    start = time.perf_counter()
    try:
        output.mkdir(parents=True, exist_ok=True)
        config = make_config(args)
        report["config"] = config
        images = []
        for path in [args.image_a.resolve(), args.image_b.resolve()]:
            image = read_image(path)
            images.append(image)
            report["samples"].append({"name": path.name, "shape_hwc": list(image.shape),
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        if report["samples"][0]["sha256"] == report["samples"][1]["sha256"]:
            raise ValueError("Use two different overlapping input images")
        (output / "profile.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        report["model_cache"] = inspect_cache(config)
        report["stage_seconds"]["preflight"] = time.perf_counter() - start
        if args.dry_run:
            report.update(stage="preflight", status="dry_run_ok")
        else:
            cuda_run(images, config, report, output)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["elapsed_seconds"] = time.perf_counter() - start
    try:
        dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"Cannot write report: {exc}", file=sys.stderr)
        return 1
    print(f"{report['status']}: {dest}")
    if report["status"] == "failed":
        print(report["error"], file=sys.stderr)
        return 1
    if args.dry_run and not report["model_cache"]["present"]:
        print("Samples and config OK. CUDA execution requires staging the missing local weights listed in the report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
