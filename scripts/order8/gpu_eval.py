"""Frozen native-grid T4 generation and single-pass, evaluation-only GPU scoring."""
import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import version

import cv2
import numpy as np

from scripts.order5b_gpu_eval import (HINTS as OLD_HINTS, PINS, digest, png, read,
                                    require, save_json, score, scorer)
from xiyuan_mvp.sdxl_inpainting import SquareDiffusionInpainter

TRUTH = ("feather", "poisson", "optimal_seam", "sd15", "sdxl25", "gpt26")
REAL = ("feather", "apap", "sdxl25", "gpt26")
GROUPS = {
    "A": ("brick_wall_003", "brick_wall_005", "dark_wooden_planks", "fine_grained_wood"),
    "B": ("brick_wall_003_local_light", "brick_wall_005_local_light", "dark_wooden_planks_local_11",
          "fine_grained_wood_local_light"),
    "C": ("grass_hard", "gravel_hard", "coffee_hard", "brick03_lit_hard"),
    "Real": ("rew-anap-intersection-88514d1e", "ges-ges-18-railstation-1-3afa9293",
             "rew-apap-railtracks-76259972", "ges-apap-01-garden-b6f9916a",
             "rew-rew-wall-de776f7d", "openpano-example-data-cmu0-ca577bf1",
             "rew-fcase-guardbar-e6936384", "ges-ges-22-wandaindoor-1-e6cdae8f"),
}
HINTS = {**OLD_HINTS,
    **{b: OLD_HINTS[a] for a, b in zip(GROUPS["A"], GROUPS["B"])},
    "grass_hard": "Continue adjacent blades of grass with matching texture and scale.",
    "gravel_hard": "Continue the surrounding gravel with contiguous edges and matching grain.",
    "coffee_hard": "Continue the adjacent coffee scene, wooden surface and existing edges.",
    "brick03_lit_hard": OLD_HINTS["brick_wall_003"],
    "rew-anap-intersection-88514d1e": "Continue existing brick roof and building lines in perspective.",
    "rew-apap-railtracks-76259972": "Connect the existing rails and sleepers at their visible angles.",
    "openpano-example-data-cmu0-ca577bf1": "Continue the existing rooftop, grass and distant edges.",
    "rew-fcase-guardbar-e6936384": "Continue the existing roadside posts and rail contours.",
    "ges-ges-22-wandaindoor-1-e6cdae8f": "Continue the existing indoor architectural lines.",
}


def load_native(root, cid):
    d = root / "inputs" / cid
    return read(d/"base.png"), read(d/"hard.png", True), read(d/"soft.png", True)


def checked(root):
    manifest = json.loads((root/"sealed.json").read_text("utf8"))
    cases = manifest["cases"]
    require({(c["group"], c["id"]) for c in cases} == {(g,k) for g, group in GROUPS.items() for k in group}
            and len(cases) == 20, "Incomplete case list")
    for c in cases:
        for rel, sha in c["sha256"].items():
            p = (root / rel).resolve()
            require(p.is_relative_to(root.resolve()) and digest(p) == sha, "Fixture SHA mismatch: " + rel)
        cid = c["id"]
        base, hard, soft = load_native(root, cid)
        require(base.shape[:2] == hard.shape == soft.shape and np.any(hard) and
                np.any((hard > 0) & (soft > 0)) and set(np.unique(hard)).issubset({0, 255}),
                "Native grid/mask mismatch " + cid)
        if c["group"] == "Real":
            require(base.shape[0] == base.shape[1], "Real window is not square " + cid)
    return manifest


def generate(root, out, manifest, models, torch):
    generated = 0
    for name, family in (("sd15", "sd15"), ("sdxl25", "sdxl")):
        todo = [c for c in manifest["cases"] if name in c["generate"]]
        if not todo:
            continue
        engine = SquareDiffusionInpainter(dict(family=family, model_id=str(models/family),
                    cpu_offload=True, local_files_only=True, variant="fp16", seed=2026, use_lcm=False,
                    vae_tiling=True, vae_slicing=True, steps=25, guidance_scale=7.5,
                    strength=.9 if family == "sd15" else .95))
        try:
            engine.load()
            for c in [todo[0]] + todo:
                # One discarded warm-up to match the archived generation measurement.
                if c is todo[0] and not hasattr(engine, "_warm"):
                    engine.repair(*load_native(root, c["id"]), hint=HINTS[c["id"]],
                                  precropped=c["group"] == "Real")
                    engine._warm = True
                    continue
                cid = c["id"]
                base, hard, soft = load_native(root, cid)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                image, evidence = engine.repair(base, hard, soft, hint=HINTS[cid], precropped=c["group"]=="Real")
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                peak = max(evidence["peak_vram_mb"], torch.cuda.max_memory_allocated()/2**20)
                modified = np.any(image != base, axis=2)
                locked = int(np.count_nonzero(modified & ((hard == 0) | (soft == 0))))
                require(locked == 0 == evidence["protected_changed_pixels"] and np.any(modified),
                        "Protection/no-edit check " + cid)
                require(0 < peak < 8192 and elapsed > 0, "VRAM/timing failure " + cid)
                path = out / "images" / cid / (name + ".png")
                png(path, image)
                save_json(path.with_suffix(".json"),
                          dict(case_id=cid, method=name, elapsed_s=elapsed, peak_vram_mib=peak,
                               sha256=digest(path), protected_changed_pixels=locked, model_pin=PINS[family],
                               input_sha256={k:c["sha256"][f"inputs/{cid}/{k}.png"] for k in ("base","hard","soft")},
                               engine=evidence))
                generated += 1
                print(f"Generated {cid}/{name} peak={peak:.1f} MiB", flush=True)
        finally:
            engine.close()
            gc.collect()
            torch.cuda.empty_cache()
    return generated


def evaluate(root, out, manifest, torch, state):
    net, weights = scorer(torch)
    state["lpips_model"] = weights
    rows = []
    for c in manifest["cases"]:
        if c["group"] == "Real":
            continue
        cid = c["id"]
        d = root / "eval" / cid
        ref = read(d / "reference.png")
        mask = read(d / "score_mask.png", True)
        bbox = cv2.boundingRect(mask)
        bbox = [bbox[0], bbox[1], bbox[0]+bbox[2], bbox[1]+bbox[3]]
        n = int(np.count_nonzero(mask))
        require(n > 0 and n == c["score_pixels"] and bbox == c["eval_bbox"], cid + " score support changed")
        base, hard, soft = load_native(root, cid)
        for arm in TRUTH:
            generated = out / "images" / cid / (arm + ".png")
            src = generated if generated.is_file() else d / (arm + ".png")
            im = read(src)
            protected = (hard == 0) | (soft == 0)
            is_locked = arm in ("sd15", "sdxl25", "gpt26")
            changed = int(np.count_nonzero(np.any(im != base, axis=2) & protected))
            if is_locked:
                require(changed == 0, cid + "/" + arm + " protected-area change")
            info = (json.loads(generated.with_suffix(".json").read_text()) if generated.is_file()
                    else c["generation"].get(arm, {}))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            metrics = score(net, im, ref, mask, torch)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated()/2**20
            require(elapsed > 0 and peak > 0, "Invalid evaluation measurement")
            rows.append(dict(case_id=cid, group=c["group"], method=arm, **metrics, score_pixels=n,
                        eval_elapsed_s=elapsed, eval_peak_vram_mib=peak,
                        generation_elapsed_s=info.get("elapsed_s", "unrecorded"),
                        generation_peak_vram_mib=info.get("peak_vram_mib", "not_observable"),
                        generation_timing_scope=info.get("timing_scope", "synchronized warm T4 generation"
                            if generated.is_file() else "archived method; original measurement only"),
                        eval_xyxy=json.dumps(bbox), eval_sha256=digest(d/"score_mask.png"),
                        reference_sha256=digest(d/"reference.png"), png_sha256=digest(src),
                        protection_applicable=is_locked, protected_changed_pixels=changed))
        print("Offline scored", cid, flush=True)
    require(len(rows) == 72 and len({(r["case_id"], r["method"]) for r in rows}) == 72, "Incomplete evaluation")
    path = out / "mega_metrics_12truth.csv"
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    state.update(rows=len(rows), csv_sha256=digest(path))


def run(root, out, models):
    import torch
    require(Path("/kaggle/working").is_dir() and torch.cuda.is_available() and
            "T4" in torch.cuda.get_device_name(0), "Kaggle T4 is required")
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(2)
    m = checked(root)
    out.mkdir(exist_ok=False, parents=True)
    device = torch.cuda.get_device_name(0)
    state = dict(status="running", stage=m["stage"], device=device, device_index=0,
                 gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                 torch=torch.__version__, cuda=torch.version.cuda, manifest_sha256=digest(root/"sealed.json"),
                 fixture_manifest_sha256=m["fixture_manifest_sha256"],
                 software={k:version(k) for k in ["torchvision","lpips","diffusers"]},
                 evaluation_protocol="Full native image, spatial calibrated AlexNet v0.1, float32 RGB [-1,1]; "
                   "SSIM reflected population Gaussian 11x11 sigma=1.5; PSNR/MAE [0,255]; reduce on frozen nonzero "
                   "score_mask. eval_elapsed_s/peak_vram_mib are synchronized GPU scorer time / absolute allocated MiB, "
                   "including resident LPIPS but excluding PNG I/O. Different from generator metrics.")
    save_json(out/"run.json", state)
    state["generated"] = generate(root, out, m, models, torch)
    if m["stage"] == "full":
        evaluate(root, out, m, torch, state)
    state["status"] = "complete"
    save_json(out/"run.json", state)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]))

