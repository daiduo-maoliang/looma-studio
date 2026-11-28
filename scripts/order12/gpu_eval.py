"""Order 12 T4 runner. Generate without the eval payload; score only sealed predictions."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from scripts.order5b_gpu_eval import PINS, digest, png, read, require, save_json, score, scorer
from scripts.order8.gpu_eval import GROUPS, HINTS, load_native
from xiyuan_mvp.cloud_seam_repair import boundary_jump
from xiyuan_mvp.outpaint_borders import outpaint_borders
from xiyuan_mvp.sdxl_inpainting import SquareDiffusionInpainter

ARMS = {"sdxl_diff_soft": 1, "sdxl_twopass_refine": 2, "sdxl_multiseed_select": 3}
CASES = {cid: group for group in ("A", "C") for cid in GROUPS[group]}
# Same native files, tile framing and scene hints as Order 10, without a cloud editor.
PANORAMAS = {
    "intersection_apap": (1800, 1041, "Historic urban intersection with red brick masonry, natural daylight and paved road."),
    "building": (1800, 1003, "Continue only the corresponding edges of the existing architecture, street or sky."),
    "santamaria": (1800, 1488, "Historic Italian church square. Match the actual paving, architecture and sky."),
}
LIMIT = 8192


def load(p):
    return json.loads(p.read_text("utf-8-sig"))


def write_csv(p, rows):
    with p.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_inputs(root, manifest, phase):
    cases = manifest["cases"]
    require(len(cases) == 8 and {c["id"]: c["group"] for c in cases} == CASES, "Not the frozen A+C cohort")
    if phase == "generate":
        paths = ([f"inputs/{cid}/{name}.png" for cid in CASES for name in ("base", "hard", "soft")] +
                 [f"outpaint/{cid}/{name}.png" for cid in PANORAMAS for name in ("source", "valid")])
    elif phase == "evaluate":
        paths = [f"eval/{cid}/{name}.png" for cid in CASES for name in ("reference", "score_mask")]
    else:
        raise ValueError("Unknown phase")
    for path in paths:
        require(digest(root / path) == manifest["sha256"][path], "Not the verified frozen input: " + path)


def cuda_reset(torch):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def cuda_observe(torch, start):
    torch.cuda.synchronize()
    return time.perf_counter() - start, torch.cuda.max_memory_allocated() / (2**20)


def options(models):
    return dict(model_id=str(models / "sdxl"), family="sdxl", cpu_offload=True, variant="fp16",
                local_files_only=True, use_lcm=False, vae_slicing=True, vae_tiling=True, seed=2026)


def generate_seams(root, out, models, torch):
    images = []
    for arm, expected_calls in ARMS.items():
        engine = SquareDiffusionInpainter(dict(options(models), preset=arm))
        try:
            start = cuda_reset(torch)
            engine.load()
            load_seconds, load_peak = cuda_observe(torch, start)
            require(load_peak < LIMIT, f"{arm}: over limit while loading")
            for cid, group in CASES.items():
                base, hard, soft = load_native(root, cid)
                require(base.shape[:2] == hard.shape == soft.shape and np.any(hard) and np.any(soft),
                        f"{cid}: invalid generation grid")
                start = cuda_reset(torch)
                image, diag = engine.repair(base, hard, soft, hint=HINTS[cid])
                elapsed, final_peak = cuda_observe(torch, start)
                peak = max(final_peak, diag["peak_vram_mb"], load_peak)
                changed = np.any(image != base, axis=2)
                locked = int(np.count_nonzero(changed & ((hard == 0) | (soft == 0))))
                require(locked == 0 == diag["protected_changed_pixels"] and np.any(changed), f"{cid}/{arm}: edit lock")
                require(0 < peak < LIMIT and diag["inference_calls"] == expected_calls, f"{cid}/{arm}: GPU gate")
                filename = f"images/{cid}/{arm}.png"
                path = out / filename
                png(path, image)
                row = dict(case_id=cid, group=group, method=arm, generation_elapsed_s=elapsed,
                           generation_peak_vram_mib=peak, protected_changed_pixels=locked,
                           inference_calls=diag["inference_calls"], image_path=filename, png_sha256=digest(path))
                save_json(path.with_suffix(".json"), dict(**row, engine=diag,
                          pass_model_load_seconds=load_seconds, pass_model_load_peak_mib=load_peak,
                          input_sha256={k: digest(root/"inputs"/cid/(k+".png")) for k in ("base","hard","soft")}))
                images.append(row)
                print(f"Generated {cid}/{arm}, {peak:.1f} MiB, {elapsed:.1f}s", flush=True)
        finally:
            engine.close()
            gc.collect()
            torch.cuda.empty_cache()
    return images


def generate_panoramas(root, out, models, torch):
    rows = []
    for cid, (width, height, hint) in PANORAMAS.items():
        folder = root / "outpaint" / cid
        photo, mask = read(folder/"source.png"), read(folder/"valid.png", True)
        require(photo.shape == (height, width, 3) and mask.shape == (height, width) and
                set(np.unique(mask)) == {0, 255}, cid + ": changed Order 10 native grid")
        start = cuda_reset(torch)
        final, audit = outpaint_borders(photo, mask, mode="local_sdxl", tile_size=min(1536, max(1024, height)),
                                       overlap=128, hint=hint, sdxl_options=options(models))
        elapsed, final_peak = cuda_observe(torch, start)
        tiles = audit["tiles"]
        require(len(tiles) == 2 and not any(t["cached"] for t in tiles), cid + ": unexpected tiling/cache")
        require(all(t["sdxl"]["device"] == "cuda" and t["sdxl"]["completed_denoising_steps"] > 0
                    for t in tiles), cid + ": no GPU evidence")
        peak = max(final_peak, *(t["sdxl"]["peak_vram_mb"] for t in tiles))
        changed = np.any(final != photo, axis=2)
        core = cv2.erode((mask > 0).astype(np.uint8), np.ones((17,17), np.uint8)) > 0
        black = int(np.count_nonzero((mask == 0) & ~np.any(final, axis=2)))
        lock = int(np.count_nonzero(changed & (mask > 0)))
        corelock = int(np.count_nonzero(changed & core))
        jump = boundary_jump(final, mask > 0)
        require(black == audit["remaining_black_pixels"] == 0 == lock == audit["valid_changed_pixels"] and
                corelock == audit["core_valid_changed_pixels"] == 0 and abs(jump-audit["boundary_jump"]) < 1e-9,
                cid + ": native verification failed")
        require(0 < peak < LIMIT, cid + ": allocation over ceiling")
        filename = f"outpaints/{cid}.png"
        path = out / filename
        png(path, final)
        row = dict(scene=cid, width=width, height=height, remaining_black_pixels=black,
                   core_valid_changed_pixels=corelock, valid_changed_pixels=lock, boundary_jump=jump,
                   elapsed_seconds=elapsed, peak_vram_mib=peak, tile_count=len(tiles),
                   source_sha256=digest(folder/"source.png"), mask_sha256=digest(folder/"valid.png"),
                   png_sha256=digest(path), image_path=filename)
        save_json(path.with_suffix(".json"), dict(**row, engine=audit))
        rows.append(row)
        print(f"Outpainted {cid}, {len(tiles)} tiles, {peak:.1f} MiB, {elapsed:.1f}s", flush=True)
    write_csv(out/"new_outpaint.csv", rows)
    return rows


def generate(root, out, models, torch, manifest):
    check_inputs(root, manifest, "generate")
    require((models/"sdxl"/"model_index.json").is_file(), "Missing local SDXL model")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "Refusing to mix existing results with a new generation")
    seams = generate_seams(root, out, models, torch)
    panos = generate_panoramas(root, out, models, torch)
    snap = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    require(len(seams) == 24 and len(panos) == 3 and len(snap) == 55, "Incomplete pre-evaluation freeze")
    save_json(out/"freeze.json", dict(manifest_sha256=digest(root/"sealed.json"), files=snap))
    return dict(hard_outputs=len(seams), outpaint_outputs=len(panos),
                seam_inference_calls=sum(r["inference_calls"] for r in seams),
                outpaint_inference_calls=sum(r["tile_count"] for r in panos),
                peak_vram_mib=max([r["generation_peak_vram_mib"] for r in seams] + [r["peak_vram_mib"] for r in panos]),
                protected_changed_pixels=sum(r["protected_changed_pixels"] for r in seams)+sum(r["valid_changed_pixels"] for r in panos),
                freeze_sha256=digest(out/"freeze.json"))


def evaluate(root, out, torch, manifest):
    state = load(out/"run.json")
    freeze = load(out/"freeze.json")
    require(state["status"] == "frozen" and state["freeze_sha256"] == digest(out/"freeze.json") and
            state["manifest_sha256"] == freeze["manifest_sha256"] == digest(root/"sealed.json"), "Freeze receipt mismatch")
    for rel, h in freeze["files"].items():
        require((out/rel).resolve().is_relative_to(out.resolve()) and digest(out/rel) == h, "Modified output: "+rel)
    check_inputs(root, manifest, "evaluate")
    net, weights = scorer(torch)
    rows = []
    for c in manifest["cases"]:
        cid = c["id"]
        folder = root/"eval"/cid
        ref, mask = read(folder/"reference.png"), read(folder/"score_mask.png", True)
        x,y,w,h = cv2.boundingRect(mask)
        bbox, n = [x,y,x+w,y+h], int(np.count_nonzero(mask))
        require(n > 0 and bbox == c["eval_bbox"] and n == c["score_pixels"], cid + ": non-frozen support")
        for arm in ARMS:
            path = out/"images"/cid/(arm+".png")
            im = read(path)
            meta = load(path.with_suffix(".json"))
            start = cuda_reset(torch)
            metrics = score(net, im, ref, mask, torch)
            elapsed, peak = cuda_observe(torch, start)
            require(isinstance(metrics, dict) and 0 < peak < LIMIT, "Invalid GPU evaluation")
            row = {k:v for k,v in meta.items() if k not in ("engine","input_sha256","pass_model_load_seconds",
                                                              "pass_model_load_peak_mib")}
            rows.append(dict(**row, **metrics, score_pixels=n, eval_xyxy=json.dumps(bbox),
                             eval_sha256=digest(folder/"score_mask.png"), reference_sha256=digest(folder/"reference.png"),
                             eval_elapsed_s=elapsed, eval_peak_vram_mib=peak))
    write_csv(out/"new_hard_seam.csv", rows)
    state.update(status="complete", rows=len(rows), lpips_model=weights, eval_peak_vram_mib=max(r["eval_peak_vram_mib"] for r in rows),
                 csv_sha256={k:digest(out/k) for k in ("new_hard_seam.csv","new_outpaint.csv")})
    save_json(out/"run.json", state)


def run(root, out, models, phase=None):
    import torch
    require(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0), "A real T4 is required")
    require(all(os.environ.get(k)=="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")), "Offline mode required")
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(2)
    manifest = load(root/"sealed.json")
    if phase in (None, "generate"):
        state = generate(root, out, models, torch, manifest)
        state.update(status="frozen", device=torch.cuda.get_device_name(0), gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                     model_pin=PINS["sdxl"], manifest_sha256=digest(root/"sealed.json"), torch=str(torch.__version__),
                     software={k:version(k) for k in ("torchvision","lpips","diffusers","transformers","accelerate")},
                     inference_calls=state["seam_inference_calls"]+state["outpaint_inference_calls"],
                     seam_timing_scope="model preloaded, synchronized repair + native composite; no discarded warmup",
                     outpaint_timing_scope="uncached full local_sdxl call including load, all tiles, native composite and unload",
                     protocol="Order8 native GPU spatial AlexNet v0.1 and full-grid Gaussian SSIM, reduced on frozen support.")
        save_json(out/"run.json", state)
    if phase in (None, "evaluate"):
        evaluate(root, out, torch, manifest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("generate", "evaluate"))
    for name in ("fixtures", "out", "models"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    run(args.fixtures, args.out, args.models, args.phase)
