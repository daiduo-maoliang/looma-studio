"""Private Order 5B T4 benchmark. No downloads, model selection or reference-based tuning.

Run in a fresh process after staging snapshots and AlexNet weights. See --help.
Generation accepts precisely five arrays (native base/hard/soft and archived
base/hard request grids). Evaluation-only images are opened in a separate phase.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xiyuan_mvp.cloud_seam_repair import square_window


HINTS = {
    "brick_wall_003": "Brick wall. Continue the visible mortar courses, joints, roughness and brick scale.",
    "brick_wall_005": "Brick wall. Connect the existing mortar lines across the break at their actual angles.",
    "dark_wooden_planks": "Dark wooden planks. Continue adjacent board edges, dark grooves and natural grain direction.",
    "fine_grained_wood": "Fine-grained wood. Match the direction, spacing, scale and subtle contrast of the visible grain.",
    "ges-ges-18-railstation-1-3afa9293": "Rail station. Continue the existing platform edge and painted line in perspective.",
    "ges-apap-01-garden-b6f9916a": "Garden photograph. Continue existing stonework, vegetation and visible edges; no new objects.",
    "rew-rew-wall-de776f7d": "Stone wall. Join the visible mortar and stone edges with the same perspective and roughness.",
}
GROUP1 = tuple(HINTS)[:4]
ARMS = {
    "sd15_cfg_fixed": ("sd15", False, 25, 7.5, .90),
    "sdxl_inpaint_25": ("sdxl", False, 25, 7.5, .95),
    "sdxl_inpaint_lcm8": ("sdxl", True, 8, 1.8, .90),
}
PINS = {
    "sd15": ["stable-diffusion-v1-5/stable-diffusion-inpainting", "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"],
    "sdxl": ["diffusers/stable-diffusion-xl-1.0-inpainting-0.1", "115134f363124c53c7d878647567d04daf26e41e"],
    "lcm": ["latent-consistency/lcm-lora-sdxl", "a18548dd4956b174ec5b0d78d340c8dae0a129cd"],
}
SEED = 2026
METHODS = ("feather", "poisson", "optimal_seam", "old_sd15", *ARMS, "gpt26")
METRICS = ("lpips", "ssim", "psnr", "mae", "elapsed_s", "peak_vram_mb")
FIELDS = ("group", "case_id", "method", *METRICS, "protected_changed_pixels",
          "protection_applicable", "score_pixels", "eval_xyxy", "timing_scope",
          "image_path", "png_sha256", "nominal_steps", "actual_steps", "guidance_scale", "strength")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pixhash(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def save_rows(out, rows):
    path = out / "master_sdxl_comparison.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read(path, gray=False):
    with Image.open(path) as im:
        if gray:
            return np.array(im.convert("L"))
        return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    require(ok, f"Cannot encode {path.name}")
    path.write_bytes(buf.tobytes())


def inputs(root, cid):
    """Fixed model-input allowlist. No manifest-dispatched image paths."""
    d, g = root / "inputs" / cid, root / "grids" / cid
    return (read(d / "base.png"), read(d / "hard.png", True), read(d / "soft.png", True),
            (read(g / "base.png"), read(g / "hard.png", True)))


def validate(root):
    cases = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))["cases"]
    require(len(cases) == 7 and {c["id"] for c in cases} == set(HINTS), "Unexpected frozen case set")
    for c in cases:
        cid, group = c["id"], c["group"]
        require(group == (1 if cid in GROUP1 else 3), cid + " group")
        base, hard, soft, (photo, edit) = inputs(root, cid)
        require(list(hard.shape[::-1]) == c["canvas_wh"] and
                hard.shape == soft.shape == base.shape[:2], cid + " native dimensions")
        require(set(np.unique(hard)) == {0, 255} and np.all((hard > 0) == (soft > 0)), cid + " native masks")
        require(photo.shape == (1024, 1024, 3) and edit.shape == (1024, 1024) and
                set(np.unique(edit)) == {0, 255}, cid + " request dimensions/mask")
        audited = c["order2_request_grid"]
        require(pixhash(photo) == audited["base_bgr_sha256"] and
                pixhash(edit) == audited["edit_mask_sha256"], cid + " request grid changed")
        window = square_window(hard).describe()
        if group == 1:
            require(window == c["order2_window"], cid + " local window changed")
        else:
            # Native evaluation photographs are already cut to the archived real window.
            side = c["order2_window"]["side"]
            require(window["xyxy"] == [0, 0, side, side] and c["order2_window"]["pad_ltrb"] == [0]*4,
                    cid + " real window is not the original in-bounds square")
        eval_names = ["gpt26"] + (["reference", "score_mask", "feather", "poisson", "old_sd15"] if group == 1 else [])
        expected = ({f"inputs/{cid}/{n}.png" for n in ("base", "hard", "soft")} |
                    {f"grids/{cid}/{n}.png" for n in ("base", "hard")} |
                    {f"eval/{cid}/{n}.png" for n in eval_names})
        require(set(c["sha256"]) == expected, cid + " fixture allowlist mismatch")
        for name in expected:
            # Validate the archive bytes, but never decode the reference as a model input.
            require(digest(root / name) == c["sha256"][name], name + " checksum failed")
        require(set(p.stem for p in (root / "eval" / cid).glob("*.png")) == set(eval_names),
                cid + " unexpected evaluation role")
        if group == 1:
            require(c["peak_vram_mb"]["old_sd15"] > 0 and c["elapsed_s"]["old_sd15"] > 0,
                    "Missing historical T4 measurements")
    return sorted(cases, key=lambda c: list(HINTS).index(c["id"]))


def generate(cases, fixtures, out, models, torch, run):
    from xiyuan_mvp.sdxl_inpainting import SquareDiffusionInpainter

    measured = {}
    for arm, (family, lcm, steps, cfg, strength) in ARMS.items():
        settings = dict(family=family, model_id=str(models[family]), variant="fp16", use_lcm=lcm,
                        lcm_model_id=str(models["lcm"]), local_files_only=True, cpu_offload=True,
                        vae_slicing=True, vae_tiling=True, steps=steps, strength=strength,
                        guidance_scale=cfg, seed=SEED)
        engine = SquareDiffusionInpainter(settings)
        run.update(stage="loading", arm=arm)
        save_json(out / "run.json", run)
        try:
            print(f"Loading {arm}", flush=True)
            engine.load()
            # One unrecorded full inference per arm ensures the historic warm timing scope is matched.
            base, hard, soft, grid = inputs(fixtures, cases[0]["id"])
            engine.repair(base, hard, soft, hint=HINTS[cases[0]["id"]], request_grid=grid)
            for c in cases:
                cid = c["id"]
                base, hard, soft, grid = inputs(fixtures, cid)
                before = pixhash(base)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                final, details = engine.repair(base, hard, soft, hint=HINTS[cid], request_grid=grid)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                peak = torch.cuda.max_memory_allocated() / (2**20)
                # Include peak measured inside the engine if its accounting resets on entry.
                peak = max(peak, float(details["peak_vram_mb"]))
                require(pixhash(base) == before, cid + " model modified its input")
                require(final.dtype == np.uint8 and final.shape == base.shape, cid + " invalid result")
                changed = np.any(base != final, axis=-1)
                protected = int(np.sum(changed & ((hard == 0) | (soft == 0))))
                require(protected == 0 == details["protected_changed_pixels"], cid + " protection failure")
                require(peak > 0 and elapsed > 0, arm + " invalid measurements")
                actual = int(details["completed_denoising_steps"])
                require(0 < actual <= steps, arm + " invalid denoising steps")
                image_path = f"images/{cid}/{arm}.png"
                png(out / image_path, final)
                row = dict(elapsed_s=elapsed, peak_vram_mb=peak, protected_changed_pixels=protected,
                           timing_scope="Kaggle T4 warm native-input transform + inference + protected recompose; CUDA synchronized",
                           nominal_steps=steps, actual_steps=actual, guidance_scale=cfg, strength=strength,
                           image_path=image_path, png_sha256=digest(out / image_path))
                measured[cid, arm] = row
                save_json((out / image_path).with_suffix(".json"), {
                    "case_id": cid, "method": arm, "model": PINS[family], "lora": PINS["lcm"] if lcm else None,
                    "scheduler": type(engine.pipeline.scheduler).__name__, "seed": SEED,
                    "scene_hint": HINTS[cid], "archived_request_bgr_sha256": pixhash(grid[0]),
                    "archived_request_mask_sha256": pixhash(grid[1]), "native_base_bgr_sha256": before,
                    "editable_changed_pixels": int(changed.sum()), "engine": details, **row})
                run.update(stage="generation", generated=len(measured), last_case=cid)
                save_json(out / "run.json", run)
                print(f"Generated {arm}/{cid}: {elapsed:.2f}s, {peak:.1f} MiB, protected={protected}", flush=True)
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    require(len(measured) == len(ARMS) * len(cases), "Incomplete generation")
    return measured


def gaussian(a, torch):
    """Same reflected 11x11 population Gaussian SSIM as the frozen Order 3 scorer."""
    from torch.nn import functional as F

    u = torch.arange(-5, 6, dtype=a.dtype, device=a.device)
    g = torch.exp(-.5 * (u / 1.5) ** 2)
    g /= g.sum()
    for axis in (-2, -1):
        n = a.shape[axis]
        u = torch.arange(-5, n + 5, device=a.device)
        idx = torch.where(u < 0, -u-1, torch.where(u >= n, 2*n-1-u, u))
        k = g.reshape(1, 1, 11, 1) if axis == -2 else g.reshape(1, 1, 1, 11)
        a = F.conv2d(a.index_select(axis, idx), k.repeat(a.shape[1], 1, 1, 1), groups=a.shape[1])
    return a


def score(net, candidate, ref, mask, torch):
    def rgb(a):
        return torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).to("cuda", torch.float32).permute(2, 0, 1)[None]

    require(candidate.shape == ref.shape and ref.shape[:2] == mask.shape, "Scorer grid mismatch")
    with torch.inference_mode():
        x, y = rgb(candidate), rgb(ref)
        sel = torch.from_numpy(mask != 0).to("cuda")
        spatial = net(x/127.5 - 1, y/127.5 - 1)
        require(spatial.is_cuda and spatial.shape == (1, 1, *mask.shape), "Invalid CUDA LPIPS map")
        lp = spatial[0, 0][sel].mean().item()
        x, y = x.double(), y.double()
        d = (x-y)[0, :, sel]
        mse, mae = d.square().mean().item(), d.abs().mean().item()
        mx, my = gaussian(x, torch), gaussian(y, torch)
        xx, yy, xy = mx*mx, my*my, mx*my
        c1, c2 = (.01*255)**2, (.03*255)**2
        ssim = ((2*xy + c1) * (2*(gaussian(x*y, torch) - xy) + c2) /
                ((xx + yy + c1) * (gaussian(x*x, torch)-xx + gaussian(y*y, torch)-yy + c2)))
        ss = ssim[0, :, sel].mean().item()
    require(mse > 0, "Unexpected pixel-perfect reference match; check for leakage")
    stats = dict(lpips=lp, ssim=ss, psnr=10*math.log10(255**2/mse), mae=mae)
    require(all(math.isfinite(v) for v in stats.values()), "Nonfinite CUDA scores")
    return stats


def scorer(torch):
    import lpips
    from torchvision.models import AlexNet_Weights

    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / AlexNet_Weights.IMAGENET1K_V1.url.rsplit("/", 1)[-1]
    require(ckpt.is_file(), "Pre-stage the torchvision AlexNet checkpoint in TORCH_HOME/hub/checkpoints")
    backbone = digest(ckpt)
    require(backbone.startswith("7be5be79"), "Unexpected pretrained AlexNet")
    calibration = digest(Path(lpips.__file__).parent / "weights/v0.1/alex.pth")
    require(calibration == "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
            "Unexpected AlexNet LPIPS v0.1 calibration")
    net = lpips.LPIPS(net="alex", spatial=True, pretrained=True, pnet_rand=False, version="0.1").eval().to("cuda")
    require(next(net.parameters()).is_cuda, "LPIPS is not on GPU")
    return net, {"alexnet_sha256": backbone, "calibration_sha256": calibration, "version": version("lpips")}


def evaluate(cases, fixtures, out, measured, torch, run):
    net, evidence = scorer(torch)
    run.update(stage="offline_scoring", lpips_model=evidence)
    save_json(out / "run.json", run)
    rows = []
    for c in cases:
        cid, group = c["id"], c["group"]
        base, hard, soft, _ = inputs(fixtures, cid)
        saved = fixtures / "eval" / cid
        if group == 1:
            ref, mask = read(saved / "reference.png"), read(saved / "score_mask.png", True)
            x, y, w, h = cv2.boundingRect(mask)
            require([x, y, x+w, y+h] == c["eval_bbox"] and int(np.count_nonzero(mask)) == c["score_pixels"]
                    and not np.any(mask[hard == 0]), cid + " frozen scoring support")
            for name in ["reference", "score_mask"]:
                dst = out / "evaluation-only" / cid / f"{name}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(saved / f"{name}.png", dst)
        for method in METHODS if group == 1 else ("optimal_seam", *ARMS, "gpt26"):
            locked = method in (*ARMS, "gpt26", "old_sd15")
            if method in ARMS:
                row = measured[cid, method].copy()
            else:
                image_path = f"images/{cid}/{method}.png"
                source = fixtures / "inputs" / cid / "base.png" if method == "optimal_seam" else saved / f"{method}.png"
                dest = out / image_path
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(source, dest)
                row = dict(image_path=image_path, png_sha256=digest(dest), elapsed_s=c["elapsed_s"][method],
                           peak_vram_mb=c.get("peak_vram_mb", {}).get(method),
                           timing_scope=c["archived_timing_scope"][method])
            im = read(out / row["image_path"])
            changed = int(np.count_nonzero(np.any(im != base, axis=2) & ((hard == 0) | (soft == 0))))
            if locked or method == "optimal_seam":
                require(changed == 0, cid + "/" + method + " outside-mask change")
            row.update(group=group, case_id=cid, method=method, protected_changed_pixels=changed,
                       protection_applicable=locked)
            if group == 1:
                row.update(score(net, im, ref, mask, torch), score_pixels=c["score_pixels"],
                           eval_xyxy=json.dumps(c["eval_bbox"]))
            rows.append(row)
            save_rows(out, rows)
        print("Scored saved outputs:", cid, flush=True)
    require(len(rows) == 4*8 + 3*5 and sum(r["group"] == 1 for r in rows) == 32, "Incomplete metric table")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    for name in ("sd15", "sdxl", "lcm"):
        ap.add_argument("--"+name, type=Path, help="Pinned local snapshot directory")
    ap.add_argument("--preflight", "--dry-run", action="store_true", help="Offline fixture checks only; no metrics")
    args = ap.parse_args()
    cv2.setNumThreads(2)
    cases = validate(args.fixtures)
    if args.preflight:
        print(json.dumps({"checked_cases": len(cases), "generations_planned": 21, "cuda_metrics_emitted": False}))
        return
    if not all((args.sd15, args.sdxl, args.lcm, args.out)):
        ap.error("--sd15, --sdxl, --lcm and --out are required")
    models = {n: getattr(args, n).resolve(strict=True) for n in ("sd15", "sdxl", "lcm")}
    require(all(p.is_dir() for p in models.values()), "Local pretrained snapshot missing")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    import torch

    require(Path("/kaggle/working").is_dir() and torch.cuda.is_available() and
            "T4" in torch.cuda.get_device_name(0), "This benchmark requires an actual Kaggle T4")
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "Refusing to mix results from different runs")
    run = dict(status="running", stage="starting", device=torch.cuda.get_device_name(0),
               torch=torch.__version__, cuda=torch.version.cuda, cpu_offload=True, vae_tiling=True,
               vae_slicing=True, dtype="float16", generated=0, seed=SEED, model_input_roles=["base", "hard"],
               models_receive_reference=False, hyperparameter_policy="Fixed before evaluation; one seed; no retries/tuning",
               manifest_sha256=digest(args.fixtures / "manifest.json"), script_sha256=digest(Path(__file__)),
               model_pins=PINS, software={k: version(k) for k in ("diffusers", "accelerate", "transformers", "peft")},
               metrics="Order3 spatial AlexNet LPIPS v0.1 on full native RGB [-1,1]; 11x11 Gaussian population "
                       "SSIM, PSNR and 0-255 MAE; all metrics reduced over the frozen native score_mask on CUDA. "
                       "Real photographs have no reference and no scores.",
               baseline_semantics="Frozen PNGs rescored on this GPU. Elapsed/peak columns for archived methods "
                                  "retain original measurement scopes; unknown values are null. old_sd15 is "
                                  "sd15_canny_ctx_20 (not best-of). Multiple changes vs old SD1.5, not a CFG-only ablation.",
               memory="max_memory_allocated / 2**20 during synchronized warm inference and protected recompose; "
                      "not total device-resident memory, allocator reservations, driver, or a physical 8GB card test.",
               protection="Native union of hard==0 or soft==0, compared with frozen Optimal Seam. "
                          "Feather/Poisson are full-canvas baselines, not mask-restricted editors.")
    save_json(out / "run.json", run)
    try:
        measured = generate(cases, args.fixtures, out, models, torch, run)
        rows = evaluate(cases, args.fixtures, out, measured, torch, run)
        means = {}
        for m in METHODS:
            members = [r for r in rows if r["group"] == 1 and r["method"] == m]
            require(len(members) == 4, "Cannot aggregate incomplete Group 1")
            means[m] = {k: (mean(r[k] for r in members) if all(r.get(k) is not None for r in members) else None)
                        for k in METRICS}
        max_peak = {m: max(v["peak_vram_mb"] for (_, arm), v in measured.items() if arm == m) for m in ARMS}
        run.update(status="complete", stage="done", rows=len(rows), group1_rows=32, completed_arms=list(ARMS),
                   max_new_protected_changes=max(v["protected_changed_pixels"] for v in measured.values()),
                   max_peak_mib_by_arm=max_peak, all_new_arms_below_8gib=all(p < 8192 for p in max_peak.values()),
                   csv_sha256=digest(out / "master_sdxl_comparison.csv"))
        save_json(out / "summary.json", {**run, "group1_means": means})
        save_json(out / "run.json", run)
        print("COMPLETE", run["csv_sha256"], flush=True)
    except Exception as exc:
        run.update(status="failed", error_type=type(exc).__name__)
        save_json(out / "run.json", run)
        raise


if __name__ == "__main__":
    main()
