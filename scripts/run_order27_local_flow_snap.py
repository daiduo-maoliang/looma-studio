"""Replay five frozen blind questions, never using an answer image for registration.

Run from the worktree with PYTHONPATH=. and the project venv. Optional original
real-pair inputs are resolved by scripts.order27_real_pairs. No AI provider.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from scripts.order27_fixtures import archived_pair, check, pixels, prepare_texture, read, sha
from scripts.order27_plates import render_review
from scripts.order27_real_pairs import run_real
from xiyuan_mvp.hard_seam_snap import align_hard_seam_halves, snap_seam_corridor
from xiyuan_mvp.image_io import write_image
from xiyuan_mvp.local_flow_align import local_flow_align
from xiyuan_mvp.multiband import multiband_blend
from xiyuan_mvp.optimal_seam import optimal_seam

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/order27-local-flow-snap-20261129"
QUESTIONS = ("q05", "q06", "q07", "q09", "q12")


def cut(image, box):
    x,y,u,v = box
    check(0 <= x < u <= image.shape[1] and 0 <= y < v <= image.shape[0], "invalid crop")
    return image[y:v,x:u].copy()


def score(image, reference, seam_x):
    """All RGB channels, *entire* original crop, not a moving mask.

    Horizontal derivative error around the fixed nominal seam (32px band)
    penalizes both discontinuities and over-smoothing of genuine grain.
    """
    check(image.shape == reference.shape, "incompatible reference and output")
    delta = image.astype(np.float64)-reference
    mse = np.square(delta).mean()
    dx = np.diff(delta, axis=1)
    return {"ssim": float(structural_similarity(image,reference,channel_axis=-1,data_range=255,
                                                gaussian_weights=True,sigma=1.5,use_sample_covariance=False)),
            "psnr_db": float(10*np.log10(255**2/mse)) if mse > 0 else None,
            "mae": float(abs(delta).mean()),
            "cross_seam_gradient_mae": float(abs(dx[:,max(0,seam_x-16):seam_x+16]).mean())}


def extra_gpt(entry, s, reference, seam_x):
    """q06 had no blind GPT arm. Use a *labelled* intersection with the native archive."""
    showcase = ROOT/"deliverables/final-showcase"
    path = "assets/brick05-atlas.png"
    item = read(showcase/"provenance.json")["assets"][path]
    check(sha((showcase/path).read_bytes()) == item["sha256"], "atlas checksum mismatch")
    frame = item["frames"]["cloud"]
    ax,ay,au,av = frame["xyxy"]
    x,y,u,v = entry["crop_xyxy"]
    box = [max(ax,x),max(ay,y),min(au,u),min(av,v)]
    i,j,k,l = box
    tile = cut(pixels(showcase/path),frame["atlas_xyxy"])
    common = [i-x,j-y,k-x,l-y]
    ref = cut(reference,common)
    scored = {key: score(cut(im,common),ref,seam_x-i) for key,im in s.items()}
    scored["archived_gpt26"] = score(cut(tile,[i-ax,j-ay,k-ax,l-ay]),ref,seam_x-i)
    return {"note": "Supplement only; not a blind option, top rows outside atlas are NOT filled.",
            "source": "deliverables/final-showcase/"+path, "source_sha256": item["sha256"],
            "crop_xyxy": box, "methods": scored}


def texture(entry, archived, cache):
    cid, box = entry["case"], entry["crop_xyxy"]
    receipt = prepare_texture(ROOT,cache,cid)
    source = cache/cid/"observation"
    a,b,base = (pixels(source/(name+".png")) for name in ("a","b","base"))
    w = base.shape[1]
    mid = w//2
    overlap = a.shape[1]+b.shape[1]-w
    t = perf_counter()
    pair = align_hard_seam_halves(a,b,mid,overlap_px=overlap,symmetric=True)
    elapsed = perf_counter()-t
    t = perf_counter()
    single = snap_seam_corridor(base,mid,symmetric=True)
    single_s = perf_counter()-t
    images = {**archived, "new":cut(pair.image_bgr,box), "flattened_only":cut(single.image_bgr,box),
              "original_optimal":cut(base,box)}
    # From here down: evaluation only. Do not pass reference/old outputs to either arm.
    ref = cut(pixels(cache/cid/"evaluation/reference.png"),box)
    check(np.array_equal(archived["baseline"],cut(pixels(cache/cid/"evaluation/poisson.png"),box)),
          "Poisson reproduction differs from the blind question")
    info = {"fixture":receipt, "crop_xyxy":box, "new_arm":"symmetric original-overlapping-observations",
            "single_arm_input":"verified original optimal-seam + multiband base, not Poisson or GT",
            "overlap_px":overlap, "elapsed_s":elapsed, "diagnostics":pair.diagnostics,
            "accepted":pair.diagnostics["accepted"],"min_detJ":pair.diagnostics["min_detJ"],
            "folded_pixels":pair.diagnostics["folded_pixels"],
            "single_diagnostics":single.diagnostics,"single_elapsed_s":single_s,
            "old_rerender_vs_blind_changed_pixels":0,
            "methods":{k:score(im,ref,mid-box[0]) for k,im in images.items()}}
    if cid == "brick_wall_005":
        info["supplemental_gpt"] = extra_gpt(entry,images,ref,mid)
    for k in ("flattened_only","original_optimal"):
        write_image(OUT/"ablations"/f"{cid}_{k}.png",images[k])
    mag = np.maximum(np.linalg.norm(pair.flow_a,axis=2), np.linalg.norm(pair.flow_b,axis=2))
    return images["new"],cut(mag,box),info


def regression_controls():
    """Known aligned views. Two textures + two real-scene parent images, not four field pairs."""
    manifest = {r["id"]:r for r in read(ROOT/"outputs/order8-mega-benchmark-20261128/fixtures/manifest.json")["cases"]}
    result = []
    for cid,asset in [("grass_hard","grass"),("gravel_hard","gravel"),
                      ("rew-apap-railtracks-76259972","rail-seam.png"),
                      ("ges-apap-01-garden-b6f9916a","garden-seam.png")]:
        if asset.endswith(".png"):
            rel = "deliverables/final-showcase/assets/"+asset
            parent = pixels(ROOT/rel)
            check(cid in read(ROOT/"deliverables/final-showcase/provenance.json")["assets"]["assets/"+asset]["file"],
                  "unexpected scene")
            digest = sha((ROOT/rel).read_bytes())
        else:
            # Use the vendored native pixels, not a skimage.data fetcher:
            # the control must also run on machines with an empty data cache.
            rel = f"data/benchmark/sources/{asset}.png"
            parent = pixels(ROOT/rel)
            gray = parent[:,:,0]
            check(np.array_equal(parent,np.repeat(gray[:,:,None],3,axis=2)), "expected gray source")
            digest = sha(gray.tobytes())
            check(digest == manifest[cid]["source_sha256"]["source_pixels"], "texture source mismatch")
        # Original coordinates shared in overlap, camera B has a small gain,
        # offset and independent read noise, NOT a copy of the same RGB bytes.
        h,w = parent.shape[:2]
        a = parent.copy()
        b = np.uint8(np.clip(np.rint(.96*a+3+np.random.default_rng(2708).normal(0,1,a.shape)),0,255))
        ma,mb = np.ones((h,w),np.uint8),np.ones((h,w),np.uint8)
        ma[:,3*w//4:],mb[:,:w//4]=0,0
        a[ma==0],b[mb==0]=0,0
        def blend(a,b):
            owner,_,_ = optimal_seam(a,b,ma,mb)
            return multiband_blend(a,b,ma,mb,owner)
        original = blend(a,b)
        start = perf_counter()
        trial = local_flow_align(a,b,ma&mb)
        elapsed = perf_counter()-start
        output = blend(trial.image_a,trial.image_b)
        result.append({"case":cid,"source":rel,"sha256":digest,"scope":"aligned controlled views of Order8 scene",
                       "elapsed_s":elapsed,"diagnostics":trial.diagnostics,
                       "accepted":trial.accepted,"folded_pixels":trial.diagnostics["folded_pixels"],
                       "changed_source_pixels":int(np.count_nonzero(np.any((a!=trial.image_a)|(b!=trial.image_b),axis=2))),
                       "changed_fused_pixels":int(np.any(original!=output,axis=2).sum())})
    return result


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    key = ROOT/"deliverables/final-blind-eval/answer_key.json"
    locked = read(key)
    report = {"edition":locked["edition"],"answer_key_sha256":sha(key.read_bytes()),"opencv":cv2.__version__,
              "implementation":"CPU; no AI calls. Frozen crops, no resize in metrics.",
              "texture_metrics":"Whole blind crop; RGB SSIM Gaussian 11x11 valid centers; PSNR/MAE RGB; cross_seam_gradient_mae = MAE of horizontal first differences against GT in 32px nominal seam band (lower better).",
              "real_metrics":"Common native-A overlap, eroded. No GT. Grad residual lower / structural NCC higher measure source-layer agreement, not the appearance of a single fused image.",
              "control_protocol":"Known zero geometric offset with exposure and seeded read noise, not four independent stereo captures.",
              "questions":{}}
    OUT.mkdir(exist_ok=True)
    rows,plates = [],[]
    for q in QUESTIONS:
        e = locked["questions"][q]
        old, records = archived_pair(ROOT,e)
        if q in QUESTIONS[:3]:
            new,mag,info = texture(e,old,OUT/"_cache")
        else:
            new,mag,info = run_real(e,ROOT,OUT)
        info.update(case=e["case"], archived=records, crop_max_shift_px=float(mag.max()))
        write_image(OUT/"native"/(q+"_new.png"),new)
        report["questions"][q] = info
        for method,val in info["methods"].items():
            row = {"question":q,"case":e["case"],"method":method,"scope":"exact_blind_crop", **val}
            if method == "global_h_flow":
                guard = info["old_h_flow"]
                row.update(folded_pixels=guard["folded_pixels"],min_detJ=guard["min_detJ"],
                           accepted=guard["accepted"],flow_seconds=guard["timing_s"]["flow"])
            if method in ("new","local_flow","flattened_only"):
                d = info.get("single_diagnostics") if method=="flattened_only" else info["diagnostics"]
                row.update(folded_pixels=d["folded_pixels"],min_detJ=d["min_detJ"],accepted=d["accepted"],
                           elapsed_s=info["single_elapsed_s"] if method=="flattened_only" else info["elapsed_s"])
            rows.append(row)
        if q in QUESTIONS[3:]:
            rows.append({"question":q,"case":e["case"],"method":"archived_gpt26","scope":"source_layer_scores_undefined"})
            if "sift_sensitivity" in info:
                rows.extend({"question":q,"case":e["case"],"scope":"same_window_SIFT_sensitivity","method":method,**val}
                            for method,val in info["sift_sensitivity"]["methods"].items())
        if "supplemental_gpt" in info:
            rows.extend({"question":q,"case":e["case"],"method":k,"scope":"atlas_intersection_only",**m}
                        for k,m in info["supplemental_gpt"]["methods"].items())
        plates.append((q,old["baseline"],old["candidate"],new,mag,info))
        print(q, info["case"],"complete",flush=True)
    report["regression"] = regression_controls()
    rows.extend({"question":"B","method":"aligned_control",**{k:v for k,v in c.items() if k not in
                 ("diagnostics","source","sha256")}} for c in report["regression"])
    report["review"] = render_review(OUT,plates)
    (OUT/"local_flow_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n","utf-8")
    with (OUT/"local_flow_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
