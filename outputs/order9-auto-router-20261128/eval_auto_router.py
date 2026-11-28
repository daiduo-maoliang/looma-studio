"""Order 9: blind decision pass, then a *separate-process* frozen table replay.

Run with the project Python: python outputs/order9-auto-router-20261128/eval_auto_router.py
--phase prepare reconstructs the registered camera arrays and their validity
from observation-only paths and frozen geometry (all 20 rows pixel-verified).
--phase scan reads ONLY inputs/<id>/{base,hard}.png and the registered arrays.
It never opens case manifests, historical scores, candidates, references or labels.
--phase score authenticates these decisions, joins archived rows on ID + method
and checks candidate hashes. It neither computes reference metrics nor re-routes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "outputs/order8-mega-benchmark-20261128"
BUNDLES = ROOT / ".work/order9-registered-sources"
CORE = ROOT / "xiyuan_mvp/auto_seam_router.py"
POLICIES = ("local_only", "hybrid_auto")
SINGLE = ("poisson", "optimal_seam", "sdxl25", "gpt26")
METHOD = {"SKIP_KEEP_SEAM": "optimal_seam", "LOCAL_SDXL": "sdxl25", "CLOUD_GPT26": "gpt26"}
AI = {"sdxl25", "gpt26"}
QUALITY = ("lpips", "ssim", "psnr", "mae")
LABELS = ("Poisson", "Optimal seam", "SDXL-25", "GPT-2.6", "Auto · local", "Auto · hybrid")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_python_source(path, original_hash):
    # The benchmark ledger freezes the actual workstation bytes. A checkout
    # can normalize CRLF/LF via .gitattributes without changing the program.
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return original_hash in {hashlib.sha256(src).hexdigest() for src in (lf, lf.replace(b"\n", b"\r\n"))}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def png(path, flags):
    enc = path.read_bytes()
    im = cv2.imdecode(np.frombuffer(enc, dtype=np.uint8), flags)
    require(im is not None, f"unreadable {path}")
    return im, hashlib.sha256(enc).hexdigest()


def scan(inputs, out, registered=None):
    detector_hash = digest(CORE)
    from xiyuan_mvp.auto_seam_router import detect_seam_defects, route_seam_repair
    from xiyuan_mvp.image_io import write_image

    folders = sorted(p for p in inputs.iterdir() if p.is_dir())
    require(len(folders) == 20, "expected 20 native inputs")
    rows = {}
    for folder in folders:
        base, base_sha = png(folder / "base.png", cv2.IMREAD_COLOR)
        hard, hard_sha = png(folder / "hard.png", cv2.IMREAD_GRAYSCALE)
        source = {}
        sha = ""
        if registered is not None:
            raw = (registered/(folder.name+".npz")).read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                require(set(archive.files) == {"warped_a", "warped_b", "overlap", "valid"},
                        "registered bundle has unexpected/missing roles")
                source = dict(warped_a=archive["warped_a"], warped_b=archive["warped_b"],
                              source_overlap_mask=archive["overlap"], base_valid_mask=archive["valid"])
            for k, v in source.items():
                shape = base.shape if k.startswith("warped_") else base.shape[:2]
                require(v.dtype == np.uint8 and v.shape == shape, f"{k} not in the frozen canvas grid")
            ov, valid = source["source_overlap_mask"], source["base_valid_mask"]
            require(np.isin(ov, (0,255)).all() and np.isin(valid, (0,255)).all()
                    and np.all(ov <= valid), "invalid pixel validity planes")
        start = perf_counter()
        report = detect_seam_defects(base, seam_mask=hard, config={'seam_kind': 'band'}, **source)
        actions = {p: route_seam_repair(report, p, cloud_available=True) for p in POLICIES}
        elapsed = perf_counter() - start
        mask = report["auto_repair_mask"]
        heat = report["defect_heatmap"]
        require(mask.shape == heat.shape == hard.shape and heat.dtype == np.float32
                and np.isfinite(heat).all() and heat.min() >= 0 and heat.max() <= 1,
                "invalid detector output")
        require(np.any(hard) and not np.any((mask != 0) & (hard == 0)), "outside frozen editing band")
        hpx, rpx = int(np.count_nonzero(hard)), int(np.count_nonzero(mask))
        dest = out / "scans" / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest / "defect_heatmap.npz", defect_heatmap=heat)
        write_image(dest / "auto_repair_mask.png", mask)
        write_image(dest / "defect_overlay.png", report["defect_overlay"])
        boxes = [[int(v) for v in b] for b in report["boxes"]]
        rows[folder.name] = {
            "case_id": folder.name, "base_sha256": base_sha, "hard_sha256": hard_sha,
            "source_bundle_sha256": sha, "registered_pair_used": bool(source),
            "source_overlap_fraction_of_band": (float(np.count_nonzero(ov & hard))/hpx if source else 0.),
            "repair_mask_sha256": digest(dest / "auto_repair_mask.png"), "width_px": int(hard.shape[1]), "height_px": int(hard.shape[0]),
            "defect_score": float(report["defect_score"]),
            **{k: (v.item() if isinstance(v, np.generic) else v)
               for k, v in report.get("persistence", {}).items() if np.isscalar(v)},
            **{k: float(v) for k, v in report["subscores"].items()},
            "low_thresh": float(report["low_thresh"]), "high_thresh": float(report["high_thresh"]),
            "band_pixels": hpx, "repair_pixels": rpx, "repair_fraction_of_band": rpx / hpx,
            "boxes_xywh": json.dumps(boxes, separators=(",", ":")), "n_regions": len(boxes),
            "scan_and_route_s": elapsed, **actions,
        }
    require(detector_hash == digest(CORE), "implementation changed during blind scan")
    write_json(out / "decisions.lock.json", {
        "schema": 2, "detector_sha256": detector_hash,
        "inputs": ["base.png", "hard.png"] + ([] if registered is None else [
                     "warped_a", "warped_b", "source_overlap_mask", "base_valid_mask"]),
        "cloud_availability": "cached provider outputs available; no network", "cases": rows,
    })


def audit(out, source):
    """Only run after the complete 20-case, two-policy lock exists."""
    from scripts.analyze_order8_mega import index_rows

    lock = read_json(out / "decisions.lock.json")
    require(same_python_source(CORE, lock["detector_sha256"]), "implementation changed after scan; run both phases again")
    manifest = source / "fixtures/manifest.json"
    cases = {c["id"]: c for c in read_json(manifest)["cases"]}
    rows = lock["cases"]
    require(len(rows) == len(cases) == 20 and rows.keys() == cases.keys(), "case inventory drift")
    geometry = read_json(out/"source_geometry.json")["cases"]
    require(rows.keys() == geometry.keys(), "source geometry inventory drift")
    kernel = read_json(source / "kaggle-kernel.json")
    run = read_json(source / "kaggle-out/results/run.json")
    table = source / "mega_metrics_12truth.csv"
    require(run["status"] == "complete" and kernel["status"] == "COMPLETE"
            and run["device"] == kernel["device"] == "Tesla T4" and run["stage"] == "full"
            and digest(manifest) == run["fixture_manifest_sha256"]
            and digest(source / "kaggle-sealed.json") == kernel["manifest_sha256"] == run["manifest_sha256"]
            and digest(table) == kernel["csv_sha256"] == run["csv_sha256"], "frozen T4 receipt mismatch")
    with table.open(newline="", encoding="utf-8-sig") as f:
        scores = index_rows(list(csv.DictReader(f)))
    for cid, c in cases.items():
        g = geometry[cid]
        require(rows[cid]["registered_pair_used"] and g["base_reproduction"] == "pixel_exact" and
                g["bundle_sha256"] == rows[cid]["source_bundle_sha256"] and
                g["base_sha256"] == rows[cid]["base_sha256"], f"{cid}: registered source drift")
        for role in ("base", "hard"):
            rel = f"inputs/{cid}/{role}.png"
            require(c["sha256"][rel] == rows[cid][role+"_sha256"], f"{cid}/{role}: scan input mismatch")
        if c["group"] != "Real":
            require(rows[cid]["base_sha256"] == scores[cid, "optimal_seam"]["png_sha256"],
                    f"{cid}: base is not the scored optimal seam")
            for m in SINGLE:
                r = scores[cid, m]
                p = source / "fixtures/eval" / cid / (m + ".png")
                require(digest(p) == r["png_sha256"] and r["group"] == c["group"],
                        f"{cid}/{m}: cached candidate mismatch")
                require(math.isfinite(float(r["generation_elapsed_s"])) and float(r["generation_elapsed_s"]) > 0,
                        f"{cid}/{m}: missing renderer timing")
    return lock, cases, scores, kernel


def guard_diagnostics(out, source, rows, expected):
    """Apply the live guard to actual archived pixels on the new footprint.
    
    Isolated diagnostic: neither these clipped pixels nor guard decisions can
    inherit full-reference scores measured for the Order 8 full-band render.
    """
    from xiyuan_mvp.auto_seam_router import verify_repaired_seam

    for r in rows:
        cid = r["case_id"]
        d = out / "scans" / cid
        base, base_sha = png(source / "fixtures/inputs" / cid / "base.png", cv2.IMREAD_COLOR)
        mask, mask_sha = png(d / "auto_repair_mask.png", cv2.IMREAD_GRAYSCALE)
        require(base_sha == r["base_sha256"] and mask_sha == r["repair_mask_sha256"] and np.count_nonzero(mask) == r["repair_pixels"],
                f"{cid}: guard inputs changed")
        cache = {}
        for p in POLICIES:
            m = METHOD[r[p]]
            if m not in AI:
                status, reasons, changed = "not_run_skip", [], 0
            elif m not in cache:
                candidate, sha = png(source / "fixtures/eval" / cid / (m + ".png"), cv2.IMREAD_COLOR)
                require(sha == expected[cid, m], f"{cid}/{m}: guard candidate hash mismatch")
                q = verify_repaired_seam(base, candidate, mask)
                delta = np.any(q["image"] != base, axis=2)
                require(not np.any(delta & (mask == 0)), "QC composite escaped the local mask")
                status = "accepted" if q["accepted"] else "rejected_to_base"
                reasons, changed = q["reasons"], int(np.count_nonzero(delta))
                cache[m] = status, reasons, changed
            else:
                status, reasons, changed = cache[m]
            r[p + "_cached_guard"] = status
            r[p + "_guard_reasons"] = "|".join(reasons)
            r[p + "_guard_changed_px"] = changed

def compare(out, source):
    from scripts.analyze_order8_mega import paired, holm, write_rows

    lock, cases, scores, kernel = audit(out, source)
    all_rows = lock["cases"]
    real = [dict(r, repair_base=cases[cid]["repair_base"]) for cid, r in all_rows.items()
            if cases[cid]["group"] == "Real"]
    truth = [dict(r, group=cases[cid]["group"]) for cid, r in all_rows.items()
             if cases[cid]["group"] != "Real"]
    require(len(real) == 8 and Counter(r["group"] for r in truth) == {"A": 4, "B": 4, "C": 4}, "bad split")
    cached = {k: v["png_sha256"] for k, v in scores.items()}
    with (source / "mega_real_8.csv").open(encoding="utf-8-sig", newline="") as f:
        real_index = {r["case_id"]: r for r in csv.DictReader(f)}
    require(set(real_index) == {r["case_id"] for r in real}, "real provenance table mismatch")
    for r in real:
        for m in AI:
            cached[r["case_id"], m] = real_index[r["case_id"]][m + "_sha256"]
    guard_diagnostics(out, source, truth + real, cached)
    systems = (*SINGLE, *POLICIES)
    means = {}
    def mean(rows, field):
        return float(np.mean([r[field] for r in rows]))
    for system in systems:
        is_policy = system in POLICIES
        hard_ai = lighting_skips = triggers = 0
        for r in truth:
            cid = r["case_id"]
            m = METHOD[r[system]] if is_policy else system
            score = scores[cid, m]
            for k in (*QUALITY, "generation_elapsed_s", "eval_elapsed_s"):
                r[f"{system}_{k}"] = float(score[k])
            # The AI render timer starts with a ready base. Add a common measured
            # base-preparation term once. Do not count T4 full-reference scoring.
            render = float(score["generation_elapsed_s"])
            prepare = float(scores[cid, "optimal_seam"]["generation_elapsed_s"]) if m in AI else 0.
            r[system + "_estimated_service_s"] = render + prepare + (r["scan_and_route_s"] if is_policy else 0.)
            if m in AI:
                triggers += 1
                hard_ai += int(r["group"] != "B")
            else:
                lighting_skips += int(r["group"] == "B")
        means[system] = {
            **{k: mean(truth, system + "_" + k) for k in
               (*QUALITY, "generation_elapsed_s", "eval_elapsed_s", "estimated_service_s")},
            "ai_calls": triggers, "ai_calls_avoided_fraction_vs_always_ai": (12 - triggers)/12,
            "hard_ai": hard_ai, "lighting_skips": lighting_skips, "hard_sensitivity": hard_ai/8, "lighting_specificity": lighting_skips/4, "separation_accuracy": (hard_ai + lighting_skips)/12,
            "route_counts": dict(Counter(r[system] for r in truth)) if is_policy else {system: 12},
        }
    tests = {}
    for p in POLICIES:
        tests[p] = comp = {}
        for m in SINGLE:
            t = paired([r[p + "_lpips"] for r in truth], [r[m + "_lpips"] for r in truth])
            t["estimated_service_s_saved_per_case"] = means[m]["estimated_service_s"] - means[p]["estimated_service_s"]
            t["estimated_service_fraction_saved"] = t["estimated_service_s_saved_per_case"] / means[m]["estimated_service_s"]
            t["archived_generation_s_saved_per_case"] = means[m]["generation_elapsed_s"] - means[p]["generation_elapsed_s"]
            comp[m] = t
        for t, adjusted in zip(comp.values(), holm([t["p_raw"] for t in comp.values()])):
            t["p_holm"] = float(adjusted)
    frac = [r["repair_fraction_of_band"] for r in real]
    summary = {
        "protocol": "Unweighted, 12 paired native cases. Decision-only cache replay, not live re-generation "
                    "with new masks or a score for a post-QC composite. No reference or scoring mask opened.",
        "separation_accuracy_definition": "AI on A/C (out of 8) and skip AI on B (out of 4), not oracle method accuracy.",
        "timing": "generation_elapsed_s: originally measured CPU fusion, warm T4 diffusion or provider wall time. "
                  "estimated_service_s adds measured base preparation for AI and observed scan/route time for routers; "
                  "excludes cold-start, I/O, QC. eval_elapsed_s is the archived uniform T4 SCORE timer only.",
        "cached_guard": {k: {p: dict(Counter(r[p + "_cached_guard"] for r in pop)) for p in POLICIES}
                         for k, pop in [("truth", truth), ("real", real)]},
        "statistics": "Paired exact two-sided Wilcoxon signed ranks on LPIPS; omit zero differences, enumerate "
                      "tied midranks; Holm family of four per policy. Repeated source textures across A/B.",
        "frozen_t4_table_sha256": kernel["csv_sha256"],
        "detector_sha256": lock["detector_sha256"], "decision_ledger_sha256": digest(out / "decisions.lock.json"),
        "source_geometry_sha256": digest(out/"source_geometry.json"),
        "registered_observations": "20/20 verified on same native grid. Geometry adapter and blind scan "
            "run in separate processes. Registration/archival source packing is not billed as per-image AI inference.",
        "validation_scope": "Same fixed 12 cases replayed after an error analysis of round 1; not an independent new test split.",
        "mean_scan_and_route_s": mean(truth, "scan_and_route_s"), "systems": means,
        "comparisons_vs_single": tests,
        "hybrid_lower_mean_lpips_than_every_single": all(means["hybrid_auto"]["lpips"] < means[m]["lpips"] for m in SINGLE),
        "real_8": {"mean_fraction_of_frozen_band": float(np.mean(frac)), "min_fraction": min(frac),
                   "max_fraction": max(frac), "pooled_fraction": sum(r["repair_pixels"] for r in real)/sum(r["band_pixels"] for r in real),
                   "hybrid_routes": dict(Counter(r["hybrid_auto"] for r in real)),
                   "quality_note": "No independent defect annotations; footprints are proposals, not measured localization accuracy."},
    }
    write_rows(out / "routing_12truth.csv", truth)
    write_rows(out / "routing_8real.csv", real)
    write_json(out / "summary.json", summary)
    chart(out, truth, means)
    # Examples selected by first lexicographic ID per texture group, never by performance.
    examples = [next(r for r in truth if r["group"] == g) for g in "ABC"]
    overview(out, source / "fixtures/inputs", real + examples)


def chart(out, truth, means):
    from scripts.order8_figures import pyplot
    plt = pyplot()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.35), gridspec_kw={"width_ratios": [1.1, 1.]})
    fig.subplots_adjust(left=.135, right=.91, bottom=.24, top=.77, wspace=.19)
    colors = ["#aabac4"] * 4 + ["#3b8da5", "#08796b"]
    y = np.arange(6)
    methods = list(means)
    lps = [means[m]["lpips"] for m in methods]
    times = [means[m]["estimated_service_s"] for m in methods]
    a.barh(y, lps, color=colors, height=.57)
    for i, (m, avg) in enumerate(zip(methods, lps)):
        values = [r[m + "_lpips"] for r in truth]
        a.scatter(values, i + np.linspace(-.21,.21,12), s=7, alpha=.50, color="#203c53", zorder=3)
        a.text(1.02, i, f"{avg:.4f}", va="center", transform=a.get_yaxis_transform(), fontsize=9)
    a.set_yticks(y, LABELS)
    a.set_title("A    Perceptual error", loc="left", weight="bold", fontsize=12)
    a.set_xlabel("Masked LPIPS   ↓")
    b.barh(y, times, color=colors, height=.57)
    b.set_xlim(0, max(times)*1.23)
    for i, (m, sec) in enumerate(zip(methods, times)):
        b.text(sec + .013*max(times), i, f"{sec:.2f}", va="center", fontsize=9)
        b.text(1.03, i, f"{means[m]['ai_calls']}/12", transform=b.get_yaxis_transform(), va="center", fontsize=9)
    b.text(1.03, 1.035, "AI calls", transform=b.transAxes, fontsize=9)
    b.set_title("B    Estimated wall time", loc="left", weight="bold", fontsize=12)
    b.set_yticks(y, [""]*6)
    b.set_xlabel("Mean seconds / case   ↓")
    for ax in (a, b):
        ax.set_ylim(5.55,-.55)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.16)
        ax.spines[["left","right","top"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.text(.03,.945,"XIYUAN   /   ORDER 09     •     OFFLINE ROUTING", color="#08796b", weight="bold", fontsize=10)
    fig.text(.03,.86,"Twelve paired scenes, one frozen decision per policy", weight="bold", fontsize=19)
    saved = means["hybrid_auto"]["ai_calls_avoided_fraction_vs_always_ai"]
    fig.text(.03,.105,f"Bars: scene means   •   Dots: individual scenes   •   Hybrid avoids {saved:.0%} of calls vs always running AI.", fontsize=10)
    fig.text(.03,.052,"Time = archived base + selected repair (where used) + measured router scan. CPU / T4 / provider timings; excludes scoring and live QC.", color="#435c6a", fontsize=9)
    dest = out / "charts/chart_router_vs_single.png"
    dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest, dpi=300)
    plt.close(fig)


def overview(out, inputs, rows):
    from scripts.order8_figures import font

    fonts = {s: font(s, bold=(s in (20,29,40))) for s in (17,20,22,29,40)}
    W, C, H, top = 2272, 1104, 458, 140
    sheet = Image.new("RGB", (W, top + H*((len(rows)+1)//2)+48), "#edf1f2")
    d = ImageDraw.Draw(sheet)
    def text(x, y, val, size=20, color="#143746"):
        d.text((x,y), val, font=fonts[size], fill=color)
    text(32,12,"FIELD ATLAS   /   ORDER 09",20,"#08796b")
    text(32,42,"Blind seam inspection: 8 real working windows + 3 texture examples",40)
    text(32,100,"Native base  |  Defect intensity over the same frame  |  Magnified region. Yellow boxes = connected repair regions; cyan contour = frozen seam support.",22)
    for i, row in enumerate(rows):
        cid = row["case_id"]
        x, y = 24 + (i%2)*(C+14), top + (i//2)*H
        d.rounded_rectangle((x,y,x+C,y+H-14), radius=12, fill="#ffffff")
        text(x+14,y+11,f"{i+1:02d}   /   {cid}",29)
        short = {"SKIP_KEEP_SEAM":"KEEP", "LOCAL_SDXL":"LOCAL SDXL", "CLOUD_GPT26":"CLOUD GPT-2.6"}[row["hybrid_auto"]]
        text(x+14,y+59,f"{short}     •     defect {row['defect_score']:.2f}     •     {row['repair_fraction_of_band']:.1%} of band     •     {row['n_regions']} regions",20,"#08796b")
        dest = out / "scans" / cid
        with Image.open(inputs/cid/"base.png") as im:
            base = im.convert("RGB")
        # Add coordinates only as display annotations (never detector inputs).
        overlay, _ = png(dest/"defect_overlay.png", cv2.IMREAD_COLOR)
        hard, _ = png(inputs/cid/"hard.png", cv2.IMREAD_GRAYSCALE)
        contours, _ = cv2.findContours(hard, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours,-1,(225,205,43),1,cv2.LINE_AA)
        boxes = json.loads(row["boxes_xywh"])
        for ax, ay, w, h in boxes:
            cv2.rectangle(overlay, (ax,ay), (ax+w-1,ay+h-1), (50,214,255),2,cv2.LINE_AA)
        overlay = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        # Magnify the strongest response, including in skip cases.
        with np.load(dest/"defect_heatmap.npz") as f:
            heat = f["defect_heatmap"]
        if heat.max() > 0:
            cy,cx = np.unravel_index(heat.argmax(),heat.shape)
        else:
            yy,xx = np.nonzero(hard); k = len(xx)//2; cx,cy = xx[k],yy[k]
        side = min(168, *base.size)
        ax = int(np.clip(cx-side//2,0,base.width-side)); ay = int(np.clip(cy-side//2,0,base.height-side))
        for j, (view, label) in enumerate(zip((base,overlay,overlay.crop((ax,ay,ax+side,ay+side))),
                                                ("01  /  Base","02  /  Overlay","03  /  Detail"))):
            lx, ly = x+14+j*360, y+100
            d.rectangle((lx,ly,lx+350,ly+294),fill="#152933")
            thumb = ImageOps.contain(view,(350,294), Image.Resampling.LANCZOS)
            sheet.paste(thumb,(lx+(350-thumb.width)//2,ly+(294-thumb.height)//2))
            text(lx,ly+301,label,17)
    text(28,sheet.height-40,"Native-resolution overlays, continuous heatmaps and exact binary repair footprints are stored in scans/<case>/. Real scenes have no defect ground truth.",17)
    path = out/"figures/defect_heatmaps_overview.png"
    path.parent.mkdir(exist_ok=True)
    sheet.save(path, dpi=(300,300))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("all","prepare","scan","score"), default="all")
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--registered", type=Path, default=BUNDLES)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "all":
        for phase in ("prepare","scan","score"):
            subprocess.run([sys.executable, __file__, "--phase",phase,"--source",str(args.source),
                            "--out",str(args.out),"--registered",str(args.registered)], check=True)
    elif args.phase == "prepare":
        from scripts.order9_registered_observations import prepare
        prepare(ROOT, args.source, args.registered, args.out/"source_geometry.json")
    elif args.phase == "scan":
        scan(args.source/"fixtures/inputs", args.out, args.registered)
    else:
        compare(args.out, args.source)

