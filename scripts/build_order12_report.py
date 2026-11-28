"""Assemble and independently check Order 12's downloaded T4 export. Never runs a model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order8_figures import checked_box, font, pyplot
from xiyuan_mvp.cloud_seam_repair import boundary_jump

O8 = ROOT / "outputs/order8-mega-benchmark-20261128"
O5 = ROOT / "outputs/order5b-sdxl-eval-20261128"
O10 = ROOT / "outputs/order10-outpaint-20261128"
DEFAULT = ROOT / "outputs/order12-offline-sdxl-pro-20261128"
A = ("brick_wall_003", "brick_wall_005", "dark_wooden_planks", "fine_grained_wood")
C = ("grass_hard", "gravel_hard", "coffee_hard", "brick03_lit_hard")
SCENES = ("intersection_apap", "building", "santamaria")
# Subject-balanced illustrative rows, fixed before the GPU job (not selected by LPIPS).
EXAMPLES = ("brick_wall_003", "dark_wooden_planks", "grass_hard", "coffee_hard")
NEW = ("sdxl_diff_soft", "sdxl_twopass_refine", "sdxl_multiseed_select")
METHODS = ("poisson", "feather", "sd15", "optimal_seam", "sdxl25", *NEW, "gpt26")
LABELS = dict(zip((*METHODS, "old_sd15"), ("Poisson", "Feather", "SD1.5-CFG", "Optimal Seam",
              "SDXL-25", "Soft mask", "Two-pass refine", "Multi-seed select", "Cloud GPT-2.6", "Old SD1.5")))
METRICS = ("lpips", "ssim", "psnr", "mae")
INK, MUTED, GREEN, COPPER, PAPER = "#183447", "#486473", "#007a71", "#b85426", "#f0f4f4"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.with_suffix(".csv.tmp").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".csv.tmp").replace(path)


def pixels(path, mode="RGB"):
    with Image.open(path) as im:
        need(im.format == "PNG", f"Expected lossless PNG: {path}")
        return np.array(im.convert(mode))


def indexed(rows, keys, expected):
    result = {}
    for row in rows:
        k = tuple(row[n] for n in keys)
        need(k not in result and k in expected, f"Unexpected/duplicate key: {k}")
        result[k] = row
    need(set(result) == set(expected), f"Missing rows: {set(expected)-result.keys()}")
    return result


def numbers(row, cols):
    values = [float(row[k]) for k in cols]
    need(all(map(math.isfinite, values)), f"Non-finite measurement: {cols}")
    return values


def rel(path):
    # All source/output rows contain resolvable paths relative to the project whenever possible.
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def historical():
    path = O8 / "mega_metrics_12truth.csv"
    k8 = get_json(O8 / "kaggle-kernel.json")
    need(k8["status"] == "COMPLETE" and k8["private"] and sha(path) == k8["csv_sha256"], "Order 8 receipt")
    data = [r for r in read_csv(path) if r["group"] in ("A","C")]
    past = indexed(data, ("case_id","method"), {(c,m) for c in A+C for m in METHODS if m not in NEW})
    p5 = O5 / "master_sdxl_comparison.csv"
    need(sha(p5) == get_json(O5 / "kernel-receipt.json")["csv_sha256"], "Order 5B receipt")
    old = indexed([r for r in read_csv(p5) if r["method"] == "old_sd15"], ("case_id",), {(c,) for c in A})
    for (c,), row in old.items():
        need(sha(O5 / "kaggle-out/results" / row["image_path"]) == row["png_sha256"] and
             row["score_pixels"] == past[c,"sdxl25"]["score_pixels"], f"{c}: wrong old SD1.5 fixture")
    return past, [float(old[c,]["lpips"]) for c in A]


def verify_freeze(results, run):
    """The raw images and no-reference choices must predate full-reference scoring."""
    freeze_path = results/"freeze.json"
    freeze = get_json(freeze_path)
    need(sha(freeze_path) == run["freeze_sha256"] and freeze["manifest_sha256"] == run["manifest_sha256"],
         "Pre-score freeze receipt does not match run")
    expected = {f"images/{c}/{m}.{s}" for c in A+C for m in NEW for s in ("png","json")}
    expected |= {f"outpaints/{c}.{s}" for c in SCENES for s in ("png","json")} | {"new_outpaint.csv"}
    need(set(freeze["files"]) == expected and all(sha(results/p)==freeze["files"][p] for p in expected),
         "Incomplete or changed pre-score panoramas/seams")
    files = ("new_hard_seam.csv","new_outpaint.csv")
    need(all(sha(results/p)==run["csv_sha256"][p] for p in files), "Unsealed measurement CSV")
    need(run["lpips_model"] == get_json(O8/"kaggle-out/results/run.json")["lpips_model"],
         "Different AlexNet, LPIPS calibration or library version")


def seam_data(results, past):
    new = indexed(read_csv(results/"new_hard_seam.csv"), ("case_id","method"),
                  {(c,m) for c in A+C for m in NEW})
    fx = O8/"fixtures"
    cases = {c["id"]:c for c in get_json(fx/"manifest.json")["cases"]}
    rows, images = [], {}
    for c in A+C:
        base, hard, soft = [pixels(fx/"inputs"/c/(k+".png"), mode) for k,mode in
                            (("base","RGB"),("hard","L"),("soft","L"))]
        ref = fx/"eval"/c/"reference.png"
        truth = pixels(ref)
        mask_path = fx/"eval"/c/"score_mask.png"
        score = pixels(mask_path, "L") != 0
        guard = (hard == 0) | (soft == 0)
        n = int(score.sum())
        need(n == cases[c]["score_pixels"] and n > 0 and not np.any(score & guard), f"{c}: frozen mask")
        ref_sha, mask_sha = sha(ref), sha(mask_path)
        for k in ("base", "hard","soft"):
            p = fx/"inputs"/c/(k+".png")
            need(sha(p) == cases[c]["sha256"][p.relative_to(fx).as_posix()], f"{c}: frozen {k}")
        images[c,"reference"] = ref
        for m in METHODS:
            new_arm = m in NEW
            row = (new if new_arm else past)[c,m]
            p = (results/"images"/c if new_arm else fx/"eval"/c)/(m+".png")
            need(sha(p) == row["png_sha256"] != ref_sha, f"{c}/{m}: output hash")
            need(row["reference_sha256"] == ref_sha and row["eval_sha256"] == mask_sha and
                 int(row["score_pixels"]) == n and row["group"] == ("A" if c in A else "C"),
                 f"{c}/{m}: not evaluated on the frozen native grid")
            img = pixels(p)
            need(img.shape == truth.shape == base.shape, f"{c}/{m}: raster size")
            diff = np.any(img != base, axis=2)
            protected = int((guard & diff).sum())
            need(protected == int(row["protected_changed_pixels"]), f"{c}/{m}: protected count")
            lpips,ssim,psnr,mae = numbers(row,METRICS)
            delta = img[score].astype(np.float64)-truth[score]
            need(abs(float(np.abs(delta).mean())-mae) < 1e-7 and
                 abs(10*math.log10(255**2/float(np.square(delta).mean()))-psnr) < 1e-7,
                 f"{c}/{m}: masked MAE or PSNR differs")
            seconds, = numbers(row, ["generation_elapsed_s"])
            peak = row["generation_peak_vram_mib"]
            peak = None if peak in ("", "not_observable", "unrecorded") else float(peak)
            calls = int(row["inference_calls"]) if new_arm else None
            if new_arm:
                need(calls == NEW.index(m)+1 and protected == 0 and diff.any() and 0 < peak < 8192,
                     f"{c}/{m}: generation/lock/VRAM")
                meta = get_json(p.with_suffix(".json"))
                need(all(meta["input_sha256"][k] == cases[c]["sha256"][f"inputs/{c}/{k}.png"]
                         for k in ("base","hard","soft")), f"{c}/{m}: different generator inputs")
                engine = meta["engine"]
                need(engine["cpu_offload"] is True and engine["preset"] == m and engine["variant"] == "fp16",
                     f"{c}/{m}: generator configuration")
                if m=="sdxl_multiseed_select":
                    scores = engine["candidate_scores"]
                    need(len({e["seed"] for e in scores})==len(scores)==3 and
                         all(math.isfinite(e["score"]) for e in scores) and
                         min(scores,key=lambda e:e["score"])["seed"]==engine["selected_seed"],
                         f"{c}/{m}: no-reference choice not supported by frozen sidecar")
            need(seconds > 0 and all(v>0 for v in numbers(row, ("eval_elapsed_s","eval_peak_vram_mib"))),
                 f"{c}/{m}: invalid telemetry")
            images[c,m] = p
            rows.append(dict(case_id=c, group=row["group"], method=m, lpips=lpips, ssim=ssim, psnr=psnr, mae=mae,
                score_pixels=n, generation_elapsed_s=seconds, generation_peak_vram_mib=peak,
                generation_timing_scope=row.get("generation_timing_scope","synchronized T4 pipeline + native recompose"),
                eval_elapsed_s=row["eval_elapsed_s"], eval_peak_vram_mib=row["eval_peak_vram_mib"],
                protected_changed_pixels=protected, protection_applicable=new_arm or row.get("protection_applicable")=="True",
                order12_inference_calls=calls, origin="order12_gpu" if new_arm else "order8_archive",
                png_sha256=row["png_sha256"], reference_sha256=ref_sha, eval_sha256=mask_sha, image_path=rel(p)))
    return rows, images, cases


def outpaint_data(results):
    rows, images = [], {}
    table = indexed(read_csv(results/"new_outpaint.csv"), ("scene",), {(c,) for c in SCENES})
    archived = {e["scene"]:e for e in get_json(O10/"summary.json")["scenes"]}
    for c in SCENES:
        r, a = table[c,], archived[c]
        folder = O10/".resume"/c
        paths = dict(source=folder/"source.png", fast=folder/"fast_local.png",
                     offline=results/"outpaints"/(c+".png"), cloud=O10/"results"/(c+"_full_outpainted.png"))
        # Verify outputs independently; identical masks matter more than equal dimensions.
        valid_path = folder/"valid.png"
        need(sha(paths["source"]) == a["source"]["source_sha256"] == r["source_sha256"] and
             sha(valid_path) == a["source"]["mask_sha256"] == r["mask_sha256"] and
             sha(paths["fast"]) == a["fast_local"]["result_sha256"] and
             sha(paths["cloud"]) == a["cloud_gpt26"]["result_sha256"] and
             sha(paths["offline"]) == r["png_sha256"], f"{c}: source/mask/output provenance")
        source, final = pixels(paths["source"]), pixels(paths["offline"])
        valid = pixels(valid_path,"L") > 0
        h,w = valid.shape
        need(final.shape == source.shape == (h,w,3) and (w,h) == (int(r["width"]),int(r["height"])) ==
             (a["width"],a["height"]), f"{c}: canvas size")
        diff = np.any(source != final,axis=2)
        core = cv2.erode(valid.astype(np.uint8), np.ones((17,17),np.uint8)) != 0
        counts = [int(np.count_nonzero(mask)) for mask in ((~valid & ~np.any(final,axis=2)),core & diff,valid & diff)]
        # Exact-black QC is not a perceptual acceptance test. Preserve the unmodified
        # GPU export and also report a fixed dark-pixel threshold in the original void.
        nearblack = int(np.count_nonzero((~valid) & (final.max(axis=2) <= 16)))
        need(valid.any() and (~valid).any() and np.any(diff & ~valid) and counts == [0]*3 ==
             [int(r[k]) for k in ("remaining_black_pixels","core_valid_changed_pixels","valid_changed_pixels")],
             f"{c}: protected or remaining black pixels")
        jump = boundary_jump(final, valid)
        sec,peak,tiles = numbers(r,("elapsed_seconds","peak_vram_mib","tile_count"))
        need(math.isclose(jump,float(r["boundary_jump"]),abs_tol=1e-7) and sec > 0 and 0 < peak < 8192
             and tiles > 0 and tiles.is_integer(), f"{c}: telemetry/continuity")
        rows.append(dict(scene=c,width=w,height=h,remaining_black_pixels=counts[0],core_valid_changed_pixels=counts[1],
                    valid_changed_pixels=counts[2],boundary_jump=jump,elapsed_seconds=sec,peak_vram_mib=peak,
                    tile_count=int(tiles),void_pixels=int((~valid).sum()),void_near_black_rgb_max_le16_px=nearblack,
                    void_near_black_pct=100*nearblack/int((~valid).sum()),source_boundary_jump=boundary_jump(source,valid),
                    order10_fast_boundary_jump=a["fast_local_boundary_jump"],order10_cloud_boundary_jump=a["boundary_jump"],
                    order10_fast_seconds=a["fast_local_seconds"],order10_cloud_seconds=a["elapsed_seconds"],
                    order10_cloud_timing_basis=a["timing_basis"],image_path=rel(paths["offline"]),png_sha256=r["png_sha256"],
                    source_sha256=r["source_sha256"],mask_sha256=r["mask_sha256"]))
        images[c] = paths
    return rows, images


def aggregate(rows):
    means = {}
    for m in METHODS:
        rs = [r for r in rows if r["method"]==m]
        peaks = [r["generation_peak_vram_mib"] for r in rs]
        means[m] = {k:fmean(r[k] for r in rs) for k in (*METRICS,"generation_elapsed_s")}
        means[m].update(n=len(rs), peak_mib_max=None if None in peaks else max(peaks),
                        peak_mib_mean=None if None in peaks else fmean(peaks))
    return means


def chart(out, means, rows, old):
    plt = pyplot()
    methods = ("poisson","feather","old_sd15","sd15","optimal_seam","sdxl25",*NEW,"gpt26")
    a = [fmean(old) if m=="old_sd15" else fmean(r["lpips"] for r in rows if r["group"]=="A" and r["method"]==m)
         for m in methods]
    y = np.arange(len(methods))
    with plt.rc_context({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":MUTED,
                         "xtick.color":MUTED,"ytick.color":INK}):
        fig,ax = plt.subplots(figsize=(10.8,6.2))
        fig.subplots_adjust(left=.197,right=.878,bottom=.17,top=.79)
        fig.text(.045,.94,"XIYUAN   /   ORDER 12       •       FROZEN SEAM BENCHMARK",fontsize=10,weight="bold",color=GREEN)
        fig.text(.045,.867,"Perceptual error across the offline repair pipeline",fontsize=21,weight="bold")
        # Do not imply that four historical scenes provide a full eight-scene estimate.
        x = [means[m]["lpips"] if m in means else np.nan for m in methods]
        ax.axhspan(5.55,8.45,color="#e2f3ef",zorder=0)
        ax.axvline(means["sdxl25"]["lpips"],linestyle="--",color=MUTED,alpha=.65,linewidth=.9,zorder=1)
        ax.scatter(a,y+.13,facecolors="white",edgecolors=COPPER,s=31,zorder=3,label="A only  •  4 scenes")
        for yi,m in enumerate(methods):
            if m!="old_sd15":
                ax.scatter(x[yi],yi-.08,s=58,color=GREEN if m in NEW else INK,zorder=3,marker="D")
            ax.text(1.02,yi-.07,"—" if m=="old_sd15" else f"{x[yi]:.4f}",
                    transform=ax.get_yaxis_transform(),va="center",fontsize=10,color=GREEN if m in NEW else INK,
                    weight="bold" if m in NEW else "normal")
            if m=="old_sd15":
                ax.annotate(f"{a[yi]:.4f}",(a[yi],yi+.13),xytext=(-7,0),textcoords="offset points",
                            va="center",ha="right",color=COPPER,fontsize=9)
        ax.text(1.02,1.03,"8-case mean",transform=ax.transAxes,color=MUTED,fontsize=9)
        ax.set_yticks(y,[LABELS[m] for m in methods]); ax.set_ylim(len(y)-.52,-.55)
        ax.set_xlim(min([*a,*[v for v in x if math.isfinite(v)]])-.017, max(a+list(means[m]["lpips"] for m in means))+.017)
        ax.grid(axis="x",alpha=.18);ax.set_axisbelow(True);ax.tick_params(axis="y",length=0)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#abc0c1");ax.set_xlabel("Mean masked AlexNet LPIPS   •   lower is better")
        fig.text(.045,.075,"◆   A + C  (8 paired scenes)       ○   A only  (4 paired scenes)       Shaded rows: new SDXL presets",
                 fontsize=9.5,color=MUTED)
        fig.text(.045,.034,"Old SD1.5 was measured only on A in Order 5B. No value is imputed for A + C. Dashed line: original SDXL-25, A + C.",
                 fontsize=8.5,color=MUTED)
        fig.savefig(out,dpi=300,facecolor="white")
        plt.close(fig)


def writer(sheet):
    d = ImageDraw.Draw(sheet)
    fonts = {}
    def text(x,y,s,sz=21,color=INK,bold=False):
        key = sz, bold
        if key not in fonts:
            fonts[key] = font(*key)
        d.text((x,y),s,font=fonts[key],fill=color,anchor="lt")
    return d, text


def place(sheet, pic, x, y, w, h):
    factor = min(w/pic.width,h/pic.height)
    size = (max(1,round(pic.width*factor)),max(1,round(pic.height*factor)))
    ox,oy = x+(w-size[0])//2, y+(h-size[1])//2
    sheet.paste(pic.resize(size,Image.Resampling.LANCZOS),(ox,oy))
    return ox,oy,size[0]/pic.width,size[1]/pic.height


def seam_plate(path, files, cases, best, means):
    keys = ("optimal_seam","sdxl25",best,"gpt26","reference")
    pad,gap,cell = 36,12,509
    width = 2*pad+len(keys)*cell+(len(keys)-1)*gap
    header,rowh = 155,454
    sheet = Image.new("RGB",(width,header+len(EXAMPLES)*rowh+48),PAPER)
    d,t = writer(sheet)
    t(pad,17,"XIYUAN   /   ORDER 12      •      CONTROLLED TEXTURES",21,GREEN,True)
    t(pad,53,"Hard-seam repair at matched scale",41,INK,True)
    t(pad,113,f"Four fixed examples. Full native frame above; identical detail below. New preset: {LABELS[best]}  (lowest 8-case LPIPS among new presets: {means[best]['lpips']:.4f}).",22,MUTED)
    for i,c in enumerate(EXAMPLES):
        row = header+i*rowh
        t(pad,row+7,f"{i+1:02}    /    {c}     •     GROUP {'A' if c in A else 'C'}",24,INK,True)
        box = checked_box(O8/"fixtures",c,cases[c])
        for j,m in enumerate(keys):
            x = pad+j*(gap+cell); y=row+45
            d.rounded_rectangle((x,y,x+cell,y+rowh-53),radius=7,fill="white")
            title = "Reference" if m=="reference" else ("New SDXL  /  "+LABELS[m] if m==best else LABELS[m])
            t(x+13,y+10,title,22,GREEN if m==best else INK,True)
            with Image.open(files[c,m]) as im:
                pic = im.convert("RGB")
            ox,oy,sx,sy = place(sheet,pic,x+8,y+45,cell-16,142)
            a,b,cc,dd = box
            d.rectangle((ox+int(a*sx),oy+int(b*sy),ox+int(cc*sx)-1,oy+int(dd*sy)-1),
                        outline="#05e2b6",width=2)
            place(sheet,pic.crop(box),x+8,y+198,cell-16,198)
    t(pad,sheet.height-35,"Reference shown for evaluation only; display rectangles do not change the scoring mask.",19,MUTED)
    sheet.save(path,dpi=(300,300))


def outpaint_plate(path, files, rows):
    keys, labels = ("source","fast","offline","cloud"),("Input panorama","Fast local  /  CPU","Offline SDXL  /  T4 < 8 GiB","Cloud GPT-2.6")
    cell,pad,gap = 680,36,14
    width = 2*pad+4*cell+3*gap
    heights = [round(cell*r["height"]/r["width"]) for r in rows]
    sheet = Image.new("RGB",(width,196+sum(heights)+len(rows)*105+48),PAPER)
    d,t=writer(sheet)
    t(pad,19,"XIYUAN   /   ORDER 12      •      FIELD PANORAMAS",22,GREEN,True)
    t(pad,58,"Filling the missing field of view",43,INK,True)
    t(pad,125,"Original Order 10 stitched panoramas, identical geometry. All four columns use the same scale within each scene.",23,MUTED)
    for j,title in enumerate(labels):
        t(pad+j*(cell+gap),169,title,25,GREEN if j==2 else INK,True)
    y=196
    for i,(r,h) in enumerate(zip(rows,heights)):
        c=r["scene"]
        d.line((pad,y+12,width-pad,y+12),fill="#bfced0",width=2)
        t(pad,y+22,f"{i+1:02}    /    {c}      •      {r['width']} × {r['height']} px",23,INK,True)
        for j,key in enumerate(keys):
            x=pad+j*(cell+gap)
            with Image.open(files[c][key]) as img:
                place(sheet,img.convert("RGB"),x,y+61,cell,h)
            field = {"source":"source_boundary_jump","fast":"order10_fast_boundary_jump","offline":"boundary_jump","cloud":"order10_cloud_boundary_jump"}[key]
            s = f"Boundary jump: {r[field]:.2f} DN"
            if key=="offline":
                s += f"     •     {r['peak_vram_mib']:.0f} MiB peak"
            t(x,y+69+h,s,19,GREEN if key=="offline" else MUTED)
        y+=h+105
    t(pad,sheet.height-36,"Exact-black count is zero for SDXL, but dark wedges remain visible. Boundary jump alone does not measure photographic realism.",20,MUTED)
    sheet.save(path,dpi=(300,300))


def build(results, out):
    results, out = results.resolve(),out.resolve()
    run = get_json(results/"run.json")
    need(run["status"].lower()=="complete" and "T4" in run["device"],"Incomplete or non-T4 inference run")
    verify_freeze(results,run)
    past, old = historical()
    rows, images, cases = seam_data(results,past)
    pans, pan_images = outpaint_data(results)
    review_path=out/"visual_review.json"
    if review_path.is_file():
        reviews=indexed(get_json(review_path)["scenes"],("scene",),{(c,) for c in SCENES})
        for r in pans:
            reviewed=reviews[r["scene"],]
            need(reviewed["evidence"]["offline"]["sha256"]==r["png_sha256"] and
                 reviewed["evidence"]["offline"]["void_near_black_pixels"]==r["void_near_black_rgb_max_le16_px"],
                 "Visual review is not for this output")
            r.update(visual_review_zh=reviewed["offline_review_zh"])
    means = aggregate(rows)
    best = min(NEW,key=lambda m:means[m]["lpips"])
    base = means["sdxl25"]["lpips"]
    delta = base-means[best]["lpips"]
    calls = sum(r["order12_inference_calls"] or 0 for r in rows)
    tiles = sum(r["tile_count"] for r in pans)
    peak = max([means[m]["peak_mib_max"] for m in NEW]+[r["peak_vram_mib"] for r in pans])
    need(run["seam_inference_calls"]==calls==48 and run["outpaint_inference_calls"]==tiles and
         run["inference_calls"]==calls+tiles and run["protected_changed_pixels"]==0 and
         run["peak_vram_mib"]==peak, "Aggregate totals do not match T4 receipt")
    (out/"charts").mkdir(parents=True,exist_ok=True)
    (out/"figures").mkdir(exist_ok=True)
    write_csv(out/"hard_seam_8_sdxl_pro.csv",rows)
    write_csv(out/"offline_outpaint_3.csv",pans)
    chart(out/"charts/chart_sdxl_pro_progression.png",means,rows,old)
    seam_plate(out/"figures/hard_seam_upgrade_overview.png",images,cases,best,means)
    outpaint_plate(out/"figures/offline_vs_cloud_outpaint_3.png",pan_images,pans)
    files=("hard_seam_8_sdxl_pro.csv","offline_outpaint_3.csv","charts/chart_sdxl_pro_progression.png",
           "figures/hard_seam_upgrade_overview.png","figures/offline_vs_cloud_outpaint_3.png")
    receipt = dict(status="complete",gpu_run=run,hard_cases={"A":A,"C":C},means=means,
                best_new_preset=best,beats_sdxl25=delta>0,mean_lpips_reduction_vs_sdxl25=delta,
                recommended_offline_preset=best if delta>0 else "sdxl25",outpaints=pans,
                score_protocol="Equal case weight. Masked native spatial AlexNet v0.1 LPIPS, 11x11 Gaussian SSIM, 8-bit RGB PSNR and MAE. GT is used only after inference and no-reference per-image selection.",
                timing_protocol="Per-scene generation wall time, including all passes or seeds; not the evaluation time. CPU blend, warm GPU and remote request times have different scopes. Unobservable GPU memory is null, not zero.",
                peak_definition="CUDA max_memory_allocated, binary MiB (excludes reserved and driver memory); per-method peak_mib_max is the maximum, not a mean.",
                old_sd15=dict(n=4,group="A",mean_lpips=fmean(old),source=rel(O5/"master_sdxl_comparison.csv")),
                seam_pipeline_calls=calls,outpaint_tile_calls=tiles,total_pipeline_calls=calls+tiles,
                newly_scored_seam_outputs=24,photographic_outputs=3,reference_used_for_per_case_selection=False,
                protected_changed_pixels=sum(r["protected_changed_pixels"] for r in rows if r["method"] in NEW)+sum(r["core_valid_changed_pixels"] for r in pans),
                highest_generation_peak_mib=peak,
                evidence_sha256={rel(p):sha(p) for p in (results/"run.json",results/"new_hard_seam.csv",results/"new_outpaint.csv",
                     O10/"summary.json",O8/"mega_metrics_12truth.csv",O5/"master_sdxl_comparison.csv")},
                artifacts_sha256={k:sha(out/k) for k in files})
    tmp = out/"summary.json.tmp"
    if review_path.is_file(): receipt["artifacts_sha256"]["visual_review.json"]=sha(review_path)
    tmp.write_text(json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(out/"summary.json")
    return receipt


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,help="Directory containing the verified T4 run.json and new_*.csv")
    ap.add_argument("--out",type=Path,default=DEFAULT)
    args=ap.parse_args()
    summary=build(args.results or args.out/"kaggle-out/results",args.out)
    print(json.dumps({k:summary[k] for k in ("best_new_preset","beats_sdxl25","highest_generation_peak_mib","total_pipeline_calls")},indent=2))
