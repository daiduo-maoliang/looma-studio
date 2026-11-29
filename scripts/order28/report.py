"""Rebuild the paired Order 28 report from downloaded native evidence (no inference).

From the repository root, run: python -m scripts.order28.report
Expected layout: .work/order28/native/{scene}/{source.png,valid.png,v2.png,audit.json},
native/device.json and Order 12's downloaded kaggle-out/results/outpaints. Legacy
cloud PNGs and scoring receipts are tracked. No thumbnail is used for scoring.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.order28.gpu import SCENES, MANIFEST_SHA, RUNTIME_SHA
from xiyuan_mvp.offline_sdxl_outpaint_v2 import measure_outpaint_border_quality


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "outputs/order12-offline-sdxl-pro-20261128"
CLOUD = ROOT / "outputs/order10-outpaint-20261128"
OUT = ROOT / "outputs/order28-offline-sdxl-outpaint-v2-20261129"
ARMS = ("v1", "v2", "cloud")
METRICS = ("void_pixels", "remaining_black_pixels", "void_near_black_rgb_max_le16_px",
           "void_near_black_pct", "boundary_jump", "boundary_luma_gap_dn", "valid_changed_pixels",
           "core_valid_changed_pixels", "peak_vram_mib", "elapsed_seconds")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {row["scene"]: row for row in csv.DictReader(f)}


def checked_hash(path, expected, *, text=False):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return
    # Git auto-EOL can change text evidence only. Never normalize a PNG.
    if text:
        lf = data.replace(b"\r\n", b"\n")
        if any(hashlib.sha256(raw).hexdigest() == expected for raw in (lf, lf.replace(b"\n", b"\r\n"))):
            return
    raise ValueError(f"SHA-256 mismatch: {path.name}")


def checked_metric(actual, expected, context):
    require(math.isclose(actual, float(expected), rel_tol=1e-9, abs_tol=1e-5),
            f"{context}: remeasured {actual}, expected {expected}")


def read_png(path):
    out = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    require(out is not None and out.dtype == np.uint8, f"Invalid image: {path.name}")
    return out


def scene_result(native, cid, seal, old_row, review, cloud, v1_dir):
    folder = native / cid
    audit = load(folder / "audit.json")
    require(audit["scene"] == cid, f"Wrong GPU scene: {cid}")
    for filename, key in (("source.png", "source_sha256"), ("valid.png", "mask_sha256")):
        expected = seal["sha256"][f"outpaint/{cid}/{filename}"]
        require(expected == old_row[key] == cloud["source"][key] == audit[key], f"Unpaired {cid} {filename}")
        checked_hash(folder / filename, expected)
    paths = dict(v1=v1_dir / f"{cid}.png", v2=folder / "v2.png",
                 cloud=CLOUD / "results" / f"{cid}_full_outpainted.png")
    hashes = dict(v1=old_row["png_sha256"], v2=audit["png_sha256"],
                  cloud=cloud["cloud_gpt26"]["result_sha256"])
    for arm, path in paths.items():
        checked_hash(path, hashes[arm])
    src, valid = read_png(folder/"source.png"), read_png(folder/"valid.png")
    height, width = int(old_row["height"]), int(old_row["width"])
    require(src.shape == (height, width, 3) and valid.shape == src.shape[:2] and
            (height, width) == (cloud["height"], cloud["width"]), f"Invalid native grid: {cid}")
    source_stats = measure_outpaint_border_quality(src, src, valid)
    require(source_stats["remaining_black_pixels"] == source_stats["void_pixels"] > 0, f"Non-black source: {cid}")
    checked_metric(source_stats["boundary_jump"], old_row["source_boundary_jump"], cid)
    images = {arm: read_png(path) for arm, path in paths.items()}
    stats = {arm: measure_outpaint_border_quality(src, im, valid) for arm, im in images.items()}
    for arm, tag in (("v1", "offline"), ("cloud", "cloud")):
        hist = review["evidence"][tag]
        m = stats[arm]
        require(hashes[arm] == hist["sha256"] and m["void_pixels"] == review["void_pixels"] and
                m["remaining_black_pixels"] == hist["void_exact_black_pixels"] and
                m["void_near_black_rgb_max_le16_px"] == hist["void_near_black_pixels"],
                f"{cid}/{arm}: Order 12 visual audit mismatch")
        checked_metric(m["void_near_black_pct"], hist["void_near_black_pct"], f"{cid}/{arm}")
    for key, value in stats["v1"].items():
        if key in old_row:
            checked_metric(value, old_row[key], f"{cid}/v1/{key}")
    for key, value in stats["cloud"].items():
        if key in cloud:
            checked_metric(value, cloud[key], f"{cid}/cloud/{key}")
    for key, old_key in (("boundary_jump", "order10_cloud_boundary_jump"), ("elapsed_seconds", "order10_cloud_seconds")):
        checked_metric(cloud[key], old_row[old_key], f"{cid}/cloud/{key}")
    require(cloud["timing_basis"] == old_row["order10_cloud_timing_basis"], f"{cid}: cloud timing basis")

    engine = audit["engine"]
    for key, value in stats["v2"].items():
        checked_metric(value, engine[key], f"{cid}/v2/{key}")
    passes, rings = engine["sdxl_passes"], engine["rings"]
    require(engine["editor"] == "offline_sdxl" and engine["mode"] == "local_sdxl_v2" and
            len(passes) == len(rings) == engine["ring_count"] > 0 and
            all(p["device"] == "cuda" and p["completed_denoising_steps"] > 0 for p in passes),
            f"{cid}: no evidence of complete offline SDXL passes")
    require(sum(r["pixels"] for r in rings) == stats["v2"]["void_pixels"] and
            all(0 <= r["raw_near_black_pixels"] <= r["pixels"] for r in rings),
            f"{cid}: incomplete native ring counts")
    require(0 < max(p["peak_vram_mb"] for p in passes) <= audit["peak_vram_mib"] and
            0 < sum(p["inference_seconds"] for p in passes) <= audit["elapsed_seconds"] + .01,
            f"{cid}: inconsistent GPU peak/time")
    raw = sum(r["raw_near_black_pixels"] for r in rings)
    stats["v1"].update(peak_vram_mib=float(old_row["peak_vram_mib"]), elapsed_seconds=float(old_row["elapsed_seconds"]))
    stats["v2"].update(peak_vram_mib=audit["peak_vram_mib"], elapsed_seconds=audit["elapsed_seconds"])
    stats["cloud"].update(peak_vram_mib=None, elapsed_seconds=cloud["elapsed_seconds"])
    meta = dict(scene=cid, width=width, height=height, source_sha256=audit["source_sha256"],
                mask_sha256=audit["mask_sha256"], image_sha256=hashes, source=source_stats, arms=stats,
                v2_result=f"results/{cid}.png", v2_evidence=dict(
                    model_grid_wh=engine["model_grid"], rings=rings, sdxl_passes=passes,
                    peak_reserved_mib=audit["peak_reserved_mib"], ring_width=engine["ring_width"],
                    raw_proposal_near_black_pixels=raw, raw_proposal_near_black_pct=100*raw/stats["v2"]["void_pixels"]),
                cloud_time_basis=cloud["timing_basis"], historic_v1_review_zh=review["offline_review_zh"])
    return meta, [src, *(images[arm] for arm in ARMS)]


def overview(rows, grids, path):
    """No crops or retouching: all four use identical scaling per scene."""
    cell, pad, gap = 1100, 44, 18
    heights = [round(cell*r["height"]/r["width"]) for r in rows]
    width, top, row_label, rail = 2*pad+4*cell+3*gap, 215, 65, 96
    height = top + sum(row_label+h+rail+gap for h in heights) + 82
    canvas = Image.new("RGB", (width, height), "#0e1826")
    draw = ImageDraw.Draw(canvas)
    fonts = {n: ImageFont.load_default(size=n) for n in (21, 25, 31, 39, 57)}

    def label(x, y, s, n=25, color="#e8f0fa"):
        draw.text((x, y), s, fill=color, font=fonts[n])

    label(pad, 20, "PANORAMA OUTPAINTING   /   FROM BLACK WEDGES TO TEXTURE", 57)
    label(pad, 99, "ORDER 28    |    Same three real panoramas   /   registered pixel grids   /   scores measured before display resizing", 31, "#bfd0df")
    memory_label = "  /  <8 GiB" if max(r["arms"]["v2"]["peak_vram_mib"] for r in rows) < 8192 else ""
    titles = ("01   Original footprint", "02   Offline SDXL v1  /  Order 12",
              "03   Offline SDXL v2  /  Progressive rings"+memory_label, "04   Cloud GPT-2.6  /  Order 10")
    for j, title in enumerate(titles):
        x = pad+j*(cell+gap)
        accent = "#77dcc7" if j == 2 else "#91acc6"
        draw.rectangle((x, 154, x+cell, 158), fill=accent)
        label(x, 169, title, 39, accent)
    y = top
    for row, images, h in zip(rows, grids, heights):
        label(pad, y+11, f"{row['scene']}     /     {row['width']} x {row['height']} native", 31)
        y += row_label
        stats = [row["source"], *(row["arms"][arm] for arm in ARMS)]
        for j, (im, m) in enumerate(zip(images, stats)):
            x = pad+j*(cell+gap)
            thumb = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).resize((cell, h), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x, y))
            draw.rectangle((x, y+h, x+cell-1, y+h+rail-1), fill="#183331" if j == 2 else "#1a2939")
            label(x+14, y+h+8, f"Near-black: {m['void_near_black_pct']:.4f}%    |    {m['void_near_black_rgb_max_le16_px']:,} / {m['void_pixels']:,} px", 31)
            if not j:
                detail = "Source void (all RGB channels zero)    |    VRAM: n/a"
            else:
                vram = "not disclosed" if m["peak_vram_mib"] is None else f"{m['peak_vram_mib']:.1f} MiB allocated"
                detail = f"Boundary: {m['boundary_jump']:.2f} DN    |    VRAM: {vram}    |    {m['elapsed_seconds']:.1f} s"
            label(x+14, y+h+54, detail, 25, "#c4d4df")
        y += h+rail+gap
    label(pad, y+15, "Near-black = max(R,G,B) <= 16 DN within the original void.  Local memory = peak CUDA allocated MiB; cloud VRAM unavailable.  No ground truth outside the camera footprint.", 25)
    canvas.save(path, compress_level=6)


def build(native, out, v1_dir):
    run = load(out/"run.json")
    require(run["status"] == "COMPLETE" and run["enable_internet"] is False and
            run["remote_metadata_verified"] is True and run["submitted_cells_match"] is True,
            "Missing verified offline completion")
    receipt = run["receipt"]
    require(receipt["manifest_sha256"] == MANIFEST_SHA and receipt["runtime_sha256"] == RUNTIME_SHA,
            "Worker did not use the frozen Order 12 inputs/runtime")
    archive = native.parent/"download/order28-native.zip"
    checked_hash(archive, receipt["archive_sha256"])
    names = {"device.json"} | {f"{cid}/{name}" for cid in SCENES for name in ("source.png", "valid.png", "v2.png", "audit.json")}
    with zipfile.ZipFile(archive) as zf:
        require(sorted(zf.namelist()) == sorted(names), "Unexpected native archive layout")
        for name in sorted(names):
            checked_hash(native/name, hashlib.sha256(zf.read(name)).hexdigest())
    seal, old, reviews = (load(OLD/name) for name in ("fixture-seal.json", "summary.json", "visual_review.json"))
    checked_hash(OLD/"fixture-seal.json", MANIFEST_SHA, text=True)
    for name in ("offline_outpaint_3.csv", "visual_review.json"):
        checked_hash(OLD/name, old["artifacts_sha256"][name], text=True)
    checked_hash(CLOUD/"summary.json", seal["order10_summary"], text=True)
    historical = read_csv(OLD/"offline_outpaint_3.csv")
    reviews = {r["scene"]: r for r in reviews["scenes"]}
    cloud = {r["scene"]: r for r in load(CLOUD/"summary.json")["scenes"]}
    device = load(native/"device.json")
    rows, grids = [], []
    for cid in SCENES:
        row, grid = scene_result(native, cid, seal, historical[cid], reviews[cid], cloud[cid], v1_dir)
        require(all(p["device_name"] == device["device"] for p in row["v2_evidence"]["sdxl_passes"]),
                f"{cid}: device mismatch")
        rows.append(row)
        grids.append(grid)
    require(device == run["device"], "Device disagrees with completion record")
    evidence = dict(device=device, manifest_sha256=MANIFEST_SHA, runtime_sha256=RUNTIME_SHA,
                    provenance="run.json", kernel=run["kernel"], version=run["version"],
                    enable_internet=run["enable_internet"], remote_metadata_verified=True,
                    worker_wall_seconds=receipt["worker_wall_seconds"], native_archive_sha256=receipt["archive_sha256"])
    (out/"results").mkdir(parents=True, exist_ok=True)
    for row in rows:
        shutil.copyfile(native/row["scene"]/"v2.png", out/row["v2_result"])
    plate = "offline_outpaint_v1_vs_v2_overview.png"
    overview(rows, grids, out/plate)
    table = "offline_outpaint_v2_metrics.csv"
    wide = []
    for r in rows:
        fields = dict(scene=r["scene"], width=r["width"], height=r["height"], void_pixels=r["source"]["void_pixels"])
        fields.update({f"{arm}_{key}": r["arms"][arm][key] for arm in ARMS for key in METRICS if key != "void_pixels"})
        fields.update(v2_peak_reserved_mib=r["v2_evidence"]["peak_reserved_mib"],
                      v2_ring_count=len(r["v2_evidence"]["rings"]),
                      v2_raw_proposal_near_black_pct=r["v2_evidence"]["raw_proposal_near_black_pct"],
                      cloud_timing_basis=r["cloud_time_basis"])
        wide.append(fields)
    with (out/table).open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(wide[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(wide)
    info = dict(status="measured", provenance=evidence, artifacts=dict(overview=plate, csv=table),
        protocol=dict(near_black="max(R,G,B) <= 16 DN; denominator = count of all ORIGINAL void pixels.",
            boundary_jump="Four-neighbour crossing edges: mean absolute per-channel difference, DN.",
            boundary_luma_gap_dn="Absolute difference of mean Rec.601 luma in native inner/outer 32px collars.",
            core="Valid footprint eroded by an 8-px square radius; valid_changed_pixels tests the FULL valid mask.",
            vram="Peak CUDA allocator in MiB (2^20 B), not total board usage. Reserved separately for v2; cloud unknown.",
            elapsed="v1/v2: uncached full scene per call incl. load, synthesis, native composite, unload. Cloud: Order 10 historical acquisition; see per-scene basis.",
            raw_proposal="Count max(B,G,R)<=16 across disjoint native proposal rings BEFORE Lab anchoring, exposure rescue and feathering."),
        caveats=["Outside-mask scenery is synthesized, not recovered; no hidden-scene ground truth.",
                 "Near-black ratio flags pixel brightness, not geometry or semantics; legitimate dark objects count.",
                 "These three photographs on the named GPU are not a universal quality, latency or VRAM guarantee."],
        scenes=rows)
    (out/"summary.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", type=Path, default=ROOT/".work/order28/native")
    p.add_argument("--v1-dir", type=Path, default=OLD/"kaggle-out/results/outpaints")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    build(args.native, args.out, args.v1_dir)
