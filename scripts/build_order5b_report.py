"""Build Order 5B figures from a completed, hash-checked T4 run, never estimates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "outputs/order5b-sdxl-eval-20261128"
FIXTURES = ROOT / ".work/order5b-kaggle-20261128/upload/fixtures.zip"
G1 = ("brick_wall_003", "brick_wall_005", "dark_wooden_planks", "fine_grained_wood")
G3 = ("ges-ges-18-railstation-1-3afa9293", "ges-apap-01-garden-b6f9916a", "rew-rew-wall-de776f7d")
LABEL = {"feather": "Feather", "poisson": "Poisson", "optimal_seam": "Optimal Seam",
         "old_sd15": "Order 3 · SD1.5", "sd15_cfg_fixed": "SD1.5 · CFG 7.5", "sdxl_inpaint_25": "SDXL · 25 steps",
         "sdxl_inpaint_lcm8": "SDXL · LCM8", "gpt26": "Cloud GPT-2.6", "reference": "Reference"}
ARMS = ("sd15_cfg_fixed", "sdxl_inpaint_25", "sdxl_inpaint_lcm8")
ALL = tuple(m for m in LABEL if m != "reference")
METRICS = ("lpips", "ssim", "psnr", "mae", "elapsed_s", "peak_vram_mb")
BG, PAPER, INK, MUTED, ACCENT = "#eff4f6", "#ffffff", "#142b3b", "#425e70", "#006a66"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def val(x):
    return float(x) if x not in (None, "") else None


def fmt(v, dp):
    return "N/A" if val(v) is None else f"{float(v):.{dp}f}"


def photo(src, mode="RGB"):
    if isinstance(src, bytes):
        src = io.BytesIO(src)
    with Image.open(src) as im:
        return im.convert(mode)


def verified(out, archive):
    artifacts = out / "kaggle-out"
    results = artifacts / "results"
    remote_hashes = json.loads((artifacts / "result-sha256.json").read_bytes())
    check(remote_hashes.keys() == {p.relative_to(artifacts).as_posix() for p in results.rglob("*") if p.is_file()},
          "downloaded result set differs from the worker manifest")
    for name, expected in remote_hashes.items():
        check(digest((artifacts / name).read_bytes()) == expected, "download checksum mismatch: " + name)
    summary = json.loads((results / "summary.json").read_bytes())
    check(summary["status"] == "complete" and "T4" in summary["device"] and
          summary["models_receive_reference"] is False and summary["generated"] == 21 and
          summary["rows"] == 47 and summary["group1_rows"] == 32 and
          set(summary["completed_arms"]) == set(ARMS) and summary["max_new_protected_changes"] == 0, "incomplete run")
    raw_csv = (results / "master_sdxl_comparison.csv").read_bytes()
    check(digest(raw_csv) == summary["csv_sha256"], "CSV digest mismatch")
    raw_manifest = archive.read("manifest.json")
    check(digest(raw_manifest) == summary["manifest_sha256"], "fixture manifest mismatch")
    cases = {c["id"]: c for c in json.loads(raw_manifest)["cases"]}
    check(set(cases) == set(G1 + G3), "wrong case set")
    rows = {}
    for r in csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig"))):
        cid, m = r["case_id"], r["method"]
        g = int(r["group"])
        check(g == cases[cid]["group"], cid)
        key = cid, m
        check(key not in rows and r["image_path"] == f"images/{cid}/{m}.png", f"duplicate or invalid image path: {key}")
        image = (results / r["image_path"]).read_bytes()
        check(digest(image) == r["png_sha256"], f"output hash mismatch: {key}")
        arr = np.asarray(photo(image))
        check(tuple(cases[cid]["canvas_wh"]) == arr.shape[1::-1], f"invalid dimensions: {key}")
        for role, files in (("inputs", ("base", "hard", "soft")), ("eval", ("reference", "score_mask") if g == 1 else ())):
            for file in files:
                p = f"{role}/{cid}/{file}.png"
                check(digest(archive.read(p)) == cases[cid]["sha256"][p], "bad fixture: " + p)
        if g == 1:
            p = f"eval/{cid}/score_mask.png"
            check(int(r["score_pixels"]) == cases[cid]["score_pixels"] and json.loads(r["eval_xyxy"]) == cases[cid]["eval_bbox"], "wrong metric support")
            for n in ("score_mask", "reference"):
                check(digest((results / "evaluation-only" / cid / (n + ".png")).read_bytes()) == cases[cid]["sha256"][f"eval/{cid}/{n}.png"], "evaluation truth mismatch")
        for metric in METRICS:
            v = val(r[metric])
            if metric == "peak_vram_mb":
                check((v is None) == (m not in ARMS + ("old_sd15",)), f"unexpected memory telemetry: {key}")
            elif metric != "elapsed_s":
                check((v is None) == (g == 3), f"score availability: {key} {metric}")
            else:
                check(v is not None and v > 0, f"missing duration: {key}")
            check(v is None or math.isfinite(v), f"nonfinite score: {key} {metric}")
        if m not in ARMS:
            p = f"inputs/{cid}/base.png" if m == "optimal_seam" else f"eval/{cid}/{m}.png"
            check(digest(image) == cases[cid]["sha256"][p], "historical comparator mismatch")
        base = np.asarray(photo(archive.read(f"inputs/{cid}/base.png")))
        protected = np.logical_or.reduce([np.asarray(photo(archive.read(f"inputs/{cid}/{n}.png"), "L")) == 0 for n in ("soft", "hard")])
        changed = np.count_nonzero(np.any(arr != base, axis=2) & protected)
        check(changed == int(r["protected_changed_pixels"]), f"protection count: {key}")
        if m not in ("feather", "poisson"):
            check(changed == 0, f"changed protected pixels: {key}")
        rows[key] = r
    expected = {(c, m) for c in G1 for m in ALL} | {(c, m) for c in G3 for m in ("optimal_seam", *ARMS, "gpt26")}
    check(rows.keys() == expected, "incomplete case x method matrix")
    for m in ALL:
        for k in METRICS:
            values = [val(rows[c, m][k]) for c in G1]
            got = summary["group1_means"][m][k]
            check((got is None and all(v is None for v in values)) or
                  (all(v is not None for v in values) and got is not None and math.isclose(statistics.mean(values), got, rel_tol=1e-7)),
                  f"mean mismatch: {m} {k}")
    return results, cases, summary, rows


def font(size, bold=False):
    names = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / ("segoeuib.ttf" if bold else "segoeui.ttf"),
             Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")]
    return ImageFont.truetype(str(next(f for f in names if f.is_file())), size)


def sheet(group, results, cases, rows, archive, save):
    is_g1 = group == 1
    ids = G1 if is_g1 else G3
    methods = ("poisson", "optimal_seam", "old_sd15", "sdxl_inpaint_25", "sdxl_inpaint_lcm8", "gpt26", "reference") if is_g1 else ("optimal_seam", "sdxl_inpaint_25", "gpt26")
    card, margin, gap, head, body = (450 if is_g1 else 580), 42, 12, 155, (586 if is_g1 else 675)
    W = margin * 2 + (card + gap) * len(methods) - gap
    H = head + len(ids) * body + 75
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    fonts = {(s, b): font(s, b) for s, b in [(17, False), (19, False), (20, False), (21, True), (24, True), (41, True)]}
    def t(x, y, s, size, color=INK, bold=False):
        d.text((int(x), int(y)), s, fill=color, font=fonts[size, bold])
    t(margin, 14, "XIYUAN RESEARCH     /     ORDER 05B", 21, ACCENT, True)
    t(margin, 43, "Hard seams   /   Four frozen texture cases" if is_g1 else "Field photographs   /   Three locked scene windows", 41, bold=True)
    t(margin, 110, "Full canvas + matched detail crop. Scores use the frozen seam mask, not the display crop." if is_g1 else
      "Order 2 native windows. Outline = the same locked detail in every column. No ground truth or full-reference scores.", 20, MUTED)
    for i, cid in enumerate(ids):
        top = head + i * body
        t(margin, top, f"{i+1:02d}   /   {cid}", 24, bold=True)
        cw, ch = cases[cid]["canvas_wh"]
        if is_g1:
            hard = np.asarray(photo(archive.read(f"inputs/{cid}/hard.png"), "L"))
            yy, xx = np.nonzero(hard)
            cx, cy = round(np.median(xx)), round(np.median(yy))
            x, y = min(max(cx-114, 0), cw-228), min(max(cy-67, 0), ch-134)
            box = x, y, x + 228, y + 134
        else:
            box = cases[cid]["zoom_xyxy"]
        for j, m in enumerate(methods):
            left, y0 = margin + j*(card+gap), top + 38
            d.rounded_rectangle((left, y0, left+card, top+body-13), radius=8, fill=PAPER)
            t(left+10, y0+7, LABEL[m], 21, ACCENT if m in ARMS else INK, True)
            src = results / (f"evaluation-only/{cid}/reference.png" if m == "reference" else rows[cid, m]["image_path"])
            pic = photo(src)
            def draw_picture(p, ystart, h):
                scale = min((card-20)/p.width, h/p.height)
                wh = (round(p.width*scale), round(p.height*scale))
                view = p.resize(wh, Image.Resampling.LANCZOS)
                x0, y1 = left+(card-view.width)//2, ystart+(h-view.height)//2
                im.paste(view, (x0, y1))
                return x0, y1, wh[0]/p.width, wh[1]/p.height
            full_h, detail_h = (174, 237) if is_g1 else (233, 287)
            x0, y1, sx, sy = draw_picture(pic, y0+43, full_h)
            a, b, x2, y2 = box
            d.rectangle((x0+int(a*sx), y1+int(b*sy), x0+int(x2*sx)-1, y1+int(y2*sy)-1), outline="#03b298", width=2)
            draw_picture(pic.crop(box), y0+full_h+52, detail_h)
            label_y = y0 + full_h + detail_h + 59
            if m == "reference":
                t(left+11, label_y, "Evaluation only; never passed to a model.", 17, MUTED)
            else:
                r = rows[cid, m]
                if is_g1:
                    t(left+11, label_y, f"LPIPS {fmt(r['lpips'], 3)}    SSIM {fmt(r['ssim'], 3)}    MAE {fmt(r['mae'], 2)}", 19)
                    label_y += 25
                t(left+11, label_y, f"{fmt(r['elapsed_s'], 2)} s     /     peak {fmt(r['peak_vram_mb'], 0)} MiB" if r["peak_vram_mb"] else
                  f"{fmt(r['elapsed_s'], 2)} s     /     peak N/A", 17, MUTED)
    t(margin, H-47, "Times: CPU fusion / cloud request / synchronized local T4 inference. Peak = CUDA allocations only. N/A = not measured.", 19, MUTED)
    im.save(save, dpi=(300, 300))


def chart(rows, summary, save):
    try:
        import matplotlib
    except ModuleNotFoundError:
        sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
        import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
        fig.subplots_adjust(left=.16, right=.975, bottom=.19, top=.79, wspace=.18)
        y = np.arange(len(ALL))
        fig.text(.055, .935, "XIYUAN  /  ORDER 05B", color=ACCENT, fontweight="bold")
        fig.text(.055, .867, "Hard-seam quality and inference memory", fontsize=22, fontweight="bold", color=INK)
        sums = summary["group1_means"]
        pal = [("#27867e" if m in ARMS else "#7792a5") for m in ALL]
        ax.barh(y, [sums[m]["lpips"] for m in ALL], color=pal, height=.60)
        ax.set_yticks(y, labels=[LABEL[m] for m in ALL])
        ax.set_title("Masked LPIPS  ↓  (four-case mean)", loc="left", fontsize=11, fontweight="bold", color=INK)
        for i, m in enumerate(ALL):
            values = [val(rows[c, m]["lpips"]) for c in G1]
            ax.scatter(values, [i-.15,i-.05,i+.05,i+.15], marker="o", s=13, color="#213a4b", alpha=.8, zorder=4)
        max_score = max(val(rows[c, m]["lpips"]) for m in ALL for c in G1)
        ax.set_xlim(0, max_score * 1.18)
        for i, m in enumerate(ALL):
            ax.text(max_score * 1.035, i, f"{sums[m]['lpips']:.4f}", va="center", fontsize=9, color=INK)
        bx.set_title("Peak allocated GPU memory (MiB)", loc="left", fontsize=11, fontweight="bold", color=INK)
        bx.set_yticks(y, labels=[""] * len(y))
        peaks = [val(rows[c, m]["peak_vram_mb"]) or 0 for c in G1 for m in ALL]
        limit = max(8192., max(peaks)) * 1.16
        bx.set_xlim(0, limit)
        for i, m in enumerate(ALL):
            peak = sums[m]["peak_vram_mb"]
            if peak is not None:
                bx.barh(i, peak, color=pal[i], height=.6)
                bx.text(peak + limit*.012, i, f"{peak:,.0f}", va="center", color=INK, fontsize=9)
            else:
                bx.text(limit*.012, i, "N/A", va="center", color=MUTED, fontsize=9)
        bx.axvline(8192, color="#ae4139", lw=1.2, linestyle="--")
        bx.text(8192, -.88, "8 GiB", va="bottom", ha="center", fontsize=9, color="#ae4139")
        for axis in (ax, bx):
            axis.set_axisbelow(True)
            axis.grid(axis="x", color="#e2e9eb", lw=.7)
            axis.set_ylim(len(ALL)-.45, -1.05)
            axis.xaxis.set_major_locator(MaxNLocator(6))
            axis.tick_params(length=0, pad=6, colors=MUTED)
            for spine in axis.spines.values():
                spine.set_visible(False)
        fig.text(.055, .09, "Bars: Group 1 four-case means. Dots: per-case LPIPS. All scores recomputed on the same Kaggle T4.", fontsize=9, color=MUTED)
        fig.text(.055, .055, "N/A: no GPU measurement for archived CPU methods or remote service. Memory excludes reservations and driver.", fontsize=9, color=MUTED)
        fig.savefig(save, dpi=300, facecolor="white")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT)
    ap.add_argument("--fixtures", type=Path, default=FIXTURES)
    args = ap.parse_args()
    with zipfile.ZipFile(args.fixtures) as archive:
        results, cases, summary, rows = verified(args.out, archive)
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            stage = Path(scratch)
            (stage / "figures").mkdir()
            (stage / "charts").mkdir()
            sheet(1, results, cases, rows, archive, stage / "figures/group1_sdxl_vs_all.png")
            sheet(3, results, cases, rows, archive, stage / "figures/real3_sdxl_overview.png")
            chart(rows, summary, stage / "charts/chart_local_upgrade_lpips.png")
            for name in ("summary.json", "master_sdxl_comparison.csv"):
                shutil.copyfile(results / name, stage / name)
            for p in stage.rglob("*"):
                if p.is_file():
                    target = args.out / p.relative_to(stage)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    p.replace(target)
    print("Validated 21 generations / 47 rows; exported three figures, CSV and summary.")


if __name__ == "__main__":
    main()
