"""Offline, case-paired analysis of the Order 8 T4 export (no model/API calls).

Usage: python scripts/analyze_order8_mega.py [--out OUTPUT_ROOT]
Never pool pixels as observations or use historical LPIPS values to fill holes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "outputs/order8-mega-benchmark-20261128"
A = ("brick_wall_003", "brick_wall_005", "dark_wooden_planks", "fine_grained_wood")
B = ("brick_wall_003_local_light", "brick_wall_005_local_light", "dark_wooden_planks_local_11",
     "fine_grained_wood_local_light")
C = ("grass_hard", "gravel_hard", "coffee_hard", "brick03_lit_hard")
REAL = ("rew-anap-intersection-88514d1e", "ges-ges-18-railstation-1-3afa9293",
        "rew-apap-railtracks-76259972", "ges-apap-01-garden-b6f9916a", "rew-rew-wall-de776f7d",
        "openpano-example-data-cmu0-ca577bf1", "rew-fcase-guardbar-e6936384",
        "ges-ges-22-wandaindoor-1-e6cdae8f")
SUBSETS = {"hard_8": A + C, "lighting_4": B, "all_12": A + B + C}
GROUP = {cid: g for g, cases in zip("ABC", (A, B, C)) for cid in cases}
METHODS = ("feather", "poisson", "optimal_seam", "sd15", "sdxl25", "gpt26")
REAL_METHODS = ("feather", "apap", "sdxl25", "gpt26")
LABEL = dict(zip(METHODS, ("Feather", "Poisson", "Optimal Seam", "SD1.5-CFG", "SDXL-25", "GPT-2.6")))
LABEL["apap"] = "APAP + obstacle-aware seam"
QUALITY = {"lpips": -1, "ssim": 1, "psnr": 1, "mae": -1}
TELEMETRY = ("eval_elapsed_s", "eval_peak_vram_mib")
BOOT, SEED = 10_000, 2026


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector(values):
    v = np.asarray(values, dtype=np.float64)
    need(v.ndim == 1 and len(v) > 0 and np.isfinite(v).all(), "finite nonempty case vector required")
    return v


def bootstrap_summary(values, indices):
    """Percentile CI for the unweighted case mean; use identical draws across methods."""
    v = vector(values)
    need(len(v) >= 2 and indices.ndim == 2 and indices.shape[1] == len(v), "wrong bootstrap shape")
    lo, hi = np.quantile(v[indices].mean(axis=1), [.025, .975])
    return {"n": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
            "ci_low": float(lo), "ci_high": float(hi)}


def paired(a, b, direction=-1):
    """Two-sided exact signed-rank test (Wilcox zeros, tied midranks, inclusive tails)."""
    a, b = vector(a), vector(b)
    need(a.shape == b.shape and direction in (-1, 1), "unmatched pairs or undefined direction")
    # Avoid splitting numerically identical differences by floating point subtraction.
    gains = np.round((a - b) * direction, 12)
    nonzero = gains[gains != 0]
    n = len(nonzero)
    need(n <= 12, "exact implementation bounded to Order 8 sample size")
    ranks2 = np.rint(2 * rankdata(np.abs(nonzero), method="average")).astype(int)
    pos = int(ranks2[nonzero > 0].sum())
    other = int(ranks2.sum()) - pos
    # Enumerate the null distribution for the *observed* tied ranks, not a no-tie table.
    mass = np.array([1], dtype=np.int64)
    for r in ranks2:
        mass = np.pad(mass, (0, r)) + np.pad(mass, (r, 0))
    p = min(1., 2 * int(mass[:min(pos, other) + 1].sum()) / 2**n)
    return dict(n_cases=len(gains), n_nonzero=n, wins=int((gains > 0).sum()), ties=len(gains)-n,
                losses=int((gains < 0).sum()), statistic=min(pos, other)/2, p_raw=p,
                mean_gain=float(gains.mean()), median_gain=float(np.median(gains)))


def holm(pvalues):
    """Step-down FWER adjustment in input order."""
    p = vector(pvalues)
    need(np.all((p >= 0) & (p <= 1)), "invalid p value")
    order = np.argsort(p, kind="stable")
    out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def index_rows(rows):
    ix = {}
    for row in rows:
        cid, m = row["case_id"], row["method"]
        need(cid in GROUP and row["group"] == GROUP[cid] and m in METHODS, f"wrong case/group/method: {cid}/{m}")
        need((cid,m) not in ix, f"duplicate: {cid}/{m}")
        for k in (*QUALITY, *TELEMETRY):
            need(math.isfinite(float(row[k])), f"nonfinite {k}: {cid}/{m}")
        need(all(float(row[k]) > 0 for k in TELEMETRY), "missing synchronized GPU telemetry")
        ix[cid,m] = row
    need(set(ix) == set(itertools.product(GROUP, METHODS)), "incomplete 12 x 6 design")
    return ix


def analyze(rows):
    ix = index_rows(rows)
    result = {}
    tests = []
    for subset, cases in SUBSETS.items():
        indices = np.random.default_rng(SEED).integers(len(cases), size=(BOOT, len(cases)))
        summaries = {}
        columns = {}
        for m in METHODS:
            summaries[m] = {}
            for k in (*QUALITY, *TELEMETRY):
                values = columns[m,k] = vector([ix[c,m][k] for c in cases])
                summaries[m][k] = bootstrap_summary(values, indices)
            for k in ("generation_elapsed_s", "generation_peak_vram_mib"):
                original = [ix[c,m].get(k) for c in cases]
                if all(v is not None and v not in ("", "not_observable", "unrecorded") for v in original):
                    summaries[m][k] = bootstrap_summary(original, indices)
                else:
                    summaries[m][k] = {"status": "not observed for every case; no imputation"}
        result[subset] = summaries
        for k, direction in QUALITY.items():
            family = []
            for ref, m in itertools.combinations(METHODS, 2):
                a, b = columns[m,k], columns[ref,k]
                effect = bootstrap_summary((a - b) * direction, indices)
                family.append(dict(subset=subset, metric=k, method=m, comparator=ref,
                                   **paired(a, b, direction), gain_ci_low=effect["ci_low"],
                                   gain_ci_high=effect["ci_high"]))
            for row, adjusted in zip(family, holm([r["p_raw"] for r in family])):
                row["p_holm"] = float(adjusted)
            tests.extend(family)
    return result, tests


def png_array(path, mode="RGB"):
    with Image.open(path) as im:
        need(im.format == "PNG", f"not a PNG: {path.name}")
        return np.asarray(im.convert(mode))


def write_rows(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def fixture_manifest(fx):
    manifest = json.loads((fx / "manifest.json").read_bytes())
    cases = {c["id"]: c for c in manifest["cases"]}
    need(len(manifest["cases"]) == 20 and set(cases) == set(GROUP) | set(REAL), "wrong fixture manifest")
    return cases


def load_verified(out):
    fx, remote = out / "fixtures", out / "kaggle-out/results"
    run = json.loads((remote / "run.json").read_bytes())
    kernel = json.loads((out / "kaggle-kernel.json").read_bytes())
    need(run["status"].lower() == "complete" and run["stage"] == "full" and run["rows"] == 72
         and "T4" in run["device"] and run["device_index"] == 0, "no completed single-T4 run")
    need(kernel["status"] == "COMPLETE" and kernel["private"] is True
         and kernel["manifest_sha256"] == run["manifest_sha256"] and kernel["csv_sha256"] == run["csv_sha256"],
         "no matching private Kaggle completion receipt")
    sealed = out / "kaggle-sealed.json"
    need(sha(sealed) == run["manifest_sha256"], "sealed GPU input manifest mismatch")
    need(sha(fx / "manifest.json") == run["fixture_manifest_sha256"], "local fixture manifest mismatch")
    weights = run["lpips_model"]
    need(weights["alexnet_sha256"].startswith("7be5be79") and
         weights["calibration_sha256"] == "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
         "unexpected LPIPS backbone or learned calibration")
    p = remote / "mega_metrics_12truth.csv"
    need(sha(p) == run["csv_sha256"], "remote metrics checksum")
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ix, cases = index_rows(rows), fixture_manifest(fx)
    locked_changes, references = 0, set()
    for cid in GROUP:
        d = fx / "eval" / cid
        mask, ref = d / "score_mask.png", d / "reference.png"
        pixels = png_array(mask, "L") != 0
        count = int(pixels.sum())
        mask_sha, ref_sha = sha(mask), sha(ref)
        references.add(ref_sha)
        base = png_array(fx / "inputs" / cid / "base.png")
        truth = png_array(ref)
        protected = (png_array(fx / "inputs" / cid / "hard.png", "L") == 0) | (png_array(fx / "inputs" / cid / "soft.png", "L") == 0)
        need(count > 0 and count == cases[cid]["score_pixels"] and not np.any(protected & pixels),
             f"wrong fixture scoring support: {cid}")
        for m in METHODS:
            r = ix[cid,m]
            candidate = d / (m + ".png")
            image_hash = sha(candidate)
            need(image_hash == r["png_sha256"] and image_hash != ref_sha, f"candidate checksum: {cid}/{m}")
            need(r["eval_sha256"] == mask_sha and r["reference_sha256"] == ref_sha
                 and int(r["score_pixels"]) == count, f"inconsistent frozen evaluation: {cid}/{m}")
            im = png_array(candidate)
            need(im.shape == base.shape == truth.shape, f"native-size mismatch: {cid}/{m}")
            # Independent byte-domain QA, never a replacement for an exported GPU score.
            delta = im[pixels].astype(np.float64) - truth[pixels]
            need(np.isclose(np.abs(delta).mean(), float(r["mae"]), atol=1e-7, rtol=0)
                 and np.isclose(10*np.log10(255**2/np.square(delta).mean()), float(r["psnr"]), atol=1e-7, rtol=0),
                 f"masked pixel scores disagree with candidate/reference: {cid}/{m}")
            if m in ("sd15", "sdxl25", "gpt26"):
                diff = im != base
                locked_changes += int(np.count_nonzero(np.any(diff, axis=-1) & protected))
                need(diff.any() and r["protection_applicable"] == "True" and int(r["protected_changed_pixels"]) == 0,
                     f"empty or unlocked repair: {cid}/{m}")
            if m in ("sd15", "sdxl25"):
                need(0 < float(r["generation_peak_vram_mib"]) < 8192, f"8 GiB inference budget exceeded: {cid}/{m}")
    need(locked_changes == 0, "protected pixels changed in truth-set repairs")
    need(len(references) == 12, "duplicate independent reference image")
    return rows, run


def real_table(fx):
    cases = fixture_manifest(fx)
    rows = []
    for cid in REAL:
        c = cases[cid]
        need(c["apap_mode"] == "apap" and c["folded_cells"] == 0, f"APAP fallback/fold: {cid}")
        d = fx / "inputs" / cid
        inputs = {role: sha(d / (role + ".png")) for role in ("base","hard","soft")}
        need(all(c["sha256"][f"inputs/{cid}/{role}.png"] == h for role,h in inputs.items()),
             f"real input changed since freeze: {cid}")
        base = png_array(d / "base.png")
        guard = (png_array(d / "hard.png", "L") == 0) | (png_array(d / "soft.png", "L") == 0)
        need(guard.any() and not guard.all(), f"invalid protection mask: {cid}")
        row = dict(case_id=cid, group="Real", has_reference=False,
                   repair_base_sha256=sha(d / "base.png"), width_px=base.shape[1], height_px=base.shape[0])
        for m in REAL_METHODS:
            path = fx / "eval" / cid / (m + ".png")
            candidate = png_array(path)
            need(candidate.shape == base.shape, f"different real grids: {cid}/{m}")
            row[m+"_image"] = path.relative_to(fx.parent).as_posix()
            row[m+"_sha256"] = sha(path)
            rel = path.relative_to(fx).as_posix()
            if rel in c["sha256"]:
                expected = c["sha256"][rel]
                elapsed = c["elapsed_s"][m]
                peak = c.get("peak_vram_mb", {}).get(m)
            elif m == "gpt26":
                receipt = json.loads((fx.parent / "cloud" / cid / "result.json").read_bytes())
                need(receipt["input_sha256"] == inputs and receipt["reference_sent"] is False,
                     f"real cloud generation inputs mismatch: {cid}")
                expected, elapsed, peak = receipt["repair_sha256"], receipt["elapsed_s"], None
            else:
                need(m == "sdxl25", f"missing frozen baseline: {cid}/{m}")
                receipt = json.loads((fx.parent / "kaggle-out/results/images" / cid / "sdxl25.json").read_bytes())
                need(receipt["input_sha256"] == inputs and receipt["protected_changed_pixels"] == 0,
                     f"real diffusion generation inputs mismatch: {cid}")
                expected, elapsed, peak = receipt["sha256"], receipt["elapsed_s"], receipt["peak_vram_mib"]
            need(expected == row[m+"_sha256"] and elapsed > 0, f"real output mismatch: {cid}/{m}")
            row[m+"_elapsed_s"] = elapsed
            if m == "sdxl25":
                need(0 < peak < 8192, f"8 GiB inference budget exceeded: {cid}")
                row["sdxl25_peak_vram_mib"] = peak
            if m in ("sdxl25", "gpt26"):
                changed = np.any(candidate != base, axis=-1)
                outside = int(np.count_nonzero(changed & guard))
                need(outside == 0 and changed.any(), f"protection or no-op: {cid}/{m}")
                row[m+"_protected_changed_px"] = outside
                row[m+"_edited_px"] = int(changed.sum())
        if cid == REAL[0]:
            need(np.array_equal(base, png_array(fx / "eval" / cid / "apap.png")), "intersection requires Order 5A APAP base")
        row["repair_base"] = c["repair_base"]
        row["apap_mode"] = c["apap_mode"]
        row["native_A_window_xywh"] = json.dumps(c["native_A_window_xywh"])
        row["focus_note"] = c.get("focus_note","original subject window")
        rows.append(row)
    return rows


def main(out, real_only=False):
    # The real panel is independent of full-reference GPU scoring.
    if __package__:
        from .order8_figures import plots, overview
    else:
        from order8_figures import plots, overview
    fx = out / "fixtures"
    real = real_table(fx)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    overview(fx, REAL, REAL_METHODS, LABEL, figures / "real8_full_overview.png", real=True)
    write_rows(out / "mega_real_8.csv", real)
    if real_only:
        return
    rows, run = load_verified(out)
    summaries, tests = analyze(rows)
    overview(fx, C, METHODS, LABEL, figures / "groupC_4_overview.png", real=False)
    charts = out / "charts"
    charts.mkdir(exist_ok=True)
    plots(charts, index_rows(rows), SUBSETS, METHODS, LABEL, summaries, tests)
    write_rows(out / "statistical_tests.csv", tests)
    shutil.copyfile(out / "kaggle-out/results/mega_metrics_12truth.csv", out / "mega_metrics_12truth.csv")
    files = ["mega_real_8.csv", "statistical_tests.csv", "mega_metrics_12truth.csv",
             "figures/groupC_4_overview.png", "figures/real8_full_overview.png",
             "charts/chart_mega_lpips_ci.png", "charts/chart_winrate_heatmap.png"]
    summary = dict(status="complete", device=run["device"], truth_rows=len(rows), real_rows=len(real),
                   protected_changed_repair_pixels=0, groups=SUBSETS, methods=METHODS, summaries=summaries,
                   coverage=dict(truth_cases=12, truth_cells=72, real_cases=8, real_cells=32,
                                 locked_truth_repairs=36, locked_real_repairs=16,
                                 independent_reference_images=12, inference_reference_inputs=0),
                   bootstrap=dict(draws=BOOT, seed=SEED, unit="case", interval="95% percentile, unweighted case means",
                                  standard_deviation="sample (ddof=1)", paired_resamples=True),
                   statistical_tests=dict(primary_endpoint="lpips", test="paired two-sided exact sign enumeration; midranks, omit zero differences; all ties p=1",
                                          differences="rounded to 12 decimals; positive gain favours method",
                                          adjustment="Holm over 15 pairs per subset and metric; other endpoints exploratory",
                                          win_rate="wins / n (ties retained in denominator)"),
                   interpretation="These are case-level summaries, not population-level proof. Some cases share source materials across/within strata. B has only four pairs; its smallest attainable two-sided exact p is 0.125 without zeros.",
                   real_protocol="No independent real-scene reference. No LPIPS/PSNR rankings for field photographs.",
                   spatial_metrics="LPIPS and SSIM maps are computed on the full native canvas with surrounding context; only frozen mask centers contribute to the mean. PSNR and MAE use only masked RGB samples, no resizing.",
                   timings="eval_* measures the common single-T4 scorer. generation_* measures the original CPU blend, warm T4 diffusion, or provider request, not comparable hardware timing. Provider VRAM is unobservable.",
                   sha256={name: sha(out / name) for name in files}, gpu_run=run)
    # Full oriented matrix, including ties in the denominator. The test CSV stores
    # only one direction of each pair to avoid duplicate hypothesis tests.
    summary["lpips_win_tie_loss"] = {}
    for subset, cases in SUBSETS.items():
        n = len(cases)
        matrix = {m: {m: [0, n, 0]} for m in METHODS}
        for t in tests:
            if t["subset"] == subset and t["metric"] == "lpips":
                a,b = t["method"],t["comparator"]
                w,tie,l = t["wins"],t["ties"],t["losses"]
                matrix[a][b],matrix[b][a] = [w,tie,l],[l,tie,w]
        summary["lpips_win_tie_loss"][subset] = matrix
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(out / "summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT)
    ap.add_argument("--real-only", action="store_true", help="validate real coverage and create only its table and montage")
    args = ap.parse_args()
    main(args.out, args.real_only)
