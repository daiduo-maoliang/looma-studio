"""Reproduce the ten fixed Smart Auto-Pro comparisons (CPU, offline inference).

Set PYTHONPATH to the checkout root; run with --fetch once to populate the
SHA256-verified cache of upstream originals. All selection/labels live in
order29_pairs, not in the engine. No source EXIF or local absolute paths saved.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np

from order20.geometry import line_bend, project
from order29_pairs import CASES, ROOT, SEED, materialize
from xiyuan_mvp.config import load_config
from xiyuan_mvp.errors import RegistrationError
from xiyuan_mvp.pipeline import StitchPipeline
from xiyuan_mvp.smart_auto_pro import diagnose_and_stitch_auto_pro, audit_stitch


OUT = ROOT/"outputs/order29-smart-auto-pro-20261129"
ADVANCED = ("extreme_matching", "auto_lens_undistort", "apap", "layered_parallax",
            "hdr_color_harmony", "dynamic_ghost_cleaner", "fast_hierarchical_seam",
            "tiled_multiband", "detail_enhance_warped", "cloud_seam_repair")


def evaluate_decisions(enabled, expected):
    """Multi-label score on primary pain-point *families*, APAP OR layers for parallax."""
    predicted = {"parallax" if d in ("apap","layered_parallax") else d for d in enabled}
    expected = set(expected)
    t, f, n = map(len, (predicted & expected, predicted-expected, expected-predicted))
    return {"expected_families":sorted(expected),"predicted_families":sorted(predicted),
            "tp":t,"fp":f,"fn":n,"precision":t/(t+f) if t+f else None,
            "recall":t/(t+n) if t+n else None, "exact":predicted == expected}


def quality_probes(result, truth):
    """Independent of router evidence. No masks/coordinates from here enter any fit."""
    reg = result.registration
    m = reg.metrics
    out = {"inliers":m.get("inliers"), "overlap_ratio":m["overlap_ratio"],
           "warp_mode":m["warp_mode_applied"],"canvas_wh":list(result.final_image.shape[1::-1])}
    if truth.get("k"):
        lens = m.get("radial_distortion", {})
        stats = line_bend(truth["clean"],truth["k"],lens.get("k1",0.),lens.get("k2",0.))
        out["lens_reference_line_rms_px"] = stats["line_rms_after_px"]
        out["lens_reference_lines"] = stats["line_segments"]
        out["k1_a"] = lens.get("k1",0.)
    elif "H" in truth and not m.get("radial_distortion", {}).get("accepted"):
        h,w = reg.image_b.shape[:2]
        pts = np.stack(np.meshgrid(np.linspace(0,w-1,24), np.linspace(0,h-1,18)),axis=-1).reshape(-1,2)
        target = project(pts,truth["H"])
        ids = np.all((target >= 1) & (target < np.array(reg.image_a.shape[1::-1])-1),axis=1)
        model = reg.apap_model
        pred = model.project_b_to_a(pts[ids]) if model is not None else project(pts[ids],reg.homography_b_to_a)
        out["common_grid_rmse_px"] = float(np.sqrt(np.mean(np.sum((target[ids]-pred)**2,axis=1))))
    if "strip" in truth and not m.get("radial_distortion",{}).get("accepted"):
        # Exposure & color drift, not absolute tone: compare median CIE Lab
        # residuals vs the clean photo on exclusive A and B observed strips.
        strip = truth["strip"]
        size = (reg.canvas_a.shape[1],reg.canvas_a.shape[0])
        ref = cv2.warpPerspective(strip,reg.canvas_transform,size)
        source_valid = cv2.warpPerspective(np.full(strip.shape[:2],255,np.uint8),reg.canvas_transform,size)>254
        def lab(img):
            return cv2.cvtColor(img.astype("f")/255.,cv2.COLOR_BGR2LAB)
        diff = lab(result.final_image)-lab(ref)
        a,b = reg.mask_a!=0,reg.mask_b!=0
        masks = [cv2.erode(np.uint8(source_valid & a & ~b),np.ones((7,7),np.uint8)).astype(bool),
                 cv2.erode(np.uint8(source_valid & b & ~a),np.ones((7,7),np.uint8)).astype(bool)]
        if all(np.count_nonzero(v)>100 for v in masks):
            biases = [np.median(diff[v],axis=0) for v in masks]
            out["side_color_bias_gap_delta_e76"] = float(np.linalg.norm(biases[0]-biases[1]))
    return out


def _method(a,b,smart,truth):
    # Reset OpenCV RNG for parity. No spec, path, label, or ground truth passed.
    cv2.setRNGSeed(SEED)
    t = perf_counter()
    try:
        if smart:
            res = diagnose_and_stitch_auto_pro(a,b)
            result, audit = res.stitch_result, res.audit
        else:
            result = StitchPipeline(load_config()).run(a,b)
            stitch_seconds = perf_counter()-t
            audit = audit_stitch(result)
    except RegistrationError as exc:
        return {"success":False, "seconds":perf_counter()-t,"error":str(exc),
                "enabled_modules":[],"audit":None,"measurements":{}}, None
    seconds = perf_counter()-t
    return {"success":True, "seconds":seconds, "enabled_modules":res.plan.enabled_modules if smart else [],
            "decision_trace":res.decision_trace if smart else [],"audit":audit,
            "stage_seconds":res.timings if smart else {},
            "baseline_stitch_only_seconds":None if smart else stitch_seconds,
            "measurements":quality_probes(result,truth)}, result.final_image


def _dump(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n","utf-8")


def _preview(im,path):
    size = min(1., 900/max(im.shape[:2]))
    im = cv2.resize(im,None,fx=size,fy=size,interpolation=cv2.INTER_AREA) if size<1 else im
    ok,buf = cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok:
        raise RuntimeError("Failed to encode comparison")
    buf.tofile(path)


def _csv(rows,path):
    records = []
    for r in rows:
        for key in ("baseline","auto_pro"):
            v = r[key]
            audit = v["audit"] or {}
            decisions = evaluate_decisions(v["enabled_modules"],r["decisions"]["expected_families"])
            records.append(dict(case=r["id"],method=key,registered=v["success"],seconds=v["seconds"],
                                baseline_stitch_only_seconds=v.get("baseline_stitch_only_seconds"),
                                modules="|".join(v["enabled_modules"]),expected="|".join(decisions["expected_families"]),
                                **{k:decisions[k] for k in ("tp","fp","fn","precision","recall","exact")},
                                overall_score=audit.get("overall_score"), **audit.get("scores",{}),
                                **{k:x for k,x in v["measurements"].items() if not isinstance(x,list)},
                                same_as_baseline=r["pixel_identical"],error=v.get("error")))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,list(dict.fromkeys(k for r in records for k in r)))
        w.writeheader()
        w.writerows(records)


def run(fetch, out):
    from order29_plate import make_plates
    out.mkdir(parents=True, exist_ok=True)
    previews = out/"previews"
    previews.mkdir(exist_ok=True)
    rows = []
    for i,s in enumerate(CASES,1):
        a,b,source,truth = materialize(s,fetch)
        base,bim = _method(a,b,False,truth)
        auto,aim = _method(a,b,True,truth)
        same = None if bim is None or aim is None else bool(np.array_equal(bim,aim))
        row = {"id":s.name,"title":s.title,"source":source,"baseline":base,"auto_pro":auto,
               "pixel_identical":same, "decisions":evaluate_decisions(auto["enabled_modules"],s.expected)}
        for mode,im in (("baseline",bim),("auto_pro",aim)):
            if im is not None:
                p = previews/f"{s.name}_{mode}.jpg"
                _preview(im,p)
                row[mode]["preview"]=p.relative_to(out).as_posix()
                row[mode]["preview_sha256"] = sha256(p.read_bytes()).hexdigest()
                row[mode]["final_bgr_sha256"] = sha256(im.tobytes()).hexdigest()
        rows.append(row)
        print(f"{i:02d}/{len(CASES)} {s.name}   {base['success']} / {auto['success']}  {auto['enabled_modules']}",flush=True)
    totals = {k:sum(r["decisions"][k] for r in rows) for k in ("tp","fp","fn","exact")}
    totals.update(precision=totals["tp"]/max(1,totals["tp"]+totals["fp"]),
                  recall=totals["tp"]/max(1,totals["tp"]+totals["fn"]))
    files = [Path(__file__),ROOT/"scripts/order29_pairs.py",ROOT/"scripts/order29_plate.py",
             ROOT/"scripts/order20/geometry.py",ROOT/"scripts/order20/data.py",
             *[ROOT/"xiyuan_mvp"/name for name in ("smart_auto_pro.py","auto_pro_geometry.py",
               "_auto_pro_lens_guard.py","auto_pro_appearance.py","lens_undistort.py")]]
    report = {"schema_version":1,"title":"Order 29 · 零配置双图实测", "seed":SEED,
              "code_sha256_lf":{p.relative_to(ROOT).as_posix():sha256(p.read_text("utf-8").encode()).hexdigest() for p in files},
              "environment":{"python":platform.python_version(),"opencv":cv2.__version__,"numpy":np.__version__,
                             "opencv_threads":cv2.getNumThreads(),"opencl":cv2.ocl.useOpenCL()},
              "protocol":{
                  "inputs":"4 independent native exposure pairs at <=1000 px long side, 6 controlled pairs of real photographic textures. 2 Times Square controls use distinct source exposures, not independent locations.",
                  "timing":"Single wall-clock trial per arm on the same arrays, baseline first; includes six-axis final audit on BOTH arms, excludes decoding/fixture generation, previews and evaluator. Baseline stitch-only latency is separate; smart intrinsically includes audit. Hardware load and cache order matter.",
                  "health":"No-reference six-axis health score, not MOS, SSIM or truth. Null score is a failed run, not zero. Registration success denotes a returned accepted estimate, not independently certified real geometry.",
                  "labels":"Closed-set primary-task family labels fixed before fitting. APAP and layered are alternatives within parallax; any additional enabled family counts as FP even when useful. Missed registrations have no applied modules. No precision/recall denominator => null.",
                  "geometry":"Known planar camera: compare accepted warp against true B-to-A on a uniform 24x18 B lattice restricted to A overlap. Barrel: pooled straight-line bending relative to undistorted photo, native ideal pixels, same reference segments; no physical-camera truth on native pairs.",
                  "photometry":"For translated crops: compare median output-minus-clean-photo Lab vectors in disjoint A-only/B-only interiors; Euclidean difference (lower=more consistent). Independent of chosen seam; measures relative tone not absolute fidelity.",
                  "privacy":"Inference from BGR pixels only, no EXIF, filenames, fixtures, labels, manual masks or cloud. Thumbnails have no copied metadata. Input digests and paths are public project references."},
              "summary":totals,"cases":rows}
    _dump(out/"auto_pro_report.json",report)
    _csv(rows,out/"auto_pro_metrics.csv")
    make_plates(report,out)


def verify(out):
    """Verify evidence from disk without calling either stitcher or touching the network."""
    from PIL import Image
    report = json.loads((out/"auto_pro_report.json").read_text("utf8"))
    rows = report["cases"]
    if [r["id"] for r in rows] != [s.name for s in CASES]:
        raise ValueError("Missing, reordered or duplicated cases")
    for name, digest in report["code_sha256_lf"].items():
        if sha256((ROOT/name).read_text("utf8").encode()).hexdigest() != digest:
            raise ValueError(f"Source code changed after run: {name}")
    with (out/"auto_pro_metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        flat = list(csv.DictReader(f))
    if len(flat) != 2*len(CASES):
        raise ValueError("CSV row count differs")
    for i,(spec,r) in enumerate(zip(CASES,rows)):
        _,_,source,_ = materialize(spec,False)
        if source != r["source"]:
            raise ValueError(f"Source no longer reproduces the input pixels: {spec.name}")
        if r["decisions"] != evaluate_decisions(r["auto_pro"]["enabled_modules"],spec.expected):
            raise ValueError(f"Incorrect decisions: {spec.name}")
        applied = [d["module"] for d in r["auto_pro"].get("decision_trace",[])
                   if d["enabled"] and d["module"] in ADVANCED]
        if applied != r["auto_pro"]["enabled_modules"]:
            raise ValueError(f"Trace contradicts module list: {spec.name}")
        for j,mode in enumerate(("baseline","auto_pro")):
            method, tab = r[mode],flat[2*i+j]
            if (tab["case"],tab["method"],tab["registered"]) != (r["id"],mode,str(method["success"])):
                raise ValueError("JSON/CSV case or status disagreement")
            if not method["success"]:
                if tab["overall_score"] or "preview" in method:
                    raise ValueError("Failed runs cannot supply scores or a panorama")
                continue
            if (float(tab["overall_score"]) != method["audit"]["overall_score"]
                    or float(tab["seconds"]) != method["seconds"]
                    or sha256((out/method["preview"]).read_bytes()).hexdigest() != method["preview_sha256"]):
                raise ValueError("JSON/CSV or panorama digest disagreement")
    if any(report["summary"][k] != sum(r["decisions"][k] for r in rows) for k in ("tp","fp","fn","exact")):
        raise ValueError("Incorrect aggregated counts")
    for name in ("smart_auto_pro_overview.png","auto_pro_decision_matrix.png"):
        with Image.open(out/name) as im:
            im.verify()
    print(f"Verified {len(rows)} pairs / {len(flat)} rows, sources, scores, traces and previews.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch",action="store_true",help="Fetch missing SHA256-pinned project inputs before inference")
    p.add_argument("--verify",action="store_true",help="Offline evidence check; uses the verified source cache")
    p.add_argument("--output-dir",type=Path,default=OUT)
    args=p.parse_args()
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    if args.verify:
        verify(args.output_dir.resolve())
    else:
        run(args.fetch,args.output_dir.resolve())


if __name__ == "__main__":
    main()
