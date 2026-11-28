"""Order 20 real-photo radial/registration benchmark (CPU; no generative models).

From the checkout root with PYTHONPATH=.: python scripts/run_order20_lens_extreme.py --fetch
The first run fetches SHA256-pinned project inputs. Later runs need no network.
Outputs are not written until all prespecified cases have been evaluated.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
from scipy import __version__ as scipy_version
from xiyuan_mvp.extreme_matching import match_extreme_pair
from xiyuan_mvp.lens_undistort import (
    estimate_radial_distortion_pair, estimate_radial_distortion_single, undistort_image_radial,
)
from order20.data import CASES, OUT, ROOT, SEED, prepare, read
from order20.geometry import CONDITIONS, KS, Condition, grid, line_bend, radial, sample, views
from order20.metrics import Fit, overlap_scores, sift, truth_eval
from order20.plates import extreme_plate, lens_plate, match_panel, panorama


def controlled(scene: str, photo: np.ndarray, k: float) -> tuple[dict,list]:
    a,b,H,clean,M=views(photo,Condition("control"),k,SEED)
    e=estimate_radial_distortion_pair(a,b)
    single=estimate_radial_distortion_single(a)
    def rectify(x: np.ndarray) -> np.ndarray:
        return undistort_image_radial(x,e.k1,e.k2,keep_fov=None)
    ua,ub=rectify(a),rectify(b)
    masks=[np.uint8(rectify(np.full(im.shape[:2],255,"B"))>254)*255 for im in (a,b)]
    before,after=sift(a,b),sift(ua,ub,*masks)
    scores,detail=overlap_scores(a,b,H,k,((before,0.,0.),(after,e.k1,e.k2)))
    row=dict(scene=scene, true_k1=k,true_k2=0., estimate=asdict(e),single=asdict(single),
             abs_error_k1=abs(k-e.k1), H_true_B_to_A=H.tolist(), A_to_resized_photo=M.tolist(),
             view_wh=[a.shape[1],a.shape[0]], **line_bend(clean,k,e.k1,e.k2))
    row["baseline"]={**before.summary(),**scores[0]}
    row["auto"]={**after.summary(),**scores[1]}
    if k == 0. and scene == CASES[0][0]:
        check = match_extreme_pair(a, b)
        row["clean_fast_path"] = check.diagnostics
    return row,[a,ua,*detail]


def native(scene: str, a: np.ndarray,b: np.ndarray,k: float) -> dict:
    def inject(im: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        h,w=im.shape[:2]
        m=radial(grid(w,h),im.shape,k,inverse=True)
        valid=np.uint8((m[...,0]>=1)&(m[...,0]<w-2)&(m[...,1]>=1)&(m[...,1]<h-2))*255
        return sample(im,m),valid
    da,ma=inject(a)
    db,mb=inject(b)
    e=estimate_radial_distortion_pair(da,db,valid_mask_a=ma,valid_mask_b=mb)
    before=sift(da,db,ma,mb)
    params=[(e.k1,e.k2),(e.k1_b,e.k2_b)]
    ua,ub=[undistort_image_radial(x,*p,keep_fov=None) for x,p in zip((da,db),params)]
    v,w=[np.uint8(undistort_image_radial(x,*p,keep_fov=None)>254)*255 for x,p in zip((ma,mb),params)]
    after=sift(ua,ub,v,w)
    return dict(scene=scene,injected_k1=k,estimate=asdict(e),baseline=before.summary(),auto=after.summary(),
                view_wh=[[x.shape[1],x.shape[0]] for x in (a,b)])


def extreme(scene: str, photo: np.ndarray,c: Condition, seed: int) -> tuple[dict,list]:
    a,b,H,_,M=views(photo,c,0.,seed)
    standard=sift(a,b)
    ablations={}
    best=None
    for cap in (1,2,3):
        e=match_extreme_pair(a,b,max_stage=cap)
        diag=e.diagnostics
        fit=Fit(e.homography_b_to_a, e.pts_a[e.inlier_mask],e.pts_b[e.inlier_mask],
                diag["matches"],diag["reprojection_rmse_px"],diag["elapsed_ms"])
        scored=dict(**truth_eval(fit,H,b.shape),stage=diag["stage"],stages_run=diag["stages_run"],
                    stages=diag["stages"])
        ablations[f"cap{cap}"]=scored
        best=fit
    row=dict(scene=scene,condition=asdict(c),seed=seed,view_wh=[a.shape[1],a.shape[0]],H_true_B_to_A=H.tolist(),
             A_to_resized_photo=M.tolist(),standard=truth_eval(standard,H,b.shape),
             cap1=ablations["cap1"], cap2=ablations["cap2"],extreme=ablations["cap3"])
    return row,[b,match_panel(a,b,standard),match_panel(a,b,best),panorama(a,b,standard),panorama(a,b,best)]


def summarize(A: list, Z: list, B: list) -> dict:
    def mean(rows: list[dict], path: tuple[str,...]) -> float:
        def get(row: dict):
            for key in path:
                row=row[key]
            return row
        vals=[x for r in rows if (x:=get(r)) is not None]
        return float(np.mean(vals))
    r=dict(nonzero_pairs=len(A),zero_pairs=len(Z),mean_abs_k1_error=mean(A,("abs_error_k1",)),
           zero_pair_triggers=sum(bool(r["estimate"]["accepted"]) for r in Z),
           zero_single_triggers=sum(bool(r["single"]["accepted"]) for r in Z),
           mean_line_reduction=mean(A,("line_reduction",)),
           baseline_mean_abs_k1_error=float(np.mean([abs(x["true_k1"]) for x in A])),
           single_nonzero_accepted=sum(bool(x["single"]["accepted"]) for x in A),
           baseline_mean_line_rms_px=mean(A,("line_rms_px",)),auto_mean_line_rms_px=mean(A,("line_rms_after_px",)))
    r["zero_pair_trigger_rate"]=r["zero_pair_triggers"]/len(Z)
    for m in ("baseline","auto"):
        for k in ("rmse_px","ghost_gradient_dn_px","overlap_ssim","grid_rmse_observed_B_px"):
            r[f"{m}_mean_{k}"]=mean(A,(m,k))
    b=dict(cases=len(B))
    for m in ("standard","cap1","cap2","extreme"):
        b[f"{m}_successes"]=sum(int(r[m]["success"]) for r in B)
        b[f"{m}_success_rate"]=b[f"{m}_successes"]/len(B)
        b[f"{m}_truth_inliers"]=sum(r[m]["truth_inliers"] for r in B)
        b[f"{m}_corner_count"]=sum(r[m]["corner_rmse_px"] is not None for r in B)
        b[f"{m}_mean_corner_returned_px"]=mean(B,(m,"corner_rmse_px")) if b[f"{m}_corner_count"] else None
    fails=len(B)-b["standard_successes"]
    joint=[r for r in B if all(r[m]["corner_rmse_px"] is not None for m in ("standard","extreme"))]
    b["paired_returned_count"]=len(joint)
    for m in ("standard","extreme"):
        b[f"{m}_mean_corner_paired_px"]=mean(joint,(m,"corner_rmse_px")) if joint else None
    rescued=sum(not r["standard"]["success"] and r["extreme"]["success"] for r in B)
    b.update(rescued=rescued,standard_failures=fails,rescued_rate=rescued/fails if fails else None,
             total_truth_inlier_ratio=b["extreme_truth_inliers"]/max(1,b["standard_truth_inliers"]))
    return dict(controlled_lens=r,extreme=b)


def table(report: dict,dest: Path) -> None:
    rows=[]
    def scalars(d: dict) -> dict:
        return {k:v for k,v in d.items() if not isinstance(v,(dict,list))}
    for exp in ("controlled_lens","zero_controls","native_pairs"):
        for r in report[exp]:
            for k in ("baseline","auto"):
                co=r["estimate"]
                meta = scalars(r)
                if "true_k1" in r:
                    meta["abs_error_k1"] = abs(r["true_k1"] - (co["k1"] if k=="auto" else 0.))
                    meta["line_rms_px"] = r["line_rms_after_px"] if k=="auto" else r["line_rms_px"]
                    meta.pop("line_rms_after_px", None)
                    meta["line_reduction"] = r["line_reduction"] if k=="auto" else (0. if r["line_reduction"] is not None else None)
                rows.append(dict(experiment=exp, method=k, **meta, **scalars(r[k]),
                                 applied_k1=co["k1"] if k=="auto" else 0.,
                                 applied_k2=co["k2"] if k=="auto" else 0.))
            if "single" in r:
                s = r["single"]
                rows.append(dict(experiment=exp,method="plumb_line_only",scene=r["scene"],
                                 true_k1=r["true_k1"], applied_k1=s["k1"],applied_k2=s["k2"],
                                 accepted=s["accepted"],reason=s["reason"],validation_before_rmse_px=s["before_rmse"],
                                 validation_after_rmse_px=s["after_rmse"],abs_error_k1=abs(r["true_k1"]-s["k1"])))
    for r in report["extreme"]:
        for k in ("standard","cap1","cap2","extreme"):
            rows.append(dict(experiment="extreme",scene=r["scene"],condition=r["condition"]["name"],
                             method=k,**scalars(r[k])))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with dest.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(rows)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch",action="store_true",help="retrieve missing pinned source bytes")
    args=parser.parse_args()
    paths,provenance=prepare(args.fetch)
    cv2.setNumThreads(2);cv2.setRNGSeed(SEED);cv2.ocl.setUseOpenCL(False)
    start=perf_counter()
    A,Z,N,B,ap,bp=[],[],[],[],[],[]
    for i,group in enumerate(paths):
        name=CASES[i][0]; im,size=read(group[0])
        provenance[i]["files"][0]["original_wh"]=size
        if i<4:
            row,p=controlled(name,im,KS[i]);A.append(row);ap.append(p)
            row,_=controlled(name,im,0.);Z.append(row)
            p0,s0=read(group[0],1024);p1,s1=read(group[1],1024)
            provenance[i]["files"][1]["original_wh"]=s1
            N.extend(native(name,p0,p1,k) for k in (0.,KS[i]))
        row,p=extreme(name,im,CONDITIONS[i],SEED+i);B.append(row);bp.append(p)
        print(f"{i+1}/{len(paths)} {name} evaluated",flush=True)
    # Preserve the smaller Atrium (640x480); add a seventh distinct exposure
    # so six trials use originals with longest side >1080, without replacing
    # a case after observing its score. The overview shows the first six.
    extra,_=read(paths[3][1])
    extra_row,_=extreme("Building / exposure 2",extra,CONDITIONS[6],SEED+6)
    B.append(extra_row)
    for r,idx,fi in zip(B,[0,1,2,3,4,5,3],[0,0,0,0,0,0,1]):
        src=provenance[idx]["files"][fi]
        r.update(source_relative=src["relative"],source_sha256=src["sha256"],source_wh=src["original_wh"])
    sums=summarize(A,Z,B)
    files=list((ROOT/"scripts/order20").glob("*.py"))+[Path(__file__).resolve()]
    for n in ("lens_geometry","lens_evidence","lens_undistort","_extreme_features","extreme_matching"):
        files.append(ROOT/f"xiyuan_mvp/{n}.py")
    rep=dict(schema_version=1,seed=SEED,environment=dict(python=platform.python_version(),opencv=cv2.__version__,
             numpy=np.__version__,scipy=scipy_version,opencv_threads=cv2.getNumThreads(),opencl=cv2.ocl.useOpenCL()),
             elapsed_s=perf_counter()-start,inputs=provenance,
             code_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_text("utf-8").encode("utf-8")).hexdigest() for p in sorted(files)},
             protocol=dict(
                 data="All original photo bytes pinned in data/research-cases.json; no originals redistributed. Working sources downscaled isotropically to longest side <=1500 (native audit <=1024).",
                 fingerprints="Code hashes use UTF-8 text normalized to LF; source photo hashes cover original bytes.",
                 b_selection="Six primary scenes (shown on plate); seventh case adds a second high-resolution Building exposure under combined haze/tilt, not an independent scene. Small native Atrium retained. All seven included in every B aggregate.",
                 controlled="Four distinct real photos used as planar radiance fields. Virtual cameras 1024x704, different centers; shared k1 injected via independent Newton inverse Brown renderer, k2=0. No black unsupported edges or ground-truth matches as input. Absolute k refers to injected camera, not the original device.",
                 fov="Native ideal pixel grid (keep_fov=None) for all correction fits. Same SIFT comparator before/after. Inlier RMSE is on each model's own observations; grid RMSE is on the same independent physical samples.",
                 common_support="Map A and B through the estimated rectification and H, compose maps and sample observed pixels exactly once in ideal-A. Intersect supports incl true overlap, erode 3 px. Full common-area Sobel/8 vector mismatch and 7x7 grayscale SSIM; co-located detail picked using anchor gradient alone.",
                 lines="Independent LSD straight segments in the ideal reference photo, transported through known distortion; pooled orthogonal TLS RMS. This measures lens-induced line bending relative to this reference, not absolute curvature in the physical world.",
                 native="Extra blind audit on two distinct native exposures of each scene, before/after injected extra k. Lens history, scene depths and parallax unknown; neither native k nor clean H has a truth label. These rows do not enter controlled MAE or false-trigger rate.",
                 extreme="Fixed single-view photographic plane and known H. Tilt from perspective of plane rotating about x, f=2.5w; roll thereafter. Exposure/airlight expressed in 8-bit encoded DN (not RAW), additive independent Gaussian noise. A is pristine. These are controlled corruptions, not independent night captures.",
                 accuracy="Only returned H with all-four-B-corner RMS <=5 px counts as success. Conditional rescue denominator = standard failures. Effective inliers = model inliers within 3px of truth, unique rounded sites on both sides. A corner error of null is a failed fit, not zero.",
                 ablations="cap1/cap2 truncate the public cascade; cap3 is fully automatic. Same thresholds/seed/images in each run. Stage counts are actual; success thresholds are identical for both methods. Per-method means of corner error include all returned H only; compare success rates alongside.",
                 time="Per-fit wall clock includes extraction, matching, robust H; CPU only, no feature caching, not a real-time guarantee."
             ),summary=sums,controlled_lens=A,zero_controls=Z,native_pairs=N,extreme=B)
    OUT.mkdir(parents=True,exist_ok=True)
    lens_plate(A,ap,OUT/"lens_undistort_overview.png")
    extreme_plate(B,bp,OUT/"extreme_matching_overview.png")
    (OUT/"lens_extreme_report.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n","utf-8")
    table(rep,OUT/"lens_extreme_metrics.csv")
    print(json.dumps(sums,indent=2))


if __name__=="__main__":
    main()
