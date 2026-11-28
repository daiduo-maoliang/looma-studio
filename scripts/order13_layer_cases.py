"""Reproduce the two photographed parallax cases, without network or model weights.

A reproducible 25% SIFT hold-out is excluded before fitting H1, H2 or APAP.
Only geometrically confirmed, unique held-out pairs are scored: within 4 A
pixels of ONE of the frozen planes (nearest for ambiguous pairs). We report
the foreground, background, and pooled error of each actual continuous warp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xiyuan_mvp.apap_registration import APAPModel, _project, warp_apap
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.layered_parallax import _unique_indices, estimate_dual_planes, layered_optimal_seam, warp_layered_parallax
from xiyuan_mvp.multiband import multiband_blend
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.registration import _build_canvas, _detect_matches

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/order13-dynamic-parallax-20261128"
CASES = {"lpc-cup-e95e0f77": "Cup and stone table", "rew-fcase-guardbar-e6936384": "Bollards and treeline"}


def _font(n):
    for candidate in ("C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, n)
        except OSError:
            pass
    return ImageFont.load_default()


def _comparison(path, name, panels, rows):
    # One row of identical-scale panoramas, one row of ungated registration
    # overlays. Ownership can hide disparity; the red/cyan row cannot.
    width, height = 470, 295
    canvas = Image.new("RGB", (3*width+32, 2*height+154), "#111b28")
    pen = ImageDraw.Draw(canvas)
    pen.text((12, 6), name + "  |  identical canvas, landmarks and blend", fill="white", font=_font(23))
    for j, (name, pano, overlay, status) in enumerate(panels):
        x = 8 + j*(width+7)
        pen.text((x, 45), name + " / " + status, fill="#61d5cb", font=_font(18))
        for i, im in enumerate((pano,overlay)):
            tile = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            tile.thumbnail((width,height), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x+(width-tile.width)//2, 79+i*(height+3)+(height-tile.height)//2))
        d = rows[j]
        pen.text((x,2*height+88), "Held-out RMSE  %.2f px" % d['joint_rmse_px'], fill="white",font=_font(18))
        pen.text((x,2*height+113), "Near %.2f px    Far %.2f px" % (d['foreground_rmse_px'],d['background_rmse_px']),
                 fill="#bfd4e8",font=_font(16))
    pen.text((12,2*height+135),"Top: optimal cut + 5-band merge. Bottom: uncropped overlap checker (red = A; cyan = B).",
             fill="#9faebd",font=_font(13))
    canvas.save(path)


def case(p, out):
    name = p.name
    a,b = [read_image(p / f"input_{k}.png") for k in ("a","b")]
    ka,kb,matches,_ = _detect_matches(a,b,.75)
    x = np.float64([ka[m.trainIdx].pt for m in matches])
    y = np.float64([kb[m.queryIdx].pt for m in matches])
    unique = _unique_indices(x,y)
    train,test = np.split(np.random.default_rng(13).permutation(unique),[round(len(unique)*.75)])
    at, bt = x[train], y[train]
    planes = estimate_dual_planes(at,bt)
    if planes.H2 is None:
        raise RuntimeError(f"{name}: two planes not found: {planes.fallback_reason}")
    h1 = planes.H1
    t,size = _build_canvas(a,b,h1)
    canvas_a = cv2.warpPerspective(a,t,size)
    mask_a = cv2.warpPerspective(np.full(a.shape[:2],255,np.uint8),t,size)
    supported = planes.inliers1 | planes.inliers2
    modes = [
        ("global", cv2.warpPerspective(b,t@h1,size),
         cv2.compare(cv2.warpPerspective(np.full(b.shape[:2],255,np.uint8),t@h1,size),127,cv2.CMP_GT),
         {"warp_mode_applied":"homography","folded_cells":0}, APAPModel(h1,t,size)),
        ("apap", *warp_apap(a,b,at[supported],bt[supported],h1,t,size,return_model=True)),
        ("layered", *warp_layered_parallax(a,b,at,bt,h1,t,size,return_model=True)),
    ]
    distances = np.stack([np.linalg.norm(_project(h,y[test])-x[test],axis=1) for h in (h1,planes.H2)])
    good = distances.min(0) < 4.
    bg = good & (distances[0] < distances[1])
    fg = good & ~bg
    if min(bg.sum(),fg.sum()) < 3:
        raise RuntimeError(f"{name}: insufficient independent landmarks")
    panels,rows = [],[]
    manual_file = OUT/"cases"/name/"manual_landmarks.json"
    annotated = json.loads(manual_file.read_text(encoding="utf-8"))
    if annotated["source_sha256"] != [hashlib.sha256((p/f"input_{i}.png").read_bytes()).hexdigest() for i in ("a","b")]:
        raise ValueError("Manual check does not refer to this photograph pair")
    manual_a = np.asarray([pt["a_xy"] for pt in annotated["points"]],np.float64)
    manual_b = np.asarray([pt["b_xy"] for pt in annotated["points"]],np.float64)
    manual_fg = np.array([pt["plane"]=="foreground" for pt in annotated["points"]])
    for key, canvas_b, mask_b, meta, model in modes:
        if key=="layered":
            owner, _, _ = layered_optimal_seam(canvas_a,canvas_b,mask_a,mask_b,model)
        else:
            owner, _, _ = optimal_seam(canvas_a,canvas_b,mask_a,mask_b)
        merged = multiband_blend(canvas_a,canvas_b,mask_a,mask_b,owner,levels=5)
        ga,gb = [cv2.cvtColor(z,cv2.COLOR_BGR2GRAY) for z in (canvas_a,canvas_b)]
        overlap = (mask_a!=0) & (mask_b!=0)
        overlay = np.where(overlap[...,None],np.dstack((gb,gb,ga)),merged)
        # Save native diagnostics, distinct from the scored point annotations.
        for label, img in (("pano",merged),("redcyan",overlay)):
            write_image(out/"figures"/f"{name}_{key}_{label}.png",img)
        err = np.linalg.norm(model.project_b_to_a(y[test])-x[test],axis=1)
        scores = {k:float(np.sqrt(np.mean(err[sel]**2))) for k,sel in (
            ("foreground_rmse_px",fg),("background_rmse_px",bg),("joint_rmse_px",good))}
        manual_pred = model.project_b_to_a(manual_b)
        manual_err = np.linalg.norm(manual_pred-manual_a,axis=1)
        manual_scores = {label:float(np.sqrt(np.mean(sample**2))) for label,sample in (
            ("joint_rmse_px",manual_err),("foreground_rmse_px",manual_err[manual_fg]),("background_rmse_px",manual_err[~manual_fg]))}
        manual_scores["errors_px"] = dict(zip([pt["id"] for pt in annotated["points"]],manual_err.tolist()))
        rows.append(dict(method=key, applied=meta["warp_mode_applied"], **scores,
                         folded_cells=int(meta["folded_cells"]), fallback_reason=meta.get("apap_fallback_reason")
                         or meta.get("layered_fallback_reason"), min_jacobian_ratio=float(meta.get("min_jacobian_ratio",1)),
                         rigid_fringe_pixels=int(meta.get("rigid_fringe_pixels",0)), manual_check=manual_scores))
        label = "fallback to H" if key=="apap" and meta["warp_mode_applied"]=="homography" else "applied"
        panels.append(({"global":"Global H","apap":"APAP","layered":"Order 13 dual plane"}[key],merged,overlay,label))
    # Exact paired landmarks + split membership, in native pixel coordinates.
    np.savez_compressed(out/"figures"/f"{name}_landmarks.npz",pts_a=x,pts_b=y,train=train,holdout=test,
                        holdout_near=fg,holdout_far=bg,train_near=planes.inliers2,train_far=planes.inliers1)
    inputs=[]
    for im in (a,b):
        scale = min(480/im.shape[1],320/im.shape[0])
        inputs.append(cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA))
    write_image(out/"figures"/f"{name}_inputs.jpg",np.hstack(inputs))
    fig = f"figures/{name}_comparison.png"
    _comparison(out/fig, CASES[name], panels, rows)
    return dict(case_id=name, category="layered_parallax", figure=fig, methods=rows,
                source_files=["input_a.png","input_b.png"], seed=13, raw_matches=len(matches),
                unique_matches=len(unique), train_count=len(train), holdout_count=len(test),
                train_background=int(planes.inliers1.sum()),train_foreground=int(planes.inliers2.sum()),
                holdout_background=int(bg.sum()),holdout_foreground=int(fg.sum()),holdout_excluded=int((~good).sum()),
                metric="Native A pixels, same held-out SIFT landmarks for all rendered maps. 4 px consensus gate; not dense scene ground truth.",
                manual_check_protocol=annotated["protocol"], manual_foreground=int(manual_fg.sum()),
                manual_background=int((~manual_fg).sum()), manual_check_file=f"cases/{name}/manual_landmarks.json",
                appearance="Seam can favor unwarped A at disocclusions. Sparse B reprojection measures the common chart, not A ownership. Only B-only extreme shear can use a rigid H1/H2 visibility composite; folds refer to the continuous geometry mesh.",
                joint_improvement_pct=100*(1-rows[2]["joint_rmse_px"]/rows[0]["joint_rmse_px"]),
                global_rmse_px=rows[0]["joint_rmse_px"],apap_rmse_px=rows[1]["joint_rmse_px"],
                layered_rmse_px=rows[2]["joint_rmse_px"], folded_cells=rows[2]["folded_cells"])


def main():
    arg=argparse.ArgumentParser(__doc__)
    arg.add_argument("--source",type=Path,required=True,help="midterm-survey photograph directory (read only)")
    arg.add_argument("--output",type=Path,default=OUT)
    opts=arg.parse_args()
    (opts.output/"figures").mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    results=[case(opts.source/name,opts.output) for name in CASES]
    (opts.output/"layer_cases.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    for row in results:
        print(row["case_id"],row["global_rmse_px"],row["apap_rmse_px"],row["layered_rmse_px"])


if __name__=="__main__":
    main()
