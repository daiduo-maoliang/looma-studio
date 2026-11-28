"""Reproduce Order 25 evidence offline (PYTHONPATH=repository root).

The no-reference evaluator sees one BGR array, not an asset name, method, mask from
the scoring benchmark, or a reference value. Historical quantitative targets are
joined *after* scoring. Unfavourable associations and tied ranks remain in the report.
"""
import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform

import cv2
import numpy as np
import PIL
import scipy
import skimage
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import spearmanr

from scripts.order25_archive import (O1, O8, ROOT, file_sha, local_fill_pair,
    order1_rois, order8_atlases, order10_views, read_json)
from scripts.order25_native import native_order8_cases

AXES = ("structural_continuity", "ghost_free", "photometric_uniformity",
        "sharpness_consistency", "geometric_uprightness", "border_integrity")
NATIVE = "order8_native_traditional"
ATLAS = "order8_lossless_roi"
GHOST = "order1_photo_roi"
OUTPUT = ROOT / "outputs/order25-quality-audit-20261128"


def ranking(rows, score_key):
    """Within-case comparisons only. No imputation when either rank vector is constant."""
    results = {}
    wins = losses = tied_nr = tied_ref = tied_both = 0
    for scene in sorted({r["scene"] for r in rows}):
        group = [r for r in rows if r["scene"] == scene]
        if len({r["method"] for r in group}) != len(group) or len(group) < 2:
            raise ValueError("Duplicate method or incomplete scene: " + scene)
        scores = [r[score_key] for r in group]
        targets = [-r["reference_loss"] for r in group]  # higher agrees with better
        if not (np.isfinite(scores).all() and np.isfinite(targets).all()):
            raise ValueError("Non-finite score/target")
        rho = (float(spearmanr(scores, targets).statistic)
               if len(set(scores)) > 1 and len(set(targets)) > 1 else None)
        results[scene] = rho
        for i, j in combinations(range(len(group)), 2):
            d, t = np.sign(scores[i]-scores[j]), np.sign(targets[i]-targets[j])
            if d*t > 0:
                wins += 1
            elif d*t < 0:
                losses += 1
            elif d == t == 0:
                tied_both += 1
            elif d == 0:
                tied_nr += 1
            else:
                tied_ref += 1
    defined = [r for r in results.values() if r is not None]
    n = wins+losses+tied_nr+tied_ref+tied_both
    # A single conventional Spearman over all paired observations; unlike the
    # primary statistic it can be dominated by between-scene difficulty.
    x = [r[score_key] for r in rows]
    y = [-r["reference_loss"] for r in rows]
    pooled = float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else None
    return dict(n_scenes=len(results), n_rows=len(rows), rho_by_scene=results,
                pooled_rho_scene_confounded=pooled,
                mean_within_scene_rho=float(np.mean(defined)) if defined else None,
                rho_defined_scenes=len(defined), pairs=n, concordant=wins, discordant=losses,
                nr_only_ties=tied_nr, target_only_ties=tied_ref, joint_ties=tied_both,
                strict_win_fraction=wins/n if n else None,
                agreement_among_nonties=wins/(wins+losses) if wins+losses else None)


def attach_reference(row, table):
    """Fail closed: reject any row whose claimed native PNG parent differs from the T4 row."""
    target = table[row["scene"], row["method"]]
    if row["source"]["parent_png_sha256"] != target["png_sha256"]:
        raise ValueError("Order 8 candidate identity mismatch")
    row.update(reference_loss=float(target["lpips"]), reference_metric="t4_lpips",
               reference_metric_source=(O8/"mega_metrics_12truth.csv").relative_to(ROOT).as_posix())


def summary_by_method(rows):
    def stats(values):
        return dict(mean=float(np.mean(values)), min=min(values), max=max(values))
    result = {}
    for method in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == method]
        result[method] = {"n": len(group), **{k:stats([r[k] for r in group]) for k in ("overall_score",*AXES)}}
    return result


def controlled_variants(im):
    """Fixed interventions on real overlapping photographic content, not real algorithm arms."""
    h, w = im.shape[:2]
    exposure = im.copy()
    exposure[:, w//2:] = np.uint8(np.minimum(255, np.int16(im[:, w//2:])+55))
    ghost = cv2.addWeighted(im, .55, cv2.warpAffine(im, np.float32([[1,0,7],[0,1,2]]),
                            (w,h), borderMode=cv2.BORDER_REFLECT_101), .45, 0)
    tilt = cv2.warpAffine(im, cv2.getRotationMatrix2D((w/2,h/2), 11, 1),
                          (w,h), borderMode=cv2.BORDER_REFLECT_101)
    yield "original", im
    yield "exposure_step_55dn", exposure
    yield "double_exposure_7x2px", ghost
    yield "rotate_11deg", tilt


def summary_art(out, pair, rows):
    from xiyuan_mvp.pano_quality_report import build_audit_card, export_audit_report_html
    a, b, ra, rb = pair
    width, margin, gap = 2320, 68, 28
    col = (width-2*margin-gap)//2
    panels = []
    for im, record, title in ((a, ra, "01 / Railtracks · before"), (b, rb, "02 / Railtracks · local outpaint")):
        card = build_audit_card(im, record["audit"], title=title)
        panels.append(card.resize((col, round(card.height*col/card.width)), Image.Resampling.LANCZOS))
    y_chart = 210+max(p.height for p in panels)+50
    sheet = Image.new("RGB", (width,y_chart+514), "#edf1ee")
    draw = ImageDraw.Draw(sheet)
    def txt(x,y,s,size,bold=False,color="#153934"):
        font = None
        for file in (("msyhbd.ttc" if bold else "msyh.ttc"), ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
            try:
                font = ImageFont.truetype(file,size)
                break
            except OSError:
                continue
        draw.text((x,y),s,font=font or ImageFont.load_default(size=size),fill=color,anchor="lt")
    txt(margin,33,"XIYUAN   /   QUALITY ENGINEERING                                      FIELD STUDY    25",25,True,"#40736e")
    txt(margin,88,"拼接质量的两种读法   /   边界修复与跨方法排序",53,True)
    txt(margin,163,"同一张实拍全景 · 不新增黑边 · CPU 纹理延拓；评分仅使用单张图像，改进幅度与退步均如实展示。",24)
    sheet.paste(panels[0],(margin,210))
    sheet.paste(panels[1],(margin+col+gap,210))
    txt(margin,y_chart,"03  /  跨算法总分分布",36,True)
    txt(margin,y_chart+59,"历史 T4 评测中的四组受控纹理，相同原生裁窗；条长为均值，圆点为逐例分数。刻度 0–100。",25)
    chartrows = [r for r in rows if r["cohort"] == ATLAS]
    for j, (m,label) in enumerate((("poisson","Poisson"),("optimal_seam","Optimal seam"),("sd15","SD 1.5"),
                                    ("sdxl25","SDXL"),("gpt26","GPT-2.6"))):
        vals = [r["overall_score"] for r in chartrows if r["method"] == m]
        mean = float(np.mean(vals))
        y = y_chart+132+j*62
        x, span = margin+265, width-2*margin-455
        txt(margin,y-3,label,25,True)
        draw.rounded_rectangle((x,y,x+span,y+28),radius=10,fill="#d5e0dc")
        draw.rounded_rectangle((x,y,x+span*mean/100,y+28),radius=10,fill="#348b7e")
        for i,v in enumerate(vals):
            px, py = x+v*span/100, y+5+i*6
            draw.ellipse((px-5,py-5,px+5,py+5),fill="#9cebd1",outline="#153934")
        txt(x+span+34,y-3,f"{mean:.2f} / 100",26,True)
    sheet.save(out/"quality_audit_showcase.png",dpi=(240,240))
    export_audit_report_html(b, rb["audit"], out/"sample_quality_certificate.html",
                             title="Railtracks / 本地补边后")


def run(out):
    from xiyuan_mvp.pano_quality_audit import audit_panorama
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rows = []
    def measure(cohort, scene, method, im, meta):
        audit = audit_panorama(im)  # no filename, family, truth, target, score mask or paired frame
        record = dict(cohort=cohort, scene=scene, method=method, width=im.shape[1], height=im.shape[0],
                      audited_bgr_sha256=hashlib.sha256(im.tobytes(order="C")).hexdigest(),
                      source=meta, overall_score=audit["overall_score"], grade=audit["grade"],
                      **audit["scores"], audit=audit)
        rows.append(record)
        return record

    manifest = O8 / "fixtures/manifest.json"
    for scene, m, im, digest in native_order8_cases():
        measure(NATIVE, scene, m, im, dict(path=manifest.relative_to(ROOT).as_posix(),
                parent_png_sha256=digest, recipe="scripts/order25_native.py"))
    for scene, m, im, meta in order8_atlases():
        measure(ATLAS, scene, m, im, meta)
    for scene, m, im, meta in order1_rois():
        measure(GHOST, scene, m, im, meta)
    for scene, pre, meta1, post, meta2, raw, meta3, inner_xywh, changed in order10_views():
        for m, im, src in (("before", pre, meta1), ("after", post, meta2)):
            measure("order10_matched_guides",scene,m,im,src)
        # Largest single rectangular strip outside the published crop guide. No mark,
        # inpainting, filtering or letterbox is introduced on either side.
        l,t,r,b = meta1["guide_xyxy"]
        h,w = pre.shape[:2]
        strips = [(0,0,w,t), (0,b+1,w,h), (0,0,l,h), (r+1,0,w,h)]
        x0,y0,x1,y1 = max(strips, key=lambda v:(v[2]-v[0])*(v[3]-v[1]))
        for m, im, src in (("before",pre,meta1), ("after",post,meta2)):
            measure("order10_unmarked_strip",scene,m,im[y0:y1,x0:x1],
                    dict(**src, clean_view_xyxy=[x0,y0,x1,y1]))
        measure("order10_unmarked_native",scene,"outpainted",raw,meta3)
        if changed != 0:
            raise ValueError("Invalid real-photo control: source crop not verifiably unchanged")
        x,y,w,h = inner_xywh
        base = raw[y:y+h,x:x+w]
        f = min(1, 768/max(w,h))
        base = cv2.resize(base,(round(w*f),round(h*f)),interpolation=cv2.INTER_AREA)
        for m, im in controlled_variants(base):
            measure("photo_injected_control",scene,m,im,dict(**meta3, crop_xywh=inner_xywh,
                    resize_wh=list(base.shape[1::-1]), intervention=m))

    a,b,src,qc = local_fill_pair()
    ra = measure("order1_native_outpaint","railtracks","before",a,src)
    rb = measure("order1_native_outpaint","railtracks","after",b,dict(**src, **qc))
    # Losses become visible only here, after every single-image audit is finished.
    with (O8/"mega_metrics_12truth.csv").open(encoding="utf-8-sig", newline="") as f:
        table = {(r["case_id"],r["method"]):r for r in csv.DictReader(f)}
    prior = {r["case_id"]:r for r in read_json(O1/"summary.json")["rows"]}
    for row in rows:
        if row["cohort"] in (ATLAS,NATIVE):
            attach_reference(row,table)
        elif row["cohort"] == GHOST:
            field = "ghost_"+dict(optimal_seam="optimal",clear="clear",feather="feather")[row["method"]]
            row.update(reference_loss=prior[row["scene"]][field],reference_metric="overlap_gradient_residual_proxy",
                       reference_metric_source=(O1/"summary.json").relative_to(ROOT).as_posix())
    groups = {c:[r for r in rows if r["cohort"] == c] for c in dict.fromkeys(r["cohort"] for r in rows)}
    ranks = {c:{k:ranking(groups[c],k) for k in ("overall_score",*AXES)} for c in (NATIVE,ATLAS,GHOST)}
    pairs = {}
    for c in ("order10_matched_guides","order10_unmarked_strip","order1_native_outpaint"):
        pairs[c] = {}
        for scene in sorted({r["scene"] for r in groups[c]}):
            by = {r["method"]:r for r in groups[c] if r["scene"] == scene}
            pairs[c][scene] = {k:round(by["after"][k]-by["before"][k],6) for k in ("overall_score",*AXES)}
    sensitivity = {}
    for m,k in (("exposure_step_55dn","photometric_uniformity"),
                ("double_exposure_7x2px","ghost_free"), ("rotate_11deg","geometric_uprightness")):
        lookup = {(r["scene"],r["method"]):r for r in groups["photo_injected_control"]}
        deltas = {s:round(r[k]-lookup[s,"original"][k],6) for (s,method),r in lookup.items() if method==m}
        detail = {s:lookup[s,m]["audit"]["details"][k] for s in deltas}
        alerts = {s:(d["status"] == "measured" and bool(d["recommendation"])) for s,d in detail.items()}
        sensitivity[m] = dict(dimension=k, deltas=deltas, dropped=sum(v<0 for v in deltas.values()),
                              targeted_advice_found=alerts, targeted_advice_count=sum(alerts.values()),
                              mean_delta=float(np.mean(list(deltas.values()))))
        if m == "exposure_step_55dn":
            def covers_step(r):
                return any(x <= r["width"]//2 < x+w for d in r["audit"]["defects"]
                           if d["dimension"] == k for x,_,w,_ in (d["box"],))
            sensitivity[m]["step_intersects_any_target_box"] = {s:covers_step(lookup[s,m]) for s in deltas}
    code = (ROOT/"xiyuan_mvp/pano_quality_audit.py").read_bytes().replace(b"\r\n",b"\n")
    report = dict(schema=1, records=len(rows), engine_source_lf_sha256=hashlib.sha256(code).hexdigest(),
        versions=dict(python=platform.python_version(), cv2=cv2.__version__, numpy=np.__version__,
                      pillow=PIL.__version__, scipy=scipy.__version__, skimage=skimage.__version__),
        comparator_sources_sha256={p.relative_to(ROOT).as_posix():file_sha(p) for p in
                                   (O8/"mega_metrics_12truth.csv", O1/"summary.json")},
        protocols={
          "rank":"Higher NR against NEGATIVE loss. Primary: average of within-scene Spearman correlations (constant vectors undefined). Secondary: pooled_rho combines all paired observations, confounded by scene. Pair agreement only within scenes: concordant / non-tied pairs; strict win fraction also includes ties in denominator. No p-value claims.",
          NATIVE:"All 8 public A/C cases x 3 replayable traditional methods; native PNGs verified byte-for-byte vs historical T4 loss table. Full-frame NR vs masked LPIPS.",
          ATLAS:"4 published texture cases x 5 methods including AI; parent SHA joins to T4. Lossless unscaled native crop (not the entire LPIPS support); separate sensitivity cohort, not independent of native.",
          GHOST:"Five published real photographic crops x 3 methods; full-overlap Order 1 gradient residual is a proxy, not ground truth for the detail crop.",
          "order10_matched_guides":"5 archived full-field BEFORE panels, 904 px wide, and original AFTER resized by identical Lanczos. Because BEFORE has an inscribed-crop guide, AFTER carries the exact same guide. Border metric comparison only; other axes may see markup.",
          "order10_unmarked_strip":"Same largest axis-aligned strip outside guide in each pair, no marked pixels. Covers only part of the full field.",
          "order10_unmarked_native":"Full original AFTER only. Full-native before PNGs are not published in this checkout.",
          "order1_native_outpaint":"Entire archived railtracks result; no artificial voids. Offline fast_local outpaint with exterior-connected zero support; auditor does not receive that mask. Not a cloud repair.",
          "photo_injected_control":"All five order10 real inscribed rectangles (verified unchanged by source study); named deterministic injected insults, NOT observed algorithm errors. A detection warning is not a verified diagnosis.",
          "limitations":"NR proxies are scene dependent, not independent ground truth. No survey of human preferences, universal ranking or guarantee of improvement. No held-out exposure/tilt annotations in the real algorithm archives."},
        rankings=ranks, pair_deltas=pairs, control_sensitivity=sensitivity,
        distributions={c:summary_by_method(g) for c,g in groups.items()}, rows=rows)
    (out/"quality_audit_report.json").write_bytes((json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8"))
    keys = ("cohort","scene","method","width","height","audited_bgr_sha256","overall_score","grade",*AXES,
            "reference_metric","reference_loss","reference_metric_source")
    with (out/"quality_audit_metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=(*keys,"source_path"),lineterminator="\n")
        wr.writeheader()
        for r in rows:
            wr.writerow(dict(**{k:r.get(k) for k in keys},source_path=r["source"]["path"]))
    summary_art(out,(a,b,ra,rb),rows)
    print(f"{len(rows)} single-image audits; wrote CSV, JSON, PNG and HTML.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    run(parser.parse_args().output_dir)
