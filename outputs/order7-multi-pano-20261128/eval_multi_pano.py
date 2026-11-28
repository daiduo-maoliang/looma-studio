"""Order 7 | Offline, native-input, same-geometry panorama benchmark.

Run: .venv/Scripts/python.exe outputs/order7-multi-pano-20261128/eval_multi_pano.py
--scene ID reruns one scene; a combined report is written only for five current
engine fingerprints.  Inputs, shuffle, paired ROI selection and metrics are
recorded. No tuning, generative repair, post-retouching, or per-method crops.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "data/gpt-fusion-library/originals"
sys.path.insert(0, str(ROOT))

from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.run_io import sha256, write_json


@dataclass(frozen=True)
class Scene:
    id: str
    title: str
    source: str
    names: tuple[str, ...]


SCENES = (
    Scene("zijing", "Zijing campus", "openpano/example-data/zijing",
          tuple(f"medium{i:02}.jpg" for i in range(1, 6))),
    Scene("garden", "APAP garden", "ges/Dataset/APAP-01_garden",
          tuple(f"DSC0293{i}.JPG" for i in range(5))),
    Scene("building", "Building 04", "ges/Dataset/GES-04_Building-4",
          tuple(f"{i}.jpg" for i in range(5))),
    Scene("wanda", "Wanda atrium", "ges/Dataset/GES-22_WandaIndoor-1",
          tuple(f"{i:02}.jpg" for i in range(4))),
    Scene("santamaria", "Santa Maria square", "ges/Dataset/NISwGSP-02_SantaMaria-all",
          tuple(f"{i:02}.jpg" for i in range(1, 6))),
)
# A fixed nonidentity, nonreversal permutation, independent of the file content.
SHUFFLES = {4: [2, 0, 3, 1], 5: [2, 4, 0, 3, 1]}
PAPER, INK, MUTED, RULE = "#f7f7f2", "#142d32", "#4e6669", "#c0cdca"
TEAL, COPPER = "#006f69", "#ab4f22"
METRICS = ("exposure_dn_before", "exposure_dn_after", "ghost_gradient_before", "ghost_gradient_after")
CSV_KEYS = ("scene_id", "input_count", "width", "height", "projection", *METRICS,
            "exposure_reduction_dn", "ghost_gradient_reduction", "total_seconds",
            "shuffle_seconds", "shuffle_pass", "shuffle_image_mae_dn")


@lru_cache(maxsize=40)
def font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def label(draw, xy, message, size=20, *, color=INK, bold=False):
    draw.text(xy, message, fill=color, font=font(size, bold), anchor="lt")


def to_pil(image, wh):
    interp = cv2.INTER_AREA if wh[0] <= image.shape[1] else cv2.INTER_CUBIC
    resized = cv2.resize(image, wh, interpolation=interp)
    return Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))


def fit(shape, max_w, max_h):
    h, w = shape[:2]
    scale = min(max_w / w, max_h / h)
    return max(1, round(w*scale)), max(1, round(h*scale))


def choose_detail(a, b, seam):
    """Pick one informative co-located detail near a real ownership boundary.

    Measure inter-render Sobel disagreement on a common small grid. Search
    fixed-size windows, with a mild preference for overlapping seam pixels.
    This illustrative ROI is never used to calculate benchmark scores.
    """
    h, w = seam.shape
    size = fit((h, w), 920, 620)
    ga, gb = (cv2.cvtColor(cv2.resize(im, size, interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2GRAY) for im in (a, b))
    dx = cv2.Sobel(ga, cv2.CV_32F, 1, 0) - cv2.Sobel(gb, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(ga, cv2.CV_32F, 0, 1) - cv2.Sobel(gb, cv2.CV_32F, 0, 1)
    energy = cv2.magnitude(dx, dy).clip(0, 128)
    native_w = max(1, min(w, round(min(0.24*w, 0.65*h, 720))))
    native_h = max(1, min(h, round(native_w*.46)))
    ww = max(1, round(native_w*size[0]/w)); hh = max(1, round(native_h*size[1]/h))
    score = cv2.boxFilter(energy, -1, (ww, hh), normalize=True)
    # Downscale a dilated real seam so thin lines cannot disappear.
    seam_grid = cv2.resize(seam, size, interpolation=cv2.INTER_AREA) > 0
    near = cv2.boxFilter(seam_grid.astype(np.float32), -1, (ww, hh))
    score *= np.where(near > 0, 1.35, 1.).astype(np.float32)
    # Only center windows completely inside the image.
    margin_x, margin_y = (ww+1)//2, (hh+1)//2
    allowed = score[margin_y:max(margin_y+1,size[1]-margin_y),
                    margin_x:max(margin_x+1,size[0]-margin_x)]
    gy, gx = np.unravel_index(allowed.argmax(), allowed.shape)
    x = np.clip(round((gx+margin_x+.5)*w/size[0]-native_w/2), 0, w-native_w)
    y = np.clip(round((gy+margin_y+.5)*h/size[1]-native_h/2), 0, h-native_h)
    return [int(x), int(y), native_w, native_h]


def scene_figure(scene, row, before, after, crop):
    full_w, full_h = 1752, 960
    pad, strip = 38, 62
    pw, ph = fit(after.shape, full_w, full_h)
    dx = pad+(full_w-pw)//2
    header_h, gap, zoom_title, zoom_h, footer_h = 160, 12, 65, 395, 135
    width = full_w+2*pad
    height = header_h+2*(strip+ph+gap)+zoom_title+zoom_h+footer_h
    card = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(card)
    label(d, (pad, 27), f"XIYUAN   /   FIELD BENCHMARK     •     07.{row['scene_no']:02}", 22, color=TEAL, bold=True)
    label(d, (pad, 67), scene.title, 62, bold=True)
    meta = f"{row['input_count']} frames    /    {row['width']} × {row['height']} px    /    {row['projection']}"
    d.text((width-pad, 116), meta, font=font(24), fill=MUTED, anchor="rb")
    y = header_h
    x0, y0, cw, ch = crop
    for idx, (im, mark, name, accent) in enumerate((
        (before, "A", "Feather blend   /   uncorrected exposures", COPPER),
        (after,  "B", "Global gains   /   optimal cuts + multi-band", TEAL),
    )):
        d.line((pad,y,width-pad,y), fill=RULE, width=2)
        d.rounded_rectangle((pad,y+13,pad+40,y+50),radius=5,fill=accent)
        label(d,(pad+11,y+19),mark,22,color="white",bold=True)
        label(d,(pad+55,y+20),name,25,bold=True)
        d.text((width-pad,y+39),"MATCHED FIELD OF VIEW",font=font(17),fill=MUTED,anchor="rb")
        y += strip
        card.paste(to_pil(im, (pw,ph)),(dx,y))
        sx, sy = pw/im.shape[1], ph/im.shape[0]
        bb = (dx+round(x0*sx), y+round(y0*sy), dx+round((x0+cw)*sx)-1, y+round((y0+ch)*sy)-1)
        d.rectangle(bb, outline="#122326", width=5)
        d.rectangle(bb, outline="#ffe398", width=2)
        y += ph+gap
    label(d,(pad,y+16),"DETAIL    /    identical source-pixel window",28,bold=True)
    d.text((width-pad,y+44),f"x {x0}   y {y0}   /   {cw} × {ch} px",font=font(21),fill=MUTED,anchor="rb")
    y += zoom_title
    zw = (full_w-gap)//2
    for k,(im,tag,accent) in enumerate(((before,"A",COPPER),(after,"B",TEAL))):
        # Preserve aspect ratio even when output mosaics are extremely tall/thin.
        crop_array = im[y0:y0+ch,x0:x0+cw]
        zp = fit(crop_array.shape,zw,zoom_h)
        zx,zy=pad+k*(zw+gap)+(zw-zp[0])//2,y+(zoom_h-zp[1])//2
        card.paste(to_pil(crop_array,zp), (zx,zy))
        d.rectangle((zx,zy,zx+45,zy+38),fill=accent)
        label(d,(zx+12,zy+7),tag,22,color="white",bold=True)
    y+=zoom_h+24
    d.line((pad,y,width-pad,y),fill=RULE,width=2)
    for x, caption, value in (
        (pad, "OVERLAP EXPOSURE / DN",f"{row[METRICS[0]]:.2f}  →  {row[METRICS[1]]:.2f}"),
        (pad+475,"GRADIENT RESIDUAL",f"{row[METRICS[2]]:.2f}  →  {row[METRICS[3]]:.2f}"),
        (pad+935,"PIPELINE / SECONDS",f"{row['total_seconds']:.2f}"),
        (pad+1355,"SHUFFLED RE-RUN","PASS" if row["shuffle_pass"] else "CHECK"),
    ):
        label(d,(x,y+17),caption,18,color=MUTED,bold=True)
        label(d,(x,y+46),value,35,color=TEAL,bold=True)
    target=OUT/"figures"/f"{scene.id}.png"
    target.parent.mkdir(exist_ok=True)
    card.save(target,compress_level=6)


def overview(rows):
    # Paired rows share one scale, not a cropped/deformed "widescreen" template.
    width, pad, gutter = 2016, 44, 24
    half=(width-2*pad-gutter)//2
    photo_dims=[fit((r["height"],r["width"]),half,615) for r in rows]
    title_h, row_h=220,105
    total=title_h+sum(row_h+h+35 for _,h in photo_dims)+75
    card=Image.new("RGB",(width,total),PAPER); d=ImageDraw.Draw(card)
    label(d,(pad,28),"XIYUAN    /    ORDER 07                                   OFFLINE FIELD STUDY    •    05 SCENES",22,color=TEAL,bold=True)
    label(d,(pad,74),"Multi-frame panorama atlas",69,bold=True)
    label(d,(pad,175),"A    Uncorrected feather",24,color=COPPER,bold=True)
    label(d,(pad+half+gutter,175),"B    Global gains + optimal seam + multi-band",24,color=TEAL,bold=True)
    y=title_h
    for r,(pw,ph),s in zip(rows,photo_dims,SCENES):
        d.line((pad,y,width-pad,y),width=2,fill=RULE)
        label(d,(pad,y+16),f"{r['scene_no']:02}    {s.title}",40,bold=True)
        label(d,(pad,y+70),f"{r['input_count']} frames   /   {r['width']} × {r['height']} px   /   {r['projection']}",19,color=MUTED)
        metrics=(f"Exposure   {r[METRICS[0]]:.2f} → {r[METRICS[1]]:.2f} DN     •     "
                 f"Gradient   {r[METRICS[2]]:.2f} → {r[METRICS[3]]:.2f}     •     Shuffle   "
                 +("PASS" if r["shuffle_pass"] else "CHECK"))
        d.text((width-pad,y+79),metrics,font=font(20,True),fill=TEAL,anchor="rb")
        y+=row_h
        for k,p in enumerate(("traditional.png","final.png")):
            im=read_image(OUT/"scenes"/s.id/p)
            card.paste(to_pil(im,(pw,ph)), (pad+k*(half+gutter)+(half-pw)//2,y))
            del im
        y+=ph+35
    label(d,(pad,y+4),"Same coordinates and scale within every pair. Native-resolution crops and shuffle evidence in the individual plates and summary.json.",21,color=MUTED)
    card.save(OUT/"multi_pano_5_overview.png",compress_level=6)


def canonical_tree(edges, indices):
    return sorted(sorted((indices[i], indices[j])) for i,j,*_ in edges)


def pixel_mae(a, b):
    if a.shape != b.shape:
        return None
    return sum(cv2.absdiff(a[y:y+256], b[y:y+256]).sum(dtype=np.float64)
               for y in range(0, a.shape[0], 256)) / a.size


def fingerprint():
    names = ["multi_stitch.py", "multi_geometry.py", "multi_input.py", "multi_photometry.py", "optimal_seam.py", "multiband.py", "default.yaml"]
    digest=hashlib.sha256()
    for n in names:
        digest.update(n.encode()+b"\x00")
        digest.update((ROOT/"xiyuan_mvp"/n).read_text(encoding="utf-8-sig").encode())
    return digest.hexdigest()


def evaluate(scene, index, version):
    from xiyuan_mvp.multi_stitch import stitch_many
    dest = OUT/"scenes"/scene.id
    dest.mkdir(exist_ok=True,parents=True)
    paths = [DATA/scene.source/n for n in scene.names]
    print(f"[{index}/5] {scene.title}: native stitch",flush=True)
    t = perf_counter()
    result = stitch_many(paths, measure_quality=True)
    sec = perf_counter()-t
    m = result.metrics
    before, after, seam = result.traditional_image, result.final_image, result.seam_mask
    if before.shape!=after.shape or seam.shape!=after.shape[:2] or not cv2.countNonZero(seam):
        raise ValueError(f"{scene.id}: inconsistent result or missing seam")
    crop = choose_detail(before, after, seam)
    write_image(dest/"traditional.png",before)
    write_image(dest/"final.png",after)
    write_image(dest/"combined_seam_mask.png",seam)
    white_clip = [float(np.mean(im[::3,::3].min(axis=2)>=254)) for im in (before,after)]
    h,w = after.shape[:2]
    del result, before, seam
    gc.collect()
    perm = SHUFFLES[len(paths)]
    print(f"  shuffled re-stitch: {perm}",flush=True)
    t=perf_counter()
    trial=stitch_many([paths[i] for i in perm],measure_quality=False)
    shuffle_sec=perf_counter()-t
    sm=trial.metrics
    diff=pixel_mae(after,trial.final_image)
    ids=list(range(len(paths)))
    tree=canonical_tree(m["sequence_tree_edges"],ids)
    trial_tree=canonical_tree(sm["sequence_tree_edges"],perm)
    order=list(map(int,m["sequence_order"]))
    trial_order=[perm[j] for j in sm["sequence_order"]]
    center,trial_center=m["sequence_center"],perm[sm["sequence_center"]]
    passed=(order==trial_order and tree==trial_tree and center==trial_center and diff is not None and diff<=1.)
    row=dict(scene_id=scene.id,scene_no=index,source=scene.source,
             input_count=len(paths),inputs=[{"name":p.name,"sha256":sha256(p)} for p in paths],
             width=w,height=h,projection=m["sequence_projection"],sequence_order=order,
             sequence_center=int(center),projection_vertical=m["sequence_vertical_model"],
             canvas_scale=m["sequence_scale"],focal_px=m["sequence_focal_px"],
             uncropped_canvas_wh=m["sequence_canvas_size"],crop_ltrb=m["sequence_crop"],
             highlight_knee=m["sequence_highlight_knee"],highlight_peak=m["sequence_highlight_peak"],
             tree_edges_inliers=m["sequence_tree_edges"],
             gains_bgr=m["sequence_gains"],exposure_overlap_pairs=m["exposure_overlap_pairs"],
             gradient_sample_count=m["ghost_sample_count"],total_seconds=round(sec,4),
             shuffle_seconds=round(shuffle_sec,4),shuffle_pass=bool(passed),
             shuffle_permutation=perm,shuffle_order_original_indices=trial_order,
             shuffle_tree_original_indices=trial_tree,shuffle_center_original_index=int(trial_center),
             shuffle_image_mae_dn=None if diff is None else float(diff),detail_xywh=crop,
             final_png_sha256=sha256(dest/"final.png"),engine_sha256=version,
             white_clip_fraction_before=white_clip[0],white_clip_fraction_after=white_clip[1],
             combined_seam_mask=(dest/"combined_seam_mask.png").relative_to(OUT).as_posix(),
             **{key:float(m[key]) for key in METRICS})
    row["exposure_reduction_dn"]=row[METRICS[0]]-row[METRICS[1]]
    row["ghost_gradient_reduction"]=row[METRICS[2]]-row[METRICS[3]]
    del trial
    gc.collect()
    scene_figure(scene,row,read_image(dest/"traditional.png"),after,crop)
    write_json(dest/"evaluation.json",row)
    print(f"  {w}x{h} | {sec:.2f}s | shuffle={passed} MAE={diff} | "
          f"exposure {row[METRICS[0]]:.3f}->{row[METRICS[1]]:.3f} | "
          f"gradient {row[METRICS[2]]:.3f}->{row[METRICS[3]]:.3f}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene",choices=[s.id for s in SCENES],action="append")
    args=parser.parse_args()
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    version=fingerprint()
    for i,s in enumerate(SCENES,1):
        if not args.scene or s.id in args.scene:
            evaluate(s,i,version)
    if fingerprint()!=version:
        raise SystemExit("Engine files changed during the run; restart before publishing.")
    paths=[OUT/"scenes"/s.id/"evaluation.json" for s in SCENES]
    if not all(p.is_file() for p in paths):
        return
    rows=[json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if any(r["engine_sha256"]!=version for r in rows):
        print("Pending scenes from another engine fingerprint; rebuild all before publishing.")
        return
    with (OUT/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=CSV_KEYS,extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)
    write_json(OUT/"summary.json",dict(schema_version=1,engine_sha256=version,evaluator_sha256=hashlib.sha256(
        Path(__file__).read_text(encoding="utf-8-sig").encode()).hexdigest(),
        environment={"python":platform.python_version(),"opencv":cv2.__version__,"numpy":np.__version__,
                     "opencv_threads":cv2.getNumThreads(),"opencl":False},
        protocol={"inputs":"Local original files, no resizing or synthetic exposure changes in the evaluator.",
        "A":"Exactly the same estimated transforms and supported crop as B; ungained, distance-feathered sources.",
        "crop":"Both outputs use one rectangle supported at every pixel. Auto prefers a near-tie wide rectangle only when it retains at least 90% of the maximum supported rectangle area.",
        "B":"Global per-channel gains with a shared highlight shoulder, smooth-surface harmonization, optimal ownership seams, Laplacian multi-band fusion. No AI retouch.",
        "exposure_dn":"Area-weighted overlap mean color offsets (absolute paired channel-mean differences) before/after the rounded gain LUT including its shared highlight shoulder, on the same untrimmed sampled support; excludes later spatial harmonization. DN in 8-bit space.",
        "ghost_gradient":"Same textured overlap pixels for A/B. Mean minimum L2 distance from the output luminance Sobel/8 vector to any valid raw-source vector, normalized by local 3x3 luminance (floor 16 DN) and scaled to 128 DN. Not an object count or ground-truth motion.",
        "shuffle":"Full independent rematch and re-render after fixed permutation: require same labelled undirected spanning tree, same spatial order and center, exact size and <=1.0 DN full-image MAE.",
        "white_clip_fraction":"Fraction with all three channels >=254 in the common cropped panorama, sampled every third row/column.",
        "timing":"Wall time from paths through both blends, common crop and metric sampling; excludes PNG/report I/O. Shuffle is timed separately without quality sampling.",
        "detail":"Same annotated rectangle on A and B; chosen for high local Sobel disagreement near a true ownership seam. Benchmark metrics are independent of this illustrative ROI."},
        scenes=rows))
    overview(rows)
    if not all(r["shuffle_pass"] for r in rows):
        raise SystemExit("Shuffle comparison failed; inspect summary.json")
    print(f"Wrote five comparison plates, atlas, and paired measurements. Engine SHA256: {version}",flush=True)


if __name__ == "__main__":
    main()
