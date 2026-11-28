"""Rebuild the four-scene, offline 720p camera-sweep experiment.

From the repository root, with PYTHONPATH set to that root:
    python outputs/order14-video-pano-20261128/eval_video_pano.py
Use --prepare-only to generate just the camera fixtures and reference receipts;
--reuse-videos runs the measurements using the existing videos.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json

import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SCENES = ("zijing", "garden", "building", "santamaria")
CAPTIONS = ("Zijing  /  Courtyard", "Garden  /  Tree canopy", "Building  /  Downtown", "Santa Maria  /  Facade")
FRACTIONS = (.5, .5, .80, .59)
W, H, FRAMES, FPS = 1280, 720, 300, 30


def read_bgr(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not decode: {path}")
    return image


def write_png(path, array):
    ok, buf = cv2.imencode(".png", array, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"Could not encode: {path}")
    buf.tofile(path)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def file_hash(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def simulate(scene, source_root):
    order = SCENES.index(scene)
    base = OUT/"fixtures"/scene
    base.mkdir(parents=True, exist_ok=True)
    source = source_root/"outputs"/"order7-multi-pano-20261128"/"scenes"/scene/"final.png"
    photo = read_bgr(source)
    sh, sw = photo.shape[:2]
    scale = max((H + 18)/sh, min(1., 3980/sw))
    pw, ph = round(sw*scale), round(sh*scale)
    scaled = cv2.resize(photo, (pw, ph), interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_CUBIC)
    top = round((ph-H-16)*FRACTIONS[order])
    ref = scaled[top:top+H+16].copy()
    write_png(base/"reference.png", ref)
    seed = 14000+order
    rng = np.random.default_rng(seed)
    blurred = set(map(int, rng.choice(FRAMES, FRAMES//5, replace=False)))
    phase = .34 * order
    rows = []
    video = base/"sweep.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise OSError(f"Cannot write mp4v at {video}")
    try:
        for i in range(FRAMES):
            t = i/(FRAMES-1)
            # Monotone speed varies over ~4x, with integer camera translations.
            u = t - .53*np.sin(2*np.pi*t)/(2*np.pi) + .12*(np.sin(4*np.pi*t+phase)-np.sin(phase))/(4*np.pi)
            x = int(round((pw-W)*u))
            y = 8 + int(round(8*np.sin(2*np.pi*3.25*t+phase)))
            gain = float(.96 + .185*np.sin(2*np.pi*1.1*t+phase) + .065*np.sin(2*np.pi*2.35*t+.8))
            image = ref[y:y+H, x:x+W]
            length = int(rng.choice((21, 27, 33))) if i in blurred else 0
            if length:
                image = cv2.blur(image, (length, 1))
            lut = np.rint(np.arange(256)*gain).clip(0,255).astype(np.uint8)
            writer.write(cv2.LUT(image,lut))
            rows.append({"frame": i, "x": x, "y": y, "gain": round(gain,6), "blur_length": length})
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(video))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != FRAMES or abs(cap.get(cv2.CAP_PROP_FPS)-FPS) > .001:
            raise ValueError(f"Invalid encoded fixture: {video}")
    finally:
        cap.release()
    dump(base/"capture.json", {"seed":seed, "source":source.relative_to(source_root).as_posix(),
         "source_sha256":file_hash(source), "video_sha256":file_hash(video), "source_size":[sw,sh],
         "reference_size":[pw,H+16], "reference_y_in_scaled_source":top,
         "camera_size":[W,H], "fps":FPS,"frame_count":FRAMES,"motion_blurred_count":len(blurred),"trajectory":rows})
    print(f"Prepared {scene}: {pw} x {H+16} world, {FRAMES} x {W}x{H} @ {FPS} fps", flush=True)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    default = ROOT.parent.parent if ROOT.parent.name == ".work" else ROOT
    p.add_argument("--source-root", type=Path, default=default, help="Read-only checkout with Order 7 native photos")
    p.add_argument("--reuse-videos", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    return p.parse_args()




def uniform_baseline(video, count):
    """Uniform sampling + translation registration + traditional N-way distance feather.

    Translation is a strong baseline for our controlled camera. Fit it independently
    from the decoded pixels: high-pass phase correlation (zero-padding prevents cyclic
    aliases), followed by normalized intensity matching around the coarse displacement.
    No capture trajectory, sharpness rejection, per-view gain, seam optimization or
    synthesized border enters this rendering.
    """
    from xiyuan_mvp.multi_photometry import Patch, feather_reference
    from xiyuan_mvp.multi_stitch import _coverage

    ids = np.rint(np.linspace(0, FRAMES-1, count)).astype(int).tolist()
    cap = cv2.VideoCapture(str(video))
    images = []
    try:
        for index in ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Failed decoding {video}:{index}")
            images.append(frame)
    finally:
        cap.release()
    coords = [(0,0)]
    prev_phase = prev_low = None
    for frame in images:
        g = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(np.float32)
        phase = cv2.copyMakeBorder(g-cv2.GaussianBlur(g,(0,0),3),20,20,0,W,cv2.BORDER_CONSTANT)
        low = cv2.GaussianBlur(g,(0,0),5)
        if prev_phase is not None:
            coarse, _ = cv2.phaseCorrelate(phase, prev_phase)
            dx,dy = np.rint(coarse).astype(int)
            # Template is from the predicted common FoV in the later view.
            # Low-pass avoids the shifted correlation peaks of horizontal box blur.
            r = 24
            l,t = max(0,-dx)+r+8, max(0,-dy)+r+8
            end,b = min(W,W-dx)-r-8, min(H,H-dy)-r-8
            if end-l<40 or b-t<40:
                raise ValueError("Uniform views have insufficient common coverage")
            response=cv2.matchTemplate(prev_low[t+dy-r:b+dy+r,l+dx-r:end+dx+r],
                low[t:b,l:end],cv2.TM_CCOEFF_NORMED)
            _,_,_,(sx,sy) = cv2.minMaxLoc(response)
            coords.append((coords[-1][0]+dx+sx-r, coords[-1][1]+dy+sy-r))
        prev_phase,prev_low=phase,low
    xy=np.array(coords)
    xy-=xy.min(axis=0)
    size=tuple(map(int,xy.max(axis=0)+[W,H]))
    full=np.full((H,W),255,np.uint8)
    patches=[Patch(int(x),int(y),im,full) for (x,y),im in zip(xy,images)]
    support=(_coverage(patches,size)>0).astype(np.uint8)*255
    photo=feather_reference(patches,(0,0,*size),lambda: None)
    trans=np.eye(3); trans[:2,2]=xy[0]
    return photo,support,ids,ids[0],trans

def to_reference(photo, mask, track, anchor, transform, ref_shape, wave=None, crop_l=0):
    """Exact camera-anchor translation + inverse of recorded leveling; no fitted evaluation flow."""
    if not np.allclose(transform[:2,:2],np.eye(2),atol=1e-5) or not np.allclose(transform[2],[0,0,1]):
        raise ValueError("Expected native pixel pitch and translation at the anchor")
    loc = track[anchor]
    tx = float(transform[0,2]) - loc["x"]
    ty = float(transform[1,2]) - loc["y"]
    if max(abs(tx-round(tx)),abs(ty-round(ty)))>.01:
        raise ValueError("Non-integral reference anchor")
    oh,ow = ref_shape[:2]
    h,w = photo.shape[:2]
    # Inverse gather onto the world grid; don't interpolate away high frequencies.
    ox = np.arange(ow, dtype=np.int32) + round(tx)
    dy = np.zeros(ow,np.int32) if wave is None else np.asarray(wave,np.int32)[np.clip(ox+crop_l,0,len(wave)-1)]
    oy = np.arange(oh,dtype=np.int32)[:,None] + round(ty) + dy
    valid = (ox>=0) & (ox<w) & (oy>=0) & (oy<h)
    xx, yy = ox.clip(0,w-1), oy.clip(0,h-1)
    return photo[yy,xx], valid & (mask[yy,xx]!=0)


def compare_quality(reference, before, after, valid):
    """Native-grid grayscale SSIM, gain-normalized gradients, longitudinal spatial AE jumps."""
    images = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32) for im in (reference,before,after)]
    support = cv2.erode(valid.astype(np.uint8),np.ones((11,11),np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0)>0
    if support.mean()<.52:
        raise ValueError("Insufficient common ground-truth support")
    def blur(im):
        return cv2.GaussianBlur(im,(11,11),1.5)
    ref = images[0]
    mu = blur(ref)
    var = blur(ref*ref)-mu*mu
    def grad(im):
        a = cv2.Sobel(im,cv2.CV_32F,1,0)
        b = cv2.Sobel(im,cv2.CV_32F,0,1)
        return float(cv2.magnitude(a,b)[support].mean()/im[support].mean())
    gt_grad = grad(ref)
    out = {"common_support_pct":float(100*support.mean()),"reference_gradient":gt_grad}
    for name, im in zip(("uniform","adaptive"), images[1:]):
        m = blur(im)
        v = blur(im*im)-m*m
        cov = blur(im*ref)-m*mu
        ssim = ((2*m*mu+6.5025)*(2*cov+58.5225))/((m*m+mu*mu+6.5025)*(v+var+58.5225))
        out[f"{name}_ssim"] = float(ssim[support].mean())
        g = grad(im)
        out[f"{name}_gradient"] = g
        out[f"{name}_gradient_retention_pct"] = 100*g/gt_grad
        # Mean undulation of output-reference luminance error; same 32 longitude
        # sectors and same photographed pixels for both methods. Not a contrast metric.
        residual = im-ref
        levels = []
        for cols in np.array_split(np.arange(im.shape[1]),32):
            q = slice(int(cols[0]),int(cols[-1])+1)
            use = support[:,q]
            levels.append(float(residual[:,q][use].mean()) if use.any() else np.nan)
        out[f"{name}_ae_jump_dn"] = float(np.nanmean(np.abs(np.diff(levels))))
    out["ae_jump_drop_pct"] = 100*(1-out["adaptive_ae_jump_dn"]/out["uniform_ae_jump_dn"])
    return out


def rounded(d):
    return {k:(round(v,5) if isinstance(v,float) else v) for k,v in d.items()}


def evaluate(scene):
    from xiyuan_mvp.video_panorama import stitch_video_panorama

    scene_dir = OUT/"results"/scene
    scene_dir.mkdir(parents=True, exist_ok=True)
    fix = OUT/"fixtures"/scene
    cap = json.loads((fix/"capture.json").read_text(encoding="utf-8"))
    video = fix/"sweep.mp4"
    if file_hash(video)!=cap["video_sha256"]:
        raise ValueError(f"Unexpected video checksum: {video}")
    track = cap["trajectory"]
    truth = {i for i,t in enumerate(track) if t["blur_length"]!=0}
    start = perf_counter()
    res = stitch_video_panorama(video,scene_dir,target_overlap=.57,reject_blur=True,
                                outpaint_mode="fast_local",straighten=True)
    elapsed = perf_counter()-start
    d = res.selection.diagnostics
    ids = list(map(int,res.selection.indices))
    sharp = np.asarray(d["sharpness_curve"])
    rejected = set(d["rejected_blur_indices"])
    if len(sharp)!=FRAMES or len(sharp)!=d["frame_count"]:
        raise ValueError("Frame diagnostics do not cover the complete stream")
    sm = res.stitch_result.metrics
    if sm["sequence_projection"] != "planar":
        raise ValueError("Unexpected projection for the controlled translation sequence")
    ref = read_bgr(fix/"reference.png")
    new_photo = res.final_image
    new, new_valid = to_reference(new_photo,res.stitch_result.valid_mask,track,
        ids[sm["sequence_center"]],res.stitch_result.registration.canvas_transform,ref.shape,
        sm.get("sequence_wave_shifts"),sm["sequence_crop"][0])
    start = perf_counter()
    old_photo,old_mask,uniform,anchor,t = uniform_baseline(video,len(ids))
    base_s = perf_counter()-start
    write_png(scene_dir/"uniform_feather.png",old_photo)
    old, old_valid = to_reference(old_photo,old_mask,track,anchor,t,ref.shape)
    shape_quality = compare_quality(ref,old,new,old_valid & new_valid)
    overlaps = [((W-abs(track[a]["x"]-track[b]["x"]))*(H-abs(track[a]["y"]-track[b]["y"])))/
                (W*H) for a,b in zip(ids[:-1],ids[1:])]
    record = rounded({
        "scene":scene,"source_frames":int(d["frame_count"]),"fps":float(d["fps"]),"video_width":W,"video_height":H,
        "selected_count":len(ids),"injected_blur_count":len(truth),"rejected_blur_count":len(rejected),
        "blur_true_positive":len(truth & rejected),"blur_false_positive":len(rejected-truth),
        "adaptive_selected_blurred":len(truth & set(ids)),"uniform_selected_blurred":len(truth & set(uniform)),
        "uniform_keyframe_sharpness":float(sharp[uniform].mean()),
        "adaptive_keyframe_sharpness":float(sharp[ids].mean()),
        "keyframe_sharpness_gain_pct":float(100*(sharp[ids].mean()/sharp[uniform].mean()-1)),
        "min_ground_truth_overlap_pct":float(100*min(overlaps)),
        "max_ground_truth_overlap_pct":float(100*max(overlaps)),
        "reference_width":ref.shape[1],"uniform_width":old_photo.shape[1],"adaptive_width":new_photo.shape[1],
        "adaptive_height":new_photo.shape[0],
        "adaptive_horizontal_coverage_pct":float(100*(max(track[i]["x"] for i in ids)-min(track[i]["x"] for i in ids)+W)/ref.shape[1]),
        "adaptive_outpainted_pixels":int((res.stitch_result.valid_mask==0).sum()),
        "adaptive_overlap_before_gain_dn":float(sm["exposure_dn_before"]),
        "adaptive_overlap_after_gain_dn":float(sm["exposure_dn_after"]),
        "remaining_black_border_pixels":int(sm["outpainting"]["remaining_black_pixels"]),
        **shape_quality,"uniform_seconds":base_s,"total_seconds":elapsed,
    })
    dump(scene_dir/"comparison.json", {"metrics":record,"adaptive_indices":ids,"uniform_indices":uniform,
          "ground_truth_overlaps":overlaps,"baseline_registration":"independent adjacent phase-correlation + NCC; translation only",
          "outpainting":sm["outpainting"],"projector":sm["sequence_projection"]})
    print(f"{scene}: "+json.dumps(record,ensure_ascii=False),flush=True)
    return record


def font(size, weight="normal"):
    names = {"normal":["segoeui.ttf","DejaVuSans.ttf"],
             "bold":["segoeuib.ttf","DejaVuSans-Bold.ttf"],
             "mono":["consola.ttf","DejaVuSansMono.ttf"]}[weight]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()

BG="#121922"
PANEL="#1a2532"
LINE="#344554"
TEXT="#f3f6f7"
DIM="#a9b9c5"
MINT="#62ebbb"
GOLD="#ffc77a"
BLUE="#7ab7ff"
SALMON="#f38082"


def label(d,xy,msg,size,color=TEXT,weight="normal",anchor=None):
    d.text(xy,msg,font=font(size,weight),fill=color,anchor=anchor,stroke_width=0)


def graph(draw, rect, values, ids, rejected, color, label_text, right_text, *, known_max=None, mark_blur=False, band=None):
    x,y,w,h = rect
    f = max(14,int(h*.15))
    label(draw,(x,y),label_text,f,DIM,"bold")
    label(draw,(x+w,y),right_text,f,DIM,"mono",anchor="rt")
    t,b = y+f+12,y+h-4
    a = np.asarray(values,dtype=np.float64)
    bottom = min(0, float(np.min(a)))
    high = max(float(known_max or np.max(a)),bottom+1)
    X = np.rint(np.linspace(x,x+w,len(a))).astype(int)
    Y = np.rint(b-(a-bottom)/(high-bottom)*(b-t)).clip(t,b).astype(int)
    if band is not None:
        yt,yb = (round(b-(v-bottom)*(b-t)/(high-bottom)) for v in (band[1],band[0]))
        draw.rectangle((x,yt,x+w,yb),fill="#384346")
    for row in (t,(t+b)//2,b):
        draw.line((x,row,x+w,row), fill=LINE, width=1)
    if mark_blur:
        for i in rejected:
            draw.line((int(X[i]),b-6,int(X[i]),b),fill=SALMON,width=2)
    draw.line(list(zip(X.tolist(),Y.tolist())), fill=color, width=max(2,h//48))
    for i in ids:
        px,py = int(X[i]), int(Y[i])
        rad=max(3,h//26)
        draw.ellipse((px-rad,py-rad,px+rad,py+rad),fill=GOLD,outline=BG,width=1)


def plot_pair(draw, box, d, cap):
    x,y,w,h = box
    gap = 11
    half=(h-gap)//2
    ids=d["selected_indices"]
    graph(draw,(x,y,w,half),d["sharpness_curve"],ids,d["rejected_blur_indices"],MINT,
          "01   FOCUS / FRAME", "yellow: picks   coral: rejected",mark_blur=True)
    # This curve is the OVERLAP WITH THE LAST ACCEPTED FRAME, not a timer.
    # Keep the value at each accepted point before resetting the reference.
    motion = np.asarray(d["displacement_curve"],float)
    motion_y = np.asarray(d["displacement_y_curve"],float)
    overlap = []
    prev = ids[0]
    for i in range(len(motion)):
        overlap.append(100*max(0,1-abs(motion[i]-motion[prev])/W) * max(0,1-abs(motion_y[i]-motion_y[prev])/H))
        if i in ids:
            prev=i
    graph(draw,(x,y+half+gap,w,half),overlap,ids,[],BLUE,"02   OVERLAP / ANCHOR", "0 - 100%   |   band = target", known_max=100,
          band=[100*x for x in d["overlap_range"]])


def fit_paste(sheet,img,box):
    x,y,w,h = box
    im=ImageOps.contain(img.convert("RGB"),(w,h),method=Image.Resampling.LANCZOS)
    dx=x+(w-im.width)//2; dy=y+(h-im.height)//2
    sheet.paste(im,(dx,dy))


def draw_filmstrip(sheet, scene, ids, box):
    x,y,w,h=box
    cap = cv2.VideoCapture(str(OUT/"fixtures"/scene/"sweep.mp4"))
    draw = ImageDraw.Draw(sheet)
    gap=5; tw=(w-gap*(len(ids)-1))//len(ids)
    try:
        for n,i in enumerate(ids):
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,im=cap.read()
            if not ok:
                raise OSError(f"Preview decode failed at frame {i}")
            th=min(round(tw*H/W),h-24)
            tile=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize((tw,th),Image.Resampling.LANCZOS)
            tx=x+n*(tw+gap)
            sheet.paste(tile,(tx,y))
            label(draw,(tx+1,y+th+2),f"F{i:03d}",15,GOLD,"mono")
    finally:
        cap.release()


def render(rows):
    by_scene={r["scene"]:r for r in rows}
    sheet=Image.new("RGB",(2700,3330),BG)
    dr=ImageDraw.Draw(sheet)
    label(dr,(60,40),"XIYUAN    /    COMPUTATIONAL PHOTOGRAPHY LAB",23,MINT,"mono")
    label(dr,(60,75),"From handheld sweep to panorama",76,TEXT,"bold")
    label(dr,(64,181),"FOUR-SCENE FIELD NOTES     /     HD simulation from real photographs     /     Adaptive selection vs. equal-budget uniform feather",29,DIM)
    label(dr,(2640,68),"STUDY   14",36,GOLD,"mono",anchor="rt")
    label(dr,(2640,120),"720P   /   30 FPS",23,DIM,"mono",anchor="rt")

    charts=Image.new("RGB",(2360,1580),BG); dc=ImageDraw.Draw(charts)
    label(dc,(60,40),"ORDER 14     /     SELECTION TELEMETRY",24,MINT,"mono")
    label(dc,(60,83),"Focus and overlap across 1,200 frames",60,TEXT,"bold")
    label(dc,(60,171),"Gold markers: selected keyframes     /     coral ticks: rejected frames     /     overlap: estimated 2D coverage relative to the preceding pick",24,DIM)
    for n,scene in enumerate(SCENES):
        r=by_scene[scene]; sd=OUT/"results"/scene
        d=json.loads((sd/"video_run.json").read_text(encoding="utf-8"))["selection"]
        cap=json.loads((OUT/"fixtures"/scene/"capture.json").read_text(encoding="utf-8"))
        ids=d["selected_indices"]
        y=256+n*745
        dr.rounded_rectangle((42,y,2658,y+725),radius=20,fill=PANEL)
        dr.line((85,y+45,153,y+45),fill=MINT,width=5)
        label(dr,(171,y+27),f"CAPTURE  0{n+1}     /     {r['selected_count']:02d} PICKS",23,MINT,"mono")
        label(dr,(83,y+78),CAPTIONS[n],48,TEXT,"bold")
        label(dr,(85,y+154),f"300 frames  /  {r['rejected_blur_count']} rejected  /  +/-8 px pitch",24,DIM)
        label(dr,(85,y+222),"SELECTED VIEWS   /   IN TEMPORAL ORDER",18,GOLD,"mono")
        draw_filmstrip(sheet,scene,ids,(85,y+257,875,148))
        plot_pair(dr,(85,y+397,875,225),d,cap)
        label(dr,(85,y+663),f"COVERAGE   {r['adaptive_horizontal_coverage_pct']:.1f}%       NATIVE   {r['adaptive_width']} x {r['adaptive_height']}",22,TEXT,"mono")
        dr.line((992,y+32,992,y+690),fill=LINE,width=2)
        for j,(name,tag,fn,color) in enumerate((
            ("A    UNIFORM SAMPLING","RAW FEATHER","uniform_feather.png",DIM),
            ("B    ADAPTIVE SELECTOR","MULTIBAND + LOCAL BORDER FILL","panorama.png",MINT)
        )):
            method=("uniform","adaptive")[j]; cy=y+19+j*352
            label(dr,(1034,cy),name+"    /    "+tag,24,color,"bold")
            label(dr,(2615,cy+1),f"SSIM   {r[method+'_ssim']:.3f}",24,color,"mono",anchor="rt")
            with Image.open(sd/fn) as im:
                fit_paste(sheet,im,(1029,cy+43,1596,298))
        cx=50+(n%2)*1160; cy=240+(n//2)*645
        dc.rounded_rectangle((cx,cy,cx+1138,cy+613),radius=14,fill=PANEL)
        label(dc,(cx+40,cy+29),f"0{n+1}   /   "+CAPTIONS[n],32,TEXT,"bold")
        plot_pair(dc,(cx+42,cy+101,1050,350),d,cap)
        label(dc,(cx+42,cy+469),"F000",19,DIM,"mono"); label(dc,(cx+1092,cy+469),"F299",19,DIM,"mono",anchor="rt")
        label(dc,(cx+42,cy+527),f"{len(ids)} PICKS     /     {r['blur_true_positive']} OF 60 INJECTED BLURS REJECTED    /    {r['total_seconds']:.1f} s",20,GOLD,"mono")
    label(dr,(63,3257),"NATIVE GRID   /   SSIM evaluated only on common photographed pixels. Synthesized border content is excluded from the score.",24,DIM)
    label(dc,(60,1535),"Source: per-frame selector diagnostics. Every capture is 10.0 s; trajectories and injection masks are included with the video fixtures.",22,DIM)
    (OUT/"charts").mkdir(exist_ok=True)
    charts.save(OUT/"charts"/"chart_video_keyframe_diagnostics.png",optimize=False)
    sheet.save(OUT/"video_pano_4_overview.png",optimize=False)


def run_benchmark():
    files = [Path(__file__).resolve(), *(ROOT/"xiyuan_mvp"/(s+".py") for s in (
        "_video_keyframes","video_panorama","multi_stitch","multi_geometry","multi_photometry","outpaint_borders"))]
    fingerprints = {f.relative_to(ROOT).as_posix():file_hash(f) for f in files}
    rows=[]
    for name in SCENES:
        rows.append(evaluate(name))
        gc.collect()
    if fingerprints != {f.relative_to(ROOT).as_posix():file_hash(f) for f in files}:
        raise RuntimeError("Evaluation source was modified during the run; repeat for a consistent receipt.")
    with (OUT/"summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    numeric={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="scene"}
    dump(OUT/"summary.json",{"protocol":{
        "input":"Four deterministic synthetic phone sweeps of real Order 7 photographic panoramas (not camera recordings); 300 x 1280 x 720 frames at 30 FPS.",
        "motion":"Integer translation, nonuniform speed, 8-pixel sinusoidal pitch. Exactly 60 uniformly sampled frames per video receive 21-33px horizontal motion blur; two continuous AE oscillations.",
        "comparison":"Equal #views; uniform frame indices inclusive of endpoints + independent translation registration (padded phase correlation + local NCC) + raw uncorrected N-way distance feather. Adaptive uses no capture truth for rendering.",
        "quality":"Reference-grid comparisons on intersection of both photographed masks eroded 5px. Integer anchor from each camera model and known camera trajectory, reversing the recorded wave shifts. No estimation warp fitted for scoring, intensity matching or horizontal resizing.",
        "ssim":"Native luminance standard SSIM: 11x11 Gaussian, sigma 1.5, data range 255; mean over common support.",
        "gradient":"Mean native Sobel magnitude divided by mean luminance on common support; retention=output/reference (100% matches reference).",
        "ae_jump":"Mean absolute adjacent change in output-minus-reference luma bias across 32 equal-width sectors of the common support (DN).",
        "keyframe_gain":"Mean measured selector sharpness at adaptive indices vs. equal-budget uniform indices; raw frames, not composites.",
        "timing":"Wall-clock seconds; total_seconds includes video decode through exported adaptive panorama and diagnostic files. Fixture synthesis, baseline and scoring are excluded; uniform_seconds covers sampling through feather.",
        "coverage":"Horizontal extent of selected ground-truth camera windows / full reference strip width; padding cannot inflate it."
    },"code_sha256":fingerprints,"scenes":rows,"arithmetic_means":rounded(numeric)})
    render(rows)


if __name__ == "__main__":
    args = options()
    cv2.setNumThreads(min(4, os.cpu_count() or 1))
    if not args.reuse_videos:
        for name in SCENES:
            simulate(name,args.source_root)
    if not args.prepare_only:
        run_benchmark()


