"""Offline Order 5A: original PNGs -> shared LoFTR/RANSAC -> three panoramas.

Run from the project root: .venv/Scripts/python.exe outputs/order5a-apap-20261128/eval_apap_parallax.py
No network or generative model is used. All rectangles and landmarks are in native A/B pixels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import platform
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "outputs/midterm-survey"
CACHE = ROOT / ".work/order5a-eval/evidence"
sys.path.insert(0, str(ROOT))
from xiyuan_mvp import registration as reglib
from xiyuan_mvp.blending import feather_blend
from xiyuan_mvp.config import load_config
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.multiband import multiband_blend
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.run_io import sha256

# Identified on the archived pre-APAP panoramas and fixed before rendering.
# (title, primary native-A rectangle xywh, secondary rectangle, primary subject, secondary subject).
CASES = {
    "rew-anap-intersection-88514d1e": ("路口", (474,12,600,375), (310,337,690,200), "屋脊与红砖立面", "路沿与低处立面"),
    "ges-ges-18-railstation-1-3afa9293": ("站台", (215,2130,936,585), (3,3280,740,215), "金属台沿、沟盖与警示条", "盲道砖与白色边线"),
    "rew-apap-railtracks-76259972": ("铁轨", (940,0,920,575), (1380,640,600,174), "远景吊车与桁架", "近景道岔"),
    "lpc-cup-e95e0f77": ("庭院", (0,165,245,153), (80,90,380,110), "杯缘与台面", "远景屋檐与树干"),
    "rew-fcase-guardbar-e6936384": ("弯道", (586,310,520,325), (670,647,490,142), "红白隔离桩列", "桩基与路沿"),
    "ges-apap-01-garden-b6f9916a": ("花园", (1010,1830,1080,675), (2040,470,1100,319), "路沿与路面黄线", "后方红砖屋脊"),
    "rew-rew-wall-de776f7d": ("石墙", (680,552,595,372), (680,199,595,173), "石墙基座与斜砖缝", "上方拱券"),
    "openpano-example-data-cmu0-ca577bf1": ("CMU 校园", (934,26,600,375), (766,495,700,203), "楼顶与树冠", "草坪与树影"),
}
LANDMARKS = {
    "rew-anap-intersection-88514d1e": [
        ("屋脊石檐下缘红砖转角", (689.6,126.0), (241.5,41.5)),
        ("立面白腰线与边柱交会", (856.0,358.0), (411.5,296.8)),
    ],
    "ges-ges-18-railstation-1-3afa9293": [
        ("警示条首根深色斜条底角", (616.8,2646.7), (1607.6,2610.4)),
    ],
}
WEIGHTS = ROOT / "models/torch/hub/checkpoints/loftr_outdoor.ckpt"
if not WEIGHTS.is_file():
    WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/loftr_outdoor.ckpt"



def parameters():
    config = load_config()
    config["registration"].update(method="loftr", warp_mode="apap", loftr_device="cpu",
                                  loftr_weights=str(WEIGHTS), loftr_max_size=640)
    return config


def estimate(cid, a, b, cfg, fingerprint, *, reuse=False, save=False):
    # Cache keys invalidate on observations, extractor/consensus code and all
    # matcher parameters; render-only APAP knobs are intentionally not included.
    files = [ARCHIVE/cid/f"input_{v}.png" for v in "ab"]
    key = hashlib.sha256(json.dumps([fingerprint, [sha256(p) for p in files],
                    {k:v for k,v in cfg.items() if k != "apap"}],sort_keys=True).encode()).hexdigest()
    path = CACHE / f"{cid}.npz"
    if reuse and path.exists():
        with np.load(path,allow_pickle=False) as z:
            if str(z["key"]) == key:
                ev = reglib.RegistrationEvidence(z["h"],z["a"],z["b"],z["preview"],json.loads(str(z["metrics"])))
                return ev, float(z["seconds"])
    t = perf_counter()
    ev = reglib.estimate_registration(a, b, cfg)
    sec = perf_counter() - t
    if save:
        CACHE.mkdir(exist_ok=True,parents=True)
        np.savez(path, key=key, h=ev.homography_b_to_a, a=ev.pts_a, b=ev.pts_b,
                 preview=ev.match_image, metrics=json.dumps(ev.metrics), seconds=sec)
    return ev, sec


def environment():
    import torch
    import kornia
    from xiyuan_mvp import loftr
    if not WEIGHTS.is_file():
        raise FileNotFoundError("Local LoFTR outdoor checkpoint is required")
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    # No download path: weights is always a verified local file.
    loftr._model("outdoor", "cpu", str(WEIGHTS))
    return {"opencv":cv2.__version__,"kornia":kornia.__version__,"torch":torch.__version__,
            "numpy":np.__version__,"python":platform.python_version(),"threads":4,
            "weights_sha256":sha256(WEIGHTS),"loftr_sha256":sha256(loftr.__file__),
            "estimator_sha256":hashlib.sha256(("".join(inspect.getsource(getattr(reglib,n))
                       for n in ("_multiplane_consensus","_estimate_registration","_resize_for_features"))).encode()).hexdigest()}


def common_alignment_metrics(g, p):
    """True source residuals BEFORE blending on the SAME valid pixels for both warps."""
    mask = cv2.erode(cv2.bitwise_and(g.overlap_mask,p.overlap_mask),np.ones((5,5),np.uint8),
                     borderType=cv2.BORDER_CONSTANT,borderValue=0)
    count = cv2.countNonZero(mask)
    if not count:
        raise RuntimeError("No common valid source support")
    scores = []
    for reg in (g,p):
        mae = grad = 0.
        for y in range(0,mask.shape[0],160):
            y2=min(y+160,mask.shape[0]); v=mask[y:y2]!=0
            if not v.any():
                continue
            a,b=reg.canvas_a,reg.canvas_b
            mae += cv2.absdiff(a[y:y2],b[y:y2])[v].sum(dtype=np.float64)
            # Derivatives of the difference == difference of the derivatives.
            top,bottom=max(0,y-1),min(mask.shape[0],y2+1)
            aa,bb=(cv2.cvtColor(im[top:bottom],cv2.COLOR_BGR2GRAY) for im in (a,b))
            diff = cv2.subtract(aa,bb,dtype=cv2.CV_32F)
            for dx,dy in ((0,1),(1,0)):
                sobel = cv2.Sobel(diff,cv2.CV_32F,dx,dy,ksize=3,scale=1./8)
                grad += np.abs(sobel[y-top:y2-top][v]).sum(dtype=np.float64)
        scores.append((mae/(3*count),grad/count))
    return count,scores


def seam_metrics(reg, output, owner):
    """Measure every 4-neighbour link crossing the TRUE partition exactly once."""
    va,vb=reg.mask_a!=0,reg.mask_b!=0
    other=vb & ~owner
    overlap=reg.overlap_mask!=0
    line=np.zeros(va.shape,bool)
    n=0
    jump=source_jump=0.
    for u,v in ((np.s_[:, :-1],np.s_[:, 1:]),(np.s_[:-1,:],np.s_[1:,:])):
        f=(owner[u] & other[v]) & (overlap[u] | overlap[v])
        r=(other[u] & owner[v]) & (overlap[u] | overlap[v])
        edges=f | r
        line[u] |= edges
        line[v] |= edges
        n += np.count_nonzero(edges)
        jump += cv2.absdiff(output[u][edges],output[v][edges]).sum(dtype=np.float64) if edges.any() else 0.
        if f.any():
            source_jump += cv2.absdiff(reg.canvas_a[u][f],reg.canvas_b[v][f]).sum(dtype=np.float64)
        if r.any():
            source_jump += cv2.absdiff(reg.canvas_b[u][r],reg.canvas_a[v][r]).sum(dtype=np.float64)
    line &= overlap
    cost = np.abs(reg.canvas_a[line].astype(np.int16)-reg.canvas_b[line]).mean() if line.any() else None
    return {"seam_output_jump_dn":jump/(3*n) if n else None,
            "seam_source_jump_dn":source_jump/(3*n) if n else None,
            "seam_colocated_source_mae_dn":float(cost) if cost is not None else None,
            "seam_links":int(n)}


def feather_owner(reg):
    da,db=(cv2.distanceTransform(m,cv2.DIST_L2,5) for m in (reg.mask_a,reg.mask_b))
    return (reg.mask_a!=0) & ((da>=db) | (reg.mask_b==0))


def render_fusion(reg, method, cfg):
    t=perf_counter()
    if method=="feather":
        output=feather_blend(reg)
        sec=perf_counter()-t
        owner=feather_owner(reg)
    else:
        # Exact Order #1 path; retain the hard labels that fuse_optimal otherwise discards.
        owner,other,line=optimal_seam(reg.canvas_a,reg.canvas_b,reg.mask_a,reg.mask_b)
        del other,line
        output=multiband_blend(reg.canvas_a,reg.canvas_b,reg.mask_a,reg.mask_b,owner,
                               levels=cfg["clear_fusion"]["multiband_levels"])
        sec=perf_counter()-t
    seam=seam_metrics(reg,output,owner)
    union=cv2.bitwise_or(reg.mask_a,reg.mask_b)
    outside_changed=exclusive_changed=0
    for y in range(0,union.shape[0],192):
        s=np.s_[y:y+192,:]
        outside_changed+=int(np.any(output[s][union[s]==0],axis=1).sum())
        for img,own,other in ((reg.canvas_a,reg.mask_a,reg.mask_b),(reg.canvas_b,reg.mask_b,reg.mask_a)):
            m=(own[s]!=0)&(other[s]==0)
            exclusive_changed+=int(np.any(output[s][m]!=img[s][m],axis=1).sum())
    _,hier=cv2.findContours(reg.mask_b,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    holes=np.count_nonzero(hier[0,:,3]>=0) if hier is not None else 0
    return output,dict(fusion_s=sec,exclusive_changed=exclusive_changed,
                       nonblack_outside=outside_changed,interior_mask_holes=int(holes),**seam)


def to_rgb(im):
    return Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))


def windows(output,transform,case):
    dx,dy=transform[:2,2].astype(int)
    out=[]
    for x,y,w,h in case[1:3]:
        x+=dx; y+=dy
        if x<0 or y<0 or x+w>output.shape[1] or y+h>output.shape[0]:
            raise ValueError("Audit window not on real registered canvas")
        out.append(to_rgb(np.ascontiguousarray(output[y:y+h,x:x+w])))
    return out


def save_preview(previews, im):
    h,w=im.shape[:2]; scale=min(1050/w,580/h,1.)
    previews.append(to_rgb(cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)))


def font(n,bold=False):
    for name in (("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name,n)
        except OSError:
            continue
    return ImageFont.load_default()


def figure(cid,index,case,crops,previews,row):
    width,col=2016,672
    sheet=Image.new("RGB",(width,790),"#152331")
    d=ImageDraw.Draw(sheet)
    title,_,_,focus,secondary=case
    d.text((16,2),f"{index:02d} / 08   {title}   ·   {focus}",font=font(28,True),fill="white")
    d.text((1220,8),cid,font=font(20),fill="#acbfcc")
    d.text((16,46),f"同组内点 RMSE   {row['global_rmse_px']:.2f} → {row['apap_rmse_px']:.2f} px     ｜     共同重叠 MAE   {row['global_mae_dn']:.2f} → {row['apap_mae_dn']:.2f} DN     ｜     折叠单元   {row['folded_cells']}",font=font(21),fill="#cee1e9")
    mode_label = "APAP 局部网格" if row["warp_mode_applied"] == "apap" else "APAP 回退全局"
    methods=("01  全局单应性  /  传统羽化","02  全局单应性  /  避障切缝 + 多频段",f"03  {mode_label}  /  避障切缝 + 多频段")
    for i,(ims,label,color) in enumerate(zip(crops,methods,("#344655","#3e4c60","#16685e"))):
        x=i*col
        d.rectangle((x,90,x+col-1,129),fill=color)
        d.text((x+12,93),label,font=font(22,True),fill="white")
        sheet.paste(ims[0].resize((col,420),Image.Resampling.LANCZOS),(x,130))
        d.text((x+12,552),"补窗  /  "+secondary,font=font(20),fill="#bad6df")
        sheet.paste(ims[1].resize((col,195),Image.Resampling.LANCZOS),(x,591))
    dest=HERE/"figures"; dest.mkdir(exist_ok=True)
    sheet.save(dest/(cid+".png"))
    review=HERE/"review"; review.mkdir(exist_ok=True)
    w,h=previews[0].size
    contact=Image.new("RGB",(w*3,h+32),"#152331"); pen=ImageDraw.Draw(contact)
    for i,p in enumerate(previews):
        pen.text((w*i+5,5),methods[i],font=font(15),fill="white")
        contact.paste(p,(w*i,32))
    contact.save(review/(cid+".jpg"),quality=94)


def landmarks(cid,reg,model):
    records=[]
    for name,a,b in LANDMARKS.get(cid,[]):
        bpts=np.array([b],dtype=float)
        h=cv2.perspectiveTransform(bpts[:,None],reg.homography_b_to_a)[0,0]
        p=model.project_b_to_a(bpts)[0]
        records.append({"feature":name,"native_a":a,"native_b":b,"h_projected_a":h.tolist(),
                        "apap_projected_a":p.tolist(),"h_residual_px":float(np.linalg.norm(h-a)),
                        "apap_residual_px":float(np.linalg.norm(p-a))})
    return records


def platform_edge_audit(global_reg, local_reg):
    """Independent rail-lip audit: vertical offset of a bright/dark metal edge.
    
    Fixed scanlines straddle the historical step in native A. The short, high-contrast
    bright cap against the dark metal web is unique in each search interval.
    Neither the samples nor this measurement are supplied to any registration stage.
    """
    dx,dy=global_reg.canvas_transform[:2,2].astype(int)
    xs=np.arange(320,501,5)
    samples=[]; contrasts=[]; valid=np.ones(len(xs),bool)
    for reg,im in ((global_reg,global_reg.canvas_a),(global_reg,global_reg.canvas_b),
                   (local_reg,local_reg.canvas_b)):
        positions=[]; peaks=[]
        for i,x in enumerate(xs):
            y=round(2195+.25*x)
            crop=np.s_[dy+y-28:dy+y+29,dx+x-3:dx+x+4]
            valid[i] &= bool(reg.overlap_mask[crop].all())
            intensity=cv2.cvtColor(im[crop],cv2.COLOR_BGR2GRAY).mean(axis=1)
            contrast=intensity[:-4]-intensity[4:]
            j=int(np.argmax(contrast))
            positions.append(y-28+j+2)
            peaks.append(contrast[j])
        samples.append(np.asarray(positions)); contrasts.append(peaks)
    contrast=np.asarray(contrasts); valid &= (contrast>=60).all(axis=0)
    if not valid.any():
        return {"sample_count":0}
    ref,h,p=(s[valid] for s in samples)
    return {"feature":"亮色台沿盖板和黑色金属腹板之间的边缘",
            "native_a_x":xs[valid].tolist(),"y_a":ref.tolist(),"y_b_h":h.tolist(),"y_b_apap":p.tolist(),
            "sample_count":int(valid.sum()),"min_edge_contrast_dn":float(contrast[:,valid].min()),
            "global_median_vertical_gap_px":float(np.median(np.abs(h-ref))),
            "apap_median_vertical_gap_px":float(np.median(np.abs(p-ref))),
            "protocol":"Native A x=320..500 step 5, y=round(2195+.25*x) +/-28 px. In each 7-px-wide grayscale column profile pick centre of strongest 4-px downward intensity drop. Require common full valid support and >=60 DN edge contrast in all three profiles; report median absolute vertical gap, not 2-D landmark error."}


def evaluate(cid,index,cfg,fingerprint,args):
    a,b=(read_image(ARCHIVE/cid/f"input_{v}.png") for v in "ab")
    c=cfg["registration"]
    evidence,et=estimate(cid,a,b,c,fingerprint,reuse=args.reuse_estimates,save=args.save_estimates)
    regs=[]; times=[]
    for name in ("homography","apap"):
        started=perf_counter()
        reg=reglib.warp_registration(a,b,evidence,{**c,"warp_mode":name})
        regs.append(reg);times.append(perf_counter()-started)
    g,p=regs
    count,(gsource,psource)=common_alignment_metrics(g,p)
    assert np.array_equal(g.canvas_transform,p.canvas_transform)
    m=p.metrics
    row={"case_id":cid,"feature_method":m["feature_method"],"primary_inliers":m["inliers"],
         "warp_inliers":m["rmse_point_count"],"secondary_plane_inliers":m["secondary_plane_inliers"],
         "warp_mode_applied":m["warp_mode_applied"],"folded_cells":m["folded_cells"],
         "global_rmse_px":m["global_rmse_px"],"apap_rmse_px":m["apap_rmse_px"],
         "global_mae_dn":gsource[0],"apap_mae_dn":psource[0],
         "global_gradient_residual":gsource[1],"apap_gradient_residual":psource[1],
         "common_overlap_pixels":count,"shared_estimate_s":et,
         "global_warp_s":times[0],"apap_warp_s":times[1],
         "global_registration_warp_s":et+times[0],"apap_registration_warp_s":et+times[1]}
    crops,previews=[],[]
    for tag,reg,method in (("h_feather",g,"feather"),("h_optimal",g,"optimal"),("apap_optimal",p,"optimal")):
        out,stats=render_fusion(reg,method,cfg)
        row.update({tag+"_"+k:v for k,v in stats.items()})
        crops.append(windows(out,reg.canvas_transform,CASES[cid]))
        save_preview(previews,out)
        del out
    figure(cid,index,CASES[cid],crops,previews,row)
    marks=landmarks(cid,g,p.apap_model)
    detail={"case_id":cid,"native_a_windows_xywh":CASES[cid][1:3],
            "homography_b_to_a":g.homography_b_to_a.tolist(),"canvas_transform":g.canvas_transform.tolist(),
            "global_metadata":g.metrics,"apap_metadata":p.metrics,"visual_landmarks":marks}
    if cid == "ges-ges-18-railstation-1-3afa9293":
        detail["platform_lip_audit"]=platform_edge_audit(g,p)
    if cid == "rew-apap-railtracks-76259972":
        # Native B reference axis through the straight mast of the left crane.
        segment=np.linspace((294.,136.),(292.,335.),64)
        audit={"native_b_endpoints":segment[[0,-1]].tolist(),"sample_count":len(segment),
               "feature":"左塔吊钢桅杆直轴","protocol":"Maximum normal distance of transformed collinear B samples to their transformed endpoint chord, in A pixels. Measures warp-induced bending; not alignment error."}
        for label,points in (("global",cv2.perspectiveTransform(segment[:,None],g.homography_b_to_a)[:,0]),
                             ("apap",p.apap_model.project_b_to_a(segment))):
            chord=points[-1]-points[0];v=points-points[0];length=np.linalg.norm(chord)
            audit[label+"_chord_px"]=float(length)
            audit[label+"_max_bend_px"]=float(np.max(np.abs(v[:,0]*chord[1]-v[:,1]*chord[0]))/length)
        detail["mast_line_audit"]=audit
    print(f"{index}/8 {cid}: RMSE {row['global_rmse_px']:.2f}->{row['apap_rmse_px']:.2f}; "
          f"MAE {gsource[0]:.2f}->{psource[0]:.2f}; folded={m['folded_cells']}",flush=True)
    return row,detail


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-estimates",action="store_true",help="reuse verified local observations and their measured extraction times")
    parser.add_argument("--save-estimates",action="store_true",help="save observations to .work for repeated grid experiments")
    args=parser.parse_args()
    cfg=parameters(); env=environment(); rows=[]; details=[]
    for i,cid in enumerate(CASES,1):
        row,detail=evaluate(cid,i,cfg,env,args)
        rows.append(row);details.append(detail)
    mean_keys=("global_rmse_px","apap_rmse_px","global_mae_dn","apap_mae_dn","global_gradient_residual",
               "apap_gradient_residual","global_registration_warp_s","apap_registration_warp_s","global_warp_s","apap_warp_s")
    mean_keys+=tuple(tag+"_"+metric for tag in ("h_feather","h_optimal","apap_optimal") for metric in
                    ("seam_output_jump_dn","seam_source_jump_dn","seam_colocated_source_mae_dn","fusion_s"))
    means={k:mean(r[k] for r in rows if r[k] is not None) for k in mean_keys}
    means.update(cases=len(rows),apap_applied=sum(r["warp_mode_applied"]=="apap" for r in rows),
                 folded_cells_total=sum(r["folded_cells"] for r in rows))
    with (HERE/"summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    rois=Image.new("RGB",(2016,790*len(rows)))
    for i,cid in enumerate(CASES):
        with Image.open(HERE/"figures"/(cid+".png")) as im:
            rois.paste(im,(0,790*i))
    rois.save(HERE/"apap_parallax_overview.png")
    definition={
        "runs":"Original input PNGs. One LoFTR estimate & primary H plus corroborated secondary RANSAC planes, then two registered canvases; feather vs Order #1 optimal_seam + multiband_blend. No AI inpaint/flow/photometric compensation.",
        "inliers":"Native-A forward Euclidean RMS on identical multi-plane consensus observations (not only tight primary H inliers). No ground truth implied.",
        "common_overlap":"5x5-eroded intersection of both registered overlap masks; exactly the same pixels for both alignment scores.",
        "mae":"Before blending: channel-mean unsigned RGB absolute difference in DN.",
        "gradient":"Before blending: grayscale Sobel 3x3 scaled by 1/8, average abs(dx_A-dx_B)+abs(dy_A-dy_B), DN/px.",
        "seam_output_jump_dn":"After blending: mean RGB absolute jump between opposite sides of every 4-neighbour owner-changing edge touching overlap. Feather uses its 50% weight boundary; not a hard feather seam. Includes scene texture crossing the cut.",
        "seam_source_jump_dn":"Same adjacent opposite-side pairs, but colors sampled in each owning warped source BEFORE blending.",
        "seam_colocated_source_mae_dn":"For comparison with Order #1: preblend source disagreement at the same coordinate on the two-sided cut within overlap.",
        "timing":"Steady loaded CPU LoFTR; registration_warp_s = same measured extraction + multipane RANSAC + that branch's canvas warp & masks; both charged shared estimate. warp_s isolates canvas warp (including anchor A). Disk I/O, model load, figure/metric generation, fusion excluded. Fusion timed separately.",
        "aggregate":"Unweighted arithmetic mean over 8 scenes; folds summed. All source alignment metrics computed at full native resolution, not on graphics.",
        "visual_landmarks":"Independently selected on original unwarped A and B by visual inspection (~1-2 px localization). Never used as fit inputs or to choose a seam. Sparse landmarks, not dense truth.",
        "visual_qc":"Human review of full 3-way panoramas and fixed windows; preserved only for matching pixel-artifact hashes. Exterior black canvas wedges are not interior holes.",
        "historical_148px":"Order #1's 148.81 px equals median disagreement of two global H estimates (SIFT vs archived LoFTR on center-grid samples); it is NOT a measured roof landmark residual.",
    }
    report={"means":means,"definitions":definition,"environment":env,"config":{k:v for k,v in cfg["registration"].items() if k!="loftr_weights"},
            "code_sha256":{name:sha256(ROOT/"xiyuan_mvp"/name) for name in ("registration.py","apap_registration.py","optimal_seam.py","multiband.py","blending.py")},
            "rows":rows,"details":details}
    # Carry over human observations only if the newly rendered pixels are identical.
    # An implementation/parameter change invalidates the corresponding visual review.
    summary_path = HERE/"summary.json"
    old = json.loads(summary_path.read_text("utf-8")) if summary_path.exists() else {}
    for detail in report["details"]:
        cid = detail["case_id"]
        hashes = {name:sha256(HERE/name) for name in (f"figures/{cid}.png", f"review/{cid}.jpg")}
        detail["visual_artifact_sha256"] = hashes
        prev = next((d for d in old.get("details",[]) if d.get("case_id")==cid and
                     d.get("visual_artifact_sha256")==hashes and d.get("visual_qc")), None)
        if prev:
            detail["visual_qc"] = prev["visual_qc"]
    (HERE/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False,ensure_ascii=False)+"\n","utf-8")
    print(json.dumps(means,indent=2),flush=True)


if __name__=="__main__":
    main()
