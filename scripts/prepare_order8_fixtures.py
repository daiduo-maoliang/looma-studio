"""Freeze the input-only and evaluation-only sides of the Order 8 benchmark.

Original images/masks from earlier orders are checked against their manifests;
novel C cases use the same native-pixel recipe as A. Real panels share a single
coordinate system (integer translation relative to original image A).
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from skimage import data
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import order2_benchmark as frozen
from xiyuan_mvp.cloud_seam_repair import Square, square_window
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.multiband import multiband_blend
from xiyuan_mvp.optimal_seam import optimal_seam

OUT = ROOT/"outputs/order8-mega-benchmark-20261128/fixtures"
O2 = ROOT/"outputs/order2-gpt26-seam-20261127"
O3 = ROOT/"outputs/order3-full-eval-20261128/fixtures"
O5 = ROOT/"outputs/order5b-sdxl-eval-20261128/kaggle-out"
O5A = ROOT/"outputs/order5a-apap-20261128"
A = frozen.CASES
B = ("brick_wall_003_local_light","brick_wall_005_local_light","dark_wooden_planks_local_11","fine_grained_wood_local_light")
C = ("grass_hard","gravel_hard","coffee_hard","brick03_lit_hard")
R = ("rew-anap-intersection-88514d1e","ges-ges-18-railstation-1-3afa9293","rew-apap-railtracks-76259972","ges-apap-01-garden-b6f9916a","rew-rew-wall-de776f7d","openpano-example-data-cmu0-ca577bf1","rew-fcase-guardbar-e6936384","ges-ges-22-wandaindoor-1-e6cdae8f")

def jread(p):
    return json.loads(p.read_text("utf-8-sig"))

def write(p, raw):
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists() and p.read_bytes()==raw:
        return
    tmp=p.with_name(p.name+".prepare-tmp")
    tmp.write_bytes(raw)
    tmp.replace(p)

def save_json(p,value):
    write(p,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())

def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else x.read_bytes()).hexdigest()

def require(check, message):
    if not check:
        raise ValueError(message)

def pixels(p,gray=False):
    return cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)

def put(row,part,name,value,expected=None):
    key=f"{part}/{row['id']}/{name}.png"
    if isinstance(value,Path):
        raw=value.read_bytes()
        row["sources"][key]=value.relative_to(ROOT).as_posix()
    else:
        ok, buf = cv2.imencode(".png",value)
        require(ok,key)
        raw=buf.tobytes()
    digest=sha(raw)
    require(expected is None or expected==digest,"source digest: "+key)
    write(OUT/key,raw)
    row["sha256"][key]=digest

def get_old_sd(row,name,key):
    cid=row["id"]
    directory=O5/"results/images"/cid
    hashes=jread(O5/"result-sha256.json")
    def path(ext):
        p=directory/(name+ext)
        require(sha(p)==hashes[p.relative_to(O5).as_posix()],"Order5B hash: "+str(p))
        return p
    meta=jread(path(".json"))
    base=pixels(OUT/"inputs"/cid/"base.png")
    hard=pixels(OUT/"inputs"/cid/"hard.png",True)
    image=path(".png")
    require(meta["method"]==name and meta["case_id"]==cid and meta["native_base_bgr_sha256"]==sha(base.tobytes()),"Order5B base: "+cid)
    require(meta["protected_changed_pixels"]==0 and not np.any(pixels(image)[hard==0]!=base[hard==0]),"Order5B protected: "+cid)
    require(meta["engine"]["device_name"]=="Tesla T4" and meta["peak_vram_mb"]<8192,"archived T4 telemetry")
    put(row,"eval",key,image,meta["png_sha256"])
    row["elapsed_s"][key]=meta["elapsed_s"]
    row["peak_vram_mb"][key]=meta["peak_vram_mb"]
    row["source_sha256"][str(path(".json").relative_to(ROOT).as_posix())]=sha(path(".json"))

def historical(row):
    cid=row["id"]
    prev=next(r for r in jread(O3/"manifest.json")["cases"] if r["id"]==cid)
    row["source_sha256"]["order3_fixture_manifest"]=sha(O3/"manifest.json")
    if cid in A:
        d=frozen.OUT/cid
        require(sha(d/"case.json")==jread(frozen.OUT/"manifest.json")["case_manifests_sha256"][f"{cid}/case.json"]==prev["source_sha256"]["group1_case_json"],"Order1 case digest")
        frozen.verify(d)
    for key,h in prev["sha256"].items():
        part,_,name=key.split("/")
        # Cloud worker independently checks provider provenance for GPT.
        if name=="gpt26.png":
            continue
        put(row,part,Path(name).stem,O3/key,h)
    basekey=f"inputs/{cid}/base.png"
    put(row,"eval","optimal_seam",OUT/basekey,row["sha256"][basekey])
    row["elapsed_s"].update(prev["elapsed_s"])
    if cid in A:
        get_old_sd(row,"sd15_cfg_fixed","sd15")
        get_old_sd(row,"sdxl_inpaint_25","sdxl25")
    row["source_sha256"].update(prev["source_sha256"])

def lit_obs(truth,sign,phase):
    pixels=frozen.obs(truth,sign,phase).astype(np.float32)
    h,w=pixels.shape[:2]
    y,x=np.indices((h,w),dtype=np.float32)
    env=np.exp(-.5*((x-w/2)/116.)**2)
    gain=1+sign*(.20+.22*y/(h-1))*env
    return np.uint8(np.clip(np.rint(pixels*gain[...,None]),0,255))

def novel(row):
    cid=row["id"]
    n=C.index(cid)
    if n<3:
        name=cid.split("_")[0]
        raw=getattr(data,name)()
        source="skimage.data."+name
        row["source_sha256"]["source_pixels"]=sha(raw.tobytes())
        im=cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR if raw.ndim==2 else cv2.COLOR_RGB2BGR)
    else:
        src=ROOT/"data/neural-validation/sources/brick_wall_003.jpg"
        source=src.relative_to(ROOT).as_posix()
        row["source_sha256"][source]=sha(src)
        im=pixels(src)
    h,w=576,832
    scale=max(1.,h/im.shape[0],w/im.shape[1])
    normalized=cv2.resize(im,(round(im.shape[1]*scale),round(im.shape[0]*scale)),interpolation=cv2.INTER_CUBIC) if scale!=1 else im
    x,y=(normalized.shape[1]-w)//2,(normalized.shape[0]-h)//2
    # The second brick fixture must not duplicate A: use a different source
    # crop and independently disjoint source-coordinate scoring support.
    if n==3:
        x,y=192,0
    truth=normalized[y:y+h,x:x+w].copy()
    require(truth.shape==(576,832,3),"native normalization failed")
    phase=n*.63
    files,times=frozen.hard_seam_fixture(truth,phase,lit_obs if n==3 else frozen.obs)
    if n==3:
        acase=frozen.verify(frozen.OUT/"brick_wall_003")
        ax,ay,aw,ah=acase["source"]["crop_xywh"]
        amask=pixels(frozen.OUT/"brick_wall_003/evaluation-only/score_mask.png",True)
        all_a=np.zeros(im.shape[:2],np.uint8)
        all_a[ay:ay+ah,ax:ax+aw]=amask
        overlap=int(np.count_nonzero(all_a[y:y+h,x:x+w] & files["evaluation-only/score_mask.png"]))
        require(overlap==0,"C brick and A brick overlap in native scoring pixels")
        row.update(score_overlap_source_px_with_A=overlap,crop_rationale="different source crop from Group A brick, frozen scored pixels do not overlap in source coordinates")
    row["source_license"]="CC0 (bundled scikit-image data documentation / Poly Haven)"
    for key,name in [("base","base_optimal_seam"),("hard","seam_hard"),("soft","seam_soft")]:
        put(row,"inputs",key,files[name+".png"])
    for key in ["feather","poisson","optimal_seam"]:
        put(row,"eval",key,files["base_"+key+".png"])
    for key in ["reference","score_mask"]:
        put(row,"eval",key,files["evaluation-only/"+key+".png"])
    for key in ["a","b"]:
        put(row,"observations",key,files[key+".png"])
    row["elapsed_s"].update(times)
    row.update(source=source,source_wh=list(im.shape[:2][::-1]),source_preparation=dict(resize_scale=scale,interpolation="cubic if needed to fill native 832x576; no tiling",crop_xywh=[x,y,w,h]),phase_rad=phase,protocol="scripts.order2_benchmark.hard_seam_fixture; brick03_lit adds signed, spatially varying camera exposure before fusion" if n==3 else "scripts.order2_benchmark.hard_seam_fixture")

def load5a():
    spec=importlib.util.spec_from_file_location("o5a",O5A/"eval_apap_parallax.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def mask_offset(mask,a):
    x,y,w,h=cv2.boundingRect(mask)
    require((h,w)==a.shape[:2] and np.count_nonzero(mask)==w*h,"old A canvas translation not recoverable")
    return np.array([x,y],dtype=int)

def real(row,old5,env):
    cid=row["id"]
    oldreal=jread(O2/"real_inputs.json")
    mid=old5.ARCHIVE/cid
    cfg=old5.parameters()
    a,b=[read_image(mid/f"input_{k}.png") for k in "ab"]
    c=cfg["registration"]
    ev,sec=old5.estimate(cid,a,b,c,env,reuse=True)
    t=perf_counter()
    reg=old5.reglib.warp_registration(a,b,ev,c)
    require(reg.metrics["warp_mode_applied"]=="apap","APAP fallback: "+cid)
    own,_,cut=optimal_seam(reg.canvas_a,reg.canvas_b,reg.mask_a,reg.mask_b)
    apap=multiband_blend(reg.canvas_a,reg.canvas_b,reg.mask_a,reg.mask_b,own,levels=cfg["clear_fusion"]["multiband_levels"])
    row["elapsed_s"]["apap"]=sec+perf_counter()-t
    offset=np.rint(reg.canvas_transform[:2,2]).astype(int)
    oldoff=mask_offset(pixels(mid/"mask_a.png",True),a)
    require(np.allclose(reg.canvas_transform,[[1,0,offset[0]],[0,1,offset[1]],[0,0,1]]),"APAP canvas transform")
    # Directly establish same native A coordinates, even when old and new H differ.
    require(np.array_equal(a,reg.canvas_a[offset[1]:offset[1]+a.shape[0],offset[0]:offset[0]+a.shape[1]]),"new A offset")
    require(np.array_equal(a,pixels(mid/"02_warped_a.png")[oldoff[1]:oldoff[1]+a.shape[0],oldoff[0]:oldoff[0]+a.shape[1]]),"archived A offset")
    row.update(apap_mode=reg.metrics["warp_mode_applied"],folded_cells=reg.metrics["folded_cells"],apap_rmse_px=reg.metrics["apap_rmse_px"],native_square_crop=True,apap_A_translation=offset.tolist(),archived_A_translation=oldoff.tolist())
    for p in [mid/"input_a.png",mid/"input_b.png",mid/"06_traditional.png",mid/"mask_a.png"]:
        row["source_sha256"][p.relative_to(ROOT).as_posix()]=sha(p)
    # Except the explicitly superseded intersection, preserve archived windows where available.
    if cid in oldreal and cid!=R[0]:
        m=oldreal[cid]
        hardp=ROOT/m["hard"]
        basep=ROOT/m["base"]
        hard0=pixels(hardp,True)
        sw=square_window(hard0)
        base=sw.cut(pixels(basep),reflect=True)
        hard=sw.cut(hard0)
        nx,ny=(np.array([sw.x,sw.y])-oldoff).tolist()
        x,y,r,d=m["zoom_xyxy"]
        row["zoom_xyxy"]=[max(0,x-sw.x),max(0,y-sw.y),min(sw.side,r-sw.x),min(sw.side,d-sw.y)]
        row["repair_base"]="Order1 global H / optimal seam"
        for p in (hardp,basep): row["source_sha256"][p.relative_to(ROOT).as_posix()]=sha(p)
        row["order2_window"]=sw.describe()
    else:
        # Fix the focus using the native-A subject region; no model output
        # is ever consulted to choose it. Then edit a band of the actual APAP cut.
        if cid in old5.CASES:
            x,y,w,h=old5.CASES[cid][1]
        else:
            x,y,w,h=[round(f*v) for f,v in zip((.12,.18,.76,.66),(a.shape[1],a.shape[0],a.shape[1],a.shape[0]))]
        x+=offset[0]; y+=offset[1]
        yy,xx=np.where(cut[y:y+h,x:x+w])
        if len(yy)==0:
            # The subject may be fully on one side after obstacle avoidance.
            # Target the closest real ownership transition, never an invented line.
            yy,xx=np.where(cut & (reg.overlap_mask!=0))
            require(len(yy)>0,"empty APAP cut: "+cid)
            yy,xx=yy-y,xx-x
            row["focus_note"]="named subject has no direct cut; nearest actual APAP seam"
        target=np.argmin(((xx-w/2)/w)**2+((yy-h/2)/h)**2)
        tx,ty=int(x+xx[target]),int(y+yy[target])
        hard0=np.zeros_like(reg.mask_a)
        # Bound repair footprint; square_window then supplies real context.
        lengths=(220,145)
        left,top=max(0,tx-lengths[0]),max(0,ty-lengths[1])
        right,bottom=min(hard0.shape[1],tx+lengths[0]),min(hard0.shape[0],ty+lengths[1])
        region=np.s_[top:bottom,left:right]
        dist=cv2.distanceTransform((~cut[region]).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        hard0[region]=np.uint8((dist<=26)&(reg.overlap_mask[region]!=0))*255
        sw=square_window(hard0)
        nx,ny=sw.x-int(offset[0]),sw.y-int(offset[1])
        hard=sw.cut(hard0); base=sw.cut(apap,reflect=True)
        row["zoom_xyxy"]=[max(0,left-sw.x),max(0,top-sw.y),min(sw.side,right-sw.x),min(sw.side,bottom-sw.y)]
        row["repair_base"]="Order5A APAP / optimal seam + multiband"
    side=sw.side
    def crop(im,translation):
        wx,wy=map(int,np.array([nx,ny])+translation)
        window=Square(wx,wy,side,im.shape[1],im.shape[0])
        return window.cut(im,reflect=True)
    feather=crop(pixels(mid/"06_traditional.png"),oldoff)
    apap_crop=crop(apap,offset)
    row["native_A_window_xywh"]=[int(nx),int(ny),side,side]
    row["repair_source_window"]=sw.describe()
    row["elapsed_s"]["feather"]=jread(mid/"run.json")["metrics"]["feather_seconds"]
    soft=np.uint8(np.rint(255*np.clip(cv2.distanceTransform((hard>0).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)/8,0,1)))
    for key,im in [("base",base),("hard",hard),("soft",soft)]: put(row,"inputs",key,im)
    for key,im in [("feather",feather),("apap",apap_crop)]: put(row,"eval",key,im)
    if cid in (R[1],R[3],R[4]):
        prev=next(r for r in jread(O3/"manifest.json")["cases"] if r["id"]==cid)
        for key in ("base","hard","soft"):
            path=f"inputs/{cid}/{key}.png"
            require(sha(OUT/path)==prev["sha256"][path],"Order3 native crop mismatch: "+path)
        get_old_sd(row,"sdxl_inpaint_25","sdxl25")
    if cid in old5.CASES:
        d=next(item for item in jread(O5A/"summary.json")["details"] if item["case_id"]==cid)
        require(np.allclose(reg.homography_b_to_a,d["homography_b_to_a"],rtol=1e-7,atol=1e-5),"Order5A geometry drift")
        row["order5a_source_rmse_px"]=d["apap_metadata"]["apap_rmse_px"]
        require(abs(row["apap_rmse_px"]-row["order5a_source_rmse_px"])<.01,"Order5A model drift")

def finish(row):
    c=row["id"]
    base=OUT/"inputs"/c
    hard=pixels(base/"hard.png",True)
    soft=pixels(base/"soft.png",True)
    require(np.array_equal(np.unique(hard),[0,255]) and np.array_equal(hard>0,soft>0),"hard / soft support: "+c)
    row["canvas_wh"]=[int(v) for v in hard.shape[::-1]]
    row["hard_pixels"]=int(np.count_nonzero(hard))
    if row["group"]!="Real":
        mask=pixels(OUT/"eval"/c/"score_mask.png",True)
        require(mask.any() and not np.any(mask[hard==0]),"score support: "+c)
        x,y,w,h=cv2.boundingRect(mask)
        row.update(eval_bbox=[x,y,x+w,y+h],score_pixels=int(np.count_nonzero(mask)))
    save_json(OUT/"cases"/(c+".json"),row)

def verify_manifest(cases):
    """Fail closed before publishing: fixed identities, unique truths, shapes, digests, locks."""
    require([c["id"] for c in cases]==list(A+B+C+R),"fixture list differs from protocol")
    truths=set()
    for c in cases:
        cid=c["id"]
        base=pixels(OUT/f"inputs/{cid}/base.png")
        hard=pixels(OUT/f"inputs/{cid}/hard.png",True)
        soft=pixels(OUT/f"inputs/{cid}/soft.png",True)
        require(np.array_equal(hard!=0,soft!=0) and hard.any() and (hard==0).any(),"invalid lock: "+cid)
        for key,h in c["sha256"].items():
            p=OUT/key
            require(sha(p)==h,"fixture digest: "+key)
            if key.startswith(("inputs/","eval/")):
                require(pixels(p).shape==base.shape,"shape: "+key)
            if p.stem in ("sdxl25","sd15"):
                require(not np.any(pixels(p)[soft==0]!=base[soft==0]),"protected change: "+key)
        if c["group"]!="Real":
            truth=c["sha256"][f"eval/{cid}/reference.png"]
            require(truth not in truths,"duplicate independent reference: "+cid)
            truths.add(truth)
            score=pixels(OUT/f"eval/{cid}/score_mask.png",True)
            require(np.count_nonzero(score)==c["score_pixels"] and not score[hard==0].any(),"score support: "+cid)
        else:
            require(c["apap_mode"]=="apap" and c["folded_cells"]==0,"invalid APAP: "+cid)
    require(len(truths)==12,"expected twelve distinct references")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",choices=("truth","real","all","manifest"),default="all")
    parser.add_argument("--case",choices=A+B+C+R)
    parser.add_argument("--force",action="store_true")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    old5=env=None
    for group,ids in [("A",A),("B",B),("C",C),("Real",R)]:
        for cid in ids:
            if args.group=="manifest" or (args.case is not None and cid!=args.case) or args.group not in ("all","real" if group=="Real" else "truth"): continue
            file=OUT/"cases"/(cid+".json")
            if file.exists() and not args.force:
                row=jread(file)
                require(all(sha(OUT/key)==digest for key,digest in row["sha256"].items()),"changed fixture "+cid)
                continue
            row=dict(id=cid,group=group,native_square_crop=False,sha256={},sources={},source_sha256={},elapsed_s={},peak_vram_mb={})
            if group=="Real":
                if old5 is None:
                    old5=load5a(); env=old5.environment()
                real(row,old5,env)
            elif group=="C": novel(row)
            else: historical(row)
            finish(row)
            print("frozen",group,cid,flush=True)
    if all((OUT/"cases"/(cid+".json")).exists() for cid in A+B+C+R):
        cases=[jread(OUT/"cases"/(cid+".json")) for cid in A+B+C+R]
        verify_manifest(cases)
        manifest=dict(version=1,cases=cases,model_inputs=["inputs/<id>/base.png","inputs/<id>/hard.png","inputs/<id>/soft.png"],evaluation_only="eval/ is prohibited as model input. Real cases have no independent reference.",timings="Archived CPU fusion, archived T4 diffusion, or provider wall times; APAP includes estimation, warp and blend. Missing generation GPU memory is unobserved.")
        save_json(OUT/"manifest.json",manifest)
        print("manifest 20 cases verified",flush=True)
if __name__=="__main__":
    main()



