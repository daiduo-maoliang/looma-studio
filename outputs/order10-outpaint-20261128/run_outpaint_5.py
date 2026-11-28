"""Order 10 field study. Run from the checkout root with the project Python.

--prepare only rebuilds the documented input panoramas. --scene resumes one
case; --remaining runs the other four only after the intersection QA gate.
No model substitution: a failed cloud call never becomes a GPT result.
"""
from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OLD = ROOT / "outputs"
CACHE = OUT / ".resume"
sys.path.insert(0, str(ROOT))
from xiyuan_mvp.config import load_config
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.run_io import sha256 as sha

NAMES = {
    "intersection_apap": ("路口红砖楼", "INTERSECTION", "Historic urban intersection with red brick masonry, natural daylight and paved road."),
    "zijing": ("紫荆校园", "ZIJING", "Tsinghua University campus with trees, lawn, buildings and sky."),
    "garden": ("花园长廊", "GARDEN", "Leafy garden, grass, sky and pavement with real shadows."),
    "building": ("建筑街区", "BUILDING 04", "Continue only the corresponding edges of the existing architecture, street or sky."),
    "santamaria": ("圣玛丽亚广场", "SANTA MARIA", "Historic Italian church square. Match the actual paving, architecture and sky."),
}
CID = "rew-anap-intersection-88514d1e"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def putjson(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")
    os.replace(tmp, path)


def render_native(scene):
    """Never infer validity from RGB. Replay the pre-crop Order 5A/7 geometry."""
    cfg = load_config()
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    if scene == "intersection_apap":
        old = OLD / "order5a-apap-20261128"
        m = module("field_order5", old / "eval_apap_parallax.py")
        cfg = m.parameters()
        a, b = (read_image(m.ARCHIVE / CID / f"input_{v}.png") for v in "ab")
        fingerprint = json.loads((old / "summary.json").read_text("utf-8"))["environment"]
        ev, _ = m.estimate(CID, a, b, cfg["registration"], fingerprint, reuse=True)
        reg = m.reglib.warp_registration(a,b,ev,cfg["registration"])
        if reg.metrics["warp_mode_applied"] != "apap":
            raise ValueError("APAP geometry not available")
        image, _ = m.render_fusion(reg, "optimal", cfg)
        mask = cv2.bitwise_or(reg.mask_a, reg.mask_b)
        return image, mask, dict(source=f"Order 5A / {CID}", support="union of APAP-warped source masks")
    from xiyuan_mvp.multi_geometry import build_geometry
    from xiyuan_mvp.multi_input import read_sources
    from xiyuan_mvp.multi_photometry import Patch, exposure_gains
    from xiyuan_mvp.multi_stitch import _coverage, _compose
    old = OLD / "order7-multi-pano-20261128"
    m = module("field_order7", old / "eval_multi_pano.py")
    case = next(s for s in m.SCENES if s.id == scene)
    paths = [m.DATA / case.source / n for n in case.names]
    sources = read_sources(paths)
    options = cfg["multi_stitch"]
    geom = build_geometry(sources, projection=options["projection"],
                          registration_config=cfg["registration"],
                          max_canvas_pixels=options["max_canvas_pixels"],
                          max_canvas_side=options["max_canvas_side"])
    patches = [Patch(*geom.warp(i,s)) for i,s in enumerate(sources)]
    stable = [patches[i] for i in geom.traversal]
    _, _, ordered = exposure_gains(stable,return_luts=True)
    image,_ = _compose(patches,geom,[ordered[i] for i in np.argsort(geom.traversal)],
                       cfg["clear_fusion"]["multiband_levels"],lambda *_:None,lambda:None)
    mask = np.uint8(_coverage(patches,geom.size)>0)*255
    previous = old / "scenes" / scene
    audit = next(r for r in json.loads((old/"summary.json").read_text("utf-8"))["scenes"]
                 if r["scene_id"] == scene)
    l,t,r,b = audit["crop_ltrb"]
    mae = None
    # Full-size archived rasters are optional in a fresh checkout.
    if (previous/"final.png").is_file():
        ref = read_image(previous / "final.png")
        if ref.shape != image[t:b,l:r].shape:
            raise ValueError("Order 7 archived crop does not register")
        mae = float(cv2.absdiff(ref,image[t:b,l:r]).mean())
        if mae > 1:
            raise ValueError("Order 7 crop differs from archived stitch")
    return image, mask, dict(source=f"Order 7 / {case.source}", support="union of five warped frame footprints",
                             old_crop_mae_dn=mae)


def prepare(scene, width):
    folder = CACHE / scene
    folder.mkdir(parents=True, exist_ok=True)
    image_path, mask_path = folder/"source.png", folder/"valid.png"
    meta = folder / "source.json"
    if meta.exists():
        info = json.loads(meta.read_text("utf-8"))
        if (info["width_limit"] == width and image_path.is_file() and mask_path.is_file()
                and info["source_sha256"] == sha(image_path) and info["mask_sha256"] == sha(mask_path)):
            return read_image(image_path), np.asarray(Image.open(mask_path).convert("L")), info
    im, mask, info = render_native(scene)
    h,w = mask.shape
    info.update(native_width=w,native_height=h,width_limit=width)
    if w > width:
        dest = width, round(h * width / w)
        # Area-normalized premultiplied resize; avoid black contamination at footprint edges.
        weight = np.float32(mask!=0)
        coverage = cv2.resize(weight,dest,interpolation=cv2.INTER_AREA)
        acc = cv2.resize(np.float32(im)*weight[:,:,None],dest,interpolation=cv2.INTER_AREA)
        im = np.uint8(np.clip(np.rint(acc/np.maximum(coverage[:,:,None],1e-8)),0,255))
        mask = np.uint8(coverage>0)*255
    im[mask==0] = 0
    write_image(image_path, im)
    write_image(mask_path, mask)
    info.update(source_sha256=sha(image_path),mask_sha256=sha(mask_path))
    putjson(meta, info)
    return im, mask, info



def run_mode(scene, mode, width=1800):
    from xiyuan_mvp.outpaint_borders import outpaint_borders
    im, mask, info = prepare(scene, width)
    folder = CACHE / scene
    target = (OUT / "results" / f"{scene}_full_outpainted.png" if mode == "cloud_gpt26"
              else folder / "fast_local.png")
    audit = folder / f"{mode}.json"
    side = min(1536, max(1024, im.shape[0]))
    config = dict(tile_size=side,overlap=128,hint=NAMES[scene][2])
    provenance = dict(source_sha256=info["source_sha256"], mask_sha256=info["mask_sha256"],
                      settings=config)
    renderer = hashlib.sha256()
    renderer.update(f"opencv={cv2.__version__} numpy={np.__version__}".encode())
    helpers = sorted(p.name for p in (ROOT/"xiyuan_mvp").glob("outpaint*.py"))
    for code in (*helpers,"multiband.py","cloud_seam_repair.py"):
        renderer.update(code.encode()+b"\0")
        renderer.update((ROOT/"xiyuan_mvp"/code).read_bytes())
    revision = renderer.hexdigest()
    previous = {}
    if target.exists() and audit.exists():
        previous = json.loads(audit.read_text("utf-8"))
        if previous["input"] == provenance and previous["result_sha256"] == sha(target) and previous.get("renderer_sha256") == revision:
            return previous
    dispatch = folder / "dispatch.json"
    livefile = folder / "uncached.json"
    if mode == "cloud_gpt26" and not any((folder/"tiles").glob("*.png")):
        putjson(dispatch,dict(before_cloud_ns=time.time_ns(),input=provenance))
    result, metrics = outpaint_borders(im,mask,mode,
        checkpoint_dir=folder/"tiles",progress=lambda msg,_:print(f"{scene}: {msg}",flush=True),**config)
    core = cv2.erode(mask,np.ones((17,17),np.uint8))!=0
    changed = int(np.count_nonzero(np.any(result[core]!=im[core],axis=1)))
    black = int(np.count_nonzero((mask==0)&np.all(result==0,axis=2)))
    if mode == "cloud_gpt26" and metrics["tiles"] and all(not t["cached"] for t in metrics["tiles"]):
        putjson(livefile,dict(input=provenance,elapsed_seconds=metrics["elapsed_seconds"],
                             tiles=metrics["tiles"],remaining_black_pixels=black,core_valid_changed_pixels=changed))
    if changed or black or metrics["core_valid_changed_pixels"] or metrics["remaining_black_pixels"]:
        raise ValueError(f"{scene} {mode}: QC failed, core delta {changed} px, remaining black {black} px")
    write_image(target,result)
    if not np.array_equal(read_image(target),result):
        raise IOError("Export round-trip mismatch")
    metrics.update(input=provenance,result_sha256=sha(target),renderer_sha256=revision)
    if mode == "cloud_gpt26":
        if metrics["tiles"] and all(not t["cached"] for t in metrics["tiles"]):
            live = {k:metrics[k] for k in ("result_sha256","elapsed_seconds","tiles")}
        elif previous.get("input") == provenance:
            live = previous.get("first_uncached_run")
            if not live and previous.get("tiles") and all(not t["cached"] for t in previous["tiles"]):
                live = {k:previous[k] for k in ("result_sha256","elapsed_seconds","tiles")}
        else:
            live = None
        metrics["first_uncached_run"] = live
        if not live and livefile.exists():
            first_attempt = json.loads(livefile.read_text("utf-8"))
            if first_attempt.get("input") == provenance:
                metrics["first_uncached_attempt"] = first_attempt
        if not live and dispatch.exists() and "first_uncached_attempt" not in metrics:
            # Recover timing for an interrupted/rejected first render, when no
            # completed wall-clock audit exists. Clearly distinguish this from
            # a single successful uncached pass, never call replay "cloud time".
            stamp = json.loads(dispatch.read_text("utf-8"))
            if stamp.get("input") == provenance:
                end = max(p.stat().st_mtime_ns for p in (folder/"tiles").glob("*.png"))
                seconds = (end - stamp["before_cloud_ns"])/1e9
                if 0 < seconds < 3600:
                    metrics["acquisition_clock"] = dict(seconds=round(seconds,4),start_ns=stamp["before_cloud_ns"],
                        end_ns=end,method="Wall interval from pre-cloud fast preview receipt to final returned-tile checkpoint")
    putjson(audit,metrics)
    print(scene,mode,metrics["elapsed_seconds"],flush=True)
    return metrics


@functools.lru_cache(48)
def font(size, bold=False):
    for name in (("msyhbd.ttc" if bold else "msyh.ttc"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def txt(d, pos, text, size, color, bold=False):
    d.text(pos,text,font=font(size,bold),fill=color,anchor="lt")


DARK, PAPER, DESAT, RULE, RED, LIME = "#12262b", "#faf8f1", "#5c7171", "#c1cfca", "#d14836", "#b9f37a"


def pix(im, width):
    return Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).resize(
        (width,round(width*im.shape[0]/im.shape[1])), Image.Resampling.LANCZOS)


def original(scene, m, width):
    p = pix(read_image(CACHE/scene/"source.png"),width)
    d = ImageDraw.Draw(p)
    x,y,w,h = m["crop_xywh"]
    f = width/m["width"]
    box = (round(x*f),round(y*f),round((x+w)*f)-1,round((y+h)*f)-1)
    d.rectangle(box,outline="#231813",width=4)
    d.rectangle(box,outline="#ff5148",width=2)
    return p


def plate(scene, width=1800):
    fast = run_mode(scene,"fast_local",width)
    ai = run_mode(scene,"cloud_gpt26",width)
    idx = list(NAMES).index(scene)+1
    title,slug,_=NAMES[scene]
    # The two baselines share the same scale. The full-bleed hero is twice as wide.
    W,pad,gutter=1920,44,24
    ww=W-2*pad
    half=(ww-gutter)//2
    source = original(scene,ai,half)
    quick = pix(read_image(CACHE/scene/"fast_local.png"),half)
    hero = pix(read_image(OUT/"results"/f"{scene}_full_outpainted.png"),ww)
    H=232+source.height+90+hero.height+120
    page=Image.new("RGB",(W,H),PAPER)
    d=ImageDraw.Draw(page)
    txt(d,(pad,32),f"XIYUAN   /   PANORAMA FIELD NOTES     •     10.{idx:02}",23,DESAT,True)
    txt(d,(pad,81),title,53,DARK,True)
    d.text((W-pad,127),f"{slug}   /   {ai['width']} × {ai['height']} px",font=font(29,True),fill=DESAT,anchor="rb")
    d.line((pad,153,W-pad,153),fill=RULE,width=2)
    txt(d,(pad,178),f"A   实拍拼接   /   红框裁切将损失 {ai['traditional_crop_loss_pct']:.2f}% 有效画面",26,RED,True)
    txt(d,(pad+half+gutter,178),"B   极速本地   /   CPU 纹理延拓",26,DESAT,True)
    page.paste(source,(pad,232)); page.paste(quick,(pad+half+gutter,232))
    y=232+source.height+23
    d.rectangle((pad,y,W-pad,y+67),fill=DARK)
    txt(d,(pad+18,y+16),"C   云端 GPT-2.6   /   无损补边 · 满画幅",30,LIME,True)
    page.paste(hero,(pad,y+67))
    y+=67+hero.height+29
    txt(d,(pad,y),f"补全区域  {ai['outpainted_area_pct']:.2f}%     /     剩余黑边  {ai['remaining_black_pixels']} px     /     核心区改动  {ai['core_valid_changed_pixels']} px",29,DARK,True)
    dest=OUT/"figures"/f"{scene}.png"
    dest.parent.mkdir(exist_ok=True)
    page.save(dest,compress_level=4)
    print(scene,"plate ready",flush=True)


def publish():
    from xiyuan_mvp.multi_geometry import straighten_panorama
    keys = ("width","height","traditional_crop_loss_pct","outpainted_area_pct","remaining_black_pixels",
            "core_valid_changed_pixels","valid_changed_pixels","boundary_jump","elapsed_seconds")
    rows,details,items=[],[],[]
    for scene in NAMES:
        if not (OUT/"figures"/f"{scene}.png").exists():
            return
        folder=CACHE/scene
        fast,ai=(json.loads((folder/f"{m}.json").read_text("utf-8")) for m in ("fast_local","cloud_gpt26"))
        r=dict(scene=scene,**{k:ai[k] for k in keys},fast_local_seconds=fast["elapsed_seconds"],
               fast_local_boundary_jump=fast["boundary_jump"],tile_count=len(ai["tiles"]))
        r["export_run_seconds"] = ai["elapsed_seconds"]
        if ai.get("first_uncached_run"):
            r["elapsed_seconds"] = ai["first_uncached_run"]["elapsed_seconds"]
        r["timing_basis"] = "uncached_render"
        if not ai.get("first_uncached_run"):
            if ai.get("first_uncached_attempt"):
                r["elapsed_seconds"] = ai["first_uncached_attempt"]["elapsed_seconds"]
                r["timing_basis"] = "uncached_attempt_then_local_QA_fix"
            elif ai.get("acquisition_clock"):
                r["elapsed_seconds"] = round(ai["acquisition_clock"]["seconds"]+r["export_run_seconds"],4)
                r["timing_basis"] = "checkpoint_acquisition_plus_final_replay"
            else:
                r["timing_basis"] = "replay_only"
        rows.append(r)
        # Separate geometry-only control; never feed a different canvas to
        # one of the three scored arms. Compare every real sample in column order.
        base = read_image(folder/"source.png")
        with Image.open(folder/"valid.png") as image:
            valid = np.asarray(image.convert("L"))
        leveled, support = straighten_panorama(base, valid)
        if not np.array_equal(base.transpose(1,0,2)[valid.T!=0],
                              leveled.transpose(1,0,2)[support.T!=0]):
            raise ValueError(f"{scene}: wave correction lost photographed samples")
        wave = dict(scored=False, height_before=valid.shape[0],height_after=support.shape[0],
                    void_pixels_before=int(np.count_nonzero(valid==0)),
                    void_pixels_after=int(np.count_nonzero(support==0)), observed_samples_identical=True)
        details.append(dict(**r,source=json.loads((folder/"source.json").read_text("utf-8")),
                            fast_local=fast,cloud_gpt26=ai,wave_control=wave))
        w=948
        items.append((original(scene,ai,w),pix(read_image(OUT/"results"/f"{scene}_full_outpainted.png"),w)))
    W,pad=2000,40
    H=244+sum(a.height+100 for a,b in items)+53
    page=Image.new("RGB",(W,H),PAPER)
    d=ImageDraw.Draw(page)
    d.rectangle((0,0,W,192),fill=DARK)
    txt(d,(pad,30),"XIYUAN    /    PANORAMA LABORATORY               FIELD STUDY   10",24,LIME,True)
    txt(d,(pad,80),"在裁剪框之外",74,"white",True)
    d.text((W-pad,133),"OUTPAINTING   /   05 FIELD PLATES",font=font(33,True),fill=LIME,anchor="rb")
    txt(d,(pad,204),"A    实拍拼接  ·  红框为最大无黑边裁切",24,RED,True)
    txt(d,(1012,204),"C    GPT-2.6  ·  补全画幅，保留全部实拍核心",24,DARK,True)
    y=244
    for i,((a,b),r) in enumerate(zip(items,rows),1):
        d.line((pad,y,W-pad,y),fill=RULE,width=2)
        txt(d,(pad,y+16),f"0{i}    {NAMES[r['scene']][0]}",36,DARK,True)
        d.text((W-pad,y+55),f"传统裁切损失 {r['traditional_crop_loss_pct']:.2f}%     /     补全 {r['outpainted_area_pct']:.2f}%     /     核心区改动 0 px",font=font(23),fill=DESAT,anchor="rb")
        y+=74
        page.paste(a,(pad,y)); page.paste(b,(1012,y)); y+=a.height+26
    txt(d,(pad,y+5),"同组保持原纵横比与视角；非相机记录的补全内容仅用于视觉展示。",22,DESAT)
    page.save(OUT/"outpaint_5_overview.png",compress_level=4)
    with (OUT/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
    from xiyuan_mvp.cloud_seam_repair import MODEL
    gate = CACHE / "first_review.json"
    approval = json.loads(gate.read_text("utf-8")) if gate.exists() else None
    if approval is not None:
        approval.update(scene="intersection_apap",receipt_mtime_utc_ns=gate.stat().st_mtime_ns,
                        description="Visual inspection gate on the pilot before starting other live scenes. Final SHA may differ after cache-only renderer refinement.")
    putjson(OUT/"summary.json",dict(model=MODEL,schema_version=1,pilot_gate=approval,
        protocol=dict(resize="Native warp at full resolution, resized by area-normalized footprint coverage to a maximum width of 1800. Any nonzero subpixel coverage is valid. No artificial black borders.",
        geometry="Order 5A original APAP evidence; Order 7 five-frame uncropped original compositing. No wave correction in this paired study.",
        loss="100 * (valid pixels minus largest all-valid rectangle area) / valid pixels",
        core="Original uint8 BGR vs exported PNG, 8px square erosion of true coverage.",
        jump="Mean per-channel absolute difference over immediately adjacent boundary pairs (DN).",
        time="elapsed_seconds: measured first fully uncached edit (including sequential cloud calls) when available. export_run_seconds: last render including checkpoint hits. Source preparation and figure export excluded."),
        scenes=details))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=NAMES, action="append",help="Run selected scene(s), defaults to intersection until reviewed.")
    parser.add_argument("--prepare",action="store_true",help="Prepare inputs only; no network.")
    parser.add_argument("--recompose",action="store_true",help="Regenerate from cached tile responses, forbid network and fail on a missing checkpoint.")
    parser.add_argument("--remaining",action="store_true",help="Run remaining four after first plate review.")
    parser.add_argument("--approve-first",action="store_true",help="Record visual approval of the CURRENT intersection result (after manually inspecting it).")
    parser.add_argument("--jobs",type=int,choices=range(1,5),default=2)
    args=parser.parse_args()
    if args.recompose and (args.prepare or args.approve_first or args.remaining):
        parser.error("Use --recompose alone or with --scene.")
    if args.scene and args.remaining:
        parser.error("Choose either --scene or --remaining.")
    scenes=args.scene or (list(NAMES) if args.prepare or args.recompose else list(NAMES)[1:] if args.remaining else [next(iter(NAMES))])
    cv2.setNumThreads(4)
    if args.prepare:
        for scene in scenes: prepare(scene,1800)
        return
    first=next(iter(NAMES))
    first_result=OUT/"results"/f"{first}_full_outpainted.png"
    gate=CACHE/"first_review.json"
    if args.approve_first:
        if not first_result.exists() or not (OUT/"figures"/f"{first}.png").exists():
            parser.error("Finish the intersection plate before attempting visual approval.")
        putjson(gate,dict(result_sha256=sha(first_result)))
    if not args.recompose and any(s!=first for s in scenes):
        if (not gate.exists() or not first_result.exists() or
                json.loads(gate.read_text("utf-8"))["result_sha256"] != sha(first_result)):
            parser.error("Inspect the completed intersection plate, then run --approve-first --remaining.")
    from concurrent.futures import ThreadPoolExecutor
    for scene in scenes: prepare(scene,1800)
    from contextlib import nullcontext
    from unittest.mock import patch
    offline = patch("xiyuan_mvp.outpaint_borders.project_edit",
                    side_effect=RuntimeError("Missing cloud tile; offline recomposition refused a paid call."))
    with (offline if args.recompose else nullcontext()), ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(plate,dict.fromkeys(scenes)))
    publish()


if __name__=="__main__":
    main()
