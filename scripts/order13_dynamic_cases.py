r"""Reproduce Order 13's two dynamic scenes from the read-only midterm survey.

Run from the worktree with PYTHONPATH set to its root. Cloud mode is explicit:
    python scripts/order13_dynamic_cases.py --survey ..\..\outputs\midterm-survey --engine cloud_gpt26
The silhouettes below are reviewed editorial masks in archived canvas coordinates,
not person detector ground truth. The generic motion detector never uses them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xiyuan_mvp.dynamic_ghost_cleaner import (detect_moving_objects, combine_motion_masks,
                                               erase_dynamic_clone, restore_observed_pose)
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.multiband import multiband_blend

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/order13-dynamic-parallax-20261128"
FIELD = "openpano-example-data-myself-3780a5b9"
MALL = "ges-ges-22-wandaindoor-1-e6cdae8f"
# Right-hand pose AND its shadow. Native XY, clockwise around visible silhouette.
FIELD_BODY = [(1067,660),(1081,658),(1095,663),(1108,681),(1106,693),(1090,700),
              (1103,706),(1146,705),(1180,711),(1210,711),(1215,722),(1208,727),
              (1180,720),(1176,738),(1144,727),(1105,738),(1104,788),(1155,835),
              (1157,855),(1140,899),(1164,914),(1158,920),(1110,912),(1106,900),
              (1119,851),(1090,833),(1072,842),(1004,892),(996,909),(977,908),
              (973,899),(978,881),(1001,852),(1033,826),(1048,786),(1051,775),
              (1027,766),(1018,751),(1017,739),(1032,719),(1046,702),(1069,695),
              (1063,684),(1063,668)]
FIELD_SHADOW = [(977,900),(1049,905),(1102,913),(1148,909),(1180,917),(1226,927),
                (1264,928),(1365,941),(1383,948),(1340,948),(1277,938),(1272,944),
                (1229,937),(1190,938),(1113,925),(1034,915),(977,908)]
# In A the yellow-shirt shopper occupies this right-hand location on the lower
# floor, while B records the actual empty corridor behind that pose. The same
# observable B frame retains this shopper to the left. No inpainting needed.
MALL_BODY = [(1828,3618),(1846,3602),(1876,3598),(1901,3626),(1904,3662),
             (1895,3680),(1919,3710),(1926,3769),(1919,3836),(1907,3873),
             (1907,3902),(1929,3952),(1950,3991),(1942,4020),(1912,4036),
             (1889,4015),(1877,3988),(1885,4030),(1861,4047),(1831,4049),
             (1814,4032),(1827,3990),(1824,3950),(1814,3913),(1826,3880),
             (1805,3871),(1792,3863),(1796,3841),(1808,3785),(1812,3729),
             (1831,3695),(1842,3685),(1824,3664)]


def read(path, gray=False):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if im is None:
        raise OSError(f"Could not read {path.name}")
    return im


def save(path, im):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, raw = cv2.imencode(".png", im, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    raw.tofile(path)


def mask_from_poly(shape, polys, margin):
    mask = np.zeros(shape, np.uint8)
    for poly in polys:
        cv2.fillPoly(mask, [np.asarray(poly, np.int32)], 255)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2))


def motion_proposals(a, b, ma, mb):
    """Bound detector work and number of full-canvas masks, keep native seam."""
    h, w = ma.shape
    scale = min(1., 1400 / max(h, w))
    size = (round(w * scale), round(h * scale))
    args = [cv2.resize(im, size, interpolation=method) for im, method in
            [(a, cv2.INTER_AREA), (b, cv2.INTER_AREA), (ma, cv2.INTER_NEAREST_EXACT),
             (mb, cv2.INTER_NEAREST_EXACT)]]
    proposals = detect_moving_objects(*args)
    merged = combine_motion_masks(proposals, (size[1], size[0]))
    mask = cv2.resize(merged.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    mask[(ma == 0) | (mb == 0)] = 0
    return mask, dict(detect_wh=list(size), candidate_count=len(proposals),
                      touching_single_side=sum(int(p.touches_single_side) for p in proposals))


def crop_figure(case, imgs, outfile, subtitle):
    windows = ([(460, 565, 1400, 1015)] if case == FIELD else
               [(1350, 2080, 2300, 2800), (1320, 3370, 2220, 4145)])
    panel = 512
    heights = [round(panel*(b-t)/(r-l)) for l,t,r,b in windows]
    fig = Image.new("RGB", (panel*3+32, 108+sum(heights)+10*len(windows)), "#111e2c")
    draw = ImageDraw.Draw(fig)
    def font(sz):
        for path in ["C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
            if Path(path).exists():
                return ImageFont.truetype(path, sz)
        return ImageFont.load_default()
    title = "01   /   Track field: one athlete, two capture times" if case == FIELD else "02   /   Wanda Cinema: moving shoppers on two floors"
    draw.text((12, 6), title, font=font(24), fill="#f3f8ff")
    draw.text((12, 43), subtitle, font=font(17), fill="#98dcd3")
    labels = ["0.5.1  /  archive", "Motion-weighted seam", "Order 13  /  locked result"]
    for j, (label, im) in enumerate(zip(labels, imgs)):
        x = 8 + (8+panel)*j
        draw.text((x, 78), label, font=font(19), fill="#c3d1df")
        y = 108
        for (l,t,r,b), h in zip(windows, heights):
            cut = Image.fromarray(cv2.cvtColor(im[t:b,l:r], cv2.COLOR_BGR2RGB))
            fig.paste(cut.resize((panel, h), Image.Resampling.LANCZOS), (x, y))
            y += h + 10
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.save(outfile)


def mae(im, target, mask):
    diff = cv2.absdiff(im, target)
    return float(np.mean(cv2.mean(diff, mask=mask)[:3]))


def changed_pixels(base, final, mask):
    return sum(int(np.any(base[y:y+256] != final[y:y+256], axis=2)[mask[y:y+256]].sum())
               for y in range(0, mask.shape[0], 256))


def run(case, survey, engine):
    source = survey / case
    dest = OUT / "cases" / case
    a, b, legacy = [read(source / f) for f in ["02_warped_a.png", "03_warped_b.png", "06_initial.png"]]
    ma, mb = [read(source / f, True) for f in ["mask_a.png", "mask_b.png"]]
    size = a.shape[1::-1]
    assert size == ((2134, 1170) if case == FIELD else (3801,4999)), "Reviewed native polygons require archived canvas dimensions."
    motion, detection = motion_proposals(a,b,ma,mb)
    owner, _, seam = optimal_seam(a,b,ma,mb,bridge_motion=True,motion_mask=motion)
    base = multiband_blend(a,b,ma,mb,owner)
    audit = {}
    if case == FIELD:
        mask = mask_from_poly(ma.shape, [FIELD_BODY, FIELD_SHADOW], 6)
        final, audit = erase_dynamic_clone(base, mask, engine, checkpoint_dir=dest / "checkpoints",
            hint="Remove the martial-arts pose entirely including the extended fist, legs and shadow. "
                 "Continue the white pitch marking, running track, grass texture and tree line naturally. "
                 "No person at this position. The other athlete at left must stay.")
        donor, donor_valid = a, ma
        keep = mask_from_poly(ma.shape, [[(575,601),(624,601),(671,725),(641,795),(636,914),
                                          (562,914),(563,797),(521,766),(533,722)]], 2)
        kept_drift = changed_pixels(base, final, keep != 0)
        details = dict(retained_pose_changed_px=kept_drift,
                       edit_outside_overlap_px=int(np.count_nonzero((mask>0)&((ma==0)|(mb==0)))),
                       reference_note="MAE vs warped A only inside valid measured overlap. Not pixel-perfect ground truth for B.",
                       identity_protocol="Reviewer-selected right pose and cast shadow; untouched left pose.")
        how = engine
        sub = "Same native crop in all panels. Right-hand pose and its cast shadow selected; left-hand pose protected."
    else:
        # A motion-weighted cut can end at the A footprint boundary, where
        # routing around the partial B subject is topologically impossible.
        # Adopt the whole B observation of this lower-floor interaction:
        # one intact B pose on the left, the measured empty ground on the
        # right. Ramp only within a broad context ring clear of both bodies.
        score_mask = mask_from_poly(ma.shape, [MALL_BODY], 12)
        x,y,r,t = 1350,3350,2070,4160
        mask = np.zeros(ma.shape, np.uint8)
        mask[y:t,x:r] = 255
        final = restore_observed_pose(base, b, mb, mask, feather=58)
        how = "registered_pose_and_background_B"
        donor, donor_valid = b, mb
        details = dict(reference_note="Scored right-hand pose region is known-empty in B. Its agreement is a donor check, not independent ground truth.",
                       identity_protocol="Use measured empty floor behind A pose; keep B's intact walking subject. Do not erase unique shoppers.")
        sub = "Upper + lower walkway / native crops. Keep intact shoppers; use observed empty floor for the displaced pose."
    inside = mask != 0
    protected = changed_pixels(base, final, ~inside)
    edits = changed_pixels(base, final, inside)
    if protected:
        raise RuntimeError("Protected pixels changed!")
    if case == FIELD and not edits:
        raise RuntimeError("No masked clone edit took effect.")
    score = cv2.bitwise_and(mask if case == FIELD else score_mask, (donor_valid!=0).astype(np.uint8)*255)
    row = dict(id=case, kind="dynamic", width=size[0], height=size[1], engine=how,
               legacy_source="06_initial.png (archived 0.5.1 clear fusion)", detection=detection,
               motion_pixels=int(np.count_nonzero(motion)), seam_in_motion_px=int(np.count_nonzero(seam & (motion!=0))),
               reviewed_mask_source=("native pose/shadow polygons + 6px safety dilation" if case == FIELD else
                                     "reviewed lower-floor two-pose context rectangle; feather strictly inward"),
               edit_mask_px=int(np.count_nonzero(mask)), editable_changed_pixels=edits,
               protected_changed_pixels=protected, observed_reference_px=cv2.countNonZero(score),
               archived_roi_mae=mae(legacy, donor, score), seam_roi_mae=mae(base, donor, score),
               final_roi_mae=mae(final, donor, score), erase_audit=audit, **details)
    if case==FIELD:
        row["requested_model"]=("gpt-image-2.6-sunburst" if engine=="cloud_gpt26" else None)
    row["source_baseline_hash"]=hashlib.sha256((source/"06_initial.png").read_bytes()).hexdigest()
    figpath = OUT / "figures" / f"{case}.png"
    save(dest/"motion_mask.png", motion*255)
    save(dest/"clone_mask.png", mask)
    save(dest/"seam.png", seam.astype(np.uint8)*255)
    save(dest/"before_erase.png", base)
    save(dest/"after_erase.png", final)
    crop_figure(case, (legacy,base,final), figpath, sub)
    row["figure"]=str(figpath.relative_to(OUT).as_posix())
    (dest/"metrics.json").write_text(json.dumps(row,indent=2)+"\n",encoding="utf8")
    return row



def resident_bytes():
    """Current and peak process working set, including native OpenCV allocations."""
    import os
    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes
        class Counters(c.Structure):
            _fields_ = [("cb", wintypes.DWORD),("PageFaultCount", wintypes.DWORD)] + [
                (v,c.c_size_t) for v in ("PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage",
                  "QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage",
                  "PagefileUsage","PeakPagefileUsage")]
        counts=Counters()
        counts.cb=c.sizeof(counts)
        from ctypes import windll
        if not windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(-1),c.byref(counts),counts.cb):
            raise OSError("Cannot query working set")
        return counts.WorkingSetSize, counts.PeakWorkingSetSize
    # Peak RSS reported by Linux in KiB, by macOS in bytes.
    import resource, sys
    high=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    return None, high


def profile_native(case, survey):
    from time import perf_counter
    src=survey/case
    a,b=[read(src/f) for f in ("02_warped_a.png","03_warped_b.png")]
    ma,mb=[read(src/f,True) for f in ("mask_a.png","mask_b.png")]
    before, previous_peak=resident_bytes()
    start=perf_counter()
    proposals=detect_moving_objects(a,b,ma,mb)
    seconds=perf_counter()-start
    _, peak=resident_bytes()
    return dict(input_wh=list(a.shape[1::-1]), detections=len(proposals), analysis_s=round(seconds,4),
                resident_before_bytes=before, process_peak_bytes=peak, peak_before_bytes=previous_peak,
                scope="Fresh process; native inputs loaded; measured detect_moving_objects only, no cloud or seam. Peak includes interpreter and inputs.")


def audit_artifacts(row, survey):
    """Validate persisted native outputs independently; never submit an image edit."""
    import subprocess, sys
    case=row["id"]
    folder=OUT/"cases"/case
    base, final = [read(folder/f) for f in ("before_erase.png","after_erase.png")]
    mask=read(folder/"clone_mask.png",True)
    allowed=mask!=0
    diff=np.zeros(mask.shape,np.uint8)
    h0,h1=hashlib.sha256(),hashlib.sha256()
    for y in range(0,mask.shape[0],128):
        band=np.s_[y:y+128,:]
        protected=~allowed[band]
        h0.update(base[band][protected].tobytes())
        h1.update(final[band][protected].tobytes())
        diff[band]=np.any(base[band]!=final[band],axis=2).astype(np.uint8)*255
    assert h0.digest()==h1.digest() and not np.any(diff[~allowed]), "Pixels changed outside mask"
    assert cv2.countNonZero(diff)==row["editable_changed_pixels"]
    row["protected_sha256_bgr_before"]=h0.hexdigest()
    row["protected_sha256_bgr_after"]=h1.hexdigest()
    row["protected_pixels"]=int(np.count_nonzero(~allowed))
    row["protected_hash_protocol"]="Uncompressed BGR triplets, row-major, clone_mask==0, full native canvas."
    save(folder/"changed_pixels.png",diff)
    # Produce a separate annotated plate; the main final figure is clean.
    left, top, right, bottom=((460,565,1410,1020) if case==FIELD else (1250,3280,2180,4210))
    score=(cv2.bitwise_and(mask,read(survey/case/"mask_a.png",True)) if case==FIELD
           else mask_from_poly(mask.shape,[MALL_BODY],12))
    save(folder/"score_mask.png",score)
    shot=base[top:bottom,left:right].copy()
    for plane,bgr in [(mask,(60,94,255)),(score,(220,213,42))]:
        contours=cv2.findContours(plane[top:bottom,left:right],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(shot,contours,-1,bgr,2,cv2.LINE_AA)
    key=np.full((40,shot.shape[1],3),(44,30,17),np.uint8)
    cv2.putText(key,"RED: allowed edit   CYAN: scored ROI   OUTSIDE: pixel-locked",
                (10,27),cv2.FONT_HERSHEY_SIMPLEX,.64,(244,244,244),1,cv2.LINE_AA)
    save(folder/"mask_review.png",np.vstack((key,shot)))
    row["native_detection_profile"]=json.loads(subprocess.check_output([
        sys.executable,str(Path(__file__).resolve()),"--profile-native","--case",case,
        "--survey",str(survey.resolve())],text=True))
    row["identity_review"]=dict(protocol="Manual review in registered source and three-panel output; count only selected foreground identity, not bystanders; not an automatic people counter.",
                                tracked_subject=("foreground athlete" if case==FIELD else "lower-floor yellow-shirt shopper"),
                                archived_intact=1 if case==FIELD else 0,
                                archived_ghosts=1 if case==FIELD else 2,
                                seam_intact=2 if case==FIELD else 1,
                                seam_partial=0 if case==FIELD else 1,
                                final_intact=1,final_partial_or_ghost=0)
    if case==MALL:
        row["reviewed_mask_source"]="Lower-floor context rectangle [1350,3350,2070,4160) with 58px inward feather; independent right-pose scoring polygon dilated 12px."
    row["mask_review"]=str((folder/"mask_review.png").relative_to(OUT).as_posix())
    (folder/"metrics.json").write_text(json.dumps(row,indent=2)+"\n",encoding="utf8")
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", type=Path, default=ROOT.parents[1]/"outputs/midterm-survey")
    parser.add_argument("--engine", choices=["cloud_gpt26","fast_local","local_sdxl"], default="fast_local")
    parser.add_argument("--case", choices=[FIELD,MALL,"all"], default="all")
    parser.add_argument("--audit-existing", action="store_true", help="Verify final PNGs and profile native detection; never edits or calls the cloud.")
    parser.add_argument("--profile-native", action="store_true", help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.profile_native:
        if args.case not in (FIELD,MALL): parser.error("Specify one case to profile")
        print(json.dumps(profile_native(args.case, args.survey)))
        return
    for case in ([FIELD,MALL] if args.case=="all" else [args.case]):
        if args.audit_existing:
            row=json.loads((OUT/"cases"/case/"metrics.json").read_text(encoding="utf8"))
        else:
            row=run(case, args.survey, args.engine)
        row=audit_artifacts(row,args.survey)
        print(case, row["engine"], "protected changed:",row["protected_changed_pixels"],flush=True)
    rows=[]
    for case in (FIELD,MALL):
        p=OUT/"cases"/case/"metrics.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf8")))
    (OUT/"dynamic_cases.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf8")


if __name__=="__main__":
    main()
