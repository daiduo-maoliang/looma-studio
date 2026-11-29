"""Multi-image geometry, global photometry and content-aware panorama stitching.

Coordinates always refer to the final center-frame canvas (before the recorded
last crop). No pair is fitted to an already blended/resampled panorama.
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np

from .config import active_perf_flags, load_config
from .errors import CancelledError, StitchError
from .multi_geometry import _translate_columns, _wave_plan, build_geometry, straighten_panorama
from .multi_input import read_sources
from .multi_photometry import Patch, exposure_gains, feather_reference, gradient_residual, smooth_color_fields
from .clear_fusion import blend_registered_pair
from .seam_mask import repair_mask_from_line
from .types import RegistrationResult, StitchResult


def _safe_crop(support, mode="area"):
    """All-valid rectangular export on a conservative occupancy grid.

    Each cell takes the minimum of its full pixel block, not a nearest or
    average sample. Refine outwards on original pixels; even a one-pixel void
    cannot enter the export. In wide mode, only on a landscape canvas,
    prefer the wider of near-ties: retain at least 90% of maximum area.
    No letterboxing, padding, resizing, or forced panorama aspect ratio.
    """
    h, w = support.shape
    if mode not in ("area","wide"):
        raise ValueError("multi_stitch.crop must be 'area' or 'wide'")
    prefer_wide = mode=="wide" and w>h
    step = max(1, (max(h,w)+639)//640)
    xs, ys = np.arange(0,w,step), np.arange(0,h,step)
    grid = np.minimum.reduceat(np.minimum.reduceat(support,ys,axis=0),xs,axis=1)
    xe = np.r_[xs,w]
    heights = np.zeros(len(xs)+1,int)
    best, box = 0, None
    for j,row in enumerate(grid):
        end = min(h,ys[j]+step)
        heights[:-1] = np.where(row, heights[:-1]+end-ys[j],0)
        stack = []
        for k,height in enumerate(heights):
            start = k
            while stack and stack[-1][1] > height:
                start, old = stack.pop()
                width = xe[k]-xs[start]
                score = width*old
                if prefer_wide:
                    bonus = min(1.,max(0.,(width/old-1.)/.65))
                    score *= 1.+bonus/9.
                if score > best:
                    best, box = score, (xs[start], end-old, xe[k], end)
            if height and (not stack or stack[-1][1] < height):
                stack.append((start, height))
    if not box:
        raise StitchError("未找到有完整像素覆盖的全景区域。")
    l,t,r,b = map(int,box)
    while l and support[t:b,l-1].all():
        l-=1
    while r<w and support[t:b,r].all():
        r+=1
    while t and support[t-1,l:r].all():
        t-=1
    while b<h and support[b,l:r].all():
        b+=1
    return l,t,r,b


def _coverage(patches, size):
    w,h = size
    count = np.zeros((h,w),np.uint8)
    for p in patches:
        count[p.y:p.bottom,p.x:p.right] += p.mask != 0
    return count


def _compose(patches, geometry, luts, levels, report, checkpoint, perf, *, hdr=False):
    """Keep source labels through every cut, including three-way junctions."""
    w,h = geometry.size
    composite = np.zeros((h,w,3),np.uint8)
    # Keep *unadjusted* sensor codes for the current fine-detail donor.
    # Scoring the blended panorama instead would mistake corrected whites
    # for unclipped texture on the next join, e.g. at three-frame overlaps.
    if hdr:
        from .hdr_exposure_fusion import fuse_exposure_mertens_overlap
        donor = np.zeros_like(composite)
    labels = np.zeros((h,w),np.uint8)
    occupied = np.zeros_like(labels)
    stable = geometry.traversal
    sorted_fields = smooth_color_fields([patches[i] for i in stable],geometry.size,[luts[i] for i in stable])
    fields = dict(zip(stable, sorted_fields))
    for nth,index in enumerate(geometry.traversal):
        checkpoint()
        p = patches[index]
        fixed = cv2.LUT(p.image,luts[index])
        field = fields[index]
        if field.min()!=128 or field.max()!=128:
            correction = cv2.resize(field,p.mask.shape[::-1],interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(fixed,1.,correction,1.,-128.,dst=fixed)
            del correction
        base_roi = np.s_[p.y:p.bottom,p.x:p.right]
        if not nth:
            cv2.copyTo(fixed, p.mask, composite[base_roi])
            if hdr:
                cv2.copyTo(p.image, p.mask, donor[base_roi])
            labels[base_roi][p.mask!=0] = index+1
            occupied[base_roi] = p.mask
            continue
        # A collar around the new footprint supplies old-only graph terminals.
        # Without it a rectangular, fully valid incoming patch consumes the
        # entire overlap and produces a straight cut at its physical boundary.
        halo = max(8, (max(p.mask.shape)+95)//96)
        l,t,r,b = max(0,p.x-halo),max(0,p.y-halo),min(w,p.right+halo),min(h,p.bottom+halo)
        roi = np.s_[t:b,l:r]
        here = np.s_[p.y-t:p.bottom-t,p.x-l:p.right-l]
        prev, ma = composite[roi], occupied[roi]
        new = np.zeros_like(prev)
        mb = np.zeros(ma.shape,np.uint8)
        new[here], mb[here] = fixed, p.mask
        del fixed
        if hdr:
            if perf.get("fast_hierarchical_seam"):
                from .perf_engine import fast_hierarchical_optimal_seam
                owns_a, owns_b, _ = fast_hierarchical_optimal_seam(prev, new, ma, mb)
            else:
                from .optimal_seam import optimal_seam
                owns_a, owns_b, _ = optimal_seam(prev, new, ma, mb, bridge_motion=True)
            # All frames already share the N-camera exposure/colour solve;
            # repeated two-camera white balancing would introduce drift.
            # Only complementary exposures may override the geometric cut.
            raw_new = np.zeros_like(new)
            raw_new[here] = p.image
            blended, photo_a = fuse_exposure_mertens_overlap(
                prev, new, ma, mb, owns_a, levels=levels,
                exposure_sources=(donor[roi], raw_new), return_owner=True,
                tiled=perf.get("tiled_multiband", False),
            )
            take_b = (mb != 0) & ((ma == 0) | ~photo_a)
            if perf.get("detail_enhance_warped"):
                from .seam_detail_enhancer import enhance_warped_overlap_detail
                blended = enhance_warped_overlap_detail(
                    blended, (ma != 0) & ~take_b, take_b, (ma != 0) & (mb != 0))
            prev[:] = blended
            cv2.copyTo(raw_new, take_b.view(np.uint8), donor[roi])
            del raw_new, blended, photo_a, take_b
        else:
            merged, _, owns_b, _audit = blend_registered_pair(
                prev, new, ma, mb, levels, perf, bridge_motion=True)
            prev[:] = merged
            del merged
        labels[roi][owns_b] = index+1
        cv2.bitwise_or(ma,mb,dst=ma)
        report(f"避障切缝与多频段融合 {nth}/{len(patches)-1}", 46+int(36*nth/(len(patches)-1)))
    return composite,labels


def _label_edges(labels, overlap):
    line = np.zeros_like(labels)
    for a,b,p,q in ((labels[:,:-1],labels[:,1:],line[:,:-1],line[:,1:]),
                     (labels[:-1,:],labels[1:,:],line[:-1,:],line[1:,:])):
        edge = (a!=b)&(a>0)&(b>0)
        p[edge] = 255
        q[edge] = 255
    return cv2.bitwise_and(line,overlap)


def _cropped_patch(p, crop):
    l,t,r,b = crop
    img, mask = np.zeros((b-t,r-l,3),np.uint8), np.zeros((b-t,r-l),np.uint8)
    x,y,right,bottom = max(l,p.x),max(t,p.y),min(r,p.right),min(b,p.bottom)
    if x<right and y<bottom:
        src = p.region(x,y,right,bottom)
        dest = np.s_[y-t:bottom-t,x-l:right-l]
        mask[dest] = p.mask[src]
        cv2.copyTo(p.image[src],mask[dest],img[dest])
    return img,mask


def _router_source_pair(patches, crop):
    """On each exactly-two-camera overlap, keep BOTH registered observations.

    Pairs vary across the panorama. Exclude their junctions from support;
    a missing donor, black padding, or a third viewpoint is not a disagreement.
    Work on the final cropped grid, without allocating N full-color canvases.
    """
    l, t, r, b = crop
    dtype = np.uint8 if len(patches) <= 8 else np.uint16
    codes = np.zeros((b-t, r-l), dtype)
    slices = []
    for i, p in enumerate(patches):
        x0, y0, x1, y1 = max(l, p.x), max(t, p.y), min(r, p.right), min(b, p.bottom)
        if x1 <= x0 or y1 <= y0:
            continue
        src = p.region(x0, y0, x1, y1)
        dst = np.s_[y0-t:y1-t, x0-l:x1-l]
        codes[dst] |= (p.mask[src] != 0).astype(dtype) << i
        slices.append((i, p, src, dst))
    lut = np.array([v.bit_count() == 2 for v in range(1 << len(patches))], np.uint8)
    brush = np.ones((3, 3), np.uint8)
    pair_ok = (lut[codes] != 0) & (cv2.erode(codes, brush) == cv2.dilate(codes, brush))
    a = np.zeros((*codes.shape, 3), np.uint8)
    bgr_b = np.zeros_like(a)
    for i, p, src, dst in slices:
        local = codes[dst]
        use = pair_ok[dst] & ((local & (1 << i)) != 0)
        smaller_present = (local & ((1 << i)-1)) != 0
        for target, mask in ((a, use & ~smaller_present), (bgr_b, use & smaller_present)):
            cv2.copyTo(p.image[src], mask.astype(np.uint8), target[dst])
    return a, bgr_b, np.uint8(pair_ok)*255


def _level_patches(patches, dy):
    """Apply the same coordinate change to every source, before seam finding."""
    for p in patches:
        delta = dy[p.x:p.right] + p.y
        ok = p.mask != 0
        cols = ok.any(axis=0)
        if not cols.any():
            raise StitchError("多图投影缺少有效像素。")
        top = int((np.argmax(ok, axis=0) + delta)[cols].min())
        end = int((p.mask.shape[0] - np.argmax(ok[::-1], axis=0) + delta)[cols].max())
        p.image = _translate_columns(p.image, delta-top, end-top)
        p.mask = _translate_columns(p.mask, delta-top, end-top)
        p.y = top


def _stitch_many_base(images, config=None, *, progress=None, cancelled=None, measure_quality=False,
                      keep_borders=False, native_video=False, max_sources=8):
    """Stitch 3–8 unordered images/paths; no model downloads or AI by default.

    Returns a workbench-compatible StitchResult. `traditional_image` is a
    genuine N-source uncorrected feather reference on the *identical* grid.
    `seam_mask` is the final ownership boundary; `repair_region` is the union
    of all overlaps. The legacy registration preview represents one real MST
    edge, not the total repair region or the panorama itself.
    """
    started = perf_counter()
    cfg = config if config is not None else load_config()
    options = cfg.get("multi_stitch", {})
    def checkpoint():
        if cancelled and cancelled():
            raise CancelledError("已取消多图拼接。")
    def report(msg, percent):
        if progress:
            progress(msg,percent)
    checkpoint()
    report("读取多图序列",2)
    sources = read_sources(list(images), cancelled=cancelled, allow_pair=native_video, max_sources=max_sources)
    report("匹配所有图对，求最大生成树与中心基准帧",7)
    geometry = build_geometry(sources, projection=options.get("projection","auto"),
                              registration_config=cfg["registration"], cancelled=cancelled,
                              max_canvas_pixels=options.get("max_canvas_pixels",20_000_000),
                              max_canvas_side=options.get("max_canvas_side",14000))
    if native_video and geometry.scale < 1.:
        raise StitchError("原尺寸视频全景超出画布预算；请缩短摇拍范围，或调高 multi_stitch 画布上限。")
    warp_budget = options.get("max_warp_pixels")
    if warp_budget is not None and geometry.warp_pixels > warp_budget:
        raise StitchError("投影后各视点合计超过拼接像素预算。")
    patches = []
    for i,source in enumerate(sources):
        checkpoint()
        patches.append(Patch(*geometry.warp(i,source)))
    reg_seconds = perf_counter()-started
    count = _coverage(patches,geometry.size)
    wave = {}
    if options.get("straighten", False):
        checkpoint()
        report("估计宽幅全景的倾斜与拱弯", 34)
        dy, h = _wave_plan(count)
        wave["sequence_wave_applied"] = bool(dy.any())
        if dy.any():
            # Geometry.transforms and canvas_transform describe the pre-wave
            # projection. Record its exact additional column-wise mapping.
            wave["sequence_pre_wave_size"] = list(geometry.size)
            wave["sequence_wave_shifts"] = dy.tolist()
            _level_patches(patches, dy)
            geometry = replace(geometry, size=(geometry.size[0], h))
            count = _coverage(patches, geometry.size)
    crop_mode = "full_support" if keep_borders else options.get("crop","wide")
    if keep_borders:
        x,y,w,h = cv2.boundingRect(count)
        crop = x,y,x+w,y+h
    else:
        crop = _safe_crop(count,crop_mode)
    l,t,r,b = crop
    view = np.s_[t:b,l:r]
    region = (count[view]>=2).astype(np.uint8)*255
    valid = (count[view]!=0).astype(np.uint8)*255
    del count
    report("求解全部重叠区的全局曝光增益",36)
    # Canonical iteration order also makes floating-point accumulations
    # reproducible when the same photos arrive in a different order.
    stable_patches = [patches[k] for k in geometry.traversal]
    gain_ordered, metrics, lut_ordered = exposure_gains(stable_patches,return_luts=True)
    undo = np.argsort(geometry.traversal)
    gains, luts = gain_ordered[undo], [lut_ordered[k] for k in undo]
    checkpoint()
    report("生成原始曝光的多图羽化对照",40)
    baseline = feather_reference(stable_patches,crop,checkpoint)
    levels = cfg.get("clear_fusion",{}).get("multiband_levels",5)
    hdr = cfg.get("hdr_color_harmony", False)
    perf = cfg.get("perf_engine", {})
    flags = active_perf_flags(perf)
    if flags:
        metrics["perf_engine_flags"] = flags
    composite, labels = _compose(patches,geometry,luts,levels,report,checkpoint,perf,hdr=hdr)
    final = np.ascontiguousarray(composite[view])
    line = _label_edges(labels[view],region)
    del labels,composite
    if hdr:
        from .hdr_exposure_fusion import apply_local_tone_harmony
        checkpoint()
        report("统一全景曝光细节与局部色调", 85)
        final = apply_local_tone_harmony(final, valid)
    checkpoint()
    report("生成联合接缝与可编辑区域",88)
    method = "hdr_exposure_fusion" if hdr else "optimal_multiband"
    mask = repair_mask_from_line(line,region,cfg["mask"],f"multi_{method}")
    if measure_quality:
        metrics.update(gradient_residual(patches,crop,region,baseline,final))
    i,j = geometry.traversal[:2]
    ca,ma = _cropped_patch(patches[i],crop)
    cb,mb = _cropped_patch(patches[j],crop)
    # For cylindrical results H describes only the relative input cameras;
    # the nonlinear final mapping is identified explicitly in the metadata.
    native = geometry.native_homographies
    h_ba = np.linalg.solve(native[i],native[j])
    planar = geometry.transforms
    canvas = np.array([[1.,0.,-l],[0.,1.,-t],[0.,0.,1.]]) @ planar[i] if planar is not None else np.eye(3)
    router = cfg.get("auto_router", {})
    pair = None
    if router.get("enabled") or router.get("preview_overlay"):
        checkpoint()
        report("提取同一画布的双源接缝观测", 95)
        pair = _router_source_pair(patches, crop)
    elapsed = perf_counter()-started
    metrics.update(**wave, sequence_count=len(sources),sequence_order=list(geometry.order),
                   sequence_center=geometry.center,sequence_traversal=list(geometry.traversal),
                   sequence_tree_edges=list(geometry.tree_edges),sequence_projection=geometry.projection,
                   sequence_gains=gains.tolist(),sequence_crop=list(crop),sequence_crop_mode=crop_mode,
                   sequence_scale=float(geometry.scale), sequence_focal_px=geometry.focal,
                   sequence_vertical_model=geometry.vertical_model,
                   sequence_canvas_size=list(geometry.size), sequence_total_seconds=elapsed,
                   registration_seconds=reg_seconds, total_seconds=elapsed, ai_seconds=0.,
                   warp_mode_requested=cfg["registration"].get("warp_mode","homography"),
                   warp_mode_applied=geometry.projection, clear_fusion_method=method,
                   clear_fusion_enabled=True,use_ai=False, seam_method=mask.method)
    if hdr:
        metrics.update(hdr_color_harmony=True, clear_bands=levels)
    reg = RegistrationResult(sources[i],sources[j],ca,cb,ma,mb,cv2.bitwise_and(ma,mb),
                             h_ba,canvas,geometry.match_image,metrics.copy())
    checkpoint()
    report("多图全景完成",100)
    return StitchResult(baseline,final,reg,mask,metrics,repair_region=region,source_images=sources,
                        repair_base_image=final,seam_mask=line,router_source_pair=pair,valid_mask=valid)


def stitch_many(images, config=None, *, progress=None, cancelled=None, measure_quality=False,
                keep_borders=False, cloud_confirmed=False, native_video=False, max_sources=8):
    """Stitch and optionally outpaint. keep_borders exports the raw support bbox
    instead of the legacy safe crop, even when border editing is disabled.
    native_video permits a short two-keyframe sweep and forbids budget downsampling.
    """
    from .pipeline import _apply_outpainting, _check_outpaint_consent
    cfg = config if config is not None else load_config()
    _check_outpaint_consent(cfg, cloud_confirmed)
    started = perf_counter()
    result = _stitch_many_base(images, cfg, progress=progress, cancelled=cancelled,
                               measure_quality=measure_quality, native_video=native_video, max_sources=max_sources,
                               keep_borders=keep_borders or
                               cfg.get("outpainting", {}).get("mode", "off") != "off")
    _apply_outpainting(result, cfg, progress=progress, cancelled=cancelled)
    result.metrics["sequence_total_seconds"] = result.metrics["total_seconds"] = perf_counter()-started
    return result
