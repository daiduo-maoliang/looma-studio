"""Opt-in, zero-configuration controller for a *pair* of photographs.

No paths reach the decision functions. Registration is estimated once on the
ordinary path and the accepted geometry is reused for every downstream stage.
The default StitchPipeline does not depend on this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .auto_pro_appearance import diagnose_focus, diagnose_light, diagnose_motion
from .auto_seam_router import CLOUD_GPT26, detect_seam_defects, route_seam_repair, verify_repaired_seam
from .blending import feather_blend
from .clear_fusion import fuse, fuse_optimal
from .config import load_config
from .errors import CancelledError, StitchError
from .hdr_exposure_fusion import fuse_hdr_pair
from .image_io import read_image
from .pano_quality_audit import audit_panorama
from .seam_mask import generate_seam_mask, repair_mask_from_line
from .types import StitchResult


CANVAS_THRESHOLD = 3_500_000
_STANDARD = {"global_homography", "auto_seam_router", "audit_panorama"}


@dataclass
class AutoProPlan:
    """Ordered decisions. 'enabled' denotes the applied path, not a suggestion."""
    decision_trace: list[dict] = field(default_factory=list)

    def record(self, stage: int, module: str, enabled: bool, reason: str, evidence: dict):
        self.decision_trace.append(dict(stage=stage, module=module, enabled=bool(enabled),
                                        status="已启用" if enabled else "已跳过",
                                        reason=reason, evidence=evidence))

    @property
    def enabled_modules(self) -> list[str]:
        return [d["module"] for d in self.decision_trace if d["enabled"] and d["module"] not in _STANDARD]

    @property
    def warp_mode(self) -> str:
        return next((m for m in ("layered_parallax", "apap") if m in self.enabled_modules), "homography")


@dataclass
class AutoProResult:
    stitch_result: StitchResult
    plan: AutoProPlan
    audit: dict
    total_seconds: float
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def decision_trace(self):
        return self.plan.decision_trace

    @property
    def final_image(self):
        return self.stitch_result.final_image

    def to_report(self) -> dict:
        return {"schema_version": 1, "status": "success",
                "plan": {"warp_mode": self.plan.warp_mode, "enabled_modules": self.plan.enabled_modules},
                "decision_trace": self.decision_trace, "audit": self.audit,
                "total_seconds": self.total_seconds, "timings": self.timings}


def audit_stitch(result: StitchResult) -> dict:
    """Compare complete final rasters with native acquisition support. No
    method-specific seam mask: both benchmark arms score the *same* task.
    """
    support = result.valid_mask
    if support is None:
        support = cv2.bitwise_or(result.registration.mask_a, result.registration.mask_b)
    return audit_panorama(result.final_image, valid_mask=support)


def _input(photo):
    if isinstance(photo, (str, Path)):
        try:
            photo = read_image(photo)
        except (StitchError, OSError):
            raise StitchError("无法读取输入图片，请检查文件。") from None
    if (not isinstance(photo, np.ndarray) or photo.ndim != 3 or photo.shape[2] != 3
            or photo.dtype != np.uint8 or min(photo.shape[:2]) < 16):
        raise StitchError("Smart Auto-Pro 需要至少 16×16 的 uint8 BGR 三通道图像。")
    return np.ascontiguousarray(photo)


def _traditional(reg, large):
    if not large:
        return feather_blend(reg)
    # The Studio archive expects a genuine feather baseline. Keep two native
    # distance maps but don't allocate several extra full-size RGB float arrays.
    da, db = (cv2.distanceTransform(m, cv2.DIST_L2, 5) for m in (reg.mask_a, reg.mask_b))
    dst = np.empty_like(reg.canvas_a)
    for y in range(0, da.shape[0], 128):
        rows = slice(y, y+128)
        den = da[rows] + db[rows]
        wa = np.divide(da[rows], den, out=np.zeros_like(den), where=den > 0)[..., None]
        dst[rows] = reg.canvas_a[rows]*wa + reg.canvas_b[rows]*(1.-wa)
        dst[rows][den == 0] = 0
    return dst


def _route(reg, base, corridor, line, support, config, consent, record, checkpoint):
    t = perf_counter()
    scan = detect_seam_defects(base, reg.canvas_a, reg.canvas_b,
                               line if line is not None else corridor.binary_mask,
                               reg.overlap_mask, config, source_overlap_mask=reg.overlap_mask,
                               base_valid_mask=support)
    hard = cv2.bitwise_and(scan["auto_repair_mask"], reg.overlap_mask)
    boxes = [list(b) for b in scan["boxes"]]
    # Even with consent, don't look up the cloud profile for a pure color shift
    # or texture change. Do not silently use local diffusion as a fallback.
    structure = scan["subscores"]["edge_break"] >= config["low_thresh"]
    usable = bool(boxes and cv2.countNonZero(hard))
    severe = usable and structure and scan["defect_score"] >= config["high_thresh"]
    x, y, w, h = cv2.boundingRect(hard)
    # A collection of small, widely separated boxes must not authorize a
    # panorama-wide upload. Keep all in the offline report instead. Even for a
    # single small hotspot send just its contextual ROI, not the default
    # minimum native square padded with unrelated parts of the original photo.
    pad = 48
    x0, y0 = max(0, x-pad), max(0, y-pad)
    x1, y1 = min(base.shape[1], x+w+pad), min(base.shape[0], y+h+pad)
    local = max(w, h) <= 1024 and (len(boxes) == 1 or sum(bw*bh for _, _, bw, bh in boxes) >= .15*w*h)
    eligible = severe and local
    decision = route_seam_repair(scan, cloud_available=None if eligible and consent else False)
    info = dict(score=scan["defect_score"], subscores=scan["subscores"], boxes_xywh=boxes,
                windows=scan["windows"], persistence=scan["persistence"],
                router_recommendation=decision, scan_seconds=perf_counter()-t,
                high_threshold=config["high_thresh"], structural_threshold=config["low_thresh"])
    if usable:
        message = f"发现 {len(boxes)} 处持续性拼缝疑点，见原画布定位框 (x,y,w,h)：{boxes[:4]}。"
    elif scan["windows"]:
        message = "检查走廊内未检出持续性缺陷，保留当前融合底图。"
    else:
        message = "无可检验的双侧窗口，保留底图；不能据此断言无缺陷。"
    output = base
    cloud = dict(authorized=consent, attempted=False, accepted=False, boxes_xywh=boxes)
    if not severe:
        why = "没有达到云端门槛的持续性结构断裂，不重绘。"
    elif not local:
        why = "缺陷范围过大或位置分散；为避免上传大范围画面，仅提供定位提示。"
    elif not consent:
        why = "纯离线：已标出疑似硬断裂，未查询凭据、未发送图片。"
    elif decision != CLOUD_GPT26:
        why = "云端服务未就绪，保留底图与定位提示。"
    else:
        from .cloud_seam_repair import repair_seam
        checkpoint("已授权：仅精修定位到的结构断裂", 85)
        cloud["attempted"] = True
        cloud["context_xywh"] = [x0, y0, x1-x0, y1-y0]
        roi = np.s_[y0:y1, x0:x1]
        try:
            patch, _ = repair_seam(base[roi].copy(), hard[roi])
        except CancelledError:
            raise
        except Exception:
            # External providers can put URLs, headers or local paths in
            # exception messages. Do not copy them into the user's report.
            why = "云端局部精修未成功，已保留离线底图；请检查服务设置。"
        else:
            candidate = base.copy()
            candidate[roi] = patch
            checked = verify_repaired_seam(base, candidate, hard, config)
            output = checked["image"]
            cloud.update(accepted=checked["accepted"], guard_reasons=checked["reasons"])
            why = ("云端仅重绘缺陷区，已通过局部质量守卫。" if checked["accepted"]
                   else "局部复检未通过，已回退原图。")
    info["delivered_action"] = ("cloud_repaired" if cloud["accepted"] else
                                "kept_base_with_locations" if usable else "kept_base")
    record(4, "auto_seam_router", True, message, info)
    record(4, "cloud_seam_repair", cloud["accepted"], why, cloud)
    return output, scan, cloud["accepted"]


def diagnose_and_stitch_auto_pro(img_a, img_b, *, allow_cloud_ai=False,
                                 progress=None, cancelled=None, canvas_limits=None) -> AutoProResult:
    """Stitch two BGR uint8 arrays or files; offline unless authorized *for this call*.

    Raises StitchError rather than returning an unregistered contact sheet.
    Progress uses the Studio callback signature (Chinese message, percent).
    """
    from .auto_pro_geometry import diagnose_geometry

    if type(allow_cloud_ai) is not bool:
        raise ValueError("allow_cloud_ai 必须是本次调用明确给出的布尔值。")
    started = perf_counter()

    def checkpoint(message, percent):
        if cancelled and cancelled():
            raise CancelledError("已取消。")
        if progress:
            progress(message, percent)

    checkpoint("读取双图，诊断拍摄环境与镜头", 3)
    a, b = _input(img_a), _input(img_b)
    cfg = load_config()
    plan = AutoProPlan()
    t = perf_counter()
    geometry = cfg["registration"]
    if canvas_limits is not None:
        max_pixels, max_side = canvas_limits
        if any(type(x) is not int or x <= 0 for x in canvas_limits):
            raise ValueError("Expected positive integer canvas limits")
        geometry = {**geometry, "max_canvas_pixels": max_pixels, "max_canvas_side": max_side}
    reg = diagnose_geometry(a, b, geometry, plan.record)
    reg_seconds = perf_counter()-t
    checkpoint("测量重叠区光照、色温与局部运动", 43)
    t = perf_counter()
    hdr, light = diagnose_light(reg)
    if light["delta_L"] is not None:
        light_reading = (f"重叠区 |ΔL*|={light['delta_L']:.1f}、|Δab|={light['delta_ab']:.1f}，"
                         f"同向样本 {light['agreement']:.0%}；")
    else:
        light_reading = f"非剪裁配对样本不足（{light['usable']}/{light['samples']}）；"
    plan.record(3, "hdr_color_harmony", hdr,
                light_reading + ("执行双源曝光融合。" if hdr else "未通过色调守卫，保留原色。"), light)
    motion, movement = diagnose_motion(reg, hdr)
    plan.record(3, "dynamic_ghost_cleaner", motion is not None,
                (f"保护 {len(movement['boxes_xywh'])} 个连通运动疑区（{movement['protected_pixels']} 像素），"
                 "绕行切缝，不自动删除人物。"
                 if motion is not None else "未发现足够大且局部集中的运动不一致块。"), movement)
    appearance_seconds = perf_counter()-t
    checkpoint("选择画布与细节策略，生成融合底图", 57)
    t = perf_counter()
    sharp, focus = diagnose_focus(reg, motion)
    pixels = reg.mask_a.size
    large = pixels > CANVAS_THRESHOLD
    perf = dict(fast_hierarchical_seam=large, tiled_multiband=large, detail_enhance_warped=sharp)
    cut = hdr or large or sharp or motion is not None or plan.warp_mode == "layered_parallax"
    line = None
    if cut:
        builder = fuse_hdr_pair if hdr else fuse_optimal
        base, line, metrics = builder(reg, cfg["clear_fusion"], perf=perf, motion_mask=motion)
        traditional = _traditional(reg, large)
        mask = repair_mask_from_line(line, reg.overlap_mask, cfg["mask"], "optimal_multiband")
    else:
        # Same guarded adaptive-detail math as the default path, without the
        # unused Poisson comparison or a forced graph cut on clean pairs.
        base, metrics = fuse(reg, cfg["clear_fusion"])
        traditional = base if metrics.get("kept_aligned_input") else feather_blend(reg)
        mask = generate_seam_mask(reg, cfg["mask"])
    threshold = dict(canvas_pixels=pixels, threshold_pixels=CANVAS_THRESHOLD)
    fast = metrics.get("seam_backend") == "fast_hierarchical"
    plan.record(4, "fast_hierarchical_seam", fast,
                (f"画布 {pixels} 像素超过门槛，采用分层拼缝。" if fast else
                 "大画布须优先保护运动物体或深度层，改用受约束图割。" if large else
                 f"画布 {pixels} 像素未超过 350 万，无需分层切缝。"),
                {**threshold, "backend": metrics.get("seam_backend"), "requested": large})
    plan.record(4, "tiled_multiband", large, "大画布启用分块多频段融合。" if large else
                "画布未超过 350 万像素，无需分块。", {**threshold, "backend": metrics.get("blend_backend")})
    gain = metrics.get("detail", {}).get("gain")
    applied = gain is not None and gain > 0
    plan.record(4, "detail_enhance_warped", applied,
                (f"重叠纹理锐度比 {focus['median_relative_acutance']:.2f}；以增益 {gain:.2f} 仅增强非锚定像素。"
                 if applied else
                 "发现清晰度落差，但输出所有权分区的二次守卫未通过，不锐化。" if sharp else
                 "同位置纹理未显示稳定清晰度落差，不锐化。"),
                {**focus, "requested": sharp, "gain": gain})
    fusion_seconds = perf_counter()-t
    checkpoint("无参考定位拼缝疑点", 76)
    t = perf_counter()
    support = cv2.bitwise_or(reg.mask_a, reg.mask_b)
    final, scan, used_cloud = _route(reg, base, mask, line, support, cfg["auto_router"],
                                     allow_cloud_ai, plan.record, checkpoint)
    routing_seconds = perf_counter()-t
    stitch = StitchResult(traditional, final, reg, mask, {
        **reg.metrics, **{"clear_"+k: v for k, v in metrics.items()},
        "registration_seconds": reg_seconds, "hdr_color_harmony": hdr, "use_ai": used_cloud,
        "clear_motion_aware": motion is not None, "clear_motion_boxes": movement["boxes_xywh"],
        "clear_fusion_enabled": True, "perf_engine_flags": sorted(k for k, v in perf.items() if v),
        "seam_method": mask.method}, repair_base_image=base, seam_mask=line, repair_region=reg.overlap_mask,
        defect_heatmap=scan["defect_heatmap"], defect_overlay=scan["defect_overlay"],
        auto_repair_mask=scan["auto_repair_mask"], valid_mask=support)
    checkpoint("对交付像素进行六维质量体检", 94)
    t = perf_counter()
    audit = audit_stitch(stitch)
    audit_seconds = perf_counter()-t
    plan.record(4, "audit_panorama", True, f"基于最终成片与真实覆盖掩膜完成体检，总分 {audit['overall_score']:.2f}。",
                dict(overall_score=audit["overall_score"], scores=audit["scores"],
                     limited_dimensions=audit["limited_dimensions"]))
    elapsed = perf_counter()-started
    result = AutoProResult(stitch, plan, audit, elapsed, dict(
        registration=reg_seconds, light_and_motion=appearance_seconds,
        focus_and_fusion=fusion_seconds, seam_routing=routing_seconds, final_audit=audit_seconds))
    stitch.metrics.update(total_seconds=elapsed, auto_pro=result.to_report())
    checkpoint("Smart Auto-Pro 完成", 100)
    return result
