from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np

from .blending import blend_generated_patch, feather_blend, poisson_blend
from .ai_guard import apply_ai_guard
from .config import active_perf_flags, load_config, validate_config
from .errors import CancelledError, InpaintingUnavailableError, StitchError
from .image_io import ensure_bgr, read_image
from .inpainting import DiffusersInpainter, extract_patch, restore_patch
from .registration import register_images, check_registration_divergence, cross_check_registration
from .refinement import prepare_structural_base
from .seam_mask import generate_seam_mask, repair_mask_from_line
from .types import MaskResult, StitchResult

ProgressCallback = Callable[[str, int], None]


def _check_outpaint_consent(config, confirmed):
    if config.get("outpainting", {}).get("mode") == "cloud_gpt26" and not confirmed:
        raise StitchError("云端去黑边需单次确认（CLI: --allow-cloud）；未发送图片。")


def _mark_pro_audit_as_source(metrics):
    # The receipt measured the original pixels, not this edited result.
    if "auto_pro" in metrics:
        metrics["source_auto_pro"] = metrics.pop("auto_pro")


def _apply_outpainting(result, config, *, progress=None, cancelled=None):
    """Final stage, after any seam repair. Never derive support from pixel color."""
    options = config.get("outpainting", {})
    mode = options.get("mode", "off")
    if mode == "off":
        return
    from .outpaint_borders import outpaint_borders
    if result.metrics.get("sequence_count", 2) > 2:
        if result.valid_mask is None or result.metrics.get("sequence_crop_mode") != "full_support":
            raise StitchError("此多图结果已裁剪，启用去黑边后请重新生成全景。")
    elif result.valid_mask is None:
        result.valid_mask = cv2.bitwise_or(result.registration.mask_a, result.registration.mask_b)
    kwargs = {"checkpoint_dir": options.get("checkpoint_dir")}
    if mode in ("local_sdxl", "local_sdxl_v2"):
        from .sdxl_inpainting import sdxl_options
        # Order #12 presets apply to an existing seam, not missing border
        # content. Retain the configured tile model/LCM settings.
        ai = config["inpainting"]
        profile = {**ai.get("sdxl", {}), "preset": "baseline"}
        if mode == "local_sdxl_v2":
            # V1 tile checkpoints cannot be replayed as progressive rings.
            # Leave the user's reusable V1 cache and seam/LCM config untouched.
            kwargs.pop("checkpoint_dir")
            kwargs["ring_width"] = options.get("ring_width", 128)
            profile.update(use_lcm=False, strength=.95)
        kwargs["sdxl_options"] = sdxl_options({**ai, "sdxl": profile})
    result.final_image, audit = outpaint_borders(result.final_image, result.valid_mask, mode,
                                                progress=progress, cancelled=cancelled, **kwargs)
    _mark_pro_audit_as_source(result.metrics)
    result.metrics["outpainting"] = audit


class StitchPipeline:
    def __init__(self, config: dict | None = None):
        self.config = config if config is not None else load_config()
        self._inpainter: DiffusersInpainter | None = None
        self._square_engine = None

    @staticmethod
    def _notify(callback: ProgressCallback | None, message: str, percent: int) -> None:
        if callback:
            callback(message, percent)

    def _finish_borders(self, result, *, progress, cancelled):
        # The border engine owns a tile-lifetime SDXL instance. A previous
        # seam stage may still have a GPU-resident legacy UNet or VAE.
        if self.config.get("outpainting", {}).get("mode") in ("local_sdxl", "local_sdxl_v2"):
            if self._square_engine is not None:
                self._square_engine.close()
                self._square_engine = None
            if self._inpainter is not None:
                import gc
                self._inpainter = None
                gc.collect()
        _apply_outpainting(result, self.config, progress=progress, cancelled=cancelled)

    def erase_clone(self, prepared: StitchResult, clone_mask: np.ndarray, *, cloud_confirmed=False,
                    progress=None, cancelled=None) -> StitchResult:
        """Edit the current final pixels, not a re-render. A motion box is not consent to erase."""
        from .dynamic_ghost_cleaner import erase_dynamic_clone
        options = self.config.get("dynamic_ghost", {})
        engine = options.get("engine", "fast_local")
        if engine == "cloud_gpt26" and not cloud_confirmed:
            raise StitchError("云端分身消除需单次确认；未发送图片。")
        if cancelled and cancelled():
            raise CancelledError("已取消。")
        extra = {}
        if engine == "local_sdxl":
            from .sdxl_inpainting import sdxl_options
            if self._square_engine is not None:
                self._square_engine.close()
                self._square_engine = None
            self._inpainter = None
            extra["sdxl_options"] = sdxl_options(self.config["inpainting"])
        start = time.perf_counter()
        image, audit = erase_dynamic_clone(prepared.final_image, clone_mask, engine,
                                           checkpoint_dir=options.get("checkpoint_dir"),
                                           progress=progress, cancelled=cancelled, **extra)
        elapsed = time.perf_counter() - start
        metrics = {**prepared.metrics, "dynamic_clone": audit, "clone_seconds": elapsed,
                   "total_seconds": prepared.metrics.get("total_seconds", 0.) + elapsed}
        _mark_pro_audit_as_source(metrics)
        return replace(prepared, final_image=image, clone_mask=np.uint8(clone_mask != 0) * 255, metrics=metrics)

    def run(self, image_a: str | Path | np.ndarray, image_b: str | Path | np.ndarray, *,
            use_ai: bool = False, custom_mask: np.ndarray | None = None,
            progress: ProgressCallback | None = None, prepared: StitchResult | None = None,
            cancelled: Callable[[], bool] | None = None,
            valid_mask_a: np.ndarray | None = None,
            valid_mask_b: np.ndarray | None = None,
            comparison_homography_b_to_a: np.ndarray | None = None,
            cloud_confirmed: bool = False, clone_mask: np.ndarray | None = None) -> StitchResult:
        started = time.perf_counter()
        if prepared is not None and prepared.has_auto_pro_geometry:
            raise StitchError("不能用手动配置重算 Pro 底图上的接缝。请关闭 Pro 开关，重新执行手动配准。")
        validate_config(self.config)
        _check_outpaint_consent(self.config, cloud_confirmed)
        if (clone_mask is not None and self.config.get("dynamic_ghost", {}).get("engine") == "cloud_gpt26"
                and not cloud_confirmed):
            raise StitchError("云端分身消除需单次确认；未发送图片。")
        router = self.config.get("auto_router", {})
        auto = router.get("enabled", False)
        if use_ai and not auto and self.config["inpainting"].get("engine") == "cloud" and not cloud_confirmed:
            raise StitchError("云端重绘需在桌面端单次确认；未发送图片。")
        if cancelled and cancelled():
            raise CancelledError("已取消。")
        timings = {}
        snap = self.config.get("local_flow_align", False)
        if prepared is not None:
            if snap and prepared.metrics.get("sequence_count", 2) > 2:
                raise StitchError("局部光流仅支持原始双图配准，不支持已融合的多图画布。")
            if snap != prepared.metrics.get("local_flow_enabled", False):
                raise StitchError("局部光流模式已更改，请重新生成拼接底图。")
        perf = self.config.get("perf_engine", {})
        flags = active_perf_flags(perf)
        if prepared is not None and prepared.metrics.get("perf_engine_flags", []) != flags:
            raise StitchError("分块、切缝或细节增强设置已更改，请重新生成拼接底图。")
        requested = self.config["registration"].get("warp_mode", "homography")
        if (prepared is not None and prepared.metrics.get("sequence_count", 2) <= 2
                and requested != prepared.metrics.get("warp_mode_requested", "homography")):
            raise StitchError("配准变形模式已更改，请重新配准后再使用接缝蒙版。")
        if prepared is not None and prepared.metrics.get("sequence_count", 2) <= 2:
            saved = prepared.registration.metrics
            registration_options = self.config["registration"]
            if (bool(registration_options.get("auto_lens_undistort")) != ("radial_distortion" in saved)
                    or bool(registration_options.get("extreme_matching")) != bool(saved.get("extreme_matching_requested"))):
                raise StitchError("镜头或特征匹配模式已更改，请重新配准后再使用接缝蒙版。")
        if prepared is None:
            self._notify(progress, "读取图片", 5)
            first = ensure_bgr(read_image(image_a) if isinstance(image_a, (str, Path)) else image_a)
            second = ensure_bgr(read_image(image_b) if isinstance(image_b, (str, Path)) else image_b)
            self._notify(progress, {"apap": "APAP 局部网格配准", "layered_parallax": "双平面分层配准"}.get(
                requested, "自动配准"), 20)
            t = time.perf_counter()
            registration = register_images(first, second, self.config["registration"],
                                           valid_mask_a=valid_mask_a, valid_mask_b=valid_mask_b)
            timings["registration_seconds"] = time.perf_counter() - t
            if snap:
                from .local_flow_align import local_flow_align
                self._notify(progress, "重叠区光流微对齐与防折叠检查", 38)
                t = time.perf_counter()
                aligned = local_flow_align(registration.canvas_a, registration.canvas_b, registration.overlap_mask)
                registration = replace(registration, canvas_a=aligned.image_a, canvas_b=aligned.image_b,
                                       metrics={**registration.metrics, "local_flow_enabled": True,
                                                "local_flow_audit": aligned.diagnostics,
                                                "local_flow_geometry_note": "H/APAP landmark model is pre-snap; stored canvases are post-guard.",
                                                "local_flow_seconds": time.perf_counter() - t})
                del aligned  # release dense maps before building any fusion pyramids
            self._notify(progress, "生成羽化与泊松融合基线", 45)
            t = time.perf_counter()
            traditional = feather_blend(registration)
            timings["feather_seconds"] = time.perf_counter() - t
            t = time.perf_counter()
            poisson = poisson_blend(registration)
            timings["poisson_seconds"] = time.perf_counter() - t
        else:
            registration = prepared.registration
            traditional = prepared.traditional_image
            poisson = prepared.poisson_image
            timings = {k: v for k, v in prepared.metrics.items() if k in (
                "registration_seconds", "feather_seconds", "poisson_seconds")}
        if flags:
            timings["perf_engine_flags"] = flags
        self._notify(progress, "生成接缝区域", 60)
        if comparison_homography_b_to_a is not None:
            timings["registration_divergence"] = check_registration_divergence(
                registration.homography_b_to_a, comparison_homography_b_to_a,
                registration.image_b.shape, self.config["registration"].get("divergence_threshold_px", 3.0))
        elif prepared is not None and "registration_divergence" in prepared.metrics:
            timings["registration_divergence"] = prepared.metrics["registration_divergence"]
        elif prepared is None and self.config["registration"].get("cross_check", False):
            self._notify(progress, "独立核验配准偏移", 60)
            timings["registration_divergence"] = cross_check_registration(
                registration, self.config["registration"], valid_mask_a, valid_mask_b)
        refinement_metrics={}
        mask_registration=registration
        is_pair = prepared is None or prepared.metrics.get("sequence_count", 2) <= 2
        hdr = self.config.get("hdr_color_harmony", False)
        motion = is_pair and self.config.get("dynamic_ghost", {}).get("motion_aware_seam", False)
        clear = self.config["clear_fusion"]
        previous = prepared.metrics if prepared is not None else {}
        same_hdr = hdr == previous.get("hdr_color_harmony", False)
        if not is_pair and not same_hdr:
            # The registration preview of a sequence contains only one MST edge;
            # rebuilding a panorama from it would silently lose the other frames.
            raise StitchError("多图 HDR 模式已更改，请使用原始照片重新生成全景。")
        reuse_base = prepared is not None and same_hdr and motion == previous.get("clear_motion_aware", False)
        # Compute a single geometric cut, even when all options are enabled.
        # Turning a forcing option OFF must also invalidate a cached forced cut.
        force_cut = (hdr or snap or motion or auto or requested == "layered_parallax"
                     or perf.get("fast_hierarchical_seam") or perf.get("tiled_multiband"))
        want_cut = is_pair and (force_cut or (clear.get("enabled") and clear.get("mode") == "optimal_multiband"))
        method = "hdr_exposure_fusion" if hdr else "optimal_multiband"
        if is_pair and previous.get("clear_fusion_method") in ("optimal_multiband", "hdr_exposure_fusion") and not want_cut:
            reuse_base = False
        if want_cut and reuse_base:
            reuse_base = (prepared.seam_mask is not None and previous.get("clear_fusion_method") == method
                          and previous.get("clear_bands", 5) == clear.get("multiband_levels", 5))
        seam_line = prepared.seam_mask if reuse_base else None
        if want_cut and not reuse_base:
            if hdr:
                from .hdr_exposure_fusion import fuse_hdr_pair as build_base
            else:
                from .clear_fusion import fuse_optimal as build_base
            self._notify(progress, "避障切缝 · 白平衡与 HDR 曝光融合" if hdr else "计算避障切缝与多频段底图", 60)
            kwargs = {"perf": perf} if flags else {}
            motion_metrics = {}
            if motion:
                from .dynamic_ghost_cleaner import detect_moving_objects, combine_motion_masks
                candidates = detect_moving_objects(registration.canvas_a, registration.canvas_b,
                                                   registration.mask_a, registration.mask_b)
                obstacles = combine_motion_masks(candidates, registration.mask_a.shape)
                kwargs["motion_mask"] = obstacles
                motion_metrics = {"motion_aware": True, "motion_pixels": int(np.count_nonzero(obstacles)),
                                  "motion_boxes": [list(c.bbox) for c in candidates],
                                  "motion_touches_single_side": [bool(c.touches_single_side) for c in candidates]}
            repair_base, seam_line, clear_metrics = build_base(registration, clear, **kwargs)
            clear_metrics.update(motion_metrics)
            refinement_metrics = {"clear_" + k: v for k, v in clear_metrics.items()}
            refinement_metrics["clear_fusion_enabled"] = True
        elif reuse_base:
            repair_base=prepared.repair_base_image if prepared.repair_base_image is not None else traditional
            refinement_metrics={k:v for k,v in prepared.metrics.items() if k.startswith(("refinement_","exposure_","overlap_mae_","flow_","local_flow_","clear_"))}
        elif clear.get("enabled"):
            from .clear_fusion import fuse
            self._notify(progress,'比较原图清晰度并融合纹理',60)
            repair_base,clear_metrics=fuse(registration,clear)
            refinement_metrics={**{'clear_'+k:v for k,v in clear_metrics.items()},'clear_fusion_enabled':True}
        elif self.config.get("refinement",{}).get("enabled",False):
            repair_base,mask_registration,refinement_metrics=prepare_structural_base(registration,self.config["refinement"])
        else:
            repair_base = poisson if self.config["blend"].get("baseline") == "poisson" else traditional
        if perf.get("detail_enhance_warped") and not reuse_base and seam_line is None:
            # Without hard ownership we cannot tell which overlap samples came
            # from A. Conservatively lock its whole support, enhancing only B\A.
            from .seam_detail_enhancer import enhance_warped_overlap_detail
            anchor = mask_registration.mask_a != 0
            warped = (mask_registration.mask_b != 0) & ~anchor
            repair_base, refinement_metrics["clear_detail"] = enhance_warped_overlap_detail(
                repair_base, anchor, warped, mask_registration.overlap_mask, return_info=True)
        allowed = prepared.repair_region if prepared is not None and prepared.repair_region is not None else registration.overlap_mask
        if reuse_base and (not previous.get("auto_router_enabled") or auto):
            mask_result = prepared.mask
        elif seam_line is not None:
            mask_result = repair_mask_from_line(seam_line, allowed, self.config["mask"], "optimal_multiband")
        else:
            mask_result = generate_seam_mask(mask_registration, self.config["mask"])
        defect = None
        routing_metrics = {}
        engine = self.config['inpainting'].get('engine','diffusion')
        if auto or router.get("preview_overlay", False):
            from .auto_seam_router import detect_seam_defects, route_seam_repair
            self._notify(progress, "扫描局部接缝缺陷", 65)
            t = time.perf_counter()
            if is_pair:
                source_a, source_b, pair_valid = registration.canvas_a, registration.canvas_b, registration.overlap_mask
                base_valid = cv2.bitwise_or(registration.mask_a, registration.mask_b)
                source_mode = "registered_pair"
            else:
                # The exported multi canvas has no padding. Use all unambiguous
                # pairs, not the arbitrary MST edge that the GUI previews.
                pair = prepared.router_source_pair
                source_a, source_b, pair_valid = pair if pair is not None else (None, None, None)
                base_valid = (prepared.valid_mask if prepared.valid_mask is not None else
                              np.full(repair_base.shape[:2], 255, dtype=np.uint8))
                source_mode = "registered_pair_mosaic" if pair is not None else "legacy_panorama_without_pair_map"
            defect = detect_seam_defects(repair_base, source_a, source_b,
                                         seam_line if seam_line is not None else mask_result.binary_mask,
                                         allowed, router, source_overlap_mask=pair_valid, base_valid_mask=base_valid)
            timings["auto_router_scan_seconds"] = time.perf_counter() - t
            policy = router.get("policy", "hybrid_auto")
            # Diagnostics-only scans do not need credentials. During preview
            # of an enabled auto run the preferred action drives the consent UI.
            unavailable = not auto or (use_ai and not cloud_confirmed)
            decision = route_seam_repair(defect, policy, cloud_available=False if unavailable else None)
            hybrid_if_authorized = route_seam_repair(defect, "hybrid_auto", cloud_available=True)
            routing_metrics = dict(auto_router_enabled=auto, auto_router_decision=decision,
                                   auto_router_hybrid_if_authorized=hybrid_if_authorized,
                                   auto_router_source_mode=source_mode, auto_router_persistence=defect["persistence"],
                                   auto_router_policy=policy, auto_router_score=defect["defect_score"],
                                   auto_router_subscores=defect["subscores"], auto_router_boxes=defect["boxes"])
            if auto:
                constrained = cv2.bitwise_and(defect["auto_repair_mask"], allowed)
                if custom_mask is not None:
                    if custom_mask.shape != constrained.shape:
                        raise StitchError("Mask 尺寸与当前画布不同，请重新生成接缝区域。")
                    constrained[custom_mask <= 127] = 0
                if not cv2.countNonZero(constrained):
                    decision = routing_metrics["auto_router_decision"] = "SKIP_KEEP_SEAM"
                # Inward-only weights: no Gaussian tail may authorize a pixel
                # outside the disconnected repair components.
                feather = min(8, int(self.config["mask"]["feather_radius"]))
                dist = cv2.distanceTransform(constrained, cv2.DIST_L2, 3)
                soft = np.uint8(np.rint(np.minimum(1., dist / feather) * 255))
                x, y, w, h = cv2.boundingRect(constrained)
                mask_result = MaskResult(constrained, soft, (x, y, x+w, y+h), "auto_defect")
                engine = {"SKIP_KEEP_SEAM": "skip", "LOCAL_SDXL": "sdxl_inpaint",
                          "CLOUD_GPT26": "cloud"}[decision]
                routing_metrics["auto_router_executed"] = bool(use_ai and engine != "skip")
                if policy == "hybrid_auto" and decision == "LOCAL_SDXL" and hybrid_if_authorized == "CLOUD_GPT26":
                    routing_metrics["auto_router_downgrade_reason"] = (
                        "cloud_not_confirmed" if unavailable else "cloud_profile_unavailable")
        if custom_mask is not None and not auto:
            if custom_mask.shape != traditional.shape[:2]:
                raise StitchError("Mask 尺寸与当前画布不同，请重新生成接缝区域。")
            custom = np.where(custom_mask > 127, 255, 0).astype(np.uint8)
            custom = cv2.bitwise_and(custom, allowed)
            ys, xs = np.where(custom > 0)
            if not xs.size:
                raise StitchError("手动 Mask 与图片重叠区域没有交集。")
            radius = int(self.config["mask"]["feather_radius"])
            soft = cv2.GaussianBlur(custom, (radius * 2 + 1, radius * 2 + 1), 0)
            soft = cv2.bitwise_and(soft, allowed)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
            mask_result = MaskResult(custom, soft, bbox, "custom")
        final = repair_base.copy()
        ai_seconds = 0.0
        ai_metrics = {}
        ai_overall_started = time.perf_counter()
        have_repair = mask_result.bbox != (0, 0, 0, 0)
        if use_ai and not have_repair:
            ai_metrics["repair_skip_reason"] = "no_local_defect" if auto else "no_ownership_boundary"
        if use_ai and self._square_engine is not None and engine not in ("skip", "sdxl_inpaint"):
            self._square_engine.close()
            self._square_engine = None
        if use_ai and engine in ("cloud", "sdxl_inpaint") and cancelled and cancelled():
            raise CancelledError("已取消。")
        if use_ai and have_repair and engine == "sdxl_inpaint":
            from .sdxl_inpainting import SquareDiffusionInpainter, sdxl_options
            profile = self.config["inpainting"]
            if auto:
                # Default to the Order #9 offline 25-step arm; a named seam
                # preset can override its denoising schedule (never LCM/online).
                profile = deepcopy(self.config["inpainting"])
                profile["local_files_only"] = True
                profile["sdxl"] = {**profile.get("sdxl", {}), "cpu_offload": True,
                                   "vae_slicing": True, "vae_tiling": True, "steps": 25,
                                   "use_lcm": False}
            options = sdxl_options(profile)
            if self._inpainter is not None:
                # Do not retain a previous full-GPU SD1.5 pipeline beside SDXL.
                import gc
                self._inpainter = None
                gc.collect()
            if self._square_engine is None or self._square_engine.config != options:
                if self._square_engine is not None:
                    self._square_engine.close()
                self._square_engine = SquareDiffusionInpainter(options)
            try:
                final, ai_metrics = self._square_engine.repair(
                    repair_base, mask_result.binary_mask, mask_result.soft_mask,
                    progress=progress, cancelled=cancelled)
            except InpaintingUnavailableError:
                if not auto:
                    raise
                # No CUDA or no cached checkpoint. Do not implicitly escalate
                # to cloud or discard a useful scan and a valid baseline.
                routing_metrics.update(auto_router_executed=False,
                                       auto_router_fallback="sdxl_unavailable_kept_base")
                ai_metrics["repair_skip_reason"] = "sdxl_unavailable_kept_base"
            ai_seconds = time.perf_counter() - ai_overall_started
            ai_metrics.update(repair_engine=engine, diffusion_executed="repair_skip_reason" not in ai_metrics)
        if use_ai and have_repair and engine == "cloud":
            from .cloud_seam_repair import MODEL, repair_seam
            self._notify(progress, "云端局部重绘 · 方窗裁切与像素锁", 70)
            final, diagnostics = repair_seam(repair_base, mask_result.binary_mask, mask_result.soft_mask)
            ai_seconds = time.perf_counter() - ai_overall_started
            ai_metrics.update(repair_engine="cloud", model_id=MODEL, cloud_repair=diagnostics)
        if use_ai and have_repair and engine in ('neural_alignment','hybrid'):
            if prepared is not None and prepared.metrics.get('sequence_count',2)>2:
                raise StitchError('本机结构修复暂支持两图。多图接缝请使用生成修复或分对处理。')
            self._notify(progress, '神经网络估计局部错位', 70)
            from .neural_alignment import repair_alignment
            ai_started = time.perf_counter()
            neural_config = deepcopy(self.config['neural_alignment'])
            neural_config['clear_fusion'] = deepcopy(self.config['clear_fusion'])
            final, ai_metrics = repair_alignment(registration, repair_base, mask_result,
                neural_config, method=neural_config['method'])
            ai_seconds = time.perf_counter() - ai_started
            if engine == 'hybrid':
                repair_base = final.copy()
                ai_metrics['neural_repair_seconds'] = ai_seconds
        diffusion_allowed = use_ai and have_repair and engine in ('diffusion', 'hybrid')
        diffusion_skip_reason = None
        if diffusion_allowed and engine == 'hybrid' and self.config['inpainting'].get('hybrid_diffusion_policy', 'always') == 'on_structural_gain':
            residual = ai_metrics.get('structural_error_after')
            if not ai_metrics.get('repair_applied', False):
                diffusion_allowed = False
                diffusion_skip_reason = 'no_confirmed_structural_gain'
            elif residual is not None and float(residual) <= float(self.config['inpainting'].get('hybrid_min_residual_error', 2.0)):
                diffusion_allowed = False
                diffusion_skip_reason = 'residual_below_generation_threshold'
        if diffusion_allowed:
            ai_started = time.perf_counter()
            ai_config = self.config["inpainting"]
            if self._inpainter is None:
                self._inpainter = DiffusersInpainter(deepcopy(ai_config))
            if isinstance(self._inpainter, DiffusersInpainter):
                self._inpainter.config = deepcopy(ai_config)
            def generate(patch, patch_mask, callback):
                if isinstance(self._inpainter, DiffusersInpainter):
                    image = self._inpainter.generate(patch, patch_mask, progress=callback, cancelled=cancelled)
                    return image, deepcopy(self._inpainter.last_metrics)
                return self._inpainter.generate(patch, patch_mask), {"test_double": True}
            if ai_config.get("patch_layout", "single") == "native_tiled":
                from .tiled_inpainting import repair_tiled
                final, generated_metrics = repair_tiled(repair_base, mask_result, ai_config,
                    self.config["blend"], generate, progress=progress, cancelled=cancelled)
            else:
                patch, patch_mask, transform = extract_patch(
                    repair_base, mask_result.binary_mask, mask_result.bbox,
                    int(ai_config["context_pixels"]), int(ai_config["patch_size"]),
                )
                generated_square, generated_metrics = generate(patch, patch_mask, progress)
                generated = restore_patch(generated_square, transform)
                crop = np.s_[transform.y0:transform.y1, transform.x0:transform.x1]
                candidate = final.copy()
                candidate[crop] = blend_generated_patch(
                    repair_base[crop], generated, mask_result.binary_mask[crop],
                    mask_result.soft_mask[crop], bool(self.config["blend"]["color_match"]),
                )
                final, guard_metrics = apply_ai_guard(
                    repair_base, candidate, mask_result.binary_mask, mask_result.soft_mask,
                    self.config.get("blend", {}),
                )
                generated_metrics.update(patch_layout="single", tile_count=1, generated_tile_count=1,
                    patch_scale=(transform.inner_x1-transform.inner_x0)/transform.original_width,
                    **guard_metrics)
            neural_peak = ai_metrics.get("peak_vram_mb")
            ai_metrics = {**ai_metrics, **generated_metrics}
            if engine == "hybrid":
                ai_metrics["neural_peak_vram_mb"] = neural_peak
                ai_metrics["diffusion_peak_vram_mb"] = generated_metrics.get("peak_vram_mb")
                peaks = [p for p in (neural_peak, generated_metrics.get("peak_vram_mb")) if p is not None]
                ai_metrics["peak_vram_mb"] = max(peaks) if peaks else None
            ai_seconds = time.perf_counter() - ai_overall_started
        elif use_ai and engine == 'hybrid':
            ai_metrics.update(diffusion_skipped=True, diffusion_skip_reason=diffusion_skip_reason,
                              diffusion_policy=self.config['inpainting'].get('hybrid_diffusion_policy', 'always'),
                              hybrid_min_residual_error=float(self.config['inpainting'].get('hybrid_min_residual_error', 2.0)))
            ai_seconds = time.perf_counter() - ai_overall_started
        if auto and routing_metrics["auto_router_executed"] and have_repair:
            from .auto_seam_router import verify_repaired_seam
            self._notify(progress, "局部二次质检", 95)
            t = time.perf_counter()
            checked = verify_repaired_seam(repair_base, final, mask_result.binary_mask, router)
            final = checked["image"]
            routing_metrics["auto_router_guard"] = {k: v for k, v in checked.items() if k != "image"}
            timings["auto_router_verify_seconds"] = time.perf_counter() - t
        if cancelled and cancelled():
            raise CancelledError("已取消。")
        # Old saved runs reconstructed registration.metrics from the entire
        # report. Never attribute a prior inspection or verdict to this run.
        base_metrics = {k: v for k, v in registration.metrics.items()
                        if not k.startswith(("auto_router_", "clear_"))
                        and k not in ("outpainting", "dynamic_clone", "clone_seconds")}
        if auto:
            for key in ("model_id", "repair_engine", "repair_skip_reason", "cloud_repair",
                        "diffusion_executed", "diffusion_skipped"):
                base_metrics.pop(key, None)
        metrics = {
            **base_metrics, **timings, **ai_metrics, **refinement_metrics, **routing_metrics,
            "use_ai": use_ai, "ai_seconds": ai_seconds, "hdr_color_harmony": hdr,
            "total_seconds": time.perf_counter() - started,
            "reused_registration": prepared is not None,
            "seam_method": mask_result.method,
        }
        if use_ai and engine in ('hybrid', 'diffusion'):
            metrics['diffusion_executed'] = bool(diffusion_allowed)
            metrics['diffusion_skipped'] = not bool(diffusion_allowed)
            if engine == 'hybrid':
                metrics['diffusion_policy'] = self.config['inpainting'].get('hybrid_diffusion_policy', 'always')
        if prepared is not None:
            metrics.update({k:v for k,v in prepared.metrics.items() if k.startswith("sequence_")})
        result = StitchResult(traditional, final, registration, mask_result, metrics, poisson, allowed,
                            prepared.source_images if prepared is not None else [], repair_base, seam_line,
                            defect["defect_heatmap"] if defect is not None else None,
                            defect["defect_overlay"] if defect is not None else None,
                            defect["auto_repair_mask"] if defect is not None else None,
                            prepared.router_source_pair if prepared is not None else None,
                            prepared.valid_mask if prepared is not None else None)
        self._finish_borders(result, progress=progress, cancelled=cancelled)
        if clone_mask is not None:
            result = self.erase_clone(result, clone_mask, cloud_confirmed=cloud_confirmed,
                                      progress=progress, cancelled=cancelled)
            metrics = result.metrics
        metrics["total_seconds"] = time.perf_counter() - started
        self._notify(progress, "完成", 100)
        return result

    def run_many(self, images, *, use_ai=False, custom_mask=None, progress=None,
                 cancelled=None, cloud_confirmed=False, keep_borders=False):
        """Register a whole sequence once; all repairs use that same panorama coordinate space."""
        images = list(images)
        if not 2 <= len(images) <= 8:
            raise StitchError("请选择 2 张配对图片，或 3–8 张具有连续重叠区域的全景照片。")
        if len(images) == 2:
            result = self.run(*images, use_ai=use_ai, custom_mask=custom_mask,
                              progress=progress, cancelled=cancelled, cloud_confirmed=cloud_confirmed)
            result.source_images = [result.registration.image_a, result.registration.image_b]
            result.metrics.update(sequence_count=2, sequence_total_seconds=result.metrics["total_seconds"])
            return result

        from .multi_stitch import _stitch_many_base

        if self.config.get("local_flow_align", False):
            raise StitchError("局部光流选项仅支持双图，请关闭后再生成多图全景。")
        validate_config(self.config)
        _check_outpaint_consent(self.config, cloud_confirmed)
        router = self.config.get("auto_router", {})
        if use_ai and not router.get("enabled") and self.config["inpainting"].get("engine") == "cloud" and not cloud_confirmed:
            raise StitchError("云端重绘需在桌面端单次确认；未发送图片。")
        started = time.perf_counter()
        needs_repair = use_ai or custom_mask is not None or router.get("enabled") or router.get("preview_overlay")
        def stage_progress(start, stop):
            if not progress:
                return None
            return lambda message, percent: progress(message, start + int((stop - start) * percent / 100))

        borders = self.config.get("outpainting", {}).get("mode", "off") != "off"
        result = _stitch_many_base(images, self.config, cancelled=cancelled, keep_borders=borders or keep_borders,
                                   progress=stage_progress(0, 70) if needs_repair or borders else progress)
        if needs_repair:
            result = self.run(images[0], images[-1], prepared=result, use_ai=use_ai, custom_mask=custom_mask,
                              cancelled=cancelled, progress=stage_progress(70, 100), cloud_confirmed=cloud_confirmed)
        else:
            self._finish_borders(result, progress=stage_progress(70, 100), cancelled=cancelled)
        elapsed = time.perf_counter() - started
        result.metrics.update(sequence_total_seconds=elapsed, total_seconds=elapsed)
        return result
