"""Offline square-window SDXL seam repair (and the paired SD1.5 benchmark arm).

The editor only takes the stitched base and edit masks. Order #2 owns the single
native square, reflected context, Lab/endpoint corrections, multiband composite
and final pixel lock. A cached diffusers pipeline operates on that same grid.
"""
from __future__ import annotations

import gc
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .cloud_seam_repair import SIZE, boundary_jump, repair_seam
from .errors import CancelledError, InpaintingUnavailableError


MODELS = {
    "sdxl": ("diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
             "115134f363124c53c7d878647567d04daf26e41e"),
    "sd15": ("stable-diffusion-v1-5/stable-diffusion-inpainting",
             "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"),
}
LORA = ("latent-consistency/lcm-lora-sdxl", "a18548dd4956b174ec5b0d78d340c8dae0a129cd")
PROMPT = ("A continuous original photograph, precisely aligned edges across the gap, "
          "matching the surrounding material on both sides, texture grain direction, "
          "pattern spacing, perspective, fine surface detail, natural light, color and exposure")
NEGATIVE = ("visible seam, double edges, smeared grain, blurry texture, invented objects, "
            "misaligned pattern, painting, oversharpening, color cast, text, watermark")
PRO_PRESETS = ("sdxl_diff_soft", "sdxl_twopass_refine", "sdxl_multiseed_select")
PRO_NEGATIVE = "blurry, smudged, soft focus, seam line, double exposure, ghosting, " + NEGATIVE
SELECTION_SEEDS = (2026, 3407, 8101)


def resolved_options(options):
    """Direct engine options, without inheriting legacy SD1.5 device/model settings."""
    opts = dict(options)
    family = opts.setdefault("family", "sdxl")
    if family not in MODELS:
        raise ValueError("family must be sd15 or sdxl")
    lcm = opts.setdefault("use_lcm", False)
    preset = opts.setdefault("preset", "baseline")
    if preset not in ("baseline", *PRO_PRESETS):
        raise ValueError(f"Unknown square diffusion preset: {preset}")
    if preset in PRO_PRESETS:
        if family != "sdxl" or lcm:
            raise ValueError("Advanced presets require non-LCM SDXL")
        # A named preset supersedes the 25-step defaults from the desktop YAML.
        opts.update(steps=30, strength=.99, negative_prompt=PRO_NEGATIVE)
        if opts.get("local_files_only", True) is not True or opts.get("cpu_offload", True) is not True:
            raise ValueError("Advanced presets require local_files_only and cpu_offload")
    if lcm and family != "sdxl":
        raise ValueError("This square LCM preset requires SDXL")
    model, revision = MODELS[family]
    opts.setdefault("model_id", model)
    opts.setdefault("revision", revision if opts["model_id"] == model else "main")
    opts.setdefault("lcm_model_id", LORA[0])
    opts.setdefault("lcm_revision", LORA[1] if opts["lcm_model_id"] == LORA[0] else "main")
    for key, value in dict(variant="fp16", cpu_offload=True, vae_slicing=True, vae_tiling=True,
                           local_files_only=True, cache_dir="models/hub", seed=2026,
                           steps=8 if lcm else 25, guidance_scale=1.8 if lcm else 7.5,
                           strength=.90 if lcm or family == "sd15" else .95,
                           prompt=PROMPT, negative_prompt=NEGATIVE).items():
        opts.setdefault(key, value)
    for key in ("use_lcm", "cpu_offload", "vae_slicing", "vae_tiling", "local_files_only"):
        if type(opts[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if type(opts["steps"]) is not int or not 1 <= opts["steps"] <= 150:
        raise ValueError("steps must be an integer in [1,150]")
    for key in ("strength", "guidance_scale"):
        if type(opts[key]) not in (float, int) or not np.isfinite(opts[key]):
            raise ValueError(f"{key} must be finite")
    if not 0 < opts["strength"] <= 1 or int(opts["steps"] * opts["strength"]) < 1:
        raise ValueError("strength produces no valid denoising steps")
    if not 1 < opts["guidance_scale"] <= 30:
        raise ValueError("guidance_scale must be > 1 for classifier-free guidance")
    if lcm and not (6 <= opts["steps"] <= 8 and 1.5 <= opts["guidance_scale"] <= 2):
        raise ValueError("LCM preset requires 6–8 steps and CFG 1.5–2.0")
    return opts


def sdxl_options(ai):
    """Translate the nested desktop/CLI profile, leaving legacy SD1.5 intact."""
    profile = ai.get("sdxl", {})
    if not isinstance(profile, dict):
        raise ValueError("inpainting.sdxl must be a mapping")
    opts = dict(profile)
    opts.update({k: ai[k] for k in ("local_files_only", "cache_dir", "seed") if k in ai})
    opts["family"] = "sdxl"
    for name in ("steps", "guidance_scale", "strength"):
        lcm_value = opts.pop("lcm_" + name, None)
        if opts.get("use_lcm"):
            opts.pop(name, None)
            if lcm_value is not None:
                opts[name] = lcm_value
    return resolved_options(opts)


def _vae_switch(pipe, name):
    """Diffusers moved the VAE controls from optional pipeline mixins to the VAE."""
    old_api = getattr(pipe, "enable_vae_" + name, None)
    if old_api is not None:
        old_api()
    else:
        getattr(pipe.vae, "enable_" + name)()


def _score_candidate(photo, hard):
    """Minimize Order #9 defect evidence plus crossing-edge discontinuity.

    Score the *finished, locked* native image. Its exterior is the original
    protected context; neither reference pixels nor a scoring ROI are inputs.
    """
    from .auto_seam_router import detect_seam_defects

    report = detect_seam_defects(photo, seam_mask=hard, config={"seam_kind": "band"})
    jump = boundary_jump(photo, hard != 0)
    defect = float(report["defect_score"])
    sharpness_drop = float(report["subscores"]["sharpness_drop"])
    score = .70 * defect + .15 * sharpness_drop + .15 * jump / (12. + jump)
    return dict(score=score, defect_score=defect, sharpness_drop=sharpness_drop,
                boundary_jump_dn=jump)


def _pass_summary(passes):
    return dict(inference_calls=len(passes), passes=passes,
                inference_seconds=sum(m["inference_seconds"] for m in passes),
                peak_vram_mb=max(m["peak_vram_mb"] for m in passes),
                peak_reserved_vram_mb=max(m["peak_reserved_vram_mb"] for m in passes),
                completed_denoising_steps=sum(m["completed_denoising_steps"] for m in passes))


class SquareDiffusionInpainter:
    def __init__(self, config):
        self.config = resolved_options(config)
        self.pipeline = None

    def load(self):
        if self.pipeline is not None:
            return
        try:
            import torch
            from diffusers import (StableDiffusionInpaintPipeline, StableDiffusionXLInpaintPipeline,
                                   EulerDiscreteScheduler, LCMScheduler)
        except ImportError as exc:
            raise InpaintingUnavailableError('请先安装 GPU 依赖：pip install -e ".[ai]"') from exc
        if not torch.cuda.is_available():
            raise InpaintingUnavailableError("本地高精扩散需要 CUDA GPU。")
        c = self.config
        cls = StableDiffusionXLInpaintPipeline if c["family"] == "sdxl" else StableDiffusionInpaintPipeline
        shared = dict(local_files_only=c["local_files_only"], cache_dir=c["cache_dir"])
        kw = {"add_watermarker": False} if c["family"] == "sdxl" else {}
        try:
            pipe = cls.from_pretrained(c["model_id"], revision=c["revision"], torch_dtype=torch.float16,
                                       variant=c["variant"], use_safetensors=True, **shared, **kw)
            if c["use_lcm"]:
                # Merge on CPU *before* installing accelerate hooks. Retain no extra adapter on GPU.
                pipe.load_lora_weights(c["lcm_model_id"], revision=c["lcm_revision"],
                                       weight_name="pytorch_lora_weights.safetensors", **shared)
                pipe.fuse_lora()
                pipe.unload_lora_weights()
            if c["preset"] in PRO_PRESETS:
                from diffusers import DPMSolverMultistepScheduler
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2,
                    use_karras_sigmas=True)
                if c["preset"] in ("sdxl_diff_soft", "sdxl_multiseed_select"):
                    # The stock SDXL processor thresholds at 0.5. Preserve real
                    # fractional conditioning in the UNet's ninth-channel input.
                    pipe.mask_processor.register_to_config(do_binarize=False)
            else:
                scheduler = LCMScheduler if c["use_lcm"] else EulerDiscreteScheduler
                pipe.scheduler = scheduler.from_config(pipe.scheduler.config)
            if c["vae_slicing"]:
                _vae_switch(pipe, "slicing")
            if c["vae_tiling"]:
                _vae_switch(pipe, "tiling")
            if c["cpu_offload"]:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            pipe.set_progress_bar_config(disable=True)
            self.pipeline = pipe
        except OSError as exc:
            raise InpaintingUnavailableError(
                "无法加载扩散权重，请先以对应 SDXL 配置运行 xiyuan_mvp.model_setup，或指定本地模型目录。"
            ) from exc

    def close(self):
        if self.pipeline is not None:
            import torch
            self.pipeline = None
            gc.collect()
            torch.cuda.empty_cache()

    def _generate(self, image, hard, prompt, progress, cancelled, *, seed=None):
        """Generate a single candidate (one or two sequential pipeline calls)."""
        c = self.config
        seed = c["seed"] if seed is None else seed
        is_soft = c["preset"] in ("sdxl_diff_soft", "sdxl_multiseed_select")
        mask = hard
        if is_soft:
            # Blur only *inwards*. The camera's protected pixels are never
            # offered to the editor, even around a thin or disconnected band.
            mask = cv2.GaussianBlur(hard, (0, 0), 4.)
            mask[hard == 0] = 0
        result, first = self._generate_pass(image, mask, prompt, progress, cancelled, seed=seed,
                                             steps=c["steps"], strength=c["strength"])
        passes = [first]
        if c["preset"] == "sdxl_twopass_refine":
            result[hard == 0] = image[hard == 0]
            result, second = self._generate_pass(result, hard, prompt + ". Fine photographic detail.",
                                                  progress, cancelled, seed=int(seed) + 1, steps=15, strength=.35)
            passes.append(second)
        return result, {**first, **_pass_summary(passes)}

    def generate_outpaint_ring(self, image, editable, prompt, *, seed, progress=None, cancelled=None):
        """One uncached, aspect-preserving SDXL pass; measure load before resetting pass peaks.

        The caller supplies a *filled* BGR model grid and a white-is-editable ring.
        Never materialize a full-resolution native panorama on the GPU.
        """
        if (self.config["family"] != "sdxl" or self.config["preset"] != "baseline"
                or self.config["use_lcm"] or self.config["variant"] != "fp16"
                or not all(self.config[k] for k in ("local_files_only", "cpu_offload", "vae_slicing", "vae_tiling"))):
            raise ValueError("Ring outpainting requires offline fp16 SDXL with offload and sliced/tiled VAE")
        h, w = image.shape[:2]
        if (image.shape != (h, w, 3) or image.dtype != np.uint8 or editable.shape != (h, w)
                or editable.dtype != np.uint8 or min(h, w) < 8 or max(h, w) > SIZE or (h % 8 or w % 8)):
            raise ValueError("Invalid bounded SDXL ring model grid")
        cold = self.pipeline is None
        try:
            import torch
        except ImportError as exc:
            raise InpaintingUnavailableError('请先安装 GPU 依赖：pip install -e ".[ai]"') from exc
        if cold and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        self.load()
        torch.cuda.synchronize()
        load_seconds = perf_counter() - started if cold else 0.
        load_peak = torch.cuda.max_memory_allocated() / 2**20 if cold else 0.
        load_reserved = torch.cuda.max_memory_reserved() / 2**20 if cold else 0.
        result, diag = self._generate_pass(
            image, editable, prompt, progress, cancelled, seed=seed, steps=self.config["steps"],
            strength=self.config["strength"], model_grid=(w, h))
        diag.update(model_load_seconds=load_seconds, model_load_peak_mib=load_peak,
                    model_load_reserved_peak_mib=load_reserved)
        if max(load_peak, diag["peak_vram_mb"]) >= 8192:
            raise InpaintingUnavailableError("环状补边超过 8192 MiB CUDA 分配上限。")
        return result, diag

    def _generate_pass(self, image, hard, prompt, progress, cancelled, *, seed, steps, strength,
                       model_grid=None):
        import torch

        c = self.config
        size = SIZE if c["family"] == "sdxl" else 512
        width, height = model_grid or (size, size)
        if model_grid is None and size != SIZE:
            image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            hard = cv2.resize(hard, (size, size), interpolation=cv2.INTER_NEAREST_EXACT)
        if not np.any(hard):
            raise ValueError("Edit vanished at native diffusion resolution")
        done = 0
        effective = int(steps * strength)
        if cancelled and cancelled():
            raise CancelledError("已取消本地扩散修复。")

        def callback(_pipe, _index, _timestep, data):
            nonlocal done
            done += 1
            if cancelled and cancelled():
                raise CancelledError("已取消本地扩散修复。")
            if progress:
                progress(f"局部扩散 {done}/{effective}", min(94, 75 + 19 * done // effective))
            return data

        kwargs = dict(image=Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
                      mask_image=Image.fromarray(hard), prompt=prompt, negative_prompt=c["negative_prompt"],
                      generator=torch.Generator(device="cpu").manual_seed(int(seed)),
                      height=height, width=width, num_inference_steps=steps,
                      guidance_scale=c["guidance_scale"], strength=strength,
                      callback_on_step_end=callback)
        if c["preset"] in PRO_PRESETS:
            kwargs["padding_mask_crop"] = 32
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        try:
            with torch.inference_mode():
                output = self.pipeline(**kwargs)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise InpaintingUnavailableError("显存不足，请启用 CPU Offload、VAE 分块并关闭其他 GPU 任务。") from exc
            raise
        finally:
            # A cancellation/error can bypass diffusers' own end-of-call offload.
            if c["cpu_offload"] and done < effective:
                self.pipeline.maybe_free_model_hooks()
        elapsed = perf_counter() - start
        metrics = dict(inference_seconds=elapsed, completed_denoising_steps=done,
                       peak_vram_mb=torch.cuda.max_memory_allocated() / 1024**2,
                       peak_reserved_vram_mb=torch.cuda.max_memory_reserved() / 1024**2,
                       scheduler=type(self.pipeline.scheduler).__name__, device="cuda",
                       device_name=torch.cuda.get_device_name(), model_size=[width, height],
                       steps=steps, strength=strength, seed=int(seed))
        if any(getattr(output, "nsfw_content_detected", None) or []):
            raise InpaintingUnavailableError("模型内容检查未通过。")
        photo = cv2.cvtColor(np.asarray(output.images[0].convert("RGB")), cv2.COLOR_RGB2BGR)
        if photo.shape != (height, width, 3):
            raise ValueError("Unexpected diffusion output dimensions")
        if model_grid is None and size != SIZE:
            photo = cv2.resize(photo, (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)
        return photo, metrics

    def repair(self, base, hard, soft=None, *, hint="", request_grid=None, progress=None, cancelled=None,
               precropped=False):
        """Return native-grid BGR + diagnostics. An archived model grid must match the source."""
        from .local_gpu_runtime import external_requested
        if external_requested():
            from .local_gpu_runtime import run_external
            arrays = {"base": base, "mask": hard, "soft": soft}
            if request_grid is not None:
                arrays.update(grid=request_grid[0], editable=request_grid[1])
            return run_external("repair", arrays, dict(sdxl_options=self.config, hint=hint, precropped=precropped),
                                progress=progress, cancelled=cancelled)
        if self.config["preset"] == "sdxl_multiseed_select":
            best, best_diag, best_score = None, None, float("inf")
            passes, scores = [], []
            start = perf_counter()
            for seed in SELECTION_SEEDS:
                candidate, diag = self._repair_once(base, hard, soft, hint, request_grid, progress,
                                                     cancelled, precropped, seed)
                # Each candidate receives the identical compositor before ranking.
                rating = _score_candidate(candidate, hard)
                scores.append(dict(seed=seed, **rating))
                passes.extend(diag["passes"])
                if rating["score"] < best_score:  # stable first seed wins a tie
                    best, best_diag, best_score = candidate, diag, rating["score"]
            best_diag.update(_pass_summary(passes), candidate_scores=scores,
                             selection_wall_seconds=perf_counter() - start)
            return best, best_diag
        return self._repair_once(base, hard, soft, hint, request_grid, progress, cancelled,
                                 precropped, self.config["seed"])

    def _repair_once(self, base, hard, soft, hint, request_grid, progress, cancelled, precropped, seed):
        metrics = {}
        def edit(image, alpha, _cloud_prompt):
            editable = 255 - alpha  # diffusers: white = redraw; project API: transparent = redraw
            if request_grid is not None:
                frozen, mask = request_grid
                if (frozen.dtype != np.uint8 or frozen.shape != image.shape or mask.dtype != np.uint8 or
                        not np.array_equal(mask, editable) or cv2.norm(frozen, image, cv2.NORM_INF) > 1):
                    raise ValueError("Archived edit grid does not reproduce the native base and hard mask")
                image, editable = frozen, mask
            if cancelled and cancelled():
                raise CancelledError("已取消本地扩散修复。")
            if progress:
                progress("加载本地方窗扩散模型", 70)
            t = perf_counter()
            self.load()
            metrics["model_load_seconds"] = perf_counter() - t
            # Both CLIP encoders have finite context; put the short scene hint before general texture cues.
            prompt = (hint.strip() + ". " if hint.strip() else "") + self.config["prompt"]
            seed_opts = {"seed": seed} if self.config["preset"] == "sdxl_multiseed_select" else {}
            photo, generation = self._generate(image, editable, prompt, progress, cancelled, **seed_opts)
            metrics.update(generation)
            return photo

        # A supplied native square is already the frozen framing (real benchmarks).
        # Keep the legacy call form when not requested.
        window_opts = {"precropped": True} if precropped else {}
        final, diag = repair_seam(base, hard, soft, editor=edit, **window_opts)
        diag["square_edit_seconds"] = diag.pop("api_elapsed_s")
        diag["request_size"] = diag.pop("api_size")
        keys = ("family", "model_id", "revision", "variant", "seed", "steps", "strength", "guidance_scale",
                "cpu_offload", "vae_slicing", "vae_tiling", "use_lcm")
        diag.update({k: self.config[k] for k in keys})
        diag.update(metrics, preset=self.config["preset"], selected_seed=int(seed))
        if self.config["use_lcm"]:
            diag.update(lcm_model_id=self.config["lcm_model_id"], lcm_revision=self.config["lcm_revision"])
        return final, diag
