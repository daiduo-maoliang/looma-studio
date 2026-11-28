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

from .cloud_seam_repair import SIZE, repair_seam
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


def resolved_options(options):
    """Direct engine options, without inheriting legacy SD1.5 device/model settings."""
    opts = dict(options)
    family = opts.setdefault("family", "sdxl")
    if family not in MODELS:
        raise ValueError("family must be sd15 or sdxl")
    lcm = opts.setdefault("use_lcm", False)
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

    def _generate(self, image, hard, prompt, progress, cancelled):
        import torch

        c = self.config
        size = SIZE if c["family"] == "sdxl" else 512
        if size != SIZE:
            image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            hard = cv2.resize(hard, (size, size), interpolation=cv2.INTER_NEAREST_EXACT)
        if not np.any(hard):
            raise ValueError("Edit vanished at native diffusion resolution")
        done = 0
        effective = int(c["steps"] * c["strength"])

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
                      generator=torch.Generator(device="cpu").manual_seed(int(c["seed"])),
                      height=size, width=size, num_inference_steps=c["steps"],
                      guidance_scale=c["guidance_scale"], strength=c["strength"],
                      callback_on_step_end=callback)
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
                       device_name=torch.cuda.get_device_name(), model_size=[size, size])
        if any(getattr(output, "nsfw_content_detected", None) or []):
            raise InpaintingUnavailableError("模型内容检查未通过。")
        photo = cv2.cvtColor(np.asarray(output.images[0].convert("RGB")), cv2.COLOR_RGB2BGR)
        if photo.shape != (size, size, 3):
            raise ValueError("Unexpected diffusion output dimensions")
        if size != SIZE:
            photo = cv2.resize(photo, (SIZE, SIZE), interpolation=cv2.INTER_LANCZOS4)
        return photo, metrics

    def repair(self, base, hard, soft=None, *, hint="", request_grid=None, progress=None, cancelled=None,
               precropped=False):
        """Return native-grid BGR + diagnostics. An archived model grid must match the source."""
        if getattr(sys, "frozen", False):
            from .local_gpu_runtime import run_external
            arrays = {"base": base, "mask": hard, "soft": soft}
            if request_grid is not None:
                arrays.update(grid=request_grid[0], editable=request_grid[1])
            return run_external("repair", arrays, dict(sdxl_options=self.config, hint=hint, precropped=precropped),
                                progress=progress, cancelled=cancelled)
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
            photo, generation = self._generate(image, editable, prompt, progress, cancelled)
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
        diag.update({k: self.config[k] for k in keys}, **metrics)
        if self.config["use_lcm"]:
            diag.update(lcm_model_id=self.config["lcm_model_id"], lcm_revision=self.config["lcm_revision"])
        return final, diag
