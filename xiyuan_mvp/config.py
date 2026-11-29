from __future__ import annotations

from copy import deepcopy
from math import isfinite
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parent / "default.yaml"
PERF_FLAGS = ("fast_hierarchical_seam", "tiled_multiband", "detail_enhance_warped")
OUTPAINT_MODES = ("off", "fast_local", "local_sdxl", "cloud_gpt26", "local_sdxl_v2")


def active_perf_flags(options: dict) -> list[str]:
    """Serializable fingerprint for checking reuse of a prepared fusion base."""
    return sorted(key for key in PERF_FLAGS if options.get(key, False))


def _merge(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, *, overrides: dict | None = None) -> dict[str, Any]:
    with DEFAULT_CONFIG.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if path:
        with Path(path).open("r", encoding="utf-8") as handle:
            file_overrides = yaml.safe_load(handle) or {}
        if not isinstance(file_overrides, dict):
            raise ValueError("配置文件的顶层必须是键值映射。")
        config = _merge(config, file_overrides)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("配置覆盖值必须是键值映射。")
        config = _merge(config, deepcopy(overrides))
    validate_config(config)
    return deepcopy(config)


def validate_config(config: dict) -> None:
    from .pano_postprocess import COLOR_PRESETS
    snap = config.get("local_flow_align", False)
    if type(snap) is not bool:
        raise ValueError("local_flow_align must be a boolean")
    if snap and config.get("refinement", {}).get("enabled"):
        raise ValueError("local_flow_align requires seam-guided fusion, not legacy refinement")
    mosaic = config.get("mosaic_2d", {})
    if not isinstance(mosaic, dict) or mosaic.get("model", "auto") not in (
            "auto", "similarity", "affine", "homography"):
        raise ValueError("Invalid mosaic_2d.model")
    post = config.get("postprocess", {})
    if not isinstance(post, dict) or post.get("upright_mode", "off") not in (
            "off", "vertical_only", "level_only", "auto_full") or post.get("color_preset", "natural") not in COLOR_PRESETS:
        raise ValueError("Invalid postprocess.upright_mode or postprocess.color_preset")
    sphere = config.get("spherical_360", {})
    if not isinstance(sphere, dict):
        raise ValueError("spherical_360 must be a mapping")
    fov, width = sphere.get("fov_deg"), sphere.get("width")
    if fov is not None and (type(fov) not in (int, float) or not 0 < fov < 180):
        raise ValueError("spherical_360.fov_deg must be null or strictly between 0 and 180")
    if width is not None and (type(width) is not int or width % 2 or not 16 <= width <= 32762):
        raise ValueError("spherical_360.width must be null or an even integer in [16,32762]")
    studio = config.get("web_studio", {})
    if not isinstance(studio, dict):
        raise ValueError("web_studio must be a mapping")
    host, port = studio.get("host", "127.0.0.1"), studio.get("port", 8765)
    if not isinstance(host, str) or not host.strip() or any(c.isspace() or c == "\0" for c in host):
        raise ValueError("web_studio.host must be a nonempty host name or address")
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("web_studio.port must be an integer in [0,65535]")
    hdr = config.get("hdr_color_harmony", False)
    if type(hdr) is not bool:
        raise ValueError("hdr_color_harmony 必须是布尔值。")
    perf = config.get("perf_engine", {})
    if not isinstance(perf, dict):
        raise ValueError("perf_engine must be a mapping")
    for key in PERF_FLAGS:
        if type(perf.get(key, False)) is not bool:
            raise ValueError(f"perf_engine.{key} must be a boolean")
    force_optimal = perf.get("fast_hierarchical_seam") or perf.get("tiled_multiband")
    if force_optimal and config.get("refinement", {}).get("enabled"):
        raise ValueError("perf_engine seam/blend options require optimal fusion, not refinement")
    router = config.get("auto_router", {})
    if not isinstance(router, dict) or router.get("policy", "hybrid_auto") not in ("hybrid_auto", "local_only"):
        raise ValueError("auto_router.policy 必须是 hybrid_auto 或 local_only。")
    for key in ("enabled", "preview_overlay"):
        if type(router.get(key, False)) is not bool:
            raise ValueError(f"auto_router.{key} 必须是布尔值。")
    lo, hi = router.get("low_thresh", .45), router.get("high_thresh", .72)
    if type(lo) not in (float, int) or type(hi) not in (float, int) or not 0 < lo < hi <= 1:
        raise ValueError("auto_router 需要 0 < low_thresh < high_thresh ≤ 1。")
    size = router.get("window_size", 64)
    if type(size) is not int or not 24 <= size <= 256:
        raise ValueError("auto_router.window_size 必须是 24 到 256 之间的整数。")
    multi = config.get("multi_stitch", {})
    if (not isinstance(multi, dict) or multi.get("projection", "auto") not in ("auto", "planar", "cylindrical")
            or multi.get("crop", "wide") not in ("area", "wide")):
        raise ValueError("无效的多图全景投影或裁剪模式。")
    if type(multi.get("straighten", False)) is not bool:
        raise ValueError("multi_stitch.straighten 必须是布尔值。")
    video = config.get("video_panorama", {})
    if not isinstance(video, dict):
        raise ValueError("video_panorama must be a mapping")
    overlap = video.get("target_overlap", .57)
    if type(overlap) not in (int, float) or not .35 <= overlap <= .80:
        raise ValueError("video_panorama.target_overlap must be in [0.35, 0.80]")
    for key in ("reject_blur", "straighten"):
        if type(video.get(key, True)) is not bool:
            raise ValueError(f"video_panorama.{key} must be a boolean")
    if video.get("outpaint_mode", "fast_local") not in OUTPAINT_MODES:
        raise ValueError("invalid video_panorama.outpaint_mode")
    border = config.get("outpainting", {})
    if not isinstance(border, dict) or border.get("mode", "off") not in OUTPAINT_MODES:
        raise ValueError("无效的 outpainting.mode。")
    if type(border.get("ring_width", 128)) is not int or border.get("ring_width", 128) < 1:
        raise ValueError("outpainting.ring_width 必须为正整数（原生像素）。")
    cache = border.get("checkpoint_dir")
    if cache is not None and (not isinstance(cache, str) or not cache.strip()
                              or "\0" in cache or "://" in cache):
        raise ValueError("outpainting.checkpoint_dir 必须是本地目录路径或 null。")
    for key, default, limit in (("max_canvas_pixels", 20_000_000, 100_000_000),
                                ("max_canvas_side", 14000, 24000)):
        val = multi.get(key, default)
        if type(val) is not int or not 1 <= val <= limit:
            raise ValueError(f"multi_stitch.{key} 必须是 1 到 {limit} 之间的整数。")
    registration = config["registration"]
    if registration.get("warp_mode", "homography") not in ("homography", "apap", "layered_parallax"):
        raise ValueError("registration.warp_mode 必须是 homography、apap 或 layered_parallax。")
    layer = registration.get("layered_parallax", {})
    if not isinstance(layer, dict):
        raise ValueError("registration.layered_parallax 必须是键值映射。")
    for key, default, lo, hi in (("grid_rows",32,2,64), ("grid_cols",32,2,64), ("min_secondary",12,12,10000)):
        value = layer.get(key, default)
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"registration.layered_parallax.{key} 必须是 {lo} 到 {hi} 之间的整数。")
    threshold = layer.get("ransac_threshold", 3.)
    if type(threshold) not in (int, float) or not isfinite(threshold) or threshold <= 0:
        raise ValueError("registration.layered_parallax.ransac_threshold 必须是有限正数。")
    dynamic = config.get("dynamic_ghost", {})
    if (not isinstance(dynamic, dict) or type(dynamic.get("motion_aware_seam", False)) is not bool
            or dynamic.get("engine", "fast_local") not in ("fast_local", "cloud_gpt26", "local_sdxl")):
        raise ValueError("无效的 dynamic_ghost 切缝或消除引擎配置。")
    cache = dynamic.get("checkpoint_dir")
    if cache is not None and (not isinstance(cache, str) or not cache.strip() or "\0" in cache or "://" in cache):
        raise ValueError("dynamic_ghost.checkpoint_dir 必须是本地目录路径或 null。")
    for key in ("auto_lens_undistort", "extreme_matching"):
        if type(registration.get(key, False)) is not bool:
            raise ValueError(f"registration.{key} 必须是布尔值。")
    apap = registration.get("apap", {})
    if not isinstance(apap, dict):
        raise ValueError("registration.apap 必须是键值映射。")
    for key in ("grid_rows", "grid_cols"):
        value = apap.get(key, 20)
        if type(value) is not int or not 2 <= value <= 64:
            raise ValueError(f"registration.apap.{key} 必须是 2 到 64 之间的整数。")
    for key, default in (("sigma", 0), ("gamma", .005)):
        value = apap.get(key, default)
        if (type(value) not in (int, float) or not isfinite(value) or
                (value < 0 if key == "sigma" else not 0 < value <= 1)):
            raise ValueError(f"registration.apap.{key} 应为有限数值；sigma ≥ 0，0 < gamma ≤ 1。")
    ranges = {
        ("registration", "max_feature_size"): (64, 8192),
        ("registration", "ratio_test"): (0.01, 1),
        ("mask", "seam_width"): (3, 512),
        ("mask", "feather_radius"): (1, 128),
        ("inpainting", "steps"): (1, 150),
        ("inpainting", "strength"): (0.01, 1),
        ("inpainting", "guidance_scale"): (0, 30),
        ("inpainting", "context_pixels"): (0, 2048),
        ("blend", "ai_opacity"): (0, 1),
        ("blend", "ai_boundary_threshold"): (1, 4),
        ("refinement", "seam_softness"): (1, 128),
        ("refinement", "max_flow_pixels"): (0.1, 128),
        ("neural_alignment", "max_size"): (128, 1024),
        ("neural_alignment", "iterations"): (1, 32),
        ("neural_alignment", "max_flow"): (1, 128),
    }
    for (section, key), (low, high) in ranges.items():
        value = config[section][key]
        if not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{section}.{key} 必须在 {low} 到 {high} 之间。")
    ai = config["inpainting"]
    if ai.get("hybrid_diffusion_policy", "always") not in ("always", "on_structural_gain"):
        raise ValueError("hybrid_diffusion_policy 必须是 always 或 on_structural_gain。")
    if not isinstance(ai.get("hybrid_min_residual_error", 2.0), (int, float)) or not 0 <= ai.get("hybrid_min_residual_error", 2.0) <= 128:
        raise ValueError("hybrid_min_residual_error 必须在 0 到 128 之间。")
    if ai.get("patch_layout", "single") not in ("single", "native_tiled"):
        raise ValueError("patch_layout 必须为 single 或 native_tiled。")
    tile_overlap = ai.get("tile_overlap", 128)
    if not isinstance(tile_overlap, int) or not 1 <= tile_overlap < ai["patch_size"]:
        raise ValueError("tile_overlap 必须为小于 Patch 尺寸的正整数。")
    if ai.get("controlnet_mask_mode", "none") not in ("none", "context_edges", "faded_edges"):
        raise ValueError("inpainting.controlnet_mask_mode 必须是 none、context_edges 或 faded_edges。")
    if not isinstance(ai.get("controlnet_edge_fade", 8), (int, float)) or not 1 <= ai.get("controlnet_edge_fade", 8) <= 64:
        raise ValueError("inpainting.controlnet_edge_fade 必须在 1 到 64 之间。")
    if not isinstance(ai.get("controlnet_edge_floor", 0.15), (int, float)) or not 0 <= ai.get("controlnet_edge_floor", 0.15) <= 1:
        raise ValueError("inpainting.controlnet_edge_floor 必须在 0 到 1 之间。")
    clear=config.get('clear_fusion',{})
    if (clear.get("mode") == "optimal_multiband" or hdr or snap or force_optimal or router.get("enabled")
            or dynamic.get("motion_aware_seam") or registration.get("warp_mode") == "layered_parallax"):
        levels = clear.get("multiband_levels", 5)
        if type(levels) is not int or not 4 <= levels <= 6:
            raise ValueError("clear_fusion.multiband_levels must be an integer from 4 to 6")
    if clear.get('enabled') and config.get('refinement',{}).get('enabled'):
        raise ValueError('清晰融合与实验性颜色/几何校正请选择一种。')
    for key,lo,hi in [('detail_scale',1,32),('guard_threshold',0,1),('clarity_margin',1.01,4),('transition_width',2,128),('min_clarity_energy',0,100000)]:
        if key in clear and (not isinstance(clear[key],(int,float)) or not lo<=clear[key]<=hi):
            raise ValueError(f'clear_fusion.{key} 必须在 {lo} 到 {hi} 之间。')
    for key,lo,hi in [('photometric_fraction_threshold',0,1),('photometric_magnitude_threshold',0,128),('photometric_agreement_threshold',0,1)]:
        if key in clear and (not isinstance(clear[key],(int,float)) or not lo<=clear[key]<=hi):
            raise ValueError(f'clear_fusion.{key} 必须在 {lo} 到 {hi} 之间。')
    if config['blend'].get('baseline', 'feather') not in ('feather', 'poisson'):
        raise ValueError('blend.baseline 必须是 feather 或 poisson。')
    if ai.get('engine','diffusion') not in ('diffusion','neural_alignment','hybrid','cloud','sdxl_inpaint'):
        raise ValueError('Unknown AI engine.')
    if ai.get('engine') == 'sdxl_inpaint':
        from .sdxl_inpainting import sdxl_options
        sdxl_options(ai)
        if ai.get("device", "auto") not in ("auto", "cuda"):
            raise ValueError("SDXL CPU Offload 需要 CUDA 设备，并非纯 CPU 推理。")
    if config['neural_alignment']['method'] not in ('raft','raft_large','raft_refined'):
        raise ValueError('神经修复方法必须是 raft、raft_large 或 raft_refined。')
    if ai["patch_size"] not in (256, 512, 768):
        raise ValueError("patch_size 只支持 256、512、768。")
    if int(ai["steps"] * ai["strength"]) < 1:
        raise ValueError("steps × strength 必须至少为 1，否则没有有效重绘步骤。")
