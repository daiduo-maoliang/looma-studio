"""Mock SDXL at the diffusers boundary. No weights, GPU, GT, or network."""
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from xiyuan_mvp import sdxl_inpainting as pro
from xiyuan_mvp.errors import CancelledError
from xiyuan_mvp.config import load_config


@pytest.fixture
def gpu(monkeypatch):
    calls = []
    pipe = Mock()
    pipe.scheduler.config = {"prediction_type": "epsilon"}
    loader = Mock()
    loader.from_pretrained.return_value = pipe
    dpm = Mock()
    dpm.from_config.return_value = SimpleNamespace(config={})
    diffusers = SimpleNamespace(StableDiffusionXLInpaintPipeline=loader, StableDiffusionInpaintPipeline=Mock(),
                                DPMSolverMultistepScheduler=dpm, EulerDiscreteScheduler=Mock(), LCMScheduler=Mock())
    torch = SimpleNamespace(float16="fp16", cuda=Mock(), inference_mode=nullcontext,
                            Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: seed))
    torch.cuda.is_available.return_value = True
    torch.cuda.get_device_name.return_value = "mock device"
    torch.cuda.max_memory_allocated.side_effect = lambda: (1000 + len(calls)) * 1024**2
    torch.cuda.max_memory_reserved.return_value = 2500 * 1024**2
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "torch", torch)

    def infer(**kw):
        calls.append(kw)
        for n in range(int(kw["num_inference_steps"] * kw["strength"])):
            kw["callback_on_step_end"](pipe, n, None, {})
        # Deliberately overwrite the exterior too, to test both lock stages.
        im = np.array(kw["image"])
        fg = np.asarray(kw["mask_image"]) != 0
        im[~fg] = 233
        im[fg] = np.random.default_rng(kw["generator"]).integers(0, 255, im[fg].shape, dtype=np.uint8)
        return SimpleNamespace(images=[Image.fromarray(im)])

    pipe.side_effect = infer
    return loader, dpm, pipe, calls


@pytest.fixture
def scene():
    y, x = np.indices((128, 162))
    base = np.uint8(np.repeat((70 + y*.5 + x*.23)[..., None], 3, axis=2))
    hard = np.zeros(base.shape[:2], np.uint8)
    hard[:, 66:96] = 255
    soft = hard.copy()
    soft[52:60] = 0
    return base, hard, soft


@pytest.mark.parametrize("preset", pro.PRO_PRESETS)
def test_presets_offline_wiring_and_locks(gpu, scene, preset):
    loader, dpm, pipe, calls = gpu
    engine = pro.SquareDiffusionInpainter({"preset": preset})
    base, hard, soft = scene
    out, meta = engine.repair(base, hard, soft, hint="fine grain")
    assert loader.from_pretrained.call_args.kwargs["local_files_only"]
    assert loader.from_pretrained.call_args.kwargs["torch_dtype"] == "fp16"
    pipe.enable_model_cpu_offload.assert_called_once()
    loader.from_pretrained.assert_called_once()
    dpm.from_config.assert_called_once_with({"prediction_type": "epsilon"},
                                            algorithm_type="dpmsolver++", solver_order=2, use_karras_sigmas=True)
    for call in calls:
        assert call["padding_mask_crop"] == 32
        assert call["negative_prompt"].startswith("blurry, smudged, soft focus, seam line, double exposure, ghosting")
    first = calls[0]
    assert first["num_inference_steps"] == 30 and first["strength"] == .99
    mask = np.asarray(first["mask_image"])
    if preset == "sdxl_twopass_refine":
        assert len(calls) == 2
        assert set(np.unique(mask)) == {0, 255}
        assert (calls[1]["num_inference_steps"], calls[1]["strength"]) == (15, .35)
        a, b = (np.asarray(c["image"]) for c in calls)
        assert np.array_equal(a[mask == 0], b[mask == 0]) and np.any(a[mask != 0] != b[mask != 0])
    else:
        assert np.any((mask != 0) & (mask != 255))
        pipe.mask_processor.register_to_config.assert_called_once_with(do_binarize=False)
    if preset == "sdxl_multiseed_select":
        assert [c["generator"] for c in calls] == list(pro.SELECTION_SEEDS)
        scores = meta["candidate_scores"]
        assert meta["selected_seed"] == min(scores, key=lambda s: s["score"])["seed"]
        assert all("boundary_jump_dn" in s and "defect_score" in s and "sharpness_drop" in s for s in scores)
        # Replay just the winning seed, no model or scores reused.
        single = pro.SquareDiffusionInpainter({"preset": "sdxl_diff_soft", "seed": meta["selected_seed"]})
        gpu[2].scheduler.config = {"prediction_type": "epsilon"}
        replay, _ = single.repair(base, hard, soft, hint="fine grain")
        np.testing.assert_array_equal(out, replay)
    n = pro.PRO_PRESETS.index(preset) + 1
    assert meta["inference_calls"] == len(meta["passes"]) == n
    assert meta["inference_seconds"] == sum(p["inference_seconds"] for p in meta["passes"])
    assert meta["peak_vram_mb"] == 1000 + n
    assert meta["completed_denoising_steps"] == {"sdxl_diff_soft":29, "sdxl_twopass_refine":34,
                                                  "sdxl_multiseed_select":87}[preset]
    locked = (hard == 0) | (soft == 0)
    assert meta["protected_changed_pixels"] == 0
    np.testing.assert_array_equal(out[locked], base[locked])
    assert np.any(out[~locked] != base[~locked])


def test_finished_candidate_rank_uses_boundary_without_ground_truth(scene):
    base, hard, _ = scene
    broken = base.copy()
    broken[hard != 0] = 250
    real = pro._score_candidate(base, hard)
    artificial = pro._score_candidate(broken, hard)
    assert artificial["boundary_jump_dn"] > real["boundary_jump_dn"]
    assert artificial["score"] > real["score"]


@pytest.mark.parametrize("bad", [{"family":"sd15"}, {"use_lcm":True}, {"local_files_only":False},
                                 {"cpu_offload":False}])
def test_pro_rejects_incompatible_settings(bad):
    with pytest.raises(ValueError):
        pro.resolved_options({"preset":"sdxl_diff_soft", **bad})


def test_preset_supersedes_nested_baseline_defaults():
    path = Path(__file__).resolve().parents[1] / "configs/sdxl-inpaint.yaml"
    ai = load_config(path)["inpainting"]
    assert ai["engine"] == "sdxl_inpaint"
    assert pro.sdxl_options(ai)["preset"] == "baseline"
    for preset in pro.PRO_PRESETS:
        cfg = load_config(path, overrides={"inpainting":{"seed":42, "sdxl":{"preset":preset}}})
        opts = pro.sdxl_options(cfg["inpainting"])
        assert (opts["preset"], opts["steps"], opts["strength"], opts["seed"]) == (preset, 30, .99, 42)
        assert opts["cpu_offload"] and opts["local_files_only"]
    with pytest.raises(ValueError, match="preset"):
        load_config(path, overrides={"inpainting":{"sdxl":{"preset":"misspelt"}}})


def test_advanced_seam_preset_does_not_change_border_tiles(monkeypatch, scene):
    from xiyuan_mvp.outpaint_borders import outpaint_borders
    from xiyuan_mvp.pipeline import _apply_outpainting
    cfg = load_config(overrides={"outpainting":{"mode":"local_sdxl"}, "inpainting":{
        "engine":"sdxl_inpaint", "sdxl":{"preset":"sdxl_multiseed_select"}}})
    base, hard, _ = scene
    result = SimpleNamespace(metrics={}, final_image=base.copy(), valid_mask=hard)
    outpaint = Mock(return_value=(base.copy(), {}))
    monkeypatch.setattr("xiyuan_mvp.outpaint_borders.outpaint_borders", outpaint)
    _apply_outpainting(result, cfg)
    opts = outpaint.call_args.kwargs["sdxl_options"]
    assert (opts["preset"], opts["steps"], opts["strength"]) == ("baseline", 25, .95)
    assert cfg["inpainting"]["sdxl"]["preset"] == "sdxl_multiseed_select"
    with pytest.raises(ValueError, match="seam repair mask"):
        outpaint_borders(base, hard, mode="local_sdxl", sdxl_options={"preset":"sdxl_multiseed_select"})


def test_promoted_yaml_replays_benchmark_schedule(gpu, scene):
    path = Path(__file__).resolve().parents[1] / "configs/sdxl-inpaint-pro.yaml"
    config = load_config(path)
    opts = pro.sdxl_options(config["inpainting"])
    assert config["inpainting"]["engine"] == "sdxl_inpaint"
    assert opts["preset"] == "sdxl_twopass_refine" and not opts["use_lcm"]
    assert (opts["model_id"], opts["revision"]) == pro.MODELS["sdxl"]
    assert opts["revision"] == "115134f363124c53c7d878647567d04daf26e41e"
    assert opts["variant"] == "fp16" and all(opts[k] for k in
        ("local_files_only", "cpu_offload", "vae_slicing", "vae_tiling"))
    _, diag = pro.SquareDiffusionInpainter(opts).repair(*scene)
    assert [(c["generator"], c["num_inference_steps"], c["strength"], c["guidance_scale"],
             c["padding_mask_crop"]) for c in gpu[3]] == [(2026, 30, .99, 7.5, 32), (2027, 15, .35, 7.5, 32)]
    assert diag["completed_denoising_steps"] == 34 and diag["protected_changed_pixels"] == 0


def test_cancel_does_not_start_another_pass(gpu, scene):
    engine = pro.SquareDiffusionInpainter({"preset":"sdxl_twopass_refine"})
    with pytest.raises(CancelledError):
        engine.repair(*scene, cancelled=lambda: bool(gpu[3]))
    assert len(gpu[3]) == 1
    gpu[2].maybe_free_model_hooks.assert_called_once()
