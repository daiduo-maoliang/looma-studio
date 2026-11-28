"""No weights, network, accelerator, or live editor required by this suite."""
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from xiyuan_mvp.config import load_config
from xiyuan_mvp.gui import MainWindow
from xiyuan_mvp import cloud_seam_repair as order2
from xiyuan_mvp import sdxl_inpainting as backend
from tests.test_order1_pipeline import rig


def profile(**options):
    return load_config(overrides={"inpainting": {"engine": "sdxl_inpaint", "sdxl": options}})["inpainting"]


def test_profiles_do_not_inherit_sd15_desktop_defaults():
    ai = profile()
    ai.update(use_lcm=True, guidance_scale=1.0, strength=1., model_id="old-sd15")
    standard = backend.sdxl_options(ai)
    ai["sdxl"]["use_lcm"] = True
    fast = backend.sdxl_options(ai)
    assert standard["family"] == fast["family"] == "sdxl"
    assert standard["model_id"] == backend.MODELS["sdxl"][0] and standard["variant"] == "fp16"
    assert all(standard[k] for k in ("cpu_offload", "vae_slicing", "vae_tiling", "local_files_only"))
    assert (standard["steps"], standard["guidance_scale"], standard["strength"]) == (25, 7.5, .95)
    assert (fast["steps"], fast["guidance_scale"], fast["strength"]) == (8, 1.8, .90)
    with pytest.raises(ValueError, match="cpu_offload"):
        profile(cpu_offload="no")
    with pytest.raises(ValueError, match="LCM"):
        profile(use_lcm=True, lcm_guidance_scale=7.5)


def make_fake_gpu(monkeypatch):
    class Euler:
        config = {"beta_start": .00085}

        @classmethod
        def from_config(cls, config):
            assert config == cls.config
            return cls()

    class LCM(Euler):
        pass

    trail = []
    pipeline = Mock()
    pipeline.scheduler.config = Euler.config

    def fake_call(**kwargs):
        image = kwargs["image"]
        assert image.mode == "RGB" and kwargs["mask_image"].mode == "L"
        trail.append(kwargs)
        edit = np.asarray(kwargs["mask_image"]) == 255
        assert edit.any() and (~edit).any()
        # Deliberately change protected pixels AND editable geometry/chroma:
        # the native composer (not an equality-friendly mock) must enforce the lock.
        pixels = np.asarray(image).astype(np.int16)
        pixels += [12, -8, 5]
        pixels[edit] = [40, 200, 80]
        for i in range(int(kwargs["num_inference_steps"] * kwargs["strength"])):
            assert kwargs["callback_on_step_end"](pipeline, i, None, {}) == {}
        return SimpleNamespace(images=[Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))])

    pipeline.side_effect = fake_call
    xl, sd = Mock(), Mock()
    xl.from_pretrained.return_value = sd.from_pretrained.return_value = pipeline
    torch = SimpleNamespace(cuda=Mock(), float16="mock.fp16", Generator=Mock(),
                            inference_mode=nullcontext)
    torch.cuda.is_available.return_value = True
    torch.cuda.max_memory_allocated.return_value = 0
    torch.cuda.max_memory_reserved.return_value = 0
    torch.cuda.get_device_name.return_value = "mock (not a measured GPU run)"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        StableDiffusionXLInpaintPipeline=xl, StableDiffusionInpaintPipeline=sd,
        LCMScheduler=LCM, EulerDiscreteScheduler=Euler))
    return xl, sd, pipeline, trail


@pytest.mark.parametrize("family,fast,offload", [("sdxl", False, True), ("sdxl", True, False), ("sd15", False, True)])
def test_loader_wiring_and_model_call(monkeypatch, family, fast, offload):
    xl, sd, pipe, trail = make_fake_gpu(monkeypatch)
    engine = backend.SquareDiffusionInpainter({"family": family, "use_lcm": fast, "cpu_offload": offload})
    engine.load()
    engine.load()
    loader = xl if family == "sdxl" else sd
    loader.from_pretrained.assert_called_once()
    assert loader.from_pretrained.call_args.args[0] == backend.MODELS[family][0]
    kw = loader.from_pretrained.call_args.kwargs
    assert kw["torch_dtype"] == "mock.fp16" and kw["local_files_only"] and kw["variant"] == "fp16"
    assert pipe.enable_model_cpu_offload.call_count == int(offload)
    assert pipe.to.call_count == int(not offload)
    pipe.enable_vae_slicing.assert_called_once()
    pipe.enable_vae_tiling.assert_called_once()
    assert pipe.load_lora_weights.call_count == pipe.fuse_lora.call_count == int(fast)
    assert type(pipe.scheduler).__name__ == ("LCM" if fast else "Euler")
    grid = np.zeros((1024, 1024, 3), np.uint8)
    mask = np.zeros(grid.shape[:2], np.uint8)
    mask[:, 440:584] = 255
    out, meta = engine._generate(grid, mask, "Texture.", None, None)
    size = 512 if family == "sd15" else 1024
    assert out.shape == grid.shape and meta["model_size"] == [size, size]
    call, = trail
    assert call["image"].size == call["mask_image"].size == (size, size)
    assert call["guidance_scale"] == (1.8 if fast else 7.5)
    assert call["num_inference_steps"] == (8 if fast else 25)
    assert meta["completed_denoising_steps"] == int(call["strength"] * call["num_inference_steps"])


def test_square_color_composite_uses_frozen_input_and_locks_native_pixels(monkeypatch):
    *_, trail = make_fake_gpu(monkeypatch)
    rng = np.random.default_rng(513)
    base = rng.integers(25, 145, size=(154, 333, 3), dtype=np.uint8)
    original = base.copy()
    hard = np.zeros(base.shape[:2], np.uint8)
    hard[3:134, 39:61] = 255
    soft = np.full_like(hard, 255)  # deliberately bleeds outside hard
    soft[88:92, :] = 0  # protected island inside hard
    win = order2.square_window(hard)
    grid = (cv2.resize(win.cut(base, reflect=True), (1024, 1024), interpolation=cv2.INTER_LANCZOS4),
            cv2.resize(win.cut(hard), (1024, 1024), interpolation=cv2.INTER_NEAREST_EXACT))
    mb = Mock(wraps=order2.multiband_blend)
    monkeypatch.setattr(order2, "multiband_blend", mb)
    engine = backend.SquareDiffusionInpainter({})
    final, d = engine.repair(base, hard, soft, hint="Red brick", request_grid=grid)
    assert d["window"] == win.describe() and any(win.pad)
    assert d["anchor"]["ring_pixels"] > 0 and np.any(np.abs(d["anchor"]["mean_delta_lab"]) > 1)
    mb.assert_called_once()
    assert mb.call_args.kwargs == {"levels": 5}
    assert d["editable_changed_pixels"] > 0 and d["protected_changed_pixels"] == 0
    protected = (hard == 0) | (soft == 0)
    np.testing.assert_array_equal(final[protected], base[protected])
    np.testing.assert_array_equal(base, original)
    call, = trail
    assert call["prompt"].startswith("Red brick")
    np.testing.assert_array_equal(np.asarray(call["image"]), grid[0][:, :, ::-1])
    np.testing.assert_array_equal(np.asarray(call["mask_image"]), grid[1])
    with pytest.raises(ValueError, match="Archived edit grid"):
        engine.repair(base, hard, soft, request_grid=(np.zeros_like(grid[0]), grid[1]))
    assert len(trail) == 1


def test_desktop_routes_to_local_inpainter_offscreen(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    reg, _ = rig(monkeypatch)
    w = MainWindow(output_root=tmp_path)
    try:
        idx = w.repair_engine.findData("sdxl_inpaint")
        assert idx >= 0
        w.repair_engine.setCurrentIndex(idx)
        assert w.repair_engine.currentText() == "本地高精扩散 (SDXL Inpainting 1024px · 8GB Offload)"
        assert not w.controlnet.isEnabled() and w.sdxl_use_lcm.isEnabled()
        w.sdxl_use_lcm.setChecked(True)
        w._sync_config()
        cfg = backend.sdxl_options(w.config["inpainting"])
        assert cfg["use_lcm"] and cfg["local_files_only"] and cfg["guidance_scale"] == 1.8
        monkeypatch.setattr(order2, "project_edit", Mock(side_effect=AssertionError("cloud invoked")))
        repair = Mock(side_effect=lambda base, hard, soft, **kw: (base.copy(), {"protected_changed_pixels": 0}))
        monkeypatch.setattr(backend.SquareDiffusionInpainter, "repair", repair)
        result = w.pipeline.run(reg.image_a, reg.image_b, use_ai=True, comparison_homography_b_to_a=np.eye(3))
        assert result.metrics["repair_engine"] == "sdxl_inpaint" and result.metrics["diffusion_executed"]
        repair.assert_called_once()
        assert w.pipeline._square_engine.config == cfg
        w._on_result(result)
        assert "保护区变化 0 px" in w.status_label.text()
    finally:
        w.close()
        app.processEvents()
