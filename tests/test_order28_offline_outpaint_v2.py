"""Order 28: native-grid oracles and a mock at the actual diffusers boundary.

No weights, credentials, archived measurements, CUDA device, or network access.
"""
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from xiyuan_mvp.config import load_config
from xiyuan_mvp.offline_sdxl_outpaint_v2 import (
    initialize_outpaint_prior,
    measure_outpaint_border_quality,
    plan_progressive_rings,
    run_progressive_ring_outpaint,
)
from xiyuan_mvp.outpaint_borders import outpaint_borders


@pytest.fixture
def scene():
    """Two distinct exposures/textures, diagonal open void, closed interior void."""
    y, x = np.indices((192, 270))
    footprint = x >= 52 + np.abs(y-98)//3
    footprint[62:69, 171:186] = False
    texture = 9*np.sin(x/2.) + 12*np.cos(y/3.)
    color = np.where((y < 96)[..., None], [202, 176, 148], [88, 116, 102])
    photo = np.uint8(np.rint(color + texture[..., None]))
    photo[145:149, 224:232] = 0  # a genuinely black feature inside valid support
    photo[~footprint] = 0
    return photo, footprint


def test_prior_preserves_every_camera_byte_including_black(scene):
    photo, valid = scene
    input_copy, support_copy = photo.copy(), valid.copy()
    prior = initialize_outpaint_prior(photo, valid)
    assert prior.dtype == np.uint8 and prior.shape == photo.shape
    np.testing.assert_array_equal(prior[valid], input_copy[valid])
    assert (prior[~valid].max(axis=1) > 16).all()
    np.testing.assert_array_equal(photo, input_copy)
    np.testing.assert_array_equal(valid, support_copy)


def test_prior_ignores_unobserved_payload_and_replays_seed(scene):
    photo, valid = scene
    other = photo.copy()
    other[~valid] = np.random.default_rng(9).integers(0, 256, (np.count_nonzero(~valid), 3), np.uint8)
    np.testing.assert_array_equal(
        initialize_outpaint_prior(photo, valid, seed=752),
        initialize_outpaint_prior(other, valid.astype(np.uint8)*17, seed=752),
    )


def test_prior_tracks_adjacent_local_statistics_not_global_average(scene):
    photo, valid = scene
    prior = initialize_outpaint_prior(photo, valid)
    # Deliberately omit the transition near y=96. Across the mask the upper
    # and lower materials differ by >60 DN, so a global fill cannot pass.
    for rows in (slice(8, 72), slice(128, 184)):
        near_camera = photo[rows, 90:130].astype(float)
        extended = prior[rows, 12:45].astype(float)
        np.testing.assert_allclose(extended.mean(axis=(0, 1)), near_camera.mean(axis=(0, 1)), atol=16)
        # Detect a uniform swatch with at most a little dither in lieu of texture.
        assert np.all(extended.std(axis=(0, 1)) >= .30 * near_camera.std(axis=(0, 1)))


def test_all_observed_is_identity_no_inference(scene):
    photo, _ = scene
    valid = np.full(photo.shape[:2], 7, np.uint8)
    assert len(plan_progressive_rings(valid)) == 0
    np.testing.assert_array_equal(initialize_outpaint_prior(photo, valid), photo)
    result, audit = run_progressive_ring_outpaint(photo, valid, lambda *_: pytest.fail("unnecessary GPU call"))
    np.testing.assert_array_equal(result, photo)
    metrics = measure_outpaint_border_quality(photo, result, valid)
    assert metrics["void_pixels"] == metrics["remaining_black_pixels"] == 0
    json.dumps([audit, metrics], allow_nan=False)


def test_no_observed_context_rejected_before_editor(scene):
    photo, valid = scene
    valid[:] = False
    with pytest.raises(ValueError):
        initialize_outpaint_prior(photo, valid)
    with pytest.raises(ValueError):
        plan_progressive_rings(valid)
    with pytest.raises(ValueError):
        run_progressive_ring_outpaint(photo, valid, lambda *_: pytest.fail("editor saw empty camera footprint"))


def test_prior_rejects_mismatched_grids(scene):
    photo, valid = scene
    with pytest.raises(ValueError):
        initialize_outpaint_prior(photo[:, :-1], valid)


def test_rings_have_exact_union_even_on_slivers_and_inside_islands(scene):
    _, valid = scene
    valid[50, :21] = True       # isolated stroke in the void
    valid[122, 206] = False    # single-pixel interior hole
    rings = plan_progressive_rings(np.uint8(valid)*255, ring_width=32)
    assert all(r.dtype == bool and r.shape == valid.shape and r.any() for r in rings)
    np.testing.assert_array_equal(np.sum(rings, axis=0), (~valid).astype(int))
    assert rings[0][122, 206] and rings[0][50, 21]


def test_rings_order_and_native_width_on_known_metric():
    # Distance to this vertical frontier is exactly x-x0 in pixels. The
    # independent oracle needs neither OpenCV nor the planner's implementation.
    valid = np.zeros((24, 352), bool)
    valid[:, :32] = True
    rings = plan_progressive_rings(valid, ring_width=128)
    assert 2 <= len(rings) <= 3
    first_x = 32
    for r in rings:
        xs = np.where(r)[1]
        assert xs.min() == first_x
        assert 1 <= xs.max() - xs.min() + 1 <= 160
        assert np.all(r[:, first_x:xs.max()+1])
        first_x = xs.max() + 1
    assert first_x == valid.shape[1]


def test_missing_fill_is_visible_to_each_pass_and_old_rings_remain_frozen():
    h, w = 96, 362
    original = np.zeros((h, w, 3), np.uint8)
    valid = np.zeros((h, w), bool)
    valid[:, :48] = True
    original[valid] = [97, 118, 101]
    original[10:13, 11:14] = 0
    rings = plan_progressive_rings(valid, ring_width=128)
    prior = initialize_outpaint_prior(original, valid, seed=17)
    before = []
    # An alternating generated stripe which cannot be obtained by mirroring
    # the constant camera background, even if a low-frequency color anchor runs.
    stripe = np.uint8(np.where((np.arange(h) % 8 < 4)[:, None, None], 178, 64))

    def infer(canvas, ring, index):
        assert index == len(before)
        np.testing.assert_array_equal(ring, rings[index])
        np.testing.assert_array_equal(canvas[valid], original[valid])
        assert np.all(canvas[ring].max(axis=1) > 16)
        if before:
            assert np.mean(np.abs(canvas[rings[index-1]].astype(float) - prior[rings[index-1]])) > 4
        before.append(canvas.copy())
        output = np.full_like(canvas, 242)  # malicious changes outside this ring
        output[ring] = np.broadcast_to(stripe, canvas.shape)[ring]
        return output

    result, audit = run_progressive_ring_outpaint(original, valid, infer, ring_width=128, seed=17)
    assert len(before) == len(rings) >= 2
    np.testing.assert_array_equal(result[valid], original[valid])
    for i, r in enumerate(rings[:-1]):
        np.testing.assert_array_equal(result[r], before[i+1][r])
    assert np.all(result[~valid].max(axis=1) > 16)
    json.dumps(audit, allow_nan=False)


def test_editor_error_is_not_reported_as_successful_cpu_fill(scene):
    photo, valid = scene

    def broken(*_):
        raise RuntimeError("synthetic inference failure")

    with pytest.raises(RuntimeError, match="synthetic inference failure"):
        run_progressive_ring_outpaint(photo, valid, broken)


def test_quality_uses_max_channel_inclusive_threshold_and_void_denominator():
    valid = np.ones((3, 6), np.uint8)
    valid[:, :2] = 0
    original = np.full((3, 6, 3), 99, np.uint8)
    original[1, 3] = 0
    out = original.copy()
    out[valid == 0] = [[0, 0, 0], [15, 16, 1], [16, 16, 16],
                       [0, 17, 0], [20, 0, 0], [80, 80, 80]]
    m = measure_outpaint_border_quality(original, out, valid)
    assert m["void_pixels"] == 6 and m["remaining_black_pixels"] == 1
    assert m["void_near_black_rgb_max_le16_px"] == 3
    assert m["void_near_black_pct"] == pytest.approx(50.)
    assert m["valid_changed_pixels"] == 0


def test_quality_boundary_step_uses_crossing_edges_in_both_directions():
    # Center hole: four actual crossing RGB edges (not diagonal-neighbor
    # differences, channel maxima, per-pixel luma, or a halo mean).
    valid = np.ones((3, 3), bool)
    valid[1, 1] = False
    photo = np.full((3, 3, 3), 242, np.uint8)
    photo[1, 1] = [100, 100, 100]
    photo[0, 1], photo[2, 1] = [110, 70, 100], [100, 240, 100]
    photo[1, 0], photo[1, 2] = [80, 110, 95], [100, 100, 160]
    m = measure_outpaint_border_quality(photo, photo, valid)
    assert m["boundary_jump"] == pytest.approx((40+140+35+60)/12)


def test_quality_boundary_luma_gap_discriminates_dark_side():
    valid = np.ones((96, 128), bool)
    valid[:, :64] = False
    photo = np.full((96, 128, 3), 102, np.uint8)
    bad = photo.copy()
    bad[~valid] = 14
    perfect = measure_outpaint_border_quality(photo, photo, valid)
    wedge = measure_outpaint_border_quality(photo, bad, valid)
    assert perfect["boundary_luma_gap_dn"] == pytest.approx(0)
    assert wedge["boundary_luma_gap_dn"] > 70


def test_quality_counts_changed_protected_pixels_not_channels(scene):
    photo, valid = scene
    out = photo.copy()
    out[100, 175] += np.array([1, 1, 1], np.uint8)
    out[63, 170, 2] += 1  # valid pixel adjacent to closed interior void
    m = measure_outpaint_border_quality(photo, out, valid)
    assert m["valid_changed_pixels"] == 2
    assert m["core_valid_changed_pixels"] == 1


def test_v2_config_is_opt_in_and_existing_modes_unchanged():
    assert load_config()["outpainting"]["mode"] == "off"
    for mode in ("fast_local", "cloud_gpt26", "local_sdxl", "local_sdxl_v2"):
        assert load_config(overrides={"outpainting": {"mode": mode}})["outpainting"]["mode"] == mode


def test_v2_config_rejects_unusable_ring_width():
    with pytest.raises(ValueError):
        load_config(overrides={"outpainting": {"mode": "local_sdxl_v2", "ring_width": 0}})


def test_offline_v2_does_not_accept_exactly_eight_gib(monkeypatch):
    """Use a mocked CUDA allocator, not a real 8 GiB allocation."""
    from xiyuan_mvp.errors import InpaintingUnavailableError
    from xiyuan_mvp.sdxl_inpainting import SquareDiffusionInpainter

    engine = SquareDiffusionInpainter({})
    engine.pipeline = Mock()
    cuda = Mock()
    cuda.max_memory_allocated.return_value = 8192*2**20
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    image = np.full((16, 24, 3), 90, np.uint8)
    edit = np.zeros(image.shape[:2], np.uint8)
    edit[:, :8] = 255
    monkeypatch.setattr(engine, "_generate_pass", lambda *a, **kw: (
        image, {"peak_vram_mb": 8192, "peak_reserved_vram_mb": 8300}))
    with pytest.raises(InpaintingUnavailableError):
        engine.generate_outpaint_ring(image, edit, "photo", seed=2026)


def test_v2_real_adapter_sends_prior_and_collects_gpu_stats(monkeypatch):
    cuda = Mock()
    cuda.is_available.return_value = True
    cuda.get_device_name.return_value = "mock"
    cuda.max_memory_allocated.return_value = 1234*2**20
    cuda.max_memory_reserved.return_value = 1500*2**20
    fake_torch = SimpleNamespace(float16="fp16", cuda=cuda, inference_mode=nullcontext,
                                 Generator=lambda device: SimpleNamespace(manual_seed=lambda n: n))
    pipe = Mock()
    loader = Mock()
    loader.from_pretrained.return_value = pipe
    diffusers = SimpleNamespace(StableDiffusionXLInpaintPipeline=loader, StableDiffusionInpaintPipeline=Mock(),
                                EulerDiscreteScheduler=Mock(), LCMScheduler=Mock())
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    masks = []

    def infer(**kw):
        image, mask = np.asarray(kw["image"]), np.asarray(kw["mask_image"])
        assert image.shape[:2] == mask.shape
        assert image.shape[:2] == (kw["height"], kw["width"])
        assert max(mask.shape) <= 1024
        assert np.all(np.array(mask.shape) % 8 == 0)
        assert set(np.unique(mask)) == {0, 255}
        assert image[mask > 0].max(axis=-1).min() > 16
        assert .9 <= kw["strength"] <= .98
        for negative in ("black border", "dark shadow wedge", "vignette", "frame", "blur"):
            assert negative in kw["negative_prompt"].lower()
        for i in range(int(kw["num_inference_steps"] * kw["strength"])):
            kw["callback_on_step_end"](pipe, i, None, {})
        masks.append(mask.copy())
        return SimpleNamespace(images=[Image.fromarray(255-image)])

    pipe.side_effect = infer
    photo = np.full((128, 520, 3), (97, 118, 101), np.uint8)
    valid = np.full(photo.shape[:2], 255, np.uint8)
    valid[:, :320] = 0
    photo[valid == 0] = 0
    out, audit = outpaint_borders(photo, valid, mode="local_sdxl_v2", ring_width=128)
    np.testing.assert_array_equal(out[valid != 0], photo[valid != 0])
    assert 2 <= len(masks) <= 3
    assert len(masks) == len(audit["sdxl_passes"])
    assert all(p["peak_vram_mb"] == 1234 for p in audit["sdxl_passes"])
    loader.from_pretrained.assert_called_once()
    opts = loader.from_pretrained.call_args.kwargs
    assert opts["local_files_only"] is True and opts["torch_dtype"] == "fp16"
    pipe.enable_model_cpu_offload.assert_called_once()
    pipe.enable_vae_slicing.assert_called_once()
    pipe.enable_vae_tiling.assert_called_once()


def test_switch_from_v1_uses_rings_not_seam_lcm_or_tile_checkpoints(monkeypatch):
    from xiyuan_mvp.pipeline import _apply_outpainting

    cfg = load_config(overrides={
        "outpainting": {"mode": "local_sdxl_v2", "checkpoint_dir": "old-v1-tiles", "ring_width": 145},
        "inpainting": {"sdxl": {"use_lcm": True}},
    })
    photo = np.full((10, 12, 3), 120, np.uint8)
    result = SimpleNamespace(final_image=photo, valid_mask=np.ones(photo.shape[:2], np.uint8), metrics={})
    outpaint = Mock(return_value=(photo, {"ring_count": 0}))
    monkeypatch.setattr("xiyuan_mvp.outpaint_borders.outpaint_borders", outpaint)
    _apply_outpainting(result, cfg)
    args, kw = outpaint.call_args
    assert args[2] == "local_sdxl_v2" and kw["ring_width"] == 145
    assert not kw.get("checkpoint_dir") and not kw["sdxl_options"]["use_lcm"]
    assert kw["sdxl_options"]["strength"] == .95
    assert cfg["inpainting"]["sdxl"]["use_lcm"] is True
    assert cfg["outpainting"]["checkpoint_dir"] == "old-v1-tiles"
