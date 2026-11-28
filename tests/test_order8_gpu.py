"""The real-scene SDXL adapter must not frame an already frozen native crop again."""
import cv2
import numpy as np
from xiyuan_mvp.sdxl_inpainting import SquareDiffusionInpainter


def test_precropped_diffusion_uses_entire_offcenter_native_square(monkeypatch):
    side = 256
    base = np.random.default_rng(2026).integers(0, 255, (side, side, 3), dtype=np.uint8)
    mask = np.zeros((side, side), np.uint8)
    mask[53:113, 20:55] = 255
    engine = SquareDiffusionInpainter({})
    monkeypatch.setattr(engine, "load", lambda: None)
    def editor(image, hard, prompt, progress, cancelled):
        assert np.array_equal(hard, cv2.resize(mask, (1024, 1024), interpolation=cv2.INTER_NEAREST_EXACT))
        np.testing.assert_allclose(image, cv2.resize(base, (1024, 1024), interpolation=cv2.INTER_LANCZOS4), atol=1)
        return image.copy(), {}
    monkeypatch.setattr(engine, "_generate", editor)
    result, meta = engine.repair(base, mask, precropped=True)
    assert meta["window"]["xyxy"] == [0, 0, side, side]
    assert meta["protected_changed_pixels"] == 0
    np.testing.assert_array_equal(result[mask == 0], base[mask == 0])
