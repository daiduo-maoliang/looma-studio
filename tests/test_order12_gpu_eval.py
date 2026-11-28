"""Contract tests only: no weights, no GPU, and no mock scores leave tmp_path."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.order12 import gpu_eval as r


def test_measured_phases_keep_truth_out_of_generation(monkeypatch, tmp_path):
    gen, eva, out = (tmp_path / part for part in ("model-input", "evaluator", "results"))
    names = tuple(r.PANORAMAS)
    monkeypatch.setattr(r, "PANORAMAS", {cid: (79, 48, "") for cid in names})
    h, w = 48, 79
    base = np.full((h, w, 3), 31, np.uint8)
    support = np.zeros((h, w), np.uint8)
    support[1:-3, 4:-2] = 255
    input_data = {"sha256": {}, "cases": []}

    def store(folder, key, img):
        r.png(folder/key, img)
        input_data["sha256"][key] = r.digest(folder/key)

    for cid, group in r.CASES.items():
        for name, arr in (("base",base), ("hard",support), ("soft",support)):
            store(gen, f"inputs/{cid}/{name}.png", arr)
        store(eva, f"eval/{cid}/score_mask.png", support)
        store(eva, f"eval/{cid}/reference.png", 255-base)
        x,y,m,n = cv2.boundingRect(support)
        input_data["cases"].append(dict(group=group, id=cid, score_pixels=int(np.count_nonzero(support)),
                                        eval_bbox=[x,y,x+m,y+n]))
    for cid in names:
        for name, arr in (("source",base), ("valid",support)):
            store(gen, f"outpaint/{cid}/{name}.png", arr)

    r.save_json(gen/"sealed.json", input_data)
    r.save_json(eva/"sealed.json", input_data)
    model = tmp_path / "models" / "sdxl" / "model_index.json"
    model.parent.mkdir(parents=True)
    model.touch()
    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None, synchronize=lambda:None,
                            reset_peak_memory_stats=lambda:None, max_memory_allocated=lambda:8*2**20))

    class Stub:
        def __init__(self, config):
            self.calls = r.ARMS[config["preset"]]
        def load(self):
            pass
        def close(self):
            pass
        def repair(self, image, hard, soft, *, hint):
            image = image.copy()
            image[(hard != 0) & (soft != 0)] = 50
            return image, dict(inference_calls=self.calls, peak_vram_mb=100, protected_changed_pixels=0)
    monkeypatch.setattr(r, "SquareDiffusionInpainter", Stub)

    def tiles(photo, mask, *, mode, **kwargs):
        assert mode == "local_sdxl" and kwargs["sdxl_options"]["local_files_only"] and not kwargs.get("editor")
        final = photo.copy()
        final[mask == 0] = 23
        return final, dict(tiles=[dict(cached=False,sdxl=dict(peak_vram_mb=peak,device="cuda",
            completed_denoising_steps=23)) for peak in (303,202)], remaining_black_pixels=0,
            valid_changed_pixels=0, core_valid_changed_pixels=0, boundary_jump=r.boundary_jump(final, mask>0))
    monkeypatch.setattr(r, "outpaint_borders", tiles)

    # These roots are physically disjoint; generation cannot even stat eval paths.
    assert not (gen/"eval").exists()
    state = r.generate(gen, out, model.parents[1], torch, input_data)
    assert state["peak_vram_mib"] == 303 and state["seam_inference_calls"] == 48
    assert state["outpaint_inference_calls"] == 6 and state["protected_changed_pixels"] == 0
    r.save_json(out/"run.json", dict(**state, status="frozen",manifest_sha256=r.digest(gen/"sealed.json")))
    monkeypatch.setattr(r, "scorer", lambda _: (None, {"model":"mock"}))
    monkeypatch.setattr(r, "score", lambda *args: dict(lpips=1,ssim=1,psnr=1,mae=1))
    assert not (eva/"inputs").exists()
    r.evaluate(eva, out, torch, input_data)
    complete = r.load(out/"run.json")
    assert complete["rows"] == 24 and complete["status"] == "complete"

    complete["status"] = "frozen"
    r.save_json(out/"run.json", complete)
    png = next((out/"images").glob("*/*.png"))
    png.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Modified output"):
        r.evaluate(eva, out, torch, input_data)
