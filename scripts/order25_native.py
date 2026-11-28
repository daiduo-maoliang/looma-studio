"""Replay public Order 8 A/C traditional renders; never supply source photos to the auditor.

This is *fixture preparation*, not part of the no-reference module.  An encoded
candidate must match the historical PNG digest before it may leave this adapter.
"""
from hashlib import sha256
import json
from pathlib import Path

import cv2
from skimage import data

from scripts import order2_benchmark as recipe
from scripts.prepare_order8_fixtures import C, lit_obs
from xiyuan_mvp.image_io import read_image


def native_order8_cases():
    """Yield (case_id, method, BGR, frozen PNG SHA-256), in manifest order."""
    root = Path(__file__).resolve().parents[1]
    manifest = root / "outputs/order8-mega-benchmark-20261128/fixtures/manifest.json"
    for row in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
        cid = row["id"]
        observe = recipe.obs
        if row["group"] == "A":
            source = read_image(recipe.SOURCE_DIR / (cid + ".jpg"))
            if cid == "fine_grained_wood":
                source = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE)
            w, h = row["canvas_wh"]
            x, y = (source.shape[1] - w) // 2, (source.shape[0] - h) // 2
            phase = recipe.CASES.index(cid) * .63
        elif row["group"] == "C":
            if cid == C[-1]:
                source = read_image(root / row["source"])
                observe = lit_obs
            else:
                raw = {"grass_hard": data.grass, "gravel_hard": data.gravel,
                       "coffee_hard": data.coffee}[cid]()
                source = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR if raw.ndim == 2 else cv2.COLOR_RGB2BGR)
            prep = row["source_preparation"]
            scale = prep["resize_scale"]
            if scale != 1:
                source = cv2.resize(source, (round(source.shape[1]*scale), round(source.shape[0]*scale)),
                                    interpolation=cv2.INTER_CUBIC)
            x, y, w, h = prep["crop_xywh"]
            phase = row["phase_rad"]
        else:
            continue

        files, _ = recipe.hard_seam_fixture(source[y:y+h, x:x+w].copy(), phase, observe)
        for method in ("feather", "poisson", "optimal_seam"):
            candidate = files[f"base_{method}.png"]
            ok, encoded = cv2.imencode(".png", candidate)
            digest = sha256(encoded).hexdigest()
            if not ok or digest != row["sha256"][f"eval/{cid}/{method}.png"]:
                raise ValueError(f"Order 8 frozen render mismatch: {cid}/{method}")
            yield cid, method, candidate, digest
