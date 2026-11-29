"""Offline fixture provisioning. This module is never imported by either aligner."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts import order2_benchmark as frozen


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pixels(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def prepare_texture(root, cache, cid):
    """Replay the unmodified acquisition; seal observation, base and truth separately."""
    source = Path("data/neural-validation/sources") / (cid + ".jpg")
    im = pixels(root / source)
    # Original Order 2 native acquisition geometry, not an alignment parameter.
    h, w = 576, 832
    y, x = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2
    files, _ = frozen.hard_seam_fixture(im[y:y+h, x:x+w].copy(), frozen.CASES.index(cid) * .63)
    row = next(r for r in read(root / "outputs/order8-mega-benchmark-20261128/fixtures/manifest.json")
               ["cases"] if r["id"] == cid)
    roles = {"observation/a": ("a", None), "observation/b": ("b", None),
             "observation/base": ("base_optimal_seam", f"inputs/{cid}/base.png"),
             "evaluation/reference": ("evaluation-only/reference", f"eval/{cid}/reference.png"),
             "evaluation/poisson": ("base_poisson", f"eval/{cid}/poisson.png")}
    digests = {}
    for dest, (key, manifest_key) in roles.items():
        ok, buf = cv2.imencode(".png", files[key+".png"])
        check(ok, "PNG encoding failed")
        digests[dest] = sha(buf.tobytes())
        if manifest_key:
            check(digests[dest] == row["sha256"][manifest_key], "Frozen fixture mismatch: "+manifest_key)
        p = cache / cid / (dest+".png")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(buf.tobytes())
    return {"builder": "scripts.order2_benchmark.hard_seam_fixture", "sha256": digests,
            "source": source.as_posix(), "source_sha256": sha((root / source).read_bytes()),
            "matched_order8_hashes": ["base", "reference", "poisson"]}


def archived_pair(root, entry):
    base = root / "deliverables/final-blind-eval"
    x, y, u, v = entry["crop_xyxy"]
    images, records = {}, {}
    for rel, meta in entry["images"].items():
        path = base / rel
        digest = sha(path.read_bytes())
        check(digest.startswith(path.stem), "Blind crop checksum mismatch")
        image = pixels(path)
        check(image.shape[:2] == (v-y, u-x), "Blind crop dimensions mismatch")
        images[meta["role"]] = image
        records[meta["role"]] = {**meta, "blind_png": rel, "sha256": digest}
    return images, records
