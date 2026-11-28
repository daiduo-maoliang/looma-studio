"""Offline single-frame observability check, separate from the primary A/B benchmark."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.order20.geometry import grid, radial, sample
from xiyuan_mvp.lens_undistort import estimate_radial_distortion_single


def main() -> None:
    """Compare masonry (informative straight edges) with unstructured photo textures."""
    root = Path(__file__).resolve().parents[1]
    data = root / "data/benchmark"
    rows = []
    for rec in json.loads((data / "sources.json").read_text("utf-8"))["sources"]:
        raw = (data / rec["file"]).read_bytes()
        if sha256(raw).hexdigest() != rec["sha256"]:
            raise ValueError(f"Bad source digest: {rec['id']}")
        photo = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        for k1 in (-.24, 0., .19):
            sensor = grid(photo.shape[1], photo.shape[0])
            image = sample(photo, radial(sensor, photo.shape, k1, inverse=True))
            fit = estimate_radial_distortion_single(image)
            rows.append(dict(source=rec["id"], sha256=rec["sha256"], true_k1=k1, true_k2=0.,
                             abs_error_k1=abs(fit.k1-k1), **asdict(fit)))
    path = root / "outputs/order20-lens-extreme-20261128/plumb_texture_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(protocol="All packaged CC0 photo textures. Separate diagnostic, not in A/B aggregates. "
                   "Independent Brown injection on the native grid; zero outside sensor. No supplied chains.",
                   observations=rows)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
