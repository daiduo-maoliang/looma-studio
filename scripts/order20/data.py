"""Frozen real-photo inputs and controlled camera views; all caches are local."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/order20-lens-extreme-20261128"
CASES = (
    ("Garden", "ges_apap_01_garden_b6f9916a"),
    ("Rail tracks", "rew_apap_railtracks_76259972"),
    ("Intersection", "rew_anap_intersection_88514d1e"),
    ("Building", "ges_ges_04_building_4_071ae930"),
    ("Station", "ges_ges_18_railstation_1_3afa9293"),
    ("Atrium", "ges_cave_01_atrium_bad372c8"),
)
SEED = 20261128


def _fetch(record: dict, fetch: bool) -> Path:
    target = ROOT / "data/gpt-fusion-library" / record["local_source"]
    if target.exists() and sha256(target.read_bytes()).hexdigest() == record["sha256"]:
        return target
    if not fetch:
        raise FileNotFoundError(f"Missing verified {target.name}. Re-run with --fetch.")
    url = record["url"]
    if not url.startswith("https://raw.githubusercontent.com/"):
        raise ValueError("expected pinned GitHub raw file")
    org, repo, rev, path = url.split("raw.githubusercontent.com/")[1].split("/", 3)
    hosts = [url, f"https://github.com/{org}/{repo}/raw/{rev}/{path}",
             f"https://fastly.jsdelivr.net/gh/{org}/{repo}@{rev}/{path}"]
    for u in hosts * 2:
        try:
            with urlopen(u, timeout=25) as r:
                data = r.read(128 * 1024**2)
            if sha256(data).hexdigest() != record["sha256"]:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            print(f"Verified {record['local_source']}", flush=True)
            return target
        except (URLError, OSError, TimeoutError):
            continue
    raise OSError(f"Could not fetch bytes matching pinned SHA256 for {target.name}")


def prepare(fetch: bool) -> tuple[list[list[Path]], list[dict]]:
    """Read only the records for the six prespecified scenes; verify every digest."""
    records = json.loads((ROOT / "data/research-cases.json").read_text("utf-8"))["cases"]
    by_id = {r["id"]: r for r in records}
    inputs, provenance = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = []
        for n, (title, cid) in enumerate(CASES):
            r = by_id[cid]
            files = r["files"][:2 if n < 4 else 1]
            provenance.append(dict(scene=title, manifest_id=cid, repository=r["repository"],
                                   revision=r["revision"], license=r["license"],
                                   files=[dict(relative=f["local_source"], sha256=f["sha256"]) for f in files]))
            futures.append([pool.submit(_fetch, f, fetch) for f in files])
        for group in futures:
            inputs.append([f.result() for f in group])
    return inputs, provenance


def read(path: Path, max_side: int = 1500) -> tuple[np.ndarray, list[int]]:
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    h, w = image.shape[:2]
    f = min(1., max_side / max(h, w))
    return cv2.resize(image, (round(w*f), round(h*f)), interpolation=cv2.INTER_AREA), [w,h]


if __name__ == "__main__":
    prepare(True)
