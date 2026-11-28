"""Pinned public research inputs; never substitute a different image on failure."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


def prepare_photos(root: Path, count: int = 5, *, indices: tuple[int, ...] | None = None) -> list[dict]:
    """Resolve scene entries (first count, or specified indices) of the pinned manifest.

    Populate the ignored library cache if needed. Public inputs have no separate
    dataset licence and are not bundled in Order 17.
    """
    cases = json.loads((root / "data/research-cases.json").read_text(encoding="utf8"))["cases"]
    cases = cases[:count] if indices is None else [cases[i] for i in indices]

    def fetch(item: dict) -> None:
        target = root / "data/gpt-fusion-library" / item["local_source"]
        if target.is_file():
            if hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Local source checksum mismatch: {item['local_source']}")
            return
        for attempt in range(3):
            try:
                with urlopen(item["url"], timeout=90) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Upstream source checksum mismatch: {item['local_source']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, (item for case in cases for item in case["files"])))
    return cases
