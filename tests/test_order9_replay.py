"""The scan process must be usable without anything from the scoring export."""
import hashlib
import runpy
from pathlib import Path

import cv2
import numpy as np
import pytest


SCRIPT = (Path(__file__).resolve().parents[1] /
          "outputs/order9-auto-router-20261128/eval_auto_router.py")


def test_anonymous_scan_without_scorer_or_reference(tmp_path):
    replay = runpy.run_path(str(SCRIPT))
    root = tmp_path / "inputs"
    out = tmp_path / "out"
    out.mkdir()
    im = np.full((48, 64, 3), 140, np.uint8)
    corridor = np.zeros(im.shape[:2], np.uint8)
    corridor[:, 25:39] = 255
    for idx in range(20):
        p = root / f"id-{idx}"
        p.mkdir(parents=True)
        for name, pixels in [("base", im), ("hard", corridor)]:
            cv2.imencode(".png", pixels)[1].tofile(p / (name + ".png"))
    replay["scan"](root, out)
    lock = replay["read_json"](out / "decisions.lock.json")
    assert lock["inputs"] == ["base.png", "hard.png"]
    assert len(lock["cases"]) == 20
    for row in lock["cases"].values():
        assert row["local_only"] == row["hybrid_auto"] == "SKIP_KEEP_SEAM"
        assert row["repair_pixels"] == 0 and row["repair_fraction_of_band"] == 0
        assert row["defect_score"] == 0
    # Joining metrics from a different detector version must fail before opening
    # score tables, even if a plausible-looking ledger is supplied.
    lock["detector_sha256"] = hashlib.sha256(b"different implementation").hexdigest()
    replay["write_json"](out / "decisions.lock.json", lock)
    with pytest.raises(ValueError, match="implementation changed"):
        replay["audit"](out, tmp_path / "no_score_tables")


def test_native_camera_bundle_has_only_declared_roles(tmp_path):
    replay = runpy.run_path(str(SCRIPT))
    inp, out, bundles = (tmp_path/s for s in ("input", "output", "observations"))
    for folder in (inp, out, bundles):
        folder.mkdir()
    im = np.full((96, 160, 3), 117, np.uint8)
    hard = np.zeros(im.shape[:2], np.uint8)
    hard[:, 65:90] = 255
    valid = np.full(hard.shape, 255, np.uint8)
    obs = dict(warped_a=im, warped_b=im, valid=valid, overlap=hard)
    for i in range(20):
        folder = inp/f"observation-{i:02d}"
        folder.mkdir()
        for k, v in (("base",im), ("hard", hard)):
            cv2.imencode(".png", v)[1].tofile(folder/(k+".png"))
        np.savez(bundles/(folder.name+".npz"), **obs)
    replay["scan"](inp, out, bundles)
    rows = replay["read_json"](out/"decisions.lock.json")["cases"]
    for r in rows.values():
        assert r["registered_pair_used"] and len(r["source_bundle_sha256"]) == 64
        assert r["defect_score"] == 0 and r["source_overlap_fraction_of_band"] == 1
    # Reject extra oracle/label channels, even if the required planes are valid.
    np.savez(bundles/"observation-00.npz", **obs, label=np.array(1))
    with pytest.raises(ValueError, match="unexpected/missing roles"):
        replay["scan"](inp, out, bundles)
