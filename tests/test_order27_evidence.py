"""Audit the delivered evidence without network access or the optional real photos."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/order27-local-flow-snap-20261129"


def test_report_preserves_real_blind_roles_and_native_crops():
    key = ROOT/"deliverables/final-blind-eval/answer_key.json"
    cases = json.loads(key.read_bytes())["questions"]
    report = json.loads((OUT/"local_flow_report.json").read_bytes())
    assert report["answer_key_sha256"] == hashlib.sha256(key.read_bytes()).hexdigest()
    assert list(report["questions"]) == ["q05","q06","q07","q09","q12"]
    for q,item in report["questions"].items():
        e = cases[q]
        assert item["case"] == e["case"] and item["crop_xyxy"] == e["crop_xyxy"]
        x,y,u,v = e["crop_xyxy"]
        with Image.open(OUT/"native"/(q+"_new.png")) as im:
            assert im.size == (u-x,v-y)
        for rel, arm in e["images"].items():
            saved = item["archived"][arm["role"]]
            assert saved["method"] == arm["method"] and saved["blind_png"] == rel
            assert saved["sha256"] == hashlib.sha256((key.parent/rel).read_bytes()).hexdigest()
        assert item["old_rerender_vs_blind_changed_pixels"] == 0
        assert item["min_detJ"] >= .25 and item["folded_pixels"] == 0


def test_texture_csv_mae_and_psnr_are_for_the_whole_sealed_window():
    # Independently decode the native Poly Haven files, validate the reference
    # raster against its frozen hash, and recompute directly from RGB bytes.
    from scripts.order27_fixtures import pixels, read, sha
    import cv2
    ledger = read(OUT/"local_flow_report.json")["questions"]
    with (OUT/"local_flow_metrics.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for q in ("q05","q06","q07"):
        r = ledger[q]
        photo = pixels(ROOT/r["fixture"]["source"])
        h,w = photo.shape[:2]
        y,x = (h-576)//2,(w-832)//2
        truth = photo[y:y+576,x:x+832]
        assert sha(cv2.imencode(".png",truth)[1].tobytes()) == r["fixture"]["sha256"]["evaluation/reference"]
        x,y,u,v = r["crop_xyxy"]
        error = pixels(OUT/"native"/(q+"_new.png")).astype(float) - truth[y:v,x:u]
        row, = [t for t in rows if (t["question"],t["method"],t["scope"]) == (q,"new","exact_blind_crop")]
        assert np.isclose(float(row["mae"]), np.abs(error).mean())
        assert np.isclose(float(row["psnr_db"]), 10*np.log10(255**2/(error**2).mean()))
