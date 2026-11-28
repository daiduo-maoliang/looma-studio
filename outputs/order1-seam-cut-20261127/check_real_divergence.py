"""Replay SIFT vs archived LoFTR, without recomputing or changing any fusion.

Run from the project root:
  .venv/Scripts/python.exe outputs/order1-seam-cut-20261127/check_real_divergence.py
"""
from pathlib import Path
import json
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from xiyuan_mvp.errors import RegistrationError
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.registration import check_registration_divergence, register_images


CASES = (
    "lpc-cup-e95e0f77", "rew-apap-railtracks-76259972", "rew-anap-intersection-88514d1e",
    "rew-fcase-guardbar-e6936384", "ges-ges-22-wandaindoor-1-e6cdae8f",
    "ges-ges-18-railstation-1-3afa9293", "openpano-example-data-myself-3780a5b9",
    "controlled-text", "controlled-coffee",
)


def compare_one(cid, controls):
    case = ROOT / "outputs/midterm-survey" / cid
    run = json.loads((case / "run.json").read_text("utf-8"))
    orig = np.asarray(run["homography_b_to_a"])
    a, b = (read_image(case / f"input_{key}.png") for key in ("a", "b"))
    overlap = cv2.cvtColor(read_image(case / "04_overlap_mask.png"), cv2.COLOR_BGR2GRAY)
    overlap_b = cv2.warpPerspective(overlap, np.asarray(run["canvas_transform"]) @ orig,
                                    b.shape[1::-1], flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    report = {"id": cid, "archived_method": run["metrics"]["feature_method"],
              "b_shape": list(b.shape[:2]), "archived_h_b_to_a": orig.tolist()}

    def distances(h, ref):
        return {"center80_grid": check_registration_divergence(h, ref, b.shape),
                "center80_grid_archived_overlap_only": check_registration_divergence(
                    h, ref, b.shape, overlap_mask_b=overlap_b)}

    truth = None
    if cid in controls:
        c = controls[cid]
        lx, ly = c["left_box"][:2]
        rx, ry = c["right_box"][:2]
        truth = np.array([[1., 0., rx-lx], [0., 1., ry-ly], [0., 0., 1.]])
        report.update(crop_case_id=c["id"], known_h_b_to_a=truth.tolist(),
                      archived_vs_known=distances(orig, truth))

    cfg = {**run["config"]["registration"], "method": "sift"}
    started = time.perf_counter()
    try:
        result = register_images(a, b, cfg)
        sift = result.homography_b_to_a
        report.update(status="ok", replay_method=result.metrics["feature_method"],
                      replay_metrics=result.metrics, replay_h_b_to_a=sift.tolist(),
                      sift_vs_archived=distances(sift, orig))
        if truth is not None:
            report["sift_vs_known"] = distances(sift, truth)
    except (RegistrationError, cv2.error) as exc:
        report.update(status="replay_failed", error=f"{type(exc).__name__}: {exc}")
    report["sift_replay_seconds"] = time.perf_counter() - started
    return report


def main():
    manifest = ROOT / "data/gpt-fusion-library/manifest.json"
    crops = {entry["id"]: entry for entry in json.loads(manifest.read_text("utf-8"))["cases"]}
    controls = {"controlled-text": crops["text-grid-clean"], "controlled-coffee": crops["coffee-clean"]}
    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError("SIFT unavailable in this OpenCV build")
    rows = []
    for cid in CASES:
        row = compare_one(cid, controls)
        rows.append(row)
        data = row.get("sift_vs_archived", {}).get("center80_grid", {})
        print(cid, row["archived_method"], row["status"], data.get("median_divergence_px"),
              row.get("error", ""), flush=True)
    report = {"opencv": cv2.__version__, "threshold_px": 3.0,
              "description": "Two B-to-A projections; a warning means disagreement, not proof of which method is correct. Only the two crop cases have known geometry.",
              "records": rows}
    (HERE / "registration_divergence.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()
