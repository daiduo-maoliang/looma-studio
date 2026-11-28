"""Package Order 5B's seven frozen cases. No model or API is invoked.

Only explicit fixture filenames enter the private Kaggle ZIP. The model may use
inputs/ and grids/; eval/ is exclusively for scoring/archived comparators.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
O1 = ROOT / "outputs/final-benchmark-20261127/textured"
O2 = ROOT / "outputs/order2-gpt26-seam-20261127"
O3 = ROOT / "outputs/order3-full-eval-20261128"
DEST = ROOT / ".work/order5b-kaggle-20261128/upload"
SLUG = "hunuunnn/xiyuan-order5b-fixtures-20261128"
G1 = ("brick_wall_003", "brick_wall_005", "dark_wooden_planks", "fine_grained_wood")
G3 = ("ges-ges-18-railstation-1-3afa9293", "ges-apap-01-garden-b6f9916a", "rew-rew-wall-de776f7d")
OLD = "sd15_canny_ctx_20"
ALLOW_UPLOAD = {"fixtures.zip", "dataset-metadata.json"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def pixels(data, gray=False):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    need(im is not None, "invalid PNG")
    return im


def write_member(z, name, data):
    # Zero timestamp entropy; source PNGs are already compressed.
    info = zipfile.ZipInfo(name)
    info.external_attr = 0o644 << 16
    z.writestr(info, data, compress_type=zipfile.ZIP_STORED)


def build(target):
    target.mkdir(parents=True, exist_ok=True)
    need(not ({p.name for p in target.iterdir()} - ALLOW_UPLOAD), f"unexpected file in upload directory: {target}")
    fx = O3 / "fixtures"
    frozen = {c["id"]: c for c in read_json(fx / "manifest.json")["cases"]}
    grid_audit = read_json(fx / "request-grid-audit.json")["cases"]
    bench = read_json(O1 / "manifest.json")["case_manifests_sha256"]
    archive = O3 / "kaggle-out/results.zip"
    need(sha(archive.read_bytes()) == read_json(O3 / "kaggle-out/order3-status.json")["results_sha256"], "Order 3 archive digest")
    tmp = target / "fixtures.zip.tmp"
    cases = []
    try:
        with zipfile.ZipFile(archive) as z3, zipfile.ZipFile(tmp, "w") as z:
            run = json.loads(z3.read("results/run.json"))
            need(run["status"] == "complete" and run["models_receive_reference"] is False, "Order 3 provenance")
            for cid in (*G1, *G3):
                c = dict(frozen[cid])
                c["sha256"] = dict(c["sha256"])
                need(c["group"] == (1 if cid in G1 else 3), "group mismatch " + cid)
                case2 = O2 / "cases" / cid / "result.json"
                cloud = read_json(case2)
                need(sha(case2.read_bytes()) == c["source_sha256"]["order2_result_json"], "Order 2 result digest")
                need(cloud["reference_sent"] is False and cloud["model_input_roles"] == ["square_base_crop", "binary_alpha_mask"], "cloud input provenance")
                data = {}
                def add(role, name, raw, expected=None):
                    p = f"{role}/{cid}/{name}.png"
                    digest = sha(raw)
                    if expected is not None:
                        need(digest == expected, "source hash mismatch: " + p)
                    if p in c["sha256"]:
                        need(digest == c["sha256"][p], "Order 3 fixture hash mismatch: " + p)
                    c["sha256"][p] = digest
                    data[p] = raw
                if cid in G1:
                    d = O1 / cid
                    need(sha((d / "case.json").read_bytes()) == bench[f"{cid}/case.json"] == c["source_sha256"]["group1_case_json"], "frozen case digest")
                    hashes = read_json(d / "case.json")["sha256"]
                    for role, names in [("inputs", {"base": "base_optimal_seam.png", "hard": "seam_hard.png", "soft": "seam_soft.png"}),
                                        ("eval", {"feather": "base_feather.png", "poisson": "base_poisson.png", "reference": "evaluation-only/reference.png", "score_mask": "evaluation-only/score_mask.png"})]:
                        for key, file in names.items():
                            add(role, key, (d / file).read_bytes(), hashes[file])
                    add("eval", "gpt26", (O2 / "cases" / cid / "gpt26_repaired.png").read_bytes(), cloud["repair_sha256"])
                    p = f"results/images/{cid}/{OLD}"
                    old = json.loads(z3.read(p + ".json"))
                    need(old["protected_changed_pixels"] == 0 and old["model_input_sha256"] == grid_audit[cid]["base_bgr_sha256"] and old["model_mask_sha256"] == grid_audit[cid]["edit_mask_sha256"], "wrong SD1.5 result " + cid)
                    add("eval", "old_sd15", z3.read(p + ".png"))
                    c["elapsed_s"]["old_sd15"] = old["elapsed_s"]
                    c["peak_vram_mb"] = {"old_sd15": old["peak_vram_mb"]}
                    c["old_sd15_method"] = OLD
                else:
                    for kind, names in [("inputs", ("base", "hard", "soft")), ("eval", ("gpt26",))]:
                        for name in names:
                            add(kind, name, (fx / kind / cid / (name + ".png")).read_bytes())
                c.setdefault("peak_vram_mb", {})
                c["archived_timing_scope"] = {
                    key: ("Order 2 remote request wall time; server VRAM unavailable" if key == "gpt26"
                          else old["timing_scope"] if key == "old_sd15" else "archived CPU blending time; not measured on T4")
                    for key in c["elapsed_s"]
                }
                for name, key in [("base", "base_bgr_sha256"), ("hard", "edit_mask_sha256")]:
                    raw = (fx / "grids" / cid / (name + ".png")).read_bytes()
                    grid = pixels(raw, name == "hard")
                    need(grid.shape[:2] == (1024, 1024) and sha(grid.tobytes()) == grid_audit[cid][key], "Order 2 request grid mismatch")
                    add("grids", name, raw)
                c["order2_request_grid"] = {k: grid_audit[cid][k] for k in ("base_bgr_sha256", "edit_mask_sha256")}
                c["source_window"] = "Order 2 original canvas" if cid in G1 else "native crop already materialized from Order 2 original canvas"
                need(set(data) == set(c["sha256"]), "unexpected original files")
                for p, raw in sorted(data.items()):
                    write_member(z, p, raw)
                cases.append(c)
            manifest = {
                "version": 1, "dataset": SLUG, "cases": cases,
                "model_allowed": ["inputs/<id>/{base,hard,soft}.png", "grids/<id>/{base,hard}.png"],
                "eval_only": "No eval/ image is a model input. Group 3 has no truth; no reference metrics.",
                "old_sd15": {"method": OLD, "grid": run["grid"], "guidance_scale": run["guidance_scale"], "strength": run["strength"], "device": run["device"]},
                "telemetry": "Inference times/VRAM of archived methods come from the original run. Missing VRAM is unknown, not zero. No archived quality metrics included.",
            }
            write_member(z, "manifest.json", encoded(manifest))
        with zipfile.ZipFile(tmp) as z:
            need(z.testzip() is None, "CRC failure")
            need(len(z.namelist()) == 1 + sum(len(c["sha256"]) for c in cases), "archive membership mismatch")
        tmp.replace(target / "fixtures.zip")
    finally:
        tmp.unlink(missing_ok=True)
    (target / "dataset-metadata.json").write_bytes(encoded({
        "id": SLUG, "title": "Xiyuan Order5B Fixtures 20261128", "licenses": [{"name": "other"}],
        "description": "Private research fixtures: seven frozen Order 2/3 cases. Includes locked model-input crops, evaluation-only images, historical timings and per-file hashes. No model weights.",
    }))
    return {"slug": SLUG, "cases": len(cases), "files": sum(len(c["sha256"]) for c in cases), "zip_sha256": sha((target / "fixtures.zip").read_bytes()), "archive_bytes": (target / "fixtures.zip").stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    print(json.dumps(build(parser.parse_args().out)))

