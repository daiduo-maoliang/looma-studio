"""Offline, native-pixel before/after evaluation for the two real blind pairs.

The estimator sees only the two original decoded photographs. Archive geometry
and A's known canvas translation are used *only* by the evaluator to replay the
old baseline and compare the very same scene rectangle. No real-pair GT exists.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from xiyuan_mvp.config import load_config
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.local_flow_align import local_flow_align, overlap_alignment_metrics
from xiyuan_mvp.multiband import multiband_blend
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.registration import estimate_registration, warp_registration


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sources(root, case, record):
    # In a full checkout use the midterm PNGs. In a source-only checkout use
    # just the four original JPEGs (see --fetch-public in this module). Comparing
    # a re-encoded PNG to the archived digest verifies decoding, EXIF orientation
    # and input order, not just a match between two JPEG file names.
    observations, provenance = [], []
    if case == "ges-ges-18-railstation-1-3afa9293":
        names = ["05.jpg", "06.jpg"]
        folders = ["data/gpt-fusion-library/originals/ges/Dataset/GES-18_RailStation-1"]
        origin = "flowerDuo/GES-GSP-Stitching@21e5e8889abce3872e97baf1310382e3d3306cf8"
    elif case == "openpano-example-data-cmu0-ca577bf1":
        names = ["medium00.jpg", "medium01.jpg"]
        folders = ["data/gpt-fusion-library/originals/openpano/example-data/CMU0"]
        origin = "ppwwyyxx/OpenPano release 0.1 / example-data.tgz / CMU0"
    else:
        raise ValueError("not an Order 27 real pair")
    for side, name in zip("ab", names):
        archived = f"outputs/midterm-survey/{case}/input_{side}.png"
        path = next((p for p in [root/archived, *(root/f/n for f in folders
                                 for n in (name, Path(name).with_suffix(".JPG").name)),
                                 root/".work/order27-public"/name] if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"{archived} or verified upstream {name} required")
        wanted = record["source_sha256"][archived]
        image = read_image(path)
        digest = hashlib.sha256(cv2.imencode(".png", image)[1]).hexdigest()
        if digest != wanted:
            raise ValueError(f"decoded {name} differs from archived {side.upper()}")
        provenance.append({"path": path.relative_to(root).as_posix(), "origin": origin,
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "verified_archived_input_png_sha256": digest})
        observations.append(image)
    return observations[0], observations[1], provenance


def _blend(a, b, ma, mb):
    owner, _, _ = optimal_seam(a, b, ma, mb)
    return multiband_blend(a, b, ma, mb, owner)


def _rect(xyxy, shape):
    x, y, r, d = map(int, xyxy)
    if not (0 <= x < r <= shape[1] and 0 <= y < d <= shape[0]):
        raise ValueError("cannot recover the entire requested window on this canvas")
    return np.s_[y:d, x:r]


def _platform_lip(frames, valid_mask, origin):
    """Order 5A's fixed independent edge probe in native A (never used by flow)."""
    samples, residuals = [], {}
    for x in range(320, 501, 5):
        y = round(2195 + .25*x)
        u, v = (x, y) - origin
        roi = np.s_[v-28:v+29, u-3:u+4]
        if valid_mask[roi].shape != (57, 7) or not valid_mask[roi].all():
            continue
        row = {"native_a_x": x}
        for name, image in frames.items():
            profile = cv2.cvtColor(image[roi], cv2.COLOR_BGR2GRAY).mean(axis=1)
            drop = profile[:-4] - profile[4:]
            j = int(np.argmax(drop))
            if drop[j] < 60:   # common 60-DN contrast threshold from original protocol
                break
            row[name] = y - 28 + j + 2
        else:
            samples.append(row)
    if samples:
        for name in frames.keys() - {"anchor_a"}:
            residuals[name] = float(np.median([abs(row[name]-row["anchor_a"]) for row in samples]))
    return {"median_vertical_gap_px": residuals, "samples": samples,
            "protocol": "Order5A platform_edge_audit: x=320..500 step 5, y=round(2195+.25*x) +/-28 native A px, strongest 4px gray drop, 7px profile width, >=60 DN contrast in every layer."}


def _archived_roi(root, entry, a, b, row, info, out):
    """Re-render old global geometry; verify against the actual displayed pixels."""
    baseline_rel = next(k for k, v in entry["images"].items() if v["role"] == "baseline")
    archived = read_image(root/"deliverables/final-blind-eval"/baseline_rel)
    h = np.array(row["homography_b_to_a"], np.float64)
    trans = np.array(row["canvas_transform"], np.float64)
    w, height = (int(row["global_metadata"][k]) for k in ("canvas_width", "canvas_height"))
    t = perf_counter()
    def warp(im, mat):
        source = np.full(im.shape[:2], 255, np.uint8)
        return (cv2.warpPerspective(im, mat, (w, height)),
                np.uint8(cv2.warpPerspective(source, mat, (w, height)) > 127) * 255)
    ca, ma = warp(a, trans)
    cb, mb = warp(b, trans @ h)
    full = _blend(ca, cb, ma, mb)
    info["old_warp_and_blend_rerun_s"] = perf_counter() - t
    box = _rect(entry["crop_xyxy"], ca.shape)
    info["old_crop_valid_union_pixels"] = int(np.count_nonzero((ma|mb)[box]))
    info["crop_total_pixels"] = int(archived.shape[0]*archived.shape[1])
    mismatch = np.any(full[box] != archived, axis=2)
    info["old_rerender_vs_blind_changed_pixels"] = int(mismatch.sum())
    info["old_rerender_vs_blind_mae_dn"] = float(cv2.absdiff(full[box], archived).mean())
    if mismatch.any():
        # A mismatched raster cannot authenticate this as the blind baseline.
        raise ValueError("old global-H/seam replay differs from published blind pixels")
    mask = ma & mb
    original_b = cb[box].copy()
    old_flow, _, old_stats = _apply_flow(ca, cb, ma, mb, mask, entry["crop_xyxy"])
    write_image(out/"ablations"/(entry["case"]+"_global_h_flow.png"), old_flow)
    info["old_h_flow"] = old_stats
    return ca[box].copy(), original_b, cb[box].copy(), mask[box].copy()


def _apply_flow(a, b, ma, mb, overlap, xyxy):
    """Modify B in the overlap. Fit on the whole pair, then crop for evaluation."""
    t = perf_counter()
    x, y, w, h = cv2.boundingRect(overlap)
    roi = np.s_[y:y+h, x:x+w]
    result = local_flow_align(a[roi], b[roi], overlap[roi])
    flow_s = perf_counter() - t
    b[roi] = result.image_b
    if not np.array_equal(a[roi], result.image_a):
        raise RuntimeError("anchor moved in locked mode")
    xx, yy, rr, dd = xyxy
    mag = np.zeros((dd-yy, rr-xx), np.float32)
    u, v, r, d = max(xx, x), max(yy, y), min(rr, x+w), min(dd, y+h)
    if r > u and d > v:
        field = result.warp_b[v-y:d-y, u-x:r-x]
        mag[v-yy:d-yy, u-xx:r-xx] = np.hypot(field[..., 0], field[..., 1])
    stats = dict(accepted=result.accepted, diagnostics=result.diagnostics,
                 min_detJ=result.diagnostics["min_detJ"], folded_pixels=result.diagnostics["folded_pixels"])
    del result
    t = perf_counter()
    candidate = _blend(a, b, ma, mb)[_rect(xyxy, ma.shape)].copy()
    stats["timing_s"] = {"flow": flow_s, "seam_multiband": perf_counter()-t}
    return candidate, mag, stats


def _apap_replay(case, entry, a, b, cfg, frozen, old, old_layers, out):
    # No archived transform, landmarks, blind crop, AI output or GT enters this fit.
    t = perf_counter()
    evidence = estimate_registration(a, b, cfg)
    reg = warp_registration(a, b, evidence, cfg)
    register_s = perf_counter() - t
    del evidence
    old_xy = np.array(frozen["archived_A_translation"])
    new_xy = reg.canvas_transform[:2, 2].astype(int)
    if not np.array_equal(old_xy, np.array(old["canvas_transform"])[:2, 2]):
        raise ValueError("old registration archives disagree on A frame")
    xyxy = np.asarray(entry["crop_xyxy"]) + np.tile(new_xy - old_xy, 2)
    box = _rect(xyxy, reg.mask_a.shape)
    global_a, global_b, global_flow_b, mask = old_layers
    if not np.array_equal(global_a, reg.canvas_a[box]):
        raise ValueError("old/new cropped A observations are not byte-identical")
    common = mask & reg.overlap_mask[box]
    def measure(aa, bb):
        return overlap_alignment_metrics(aa, bb, common)
    apap_b = reg.canvas_b[box].copy()
    methods = {"global_h": measure(global_a, global_b), "global_h_flow": measure(global_a, global_flow_b),
               "apap": measure(reg.canvas_a[box], apap_b)}
    without = _blend(reg.canvas_a, reg.canvas_b, reg.mask_a, reg.mask_b)[box].copy()
    write_image(out/"ablations"/(case+"_"+cfg["method"]+"_apap_only.png"), without)
    candidate, mag, info = _apply_flow(reg.canvas_a, reg.canvas_b, reg.mask_a, reg.mask_b, reg.overlap_mask, xyxy)
    methods["local_flow"] = measure(reg.canvas_a[box], reg.canvas_b[box])
    if case.startswith("ges-"):
        frames = {"anchor_a": global_a, "global_h": global_b, "global_h_flow": global_flow_b,
                  "apap": apap_b, "local_flow": reg.canvas_b[box]}
        info["platform_lip"] = _platform_lip(frames, common, xyxy[:2]-new_xy)
    info["timing_s"]["registration_apap"] = register_s
    info.update(methods=methods, elapsed_s=sum(info["timing_s"].values()), matcher=cfg["method"],
                archive_A_translation=old_xy.tolist(), new_A_translation=new_xy.tolist(), new_crop_xyxy=xyxy.tolist(),
                apap_mode=reg.metrics["warp_mode_applied"], apap_folded_cells=reg.metrics["folded_cells"],
                new_crop_valid_union_pixels=int(np.count_nonzero(reg.mask_a[box]|reg.mask_b[box])),
                crop_imputed_pixels=0, apap_meta=reg.metrics, homography_b_to_a=reg.homography_b_to_a.tolist(),
                archived_H_reproduced=bool(np.allclose(reg.homography_b_to_a, old["homography_b_to_a"], rtol=1e-7, atol=1e-5)),
                apap_only_vs_flow_render_changed_pixels=int(np.any(without != candidate, axis=2).sum()))
    return candidate, mag, info


def run_real(entry: dict, root: Path, out: Path):
    """Hard/identical matcher rule on both real cases. No best-of selection."""
    case = entry["case"]
    frozen = next(row for row in _load(root/"outputs/order8-mega-benchmark-20261128/fixtures/manifest.json")["cases"]
                  if row["id"] == case)
    archive = _load(root/"outputs/order5a-apap-20261128/summary.json")
    old = next(row for row in archive["details"] if row["case_id"] == case)
    a, b, sources = _sources(root, case, frozen)
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    cfg = {**load_config()["registration"], "warp_mode": "apap"}
    info = {"sources": sources, "crop_xyxy": entry["crop_xyxy"],
            "method_note": "Primary uses historical CPU LoFTR@640 then APAP + flow. The SIFT sensitivity run uses both cases, never the better matcher per case. Both estimate from original A/B. Old H is evaluated independently from frozen Order5A geometry, checked against blind pixels.",
            "ncc_and_residual_support": "For each matcher: same old/new acquisition-mask intersection in exact blind crop; 3px metric erosion. Source-layer metrics, not scores on the merged AI image.",
            "old_gpt_metrics": None, "old_gpt_note": "Single archived RGB crop, no post-GPT source layers or independent truth; structural NCC/gradient residual not defined."}
    weights = root/".work/order27-public/loftr_outdoor.ckpt"
    if not weights.is_file():
        raise FileNotFoundError("Provision pinned LoFTR weights first: python -m scripts.order27_real_pairs --fetch-public")
    weight_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    if weight_hash != archive["environment"]["weights_sha256"]:
        raise ValueError("LoFTR weights differ from Order 5A")
    import torch
    torch.set_num_threads(4)
    info["weights_sha256"] = weight_hash
    layers = _archived_roi(root, entry, a, b, old, info, out)
    for method in ("sift", "loftr"):
        config = {**cfg, "method": method, "loftr_device": "cpu", "loftr_max_size": 640,
                  "loftr_weights": str(weights)}
        im, mag, stats = _apap_replay(case, entry, a, b, config, frozen, old, layers, out)
        if method == "sift":
            write_image(out/"ablations"/(case+"_sift_apap_flow.png"), im)
            info["sift_sensitivity"] = stats
        else:
            if not stats["archived_H_reproduced"]:
                raise ValueError("same-matcher comparison failed: historical global H not reproduced")
            info.update(stats)
    return im, mag, info


def fetch_public(root: Path):
    """Explicitly provision pinned original photos and historic weights; inference never fetches."""
    import tarfile
    from urllib.request import urlopen

    frozen = _load(root/"outputs/order8-mega-benchmark-20261128/fixtures/manifest.json")["cases"]
    cache = root/".work/order27-public"
    cache.mkdir(exist_ok=True, parents=True)
    for case in ("ges-ges-18-railstation-1-3afa9293", "openpano-example-data-cmu0-ca577bf1"):
        record = next(row for row in frozen if row["id"] == case)
        try:
            _sources(root, case, record)
            continue
        except FileNotFoundError:
            pass

        if case.startswith("ges-"):
            index = _load(root/"data/research-cases.json")["cases"]
            for item in next(row for row in index if row["id"] == case.replace("-", "_"))["files"]:
                with urlopen(item["url"], timeout=120) as response:
                    data = response.read(16_000_001)
                if hashlib.sha256(data).hexdigest() != item["sha256"]:
                    raise ValueError("upstream station source checksum mismatch")
                (cache/Path(item["local_source"]).name).write_bytes(data)
        else:
            url = "https://github.com/ppwwyyxx/OpenPano/releases/download/0.1/example-data.tgz"
            wanted = {f"example-data/CMU0/medium{i:02d}.JPG" for i in (0, 1)}
            # Stream two *named* members, no archive paths extracted and no
            # persistent copies of 144 unrelated photos. Verify against the
            # independently recorded PNG hashes before making files available.
            items = {}
            with urlopen(url, timeout=180) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
                for member in tar:
                    if member.name not in wanted:
                        continue
                    if not member.isfile() or not 0 < member.size <= 8_000_000:
                        raise ValueError("unexpected CMU image member")
                    items[member.name] = tar.extractfile(member).read()
                    if set(items) == wanted:
                        break
            if set(items) != wanted:
                raise ValueError("pinned CMU0 photographs missing")
            for side, member in zip("ab", sorted(wanted)):
                photo = cv2.imdecode(np.frombuffer(items[member], np.uint8), cv2.IMREAD_COLOR)
                if photo is None or hashlib.sha256(cv2.imencode(".png", photo)[1]).hexdigest() != (
                        record["source_sha256"][f"outputs/midterm-survey/{case}/input_{side}.png"]):
                    raise ValueError("upstream CMU pixels differ from original benchmark")
                (cache/Path(member).name.lower()).write_bytes(items[member])
        _sources(root, case, record)

    expected = _load(root/"outputs/order5a-apap-20261128/summary.json")["environment"]["weights_sha256"]
    target = cache/"loftr_outdoor.ckpt"
    if not target.exists():
        url = ("https://huggingface.co/kornia/loftr/resolve/"
               "0fb3b456cf176746709c38fa9cf80695a1c82dac/loftr_outdoor.ckpt")
        with urlopen(url, timeout=180) as response:
            weights = response.read(50_000_001)
        if hashlib.sha256(weights).hexdigest() != expected:
            raise ValueError("downloaded model differs from historic Order5A weights")
        target.write_bytes(weights)
    elif hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError("invalid cached LoFTR weights")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-public", action="store_true", required=True,
                        help="Fetch four verified original JPEGs and pinned CPU LoFTR weights to the worktree cache.")
    parser.parse_args()
    fetch_public(Path(__file__).resolve().parents[1])
