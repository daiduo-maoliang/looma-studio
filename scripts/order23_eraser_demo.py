"""Order 23 B: fixed, manually traced *existing* objects, not synthetic occlusions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np

from xiyuan_mvp.cloud_seam_repair import boundary_jump
from xiyuan_mvp.smart_eraser import _cloud_feather, erase_object_in_panorama

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "outputs/order23-postprocess-upright-20261128"
CASES = [
    dict(id="wanda_pedestrian", target="Pedestrian in yellow", source=(
        "outputs/order7-multi-pano-20261128/figures/wanda.png"),
        # Interior pixels of the real optimal-cut panorama, NOT chart or synthetic pixels.
        crop=[655, 1778, 1075, 2108], polygon=[
            (171,90), (181,91), (184,103), (190,108), (191,125), (187,141),
            (187,155), (184,167), (187,174), (182,178), (175,176), (172,170),
            (170,157), (169,141), (163,137), (167,124), (163,120), (158,124),
            (156,120), (162,112), (168,106), (173,104)],
        hint="Remove the pedestrian in yellow on the lower mall floor, leaving only the wall, tiled floor and glass railing."),
    dict(id="rail_cabinet", target="Trackside cabinet and shadow", source=(
        "outputs/order1-seam-cut-20261127/cases/rew-apap-railtracks-76259972/08_optimal_multiband.png"),
        crop=[1950, 1050, 2526, 1562], polygon=[
            (322,207), (375,207), (399,229), (422,345), (409,354),
            (363,351), (351,368), (329,377), (213,379), (202,349),
            (225,341), (346,333), (328,233)],
        hint="Remove the entire green utility cabinet and its narrow shadow cast to the left. Preserve the railway, existing vegetation and other background shadows."),
]


def _read(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("Invalid benchmark photograph.")
    return im


def _write(path, image):
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise ValueError("Failed to encode result.")
    path.write_bytes(encoded.tobytes())


def _save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def _digest(im):
    return hashlib.sha256(im.tobytes()).hexdigest()


def _safe_failure(exc):
    # Never store raw transport exceptions, endpoints, headers, payload or profiles.
    msg = str(exc)
    m = re.search(r"HTTP (\d{3})\b", msg)
    if m:
        return ("preflight " if "preflight" in msg else "") + "HTTP " + m[1]
    if "preflight" in msg or "传输失败" in msg:
        types = ("SSLError", "ConnectTimeout", "ReadTimeout", "ConnectionError", "Timeout")
        return ("preflight: " if "preflight" in msg else "transport: ") + next(
            (t for t in types if t in msg), "request failed")
    if "凭据" in msg or "服务商配置" in msg:
        return "Local project profile or credential unavailable"
    return f"Edit failed: {type(exc).__name__}"


def _verify(result, original, mask, stats):
    changed = np.any(result != original, axis=2)
    if (np.any(changed & (mask == 0)) or stats["outside_changed_pixels"] != 0
            or stats["editable_changed_pixels"] != np.count_nonzero(changed)
            or stats["boundary_before"] != boundary_jump(original, mask)
            or stats["boundary_after"] != boundary_jump(result, mask)):
        raise ValueError("Mask lock or recorded metric verification failed.")


def _run_case(config, out, cloud):
    name = config["id"]
    sub = out / "eraser" / name
    sub.mkdir(parents=True, exist_ok=True)
    x, y, r, b = config["crop"]
    im = np.ascontiguousarray(_read(ROOT/config["source"])[y:b, x:r])
    mask = np.zeros(im.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array(config["polygon"], np.int32)], 255)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    key = {"original_sha256_bgr": _digest(im), "mask_sha256_u8": _digest(mask)}

    def rel(file):
        return (sub / file).relative_to(out).as_posix()

    x1, y1, w, h = cv2.boundingRect(mask)
    row = dict(id=name, target=config["target"], source=config["source"], source_crop_xyxy=config["crop"],
               roi_xyxy=[x1, y1, x1+w, y1+h], original=rel("original.png"), mask=rel("mask.png"),
               offline=rel("offline.png"), cloud=None, cloud_stats=None, **key)
    _write(out/row["original"], im)
    _write(out/row["mask"], mask)
    offline, stats = erase_object_in_panorama(im, mask)
    _verify(offline, im, mask, stats)
    _write(out/row["offline"], offline)
    row.update(offline_stats=stats, offline_sha256_bgr=_digest(offline))
    receipt = sub / "live.json"
    imgfile = sub / "cloud.png"
    cache = sub / "native_edit.png"
    if cloud == "live":
        tic = perf_counter()
        try:
            # Freeze the native mask-locked multiband result, before the optional
            # inward feather. The public default applies exactly the same last
            # step as the replay below; retuning the edge never spends a new edit.
            edited, cstats = erase_object_in_panorama(im, mask, backend="cloud_gpt26",
                                                      hint=config["hint"], cloud_feather_px=0)
        except (ValueError, RuntimeError, OSError) as exc:
            record = dict(status="failed", reason=_safe_failure(exc), elapsed_s=perf_counter()-tic, **key)
        else:
            _verify(edited, im, mask, cstats)
            sparse = np.zeros_like(edited)
            cv2.copyTo(edited, mask, sparse)
            _write(cache, sparse)
            record = dict(stage="native_multiband_before_inward_feather", status="success",
                          stats=cstats, cloud_sha256_bgr=_digest(edited), **key)
        _save_json(receipt, record)
    if cloud in ("live", "replay") and receipt.is_file():
        record = json.loads(receipt.read_text(encoding="utf8"))
        if any(record[k] != key[k] for k in key):
            raise ValueError("Live receipt is for different image or mask.")
        row["cloud_status"] = record["status"]
        if record["status"] == "success":
            saved = im.copy()
            cv2.copyTo(_read(cache), mask, saved)
            receipt_info = record["stats"]["receipt"]
            if (_digest(saved) != record["cloud_sha256_bgr"] or receipt_info.get("http_status") != 200
                    or receipt_info.get("response_model_matches") is False):
                raise ValueError("Cloud artifact hash, HTTP status or echoed model mismatch.")
            _verify(saved, im, mask, record["stats"])
            tic = perf_counter()
            edited = _cloud_feather(im, mask, saved, width=3)
            stats = dict(record["stats"], cloud_feather_px=3, boundary_after=boundary_jump(edited, mask),
                         editable_changed_pixels=int(np.any(edited[mask!=0]!=im[mask!=0], axis=-1).sum()),
                         outside_changed_pixels=int(np.any(edited[mask==0]!=im[mask==0], axis=-1).sum()))
            stats["inward_feather_and_audit_s"] = perf_counter() - tic
            stats["elapsed_s"] += stats["inward_feather_and_audit_s"]
            stats["time_basis"] = "measured live core + measured local edge finish/audit"
            _verify(edited, im, mask, stats)
            _write(imgfile, edited)
            row.update(cloud=rel("cloud.png"), cloud_stats=stats, cloud_sha256_bgr=_digest(edited))
        else:
            row.update(cloud_error=record["reason"], cloud_attempt_elapsed_s=record["elapsed_s"])
        row["cloud_receipt"] = rel("live.json")
    else:
        row["cloud_status"] = "disabled" if cloud == "off" else "no_live_receipt"
    return row


def run_eraser_demo(out_dir=DEFAULT, *, cloud="replay"):
    """'live' = at most two single-ROI edits, 'replay' = verified live evidence, no network."""
    if cloud not in ("off", "live", "replay"):
        raise ValueError("Expected live, replay or off.")
    out = Path(out_dir)
    if cloud == "live":
        if any((out / "eraser" / c["id"] / "live.json").exists() for c in CASES):
            raise ValueError("Existing live evidence: use replay, or a fresh output directory for new edits.")
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(lambda c: _run_case(c, out, cloud), CASES))
    else:
        rows = [_run_case(c, out, cloud) for c in CASES]
    report = dict(cloud_mode=cloud, mask_policy="Only the native binary silhouette is writable.",
                  quality_limit="No clean ground truth; low boundary steps do not prove semantic removal.",
                  cases=rows)
    _save_json(out/"eraser/summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT)
    p.add_argument("--cloud", choices=("off", "replay", "live"), default="replay")
    args = p.parse_args()
    run_eraser_demo(args.out_dir, cloud=args.cloud)
