"""Offline geometry adapter for the Order 8 renders. Never opens truth/score images.

This runs before, and in a different process from, the detector. Provision only
native camera observations (NOT texture originals), warp validity, and canvas
provenance. A stored patch and its inputs must reproduce the frozen Optimal
Seam pixels. No align-by-best-score or speculative resizing is allowed.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

from xiyuan_mvp.cloud_seam_repair import Square
from xiyuan_mvp.multiband import multiband_blend
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.registration import _build_canvas, warp_registration


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def photo(path, gray=False, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        check(hashlib.sha256(raw).hexdigest() == expected, f"observation digest mismatch: {path}")
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    check(im is not None, f"invalid PNG: {path}")
    return im


def rendered(a, b, ma, mb):
    owner, _, _ = optimal_seam(a, b, ma, mb)
    return multiband_blend(a, b, ma, mb, owner)


def translated_pair(a, b, shape):
    # Geometry contract of the historical side-by-side acquisition: native A
    # starts at the left edge, native B ends at the right edge, same row grid.
    h, w = shape[:2]
    check(a.shape[0] == b.shape[0] == h and a.shape[1] < w and b.shape[1] < w
          and a.shape[1] + b.shape[1] > w, "invalid translated observation layout")
    x = w - b.shape[1]
    ca, cb = (np.zeros(shape, np.uint8) for _ in range(2))
    ma, mb = (np.zeros((h, w), np.uint8) for _ in range(2))
    ca[:, :a.shape[1]], cb[:, x:] = a, b
    ma[:, :a.shape[1]], mb[:, x:] = 255, 255
    return (ca, cb, ma, mb), {"a_xy": [0, 0], "b_xy": [x, 0]}


def perspective_pair(a, b, h, shape):
    # Rebuild canvas entirely from *observation* bounds; no reference transform.
    t, wh = _build_canvas(a, b, h)
    check(wh == shape[:2][::-1], "frozen homography does not reproduce canvas")
    def warp(im, matrix):
        mask = np.full(im.shape[:2], 255, np.uint8)
        return cv2.warpPerspective(im, matrix, wh), np.uint8(cv2.warpPerspective(mask, matrix, wh) > 127)*255
    ca, ma = warp(a, t)
    cb, mb = warp(b, t @ h)
    return (ca, cb, ma, mb), {"b_to_a": h.tolist(), "a_to_canvas": t.tolist()}


def prepare(repo, source, bundles, receipt_file):
    """Select an acquisition adapter by recorded layout, never by case ID/group.

    A manifest is used here only to recover input hashes and geometric provenance.
    It is not a detector input. Every adapter emits the same four array roles.
    """
    repo, source, bundles = map(Path, (repo, source, bundles))
    cv2.setNumThreads(1)
    bundles.mkdir(parents=True, exist_ok=True)
    fix = source / "fixtures"
    current = read_json(fix/"manifest.json")["cases"]
    oldmanifest = repo/"outputs/order3-full-eval-20261128/fixtures/manifest.json"
    old = {r["id"]: r for r in read_json(oldmanifest)["cases"]}
    old_hash = sha(oldmanifest)
    apap_lib = fingerprint = None
    geometry = {}
    for r in current:
        cid = r["id"]
        check(Path(cid).name == cid, "unexpected observation key")
        basekey = f"inputs/{cid}/base.png"
        base = photo(fix/basekey, expected=r["sha256"][basekey])
        observed = (fix/"observations"/cid, repo/"outputs/final-benchmark-20261127/textured"/cid,
                    repo/"data/neural-validation/cases"/cid)
        origins = {}
        if "repair_source_window" in r:
            mid = repo/"outputs/midterm-survey"/cid
            box = r["repair_source_window"]
            native = r["native_A_window_xywh"]
            if "order2_window" in r:
                rec = read_json(mid/"run.json")
                ims = []
                for name in ("02_warped_a", "03_warped_b", "mask_a", "mask_b"):
                    p = mid/(name+".png")
                    att = rec["artifacts"][name]
                    check(att["file"] == p.name, "unexpected source artifact name")
                    ims.append(photo(p, name.startswith("mask"), att["sha256"]))
                    origins[str(p.relative_to(repo).as_posix())] = att["sha256"]
                ca, cb, ma, mb = ims
                tr = np.asarray(rec["canvas_transform"])[:2, 2]
                use = "archived registered canvas"
                orig = rendered(ca, cb, ma, mb)
                other = {"b_to_a": rec["homography_b_to_a"]}
            else:
                check(r["repair_base"] == "Order5A APAP / optimal seam + multiband", "unknown crop renderer")
                if apap_lib is None:
                    spec = importlib.util.spec_from_file_location("order9_old5",
                        repo/"outputs/order5a-apap-20261128/eval_apap_parallax.py")
                    apap_lib = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(apap_lib)
                    # Only local weights; no model downloads or cloud compute.
                    check(apap_lib.WEIGHTS.is_file(), "missing frozen local APAP matcher")
                    fingerprint = apap_lib.environment()
                pair = []
                for name in ("input_a.png", "input_b.png"):
                    p = mid/name
                    relative = p.relative_to(repo).as_posix()
                    pair.append(photo(p, expected=r["source_sha256"][relative]))
                    origins[relative] = r["source_sha256"][relative]
                cfg = apap_lib.parameters()["registration"]
                ev, _ = apap_lib.estimate(cid, *pair, cfg, fingerprint, reuse=True)
                reg = warp_registration(*pair, ev, cfg)
                check(reg.metrics["warp_mode_applied"] == "apap", "wrong camera warp")
                ca, cb, ma, mb = reg.canvas_a, reg.canvas_b, reg.mask_a, reg.mask_b
                tr = reg.canvas_transform[:2, 2]
                orig = rendered(ca, cb, ma, mb)
                use = "registered APAP canvas"
                other = {"b_to_a": ev.homography_b_to_a.tolist(), "matcher": fingerprint["weights_sha256"]}
            x, y, right, bottom = box["xyxy"]
            sw = Square(x, y, box["side"], ca.shape[1], ca.shape[0])
            check(sw.describe() == box and tuple(native[:2] + tr) == (x,y)
                  and (right-x,bottom-y) == tuple(native[2:]), "source square geometry drift")
            expected_base = sw.cut(orig, reflect=True)
            # Padded display pixels are NOT observations or editable context.
            ims = [sw.cut(im) for im in (ca, cb, ma, mb)]
            info = dict(kind=use, native_A_window=native, canvas_window=box, a_translation=tr.tolist(), **other)
            del ca, cb, ma, mb, orig
        else:
            d = next((d for d in observed if (d/"a.png").is_file() and (d/"b.png").is_file()), None)
            check(d is not None, f"missing native observations: {cid}")
            if r["source_sha256"].get("order3_fixture_manifest"):
                check(old_hash == r["source_sha256"]["order3_fixture_manifest"], "historical geometry manifest drift")
            pair = []
            for role in ("a", "b"):
                p = d/(role+".png")
                h = sha(p)
                # Original acquisition digests if provided by sealed input manifests.
                h0 = r["sha256"].get(f"observations/{cid}/{role}.png", r["source_sha256"].get(p.name))
                if h0:
                    check(h0 == h, f"source PNG changed: {p}")
                pair.append(photo(p))
                origins[p.relative_to(repo).as_posix()] = h
            h = old.get(cid, {}).get("registration", {}).get("b_to_a")
            if h is not None:
                h = np.asarray(h, dtype=np.float64)
                ims, info = perspective_pair(*pair, h, base.shape)
                info["kind"] = "homography of observations"
            else:
                ims, info = translated_pair(*pair, base.shape)
                info["kind"] = "translated camera crops"
            expected_base = rendered(*ims)
        check(np.array_equal(expected_base, base), f"{cid}: candidate observation geometry does not reproduce base pixels")
        ca, cb, ma, mb = ims
        check(all(x.shape[:2] == base.shape[:2] for x in ims) and (ma & mb).any(), "invalid overlap")
        archive = bundles/(cid+".npz")
        np.savez_compressed(archive, warped_a=ca, warped_b=cb, overlap=ma & mb, valid=ma | mb)
        geometry[cid] = dict(**info, raw_sha256=origins, bundle_sha256=sha(archive),
                             base_sha256=r["sha256"][basekey], base_reproduction="pixel_exact")
        print(f"verified {cid}: {info['kind']}", flush=True)
    receipt = {"protocol": "Sensor observations only. Reproduced registered-and-cropped native base; masks exclude padding.",
               "cases": geometry}
    receipt_file.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf8")
