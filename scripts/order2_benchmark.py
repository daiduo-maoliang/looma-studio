"""Freeze/verify the four registered, controlled texture pairs used by Orders 2 & 3.

The source raster is decoded once, then cropped without resampling. Only this
offline builder/evaluator opens truth. The model input contract is a whitelist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xiyuan_mvp.blending import feather_blend, poisson_blend
from xiyuan_mvp.multiband import multiband_blend
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.types import RegistrationResult

OUT = ROOT / "outputs/final-benchmark-20261127/textured"
SOURCE_DIR = ROOT / "data/neural-validation/sources"
CASES = ("brick_wall_003", "brick_wall_005", "dark_wooden_planks", "fine_grained_wood")
MODEL_INPUTS = ("base_optimal_seam.png", "seam_hard.png", "seam_soft.png")
SCORE_PROTOCOL = {
    "mask": "evaluation-only/score_mask.png; score all nonzero samples",
    "mae": "mean absolute uint8 sRGB channel difference; scale 0-255",
    "ssim": "mean over masked centers and channels of full-frame local SSIM, gaussian 11x11 sigma=1.5, population covariance, data_range=255, reflected image edges",
}


def score(image, reference, mask):
    if not (image.shape == reference.shape and image.shape[:2] == mask.shape and
            image.ndim == 3 and image.shape[2] == 3 and
            image.dtype == reference.dtype == np.uint8 and mask.any()):
        raise ValueError("expected equal uint8 color images and nonempty HW score mask")
    keep = mask != 0
    _, local = structural_similarity(image, reference, data_range=255, gaussian_weights=True,
                                     sigma=1.5, use_sample_covariance=False, channel_axis=-1, full=True)
    return {"mae": float(np.abs(image[keep].astype(np.int16) - reference[keep]).mean()),
            "ssim": float(local[keep].mean())}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png(path, pixels):
    ok, buf = cv2.imencode(".png", pixels)
    if not ok:
        raise IOError(f"failed PNG encode: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


def obs(ref, sign, phase):
    """Symmetric parallax/rolling displacement + local camera shake and exposure.

    Both cameras have nonzero, opposite residual displacements throughout the
    overlap, not a single corrupted donor superimposed on a perfect target.
    """
    h, w = ref.shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)
    r = np.abs(x - w//2)
    # Plateau narrower than overlap; smooth transition to undistorted context.
    env = np.cos(np.clip((r - 12)/82, 0, 1) * np.pi/2)**2
    dx = sign * env * (10 + 3.8*np.sin(y/56 + phase))
    dy = sign * env * (17 + 4.8*np.cos(y/79 + phase))
    warped = cv2.remap(ref, x+dx, y+dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    # Short directional motion PSFs; distinct axes mimic different capture
    # motions. No blur or other handicap is applied to any *baseline*.
    kernel = np.zeros((11, 11), np.float32)
    if sign == 1:
        cv2.line(kernel, (1, 3), (9, 7), 1., 1)
    else:
        cv2.line(kernel, (2, 9), (8, 1), 1., 1)
    kernel /= kernel.sum()
    blur = cv2.filter2D(warped, cv2.CV_32F, kernel)
    strength = (.85 * env ** 2)[..., None]
    pixels = warped * (1-strength) + blur * strength
    # Near optical seam only, so invariant outer context is an exposure anchor.
    gain = 1 + sign * (.115 + .017*np.sin(y/86+phase))*env
    return np.clip(np.rint(pixels*gain[..., None] + sign*3.5*env[..., None]), 0, 255).astype(np.uint8)


def verify(folder):
    case = json.loads((folder / "case.json").read_text(encoding="utf8"))
    for name, digest in case["sha256"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"frozen hash mismatch: {folder.name}/{name}")
    return case


def hard_seam_fixture(truth, phase, observe=obs):
    """Shared native hard-seam recipe. No fusion method receives truth."""
    h, w = truth.shape[:2]
    xl, xr = w//2-24, w//2+24
    a, b = observe(truth, 1, phase)[:, :xr].copy(), observe(truth, -1, phase)[:, xl:].copy()
    ca, cb = np.zeros_like(truth), np.zeros_like(truth)
    ca[:, :xr], cb[:, xl:] = a, b
    ma, mb = np.zeros((h,w), np.uint8), np.zeros((h,w), np.uint8)
    ma[:, :xr], mb[:, xl:] = 255, 255
    reg = RegistrationResult(a, b, ca, cb, ma, mb, ma & mb, np.array([[1.,0,xl],[0,1.,0],[0,0,1.]]),
                             np.eye(3), np.empty((0,0), np.uint8))
    baselines, timings = {}, {}
    for name, fn in (("feather", feather_blend), ("poisson", poisson_blend)):
        start = perf_counter()
        baselines[name] = fn(reg)
        timings[name] = perf_counter() - start
    start = perf_counter()
    own, _, center = optimal_seam(ca, cb, ma, mb)
    baselines["optimal_seam"] = multiband_blend(ca, cb, ma, mb, own)
    timings["optimal_seam"] = perf_counter() - start
    assert np.all(np.any(center, axis=1))
    # Euclidean band around the actual native graph-cut polyline, not a guessed
    # vertical center. Binary support and 10px inward feather are frozen once.
    dt = cv2.distanceTransform((~center).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    hard = (dt <= 27).astype(np.uint8)*255
    inside = cv2.distanceTransform(hard, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    u = np.clip(inside / 10, 0, 1)
    soft = np.rint(255 * u*u*(3-2*u)).astype(np.uint8)
    files = {"a.png": a, "b.png": b, "seam_hard.png": hard, "seam_soft.png": soft,
             "evaluation-only/reference.png": truth, "evaluation-only/score_mask.png": hard}
    for name, im in baselines.items():
        files[f"base_{name}.png"] = im
    return files, timings


def freeze(cid):
    root = OUT / cid
    if (root / "case.json").exists():
        return verify(root)
    src = SOURCE_DIR / (cid + ".jpg")
    im = cv2.imdecode(np.frombuffer(src.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    n = CASES.index(cid)
    if cid == "fine_grained_wood":  # run grain across, not along, the joint
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    h, w = 576, 832
    sx, sy = (im.shape[1]-w)//2, (im.shape[0]-h)//2
    truth = im[sy:sy+h, sx:sx+w].copy()
    phase = n*.63
    files, timings = hard_seam_fixture(truth, phase)
    hard = files["seam_hard.png"]
    baselines = {k: files[f"base_{k}.png"] for k in timings}
    xl, xr = w//2-24, w//2+24
    for name, image in files.items():
        png(root / name, image)
    metrics = {k: dict(score(v, truth, hard), elapsed_s=timings[k]) for k,v in baselines.items()}
    row = {
        "id": cid, "version": 1, "source": {"file": src.relative_to(ROOT).as_posix(), "sha256": sha(src),
        "license": "CC0-1.0", "page": f"https://polyhaven.com/a/{cid}",
        "rotate_clockwise_90_before_crop": cid=="fine_grained_wood", "crop_xywh": [sx, sy, w, h]},
        "recipe": {"phase_rad": phase, "local_parallax": "opposed smooth +/- (10+3.8*sin,17+4.8*cos)px",
                   "imaging": "opposed local exposure; two short directional motion PSFs; see generator",
                   "width_nominal_hard_px": 56, "soft_feather_inward_px": 10},
        "geometry": {"canvas_wh":[w,h], "a_xywh":[0,0,xr,h], "b_xywh":[xl,0,w-xl,h],
                     "overlap_x_half_open":[xl,xr]},
        "inputs_allowed_for_inference": list(MODEL_INPUTS), "score_protocol": SCORE_PROTOCOL,
        "baseline_metrics": metrics, "score_pixels": int((hard!=0).sum()),
        "sha256": {name: sha(root / name) for name in files},
    }
    (root / "case.json").write_text(json.dumps(row, indent=2)+"\n", encoding="utf8")
    return verify(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--inference-zip", action="store_true", help="export exactly the twelve frozen PNGs; no evaluation-only paths")
    args = parser.parse_args()
    if args.inference_zip and args.case:
        parser.error("inference export must contain all four cases")
    cv2.setNumThreads(1)
    for cid in ([args.case] if args.case else CASES):
        row = verify(OUT/cid) if args.verify else freeze(cid)
        print(cid, json.dumps(row["baseline_metrics"]), flush=True)
    if not args.case and not args.verify:
        manifests = {f"{cid}/case.json": sha(OUT/cid/"case.json") for cid in CASES}
        manifest = OUT/"manifest.json"
        payload = {"case_manifests_sha256": manifests, "inference_files_per_case": list(MODEL_INPUTS),
                   "evaluation_files_must_not_be_model_inputs": True}
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf8")) != payload:
                raise ValueError("frozen manifest changed")
        else:
            manifest.write_text(json.dumps(payload, indent=2)+"\n", encoding="utf8")
    if args.verify and not args.case:
        manifest = json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
        for name, digest in manifest["case_manifests_sha256"].items():
            if sha(OUT/name) != digest:
                raise ValueError(f"frozen case metadata mismatch: {name}")

    if args.inference_zip:
        import zipfile
        dest = OUT.parent / "textured-inference-only.zip"
        names=[f"{cid}/{n}" for cid in CASES for n in MODEL_INPUTS]
        with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_STORED) as z:
            for name in names:
                z.write(OUT/name, name)
        with zipfile.ZipFile(dest) as z:
            assert z.namelist()==names
            for name in names:
                assert hashlib.sha256(z.read(name)).hexdigest()==sha(OUT/name)


if __name__ == "__main__":
    main()
