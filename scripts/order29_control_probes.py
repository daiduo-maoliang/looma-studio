"""Supplemental procedural controls with known native B -> A geometry.

Not members of the ten photographic comparisons. The displacement families
mirror geometry regression tests, with a separate fixed seed. Neither labels
nor landmarks are arguments to either production path. No downloads required.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from xiyuan_mvp.errors import RegistrationError
from xiyuan_mvp.lens_geometry import distort_points_radial, undistort_points_radial
from xiyuan_mvp.pipeline import StitchPipeline
from xiyuan_mvp.run_io import write_json
from xiyuan_mvp.smart_auto_pro import diagnose_and_stitch_auto_pro

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/order29-smart-auto-pro-20261129/control_probes.json"
SEED = 291731
H, W, LEFT = 280, 370, 109
CASES = ("smooth_depth", "two_plane", "one_camera_blurred")


def texture():
    rng = np.random.default_rng(SEED)
    w = W + LEFT
    p = np.full((H, w), 128.)
    for period, sigma in ((17, 32.), (6, 45.), (2, 20.)):
        p += cv2.resize(rng.normal(0, sigma, (H//period, w//period)), (w, H),
                        interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(p.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def offset(case, x, y):
    if case == "smooth_depth":
        return 8*np.sin(y/31)*np.cos(x/61), 4*np.sin(x/61)
    if case == "two_plane":
        return 21.*(y > .65*H), np.zeros_like(x)
    return np.zeros_like(x), np.zeros_like(x)


def views(scene, case):
    a, b = scene[:, :W].copy(), scene[:, LEFT:].copy()
    y, x = np.indices(b.shape[:2], np.float32)
    dx, dy = offset(case, x, y)
    b = cv2.remap(b, (x+dx).astype("f"), (y+dy).astype("f"), cv2.INTER_LINEAR)
    if case == "one_camera_blurred":
        b = cv2.GaussianBlur(b, (9, 9), 1.65)
    return a, b


def landmarks(case):
    # Fixed lattice before estimation. At a depth jump, report each side.
    x, y = np.meshgrid(np.arange(12.5, W-12, 13.), np.arange(12.5, H-12, 13.))
    dx, dy = offset(case, x, y)
    tx, ty = x+dx+LEFT, y+dy
    ok = (tx >= 4) & (tx <= W-5) & (ty >= 4) & (ty <= H-5)
    if case == "two_plane":
        ok &= abs(y-.65*H) >= 8
    return np.column_stack((x[ok], y[ok])), np.column_stack((tx[ok], ty[ok]))


def projection_errors(reg, probes, truth, case):
    lens = reg.metrics.get("radial_distortion", {})
    b = probes
    if lens.get("accepted"):
        b = undistort_points_radial(b, reg.image_b.shape, lens["k1_b"], lens["k2_b"])
    global_xy = cv2.perspectiveTransform(b[:, None], reg.homography_b_to_a)[:, 0]
    local_xy = reg.apap_model.project_b_to_a(b) if reg.apap_model is not None else global_xy

    def measure(pred):
        if lens.get("accepted"):
            pred = distort_points_radial(pred, reg.image_a.shape, lens["k1"], lens["k2"])
        e2 = np.sum((pred-truth)**2, axis=1)
        d = {"rmse_px": float(np.sqrt(e2.mean())), "p90_px": float(np.percentile(np.sqrt(e2), 90))}
        if case == "two_plane":
            bottom = probes[:, 1] > .65*H
            d.update(upper_rmse_px=float(np.sqrt(e2[~bottom].mean())),
                     lower_rmse_px=float(np.sqrt(e2[bottom].mean())))
        return d
    return {"own_global_H": measure(global_xy), "rendered_warp": measure(local_xy)}


def run():
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    hashes = {p.name: hashlib.sha256(p.read_text("utf-8").encode()).hexdigest()
              for p in (Path(__file__), *(ROOT/"xiyuan_mvp"/name for name in (
                  "auto_pro_geometry.py", "auto_pro_appearance.py", "smart_auto_pro.py")))}
    report = {"protocol": "Supplement only, excluded from ten-case P/R. Procedural regression "
              "controls, not independent photographs or novel/held-out deformation families. "
              "Same predetermined 13 px lattice restricted to known overlap for each arm. "
              "Euclidean B-to-A native pixel error, not fit-inlier residual. own_global_H uses "
              "that arm's global homography without local mesh displacement. No cases dropped on "
              "failure. No runtime speed comparison.", "seed": SEED, "opencv": cv2.__version__,
              "numpy": np.__version__, "source_sha256_lf": hashes, "cases": []}
    scene = texture()
    for case in CASES:
        a, b = views(scene, case)
        probes, target = landmarks(case)
        row = {"case": case, "count": len(probes),
               "input_bgr_sha256": [hashlib.sha256(v.tobytes()).hexdigest() for v in (a, b)]}
        for name in ("baseline", "smart_auto_pro"):
            cv2.setRNGSeed(SEED)
            try:
                if name == "baseline":
                    result = StitchPipeline().run(a, b)
                    modules = []
                else:
                    pro = diagnose_and_stitch_auto_pro(a, b)
                    result, modules = pro.stitch_result, pro.plan.enabled_modules
            except RegistrationError as e:
                row[name] = {"registered": False, "reason": str(e)}
                continue
            reg = result.registration
            row[name] = {"registered": True, "warp_mode": reg.metrics["warp_mode_applied"],
                         "enabled_modules": modules, **projection_errors(reg, probes, target, case)}
            if case == "one_camera_blurred" and not reg.metrics.get("radial_distortion", {}).get("accepted"):
                # Known B-exclusive world rectangle against original, unblurred texture.
                x, y = np.rint(reg.canvas_transform[:2, 2]).astype(int)
                roi = np.s_[y+16:y+H-16, x+W+12:x+W+LEFT-12]
                ref = scene[16:H-16, W+12:W+LEFT-12]
                if np.all(reg.mask_b[roi]) and not np.any(reg.mask_a[roi]):
                    row[name]["blur_B_exclusive_mae_dn"] = float(cv2.absdiff(result.final_image[roi], ref).mean())
        report["cases"].append(row)
    write_json(OUT, report)


if __name__ == "__main__":
    run()
