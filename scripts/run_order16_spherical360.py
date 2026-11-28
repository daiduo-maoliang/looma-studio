"""Reproduce the Order 16 benchmark (offline; never writes to the source archive).

From a checkout: python scripts/run_order16_spherical360.py [--source-root REPO]
The read-only source checkout needs Order 7 native scenes/*/final.png and the
untracked GES originals under data/gpt-fusion-library/originals/ges/Dataset.
See the source IDs + SHA256 fingerprints in the published JSON receipt.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
import scipy
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.order16_sources import CAPTURES, RINGS, load_real, load_virtual
from xiyuan_mvp.image_io import write_image
from xiyuan_mvp.pano_viewer_export import export_spherical_viewer_html
from xiyuan_mvp.spherical_pano import SphericalPanorama, stitch_spherical_360
from xiyuan_mvp.spherical_pose import pose_metrics
from xiyuan_mvp.spherical_render import render_equirectangular

OUT = ROOT / "outputs/order16-spherical-360-20261128"
METHODS = ("chain_flat", "ba_flat", "ba_circular")
WIDTH = 3072


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def truth_scores(result: SphericalPanorama, meta: dict) -> dict:
    """Evaluate independently of detected features, including held-out dense transfer.

    Generate regular native sensor points in each ground-truth adjacent overlap.
    Use the estimated rotation and focal to transfer them to the neighbour (all
    edges including last->first); equally weight every visible sample. Gauge free.
    """
    truth = np.asarray(meta["camera_to_world_truth"])
    est, fs = result.rotations, result.focals
    f = meta["focal_px"]
    w, h = meta["frame_wh"]
    cx, cy = (w-1)/2., (h-1)/2.
    x, y = np.meshgrid(np.arange(4, w, 11)-cx, np.arange(4, h, 11)-cy)
    rays = np.stack((x.flatten(), y.flatten(), np.full(x.size, f)), axis=-1)
    errors = []
    for i in range(len(est)):
        j = (i+1) % len(est)
        a = rays @ (truth[i].T @ truth[j])
        obs = a[:, :2] * (f/np.where(a[:, 2:] != 0, a[:, 2:], 1.e-9))
        keep = (a[:, 2] > 0) & (np.abs(obs[:, 0]) <= cx) & (np.abs(obs[:, 1]) <= cy)
        b = rays[keep].copy()
        b[:, 2] = fs[i]
        b = b @ (est[i].T @ est[j])
        if np.any(b[:, 2] <= 0):
            raise ValueError("Estimated pose projects held-out visible points behind the sensor")
        errors.extend(np.sum((b[:, :2]*fs[j]/b[:, 2:] - obs[keep])**2, axis=1))
    end = Rotation.from_matrix((truth[0].T@truth[-1]).T @ (est[0].T@est[-1])).magnitude()
    # True world down, transported by each recovered camera gauge into the
    # output chart. Independent of arbitrary world yaw; does not assume a
    # fitted optical-axis plane is an actual gravity measurement.
    down = (est @ truth.transpose(0, 2, 1))[:, :, 1].mean(axis=0)
    tilt = np.rad2deg(np.arctan2(np.hypot(down[0], down[2]), down[1]))
    return {"heldout_transfer_rmse_px": float(np.sqrt(np.mean(errors))),
            "heldout_samples": len(errors), "truth_loop_deg": float(np.rad2deg(end)),
            "truth_loop_px": float(end*f), "gravity_tilt_deg": float(tilt),
            "focal_relative_error_pct": float(100 * np.abs(fs/f-1).mean())}


def assessment(name: str, method: str, result: SphericalPanorama, metrics: dict) -> dict:
    m = result.metrics
    keys = ("reprojection_rmse_px", "loop_error_deg", "loop_error_px", "horizon_roll_deg",
            "camera_roll_rms_deg", "matches", "positive_depth_matches")
    return {"scene": name, "method": method, "frames": len(result.focals),
            **{k: metrics[k] for k in keys},
            "pre_level_tilt_deg": m["pre_level"]["horizon_roll_deg"],
            **{k: m[k] for k in ("boundary_luma_jump", "boundary_gradient_jump", "boundary_valid_rows",
                                 "coverage_fraction", "longitude_coverage_deg", "equator_coverage_deg")},
            "focal_mean_px": float(result.focals.mean()), "e2e_s": m["seconds"]["total"]}


def write_render(folder: Path, method: str, result: SphericalPanorama, final: bool) -> None:
    write_image(folder / f"{method}.png", result.equirectangular)
    if final:
        write_image(folder / "coverage.png", result.coverage_mask.astype(np.uint8)*255)
        write_image(folder / "planet.png", result.tiny_planet)


def relocated_cut(images: list[np.ndarray], result: SphericalPanorama) -> dict:
    """Photometric artifact test without rewarding blurred real gradients.

    Rotate the *coordinate system* by precisely a quarter turn, re-render with
    the same blend and intrinsics, then undo that integer column shift. The
    same physical rays formerly at the cut are now in the chart interior.
    Compare only observed pixels of the original meridian strip.
    """
    original = result.equirectangular
    w = original.shape[1]
    shift = w//4
    assert w % 4 == 0
    yaw = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    moved, valid = render_equirectangular(
        images, yaw @ result.rotations, result.focals, width=w,
        blend=result.metrics["blend"], return_mask=True)
    half_strip = 16
    cols = np.r_[np.arange(-half_strip, 0), np.arange(half_strip)]
    interior = (cols+shift) % w
    common = valid[:, interior] & result.coverage_mask[:, cols]
    diff = np.abs(original[:, cols].astype(np.int16)-moved[:, interior])
    return {"relocated_cut_mae_dn": float(diff[common].mean()),
            "relocated_cut_pixels": int(common.sum())}


def viewer(name: str, result: SphericalPanorama, path: Path) -> None:
    export_spherical_viewer_html(result.equirectangular, path, title=f"Xiyuan 360 | {name}",
                                 metadata={"scene": name, "cameras": len(result.focals),
                                           "longitude_coverage_deg": result.metrics["longitude_coverage_deg"],
                                           "raster_coverage_fraction": result.metrics["coverage_fraction"],
                                           "black_regions": "Unobserved; no synthetic fill."})


def run_ring(name: str, source_root: Path) -> tuple[dict, list[dict]]:
    images, meta = load_virtual(source_root, name)
    shapes = [im.shape for im in images]
    shots = {}
    # Select the mid-meridian of the nominal first/last overlap, not the
    # antimeridian behind the first camera. Same gauge in all three methods.
    seam = -180./len(images)
    for method in METHODS:
        cv2.setRNGSeed(16)
        shots[method] = stitch_spherical_360(images, width=WIDTH, planet_size=1100,
                                             bundle_adjust=method != "chain_flat",
                                             seam_longitude_deg=seam,
                                             blend="circular" if method == "ba_circular" else "flat")
        write_render(OUT/name, method, shots[method], method == "ba_circular")
    common = shots["ba_circular"].edges
    if not any(e.i == 0 and e.j == len(images)-1 for e in common):
        raise RuntimeError(f"{name}: the full-ring experiment has no image-supported end-to-start edge")
    np.testing.assert_allclose(shots["ba_circular"].rotations, shots["ba_flat"].rotations, atol=1e-7)
    rows, solutions = [], {}
    for method, res in shots.items():
        row = assessment(name, method, res, pose_metrics(res.rotations, common, shapes, res.focals))
        row.update(truth_scores(res, meta))
        row.update(relocated_cut(images, res))
        rows.append(row)
        solutions[method] = {"cameras": res.cameras, "engine": res.metrics}
    viewer(name, shots["ba_circular"], OUT/name/"viewer.html")
    return {"kind": "virtual pinholes on real photographic texture", **meta, "solutions": solutions}, rows


def run_capture(name: str, source_root: Path) -> tuple[dict, list[dict]]:
    images, meta = load_real(source_root, name)
    cv2.setRNGSeed(16)
    result = stitch_spherical_360(images, width=WIDTH, planet_size=1100)
    write_render(OUT/name, "ba_circular", result, True)
    path = OUT/"viewer_demo.html" if name == "santamaria" else OUT/name/"viewer.html"
    viewer(name, result, path)
    row = assessment(name, "ba_circular", result, result.metrics["after"])
    return {"kind": "real multi-view photographs; coverage measured, not presumed",
            **meta, "solutions": {"ba_circular": {"engine": result.metrics, "cameras": result.cameras}}}, [row]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, help="read-only checkout containing original photos")
    args = p.parse_args()
    archive = args.source_root
    if archive is None:
        archive = ROOT
        if not (ROOT/"data/gpt-fusion-library/originals").is_dir() and ROOT.parent.name == ".work":
            archive = ROOT.parents[1]
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    OUT.mkdir(exist_ok=True, parents=True)
    scenes, rows = {}, []
    for name in [*RINGS, *CAPTURES]:
        print(f"Processing {name}", flush=True)
        scenes[name], table = (run_ring if name in RINGS else run_capture)(name, archive)
        rows.extend(table)
    from scripts.order16_figure import overview
    overview(OUT, rows)
    report = {
        "schema": 1, "width_px": WIDTH, "python": platform.python_version(),
        "numpy": np.__version__, "cv2": cv2.__version__, "scipy": scipy.__version__,
        "protocol": {
            "poses": "R: camera to world; camera x right, y down, z forward. Native resolution intrinsics.",
            "A": "Two independent synthetic 360 sweeps on different Order 7 real panoramas; square angular texels, smooth longitude collar (1/16 native width), clamped latitude. No true poses, tracks or intrinsics given to estimator.",
            "chain": "Adjacent-only feature calibration and pairwise SO(3) accumulation; no first/last or chord used for fitting. Same global leveling and seam meridian as BA.",
            "BA": "Verified all-pairs graph including first/last. Flat and circular run independently with identical fitted geometry.",
            "loop_error": "Predicted relative endpoint rotation vs separate endpoint match fit; px = radians times endpoint focal. All methods scored on identical BA correspondences for a scene.",
            "reprojection": "Symmetric native pinhole transfer RMSE (positive-depth observations counted). In-sample. Separate truth_loop and heldout_transfer use generator truth only for evaluation.",
            "horizon": "Sweep-plane inclination vs chart down is a gauge proxy. Gravity tilt is independently evaluated only in A. Individual camera wobble is retained.",
            "boundary": "Direct luma jump (8-bit DN) and local change of horizontal slope (DN/px); common end columns and neighbours valid. Distinct neighbouring texels can have real contrast. Null = unobserved/not measured.",
            "relocated_cut": "Re-render unchanged cameras with chart yaw +90 deg and undo the output shift. Mean absolute BGR difference on identical valid rays within 16 px of either side of original cut. This tests dependence on the arbitrary chart boundary, not edge blur. Evaluation-only, excluded from timing.",
            "coverage": "Raster fraction is not solid angle. Longitude coverage counts columns with any optical support. A closing edge is not proof of a full azimuth sweep.",
            "timing": "Wall clock from supplied BGR arrays to engine outputs including matching, BA if enabled, rendering and planet. Excludes benchmark disk I/O, texture generation and HTML encoding.",
        }, "rows": rows, "scenes": scenes,
    }
    with (OUT/"spherical_360_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    artifacts = [*OUT.rglob("*.png"), *OUT.rglob("*.html"), OUT/"spherical_360_metrics.csv"]
    report["output_sha256"] = {p.relative_to(OUT).as_posix(): digest(p) for p in sorted(artifacts)}
    sources = [*ROOT.glob("xiyuan_mvp/spherical_*.py"), ROOT/"xiyuan_mvp/pano_viewer_export.py",
               ROOT/"xiyuan_mvp/spherical_viewer.html", *ROOT.glob("scripts/order16_*.py"), Path(__file__)]
    report["source_sha256_lf"] = {p.resolve().relative_to(ROOT).as_posix():
                                  hashlib.sha256(p.read_text("utf-8").encode("utf-8")).hexdigest()
                                  for p in sorted(sources)}
    (OUT/"spherical_360_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                            allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
