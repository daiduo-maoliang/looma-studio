"""Rebuild Order 23 evidence. Default: local photos + verified cloud receipts, zero network.

    python -m scripts.run_order23_postprocess
    python -m scripts.run_order23_postprocess --cloud live --out-dir outputs/order23-new-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np
from PIL import __version__ as pillow_version

from scripts.order23_eraser_demo import run_eraser_demo
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.smart_eraser import erase_object_in_panorama
from xiyuan_mvp.upright_geometry import auto_upright_perspective

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs/order23-postprocess-upright-20261128"
COURTYARD = "data/order23/urban_courtyard_3k.jpg"
LANDSCAPE = "data/order23/kloofendal_1536.jpg"


def rectilinear(pano, *, yaw, pitch, roll, hfov, size):
    """Sample one pinhole camera from an actual full sphere; no stretch or filled corners."""
    w, h = size
    cx, cy = (w-1)/2, (h-1)/2
    f = w / (2*np.tan(np.deg2rad(hfov)/2))
    y, x = np.mgrid[:h, :w]
    x, y = (x-cx)/f, (cy-y)/f
    c, s = np.cos(np.deg2rad(roll)), np.sin(np.deg2rad(roll))
    x, y = c*x-s*y, s*x+c*y
    cp, sp = np.cos(np.deg2rad(pitch)), np.sin(np.deg2rad(pitch))
    y, z = cp*y+sp, cp-sp*y
    lon = np.arctan2(x, z) + np.deg2rad(yaw)
    lat = np.arctan2(y, np.hypot(x, z))
    u = (lon/(2*np.pi)+.5)*pano.shape[1]-.5
    v = np.clip((.5-lat/np.pi)*pano.shape[0]-.5, 0, pano.shape[0]-1)
    view = cv2.remap(pano, u.astype('f'), v.astype('f'), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)
    # True vertical VP in homogeneous image pixels, from camera extrinsics alone.
    vp = [f*s*cp+cx*sp, -f*c*cp+cy*sp, sp]
    return view, vp


def camera_vertical_error(vp, size, homography):
    """Calibrated diagnostic independent of LSD, along 3 world verticals across frame."""
    w, h = size
    H = np.asarray(homography)
    points = np.array([[x*(w-1), (h-1)/2, 1.] for x in (.2, .5, .8)])
    lines = np.cross(points @ H.T, H @ vp)
    return float(np.rad2deg(np.arctan2(abs(lines[:, 1]), abs(lines[:, 0]))).mean())


def geometry_benchmark():
    assets = "deliverables/final-showcase/assets/intersection-apap.png"
    rail = ("outputs/order1-seam-cut-20261127/cases/"
            "rew-apap-railtracks-76259972/08_optimal_multiband.png")
    # Fixed field windows: no charts, black panorama perimeter, or result-dependent crops.
    site = read_image(ROOT / rail)[340:1060, 1000:2520].copy()
    brick = read_image(ROOT / assets)
    h, w = brick.shape[:2]
    # Rotate a real building crop; uniform zoom exactly covers all rotated corners.
    degrees = 7.
    c, s = np.cos(np.deg2rad(degrees)), abs(np.sin(np.deg2rad(degrees)))
    zoom = max(c+s*(h-1)/(w-1), c+s*(w-1)/(h-1))
    M = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), degrees, zoom)
    brick = cv2.warpAffine(brick, M, (w, h))
    camera = dict(yaw=-68., pitch=18., roll=6., hfov=85., size=[1040, 680])
    court, vp = rectilinear(read_image(ROOT / COURTYARD), **camera)
    guard_camera = dict(yaw=-65., pitch=2., roll=0., hfov=96., size=[960, 520])
    hill, _ = rectilinear(read_image(ROOT / LANDSCAPE), **guard_camera)
    cases = [
        ("railworks", "Railworks", site, rail, dict(kind="native stitched tilt",
            crop_xyxy=[1000,340,2520,1060])),
        ("intersection", "Brick intersection", brick, assets, dict(kind="controlled extra roll",
            opencv_rotation_deg=degrees, input_to_view=M.tolist())),
        ("courtyard", "Urban courtyard", court, COURTYARD, dict(kind="calibrated upward view", **camera)),
        ("hillside_guard", "Kloofendal hills", hill, LANDSCAPE, dict(kind="no-architecture guard", **guard_camera)),
    ]
    rows, views = [], []
    for ident, title, image, source, preparation in cases:
        result, metrics = auto_upright_perspective(image)
        row = dict(id=ident, title=title, source=source, preparation=preparation,
                   source_sha256=hashlib.sha256((ROOT/source).read_bytes()).hexdigest(),
                   input_bgr_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                   input_wh=list(image.shape[1::-1]), output_wh=list(result.shape[1::-1]), **metrics)
        if ident == "hillside_guard":
            row["byte_identical"] = bool(np.array_equal(image, result))
        if ident == "courtyard":
            row["known_vertical_error_deg"] = {
                "before": camera_vertical_error(vp, camera["size"], np.eye(3)),
                "after": camera_vertical_error(vp, camera["size"], metrics["homography"]),
            }
        rows.append(row)
        views.append((image, result))
    mean = {stage: {key: float(np.mean([r[stage][key] for r in rows[:3]]))
                    for key in ("vertical_mean_deg", "vertical_median_deg", "horizontal_mean_deg")}
            for stage in ("before","after")}
    # At zero pitch, world vertical and world horizon are exactly perpendicular.
    # This extra *same scene* control isolates level-only roll from oblique facade lines.
    level_camera = dict(camera, pitch=0., roll=-8.)
    level_view, level_vp = rectilinear(read_image(ROOT / COURTYARD), **level_camera)
    _, level = auto_upright_perspective(level_view, mode="level_only")
    level.update(camera=level_camera, source=COURTYARD, physical_roll_abs_deg={
        "before": camera_vertical_error(level_vp, camera["size"], np.eye(3)),
        "after": camera_vertical_error(level_vp, camera["size"], level["homography"]),
    })
    return dict(cases=rows, mean_over_three_buildings=mean, level_only_control=level,
                measurement="Fresh weighted LSD consensus at each stage; horizontal family is not "
                            "necessarily the physical horizon in oblique views. The guard is excluded."), views


def main():
    from scripts.order23_color_demo import run_color_demo
    from scripts.order23_overview import build_overview

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cloud", choices=("replay", "off", "live"), default="replay",
                        help="replay never contacts a provider; live sends two targeted edits")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    geom, views = geometry_benchmark()
    edits = run_eraser_demo(out, cloud=args.cloud)
    # Also exercise the actual production operator on the full native stitch, not
    # just a figure detail. No new cloud edit or simulated cloud success here.
    rail = next(c for c in edits["cases"] if c["id"] == "rail_cabinet")
    native = read_image(ROOT / rail["source"])
    mask = np.zeros(native.shape[:2], np.uint8)
    x,y,r,b = rail["source_crop_xyxy"]
    mask[y:b,x:r] = read_image(out / rail["mask"])[...,0]
    cleaned, stats = erase_object_in_panorama(native, mask)
    changed = np.any(native != cleaned, axis=2)
    outside = int(np.count_nonzero(changed & (mask == 0)))
    if outside != 0 or outside != stats["outside_changed_pixels"] or not changed.any():
        raise AssertionError("full native panorama mask-lock check failed")
    edits["additional_full_frame_offline"] = dict(source=rail["source"], size_wh=list(native.shape[1::-1]),
        mask_pixels=int(np.count_nonzero(mask)), outside_pixels=int(np.count_nonzero(mask == 0)),
        verified_outside_changed_pixels=outside, **stats)
    color = run_color_demo(out)
    build_overview(out, geom, views, edits)
    results = dict(schema_version=1, environment=dict(python=platform.python_version(),
                   opencv=cv2.__version__, numpy=np.__version__, pillow=pillow_version),
                   upright=geom, eraser=edits, color_gpano=color,
                   artifacts=["upright_and_eraser_overview.png", "color_presets_gallery.png",
                              "demo_gpano_360.jpg", "eraser/summary.json"])
    target = out / "postprocess_report.json"
    target.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                      encoding="utf-8")
    print(f"Wrote {target.name}; cloud evidence: " + ", ".join(c["cloud_status"] for c in edits["cases"]))


if __name__ == "__main__":
    main()
