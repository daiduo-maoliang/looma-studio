"""Order 22: controlled 2-D captures, reference-only scoring and repeatability.

Run from the repository root with PYTHONPATH set to that root:
    python scripts/run_order22_mosaic2d.py
No downloads, template matching against the reference, grid hints, EXIF or
post-hoc photometric fitting. Geometry and photometry are fixed before fitting.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
import scipy
from skimage.metrics import structural_similarity

from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.mosaic_2d import Mosaic2DResult, stitch_mosaic_2d
from scripts.order22_plate import PlateRow, draw_overview

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/order22-mosaic-2d-20261128"


@dataclass(frozen=True)
class Scene:
    key: str
    label: str
    rows: int
    cols: int
    source: str
    description: str
    seed: int
    crop: tuple[int, int, int, int] | None = None


SCENES = (
    Scene("brick", "Brick masonry", 2, 2, "data/neural-validation/sources/brick_wall_005.jpg",
          "Poly Haven brick_wall_005 diffuse texture, CC0 (data/neural-validation/sources.json).", 2201),
    Scene("rail", "Rail yard", 2, 3,
          "outputs/order1-seam-cut-20261127/cases/rew-apap-railtracks-76259972/08_optimal_multiband.png",
          "Native interior of archived Order 1 railtracks real-photo stitch; "
          "reference is a frozen photographic raster, not a new independent capture.", 2202,
          (250, 445, 2938, 1573)),
    Scene("wood", "Dark timber", 3, 3, "data/neural-validation/sources/dark_wooden_planks.jpg",
          "Poly Haven dark_wooden_planks diffuse texture, CC0 (data/neural-validation/sources.json).", 2203),
)


def project(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Apply a homography to a point array in float64, preserving shape."""
    return cv2.perspectiveTransform(np.ascontiguousarray(xy, dtype=np.float64).reshape(-1, 1, 2),
                                    np.asarray(H, dtype=np.float64)).reshape(xy.shape)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Capture:
    truth: np.ndarray
    tiles: list[np.ndarray]
    tile_to_truth: list[np.ndarray]
    junctions: list[tuple[list[int], np.ndarray]]
    gains: list[float]
    source_wh: list[int]


def capture(s: Scene) -> Capture:
    """Sample each tile directly from the same native raster (no padded pixels)."""
    gt = read_image(ROOT / s.source)
    source_wh = list(gt.shape[1::-1])
    if s.crop:
        x0, y0, x1, y1 = s.crop
        gt = gt[y0:y1, x0:x1].copy()
    h, w = gt.shape[:2]
    margin, overlap = 22, .40
    tw = round((w - 2 * margin) / (1 + (s.cols - 1) * (1 - overlap)))
    th = round((h - 2 * margin) / (1 + (s.rows - 1) * (1 - overlap)))
    xs = np.linspace(margin + (tw-1)/2, w-1-margin-(tw-1)/2, s.cols)
    ys = np.linspace(margin + (th-1)/2, h-1-margin-(th-1)/2, s.rows)
    rng = np.random.default_rng(s.seed)
    gains = np.exp(rng.permutation(np.linspace(-.18, .18, s.rows*s.cols)))
    corners = np.float32([[0, 0], [tw-1, 0], [tw-1, th-1], [0, th-1]])
    tiles, poses = [], []
    for y in ys:
        for x in xs:
            angle = rng.uniform(-1.45, 1.45)
            scale = rng.uniform(.987, 1.013) if s.key == "rail" else 1.
            affine = cv2.getRotationMatrix2D(((tw-1)/2, (th-1)/2), angle, scale)
            quad = corners @ affine[:, :2].T + affine[:, 2]
            quad += [x - (tw-1)/2, y - (th-1)/2]
            if s.key == "brick":
                quad += rng.uniform(-2.8, 2.8, size=(4, 2))
            if (quad.min(axis=0) < 1).any() or (quad.max(axis=0) > [w-2, h-2]).any():
                raise ValueError("Sampling would introduce an artificial padded border")
            H = cv2.getPerspectiveTransform(corners, np.float32(quad))
            tile = cv2.warpPerspective(gt, H, (tw, th),
                                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            tiles.append(np.rint(tile * gains[len(tiles)]).clip(0, 255).astype(np.uint8))
            poses.append(H)
    joints = []
    for r in range(s.rows-1):
        for c in range(s.cols-1):
            i = r*s.cols + c
            joints.append(([i, i+1, i+s.cols, i+s.cols+1],
                           np.array([(xs[c]+xs[c+1])/2, (ys[r]+ys[r+1])/2])))
    return Capture(gt, tiles, poses, joints, gains.tolist(), source_wh)


def poses(result: Mosaic2DResult, order: list[int]) -> dict[int, np.ndarray]:
    """Convert the engine's shuffled input IDs back to benchmark IDs for scoring only."""
    return {order[n["id"]]: np.array(n["transform"]) for n in result.tile_graph["nodes"]}


def placed(cap: Capture, result: Mosaic2DResult, order: list[int]
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    est = poses(result, order)
    anchor = order[result.tile_graph["anchor"]]
    # Single exact gauge change. Never separately align rows, columns or crops.
    H = cap.tile_to_truth[anchor] @ np.linalg.inv(est[anchor])
    wh = cap.truth.shape[1::-1]
    image = cv2.warpPerspective(result.mosaic_bgr, H, wh)
    # Keep only pixels with full bilinear support.
    mask = cv2.warpPerspective(np.uint8(result.valid_mask != 0)*255, H, wh) == 255
    return image, mask, H


def junction(cap: Capture, result: Mosaic2DResult, order: list[int], gauge: np.ndarray
             ) -> list[float]:
    """Ground-truth 3x3 lattice around EACH four-way junction. All six tile pairs."""
    est, out = poses(result, order), []
    offsets = np.array([(x, y) for x in (-8, 0, 8) for y in (-8, 0, 8)])
    for ids, center in cap.junctions:
        pred = []
        for i in ids:
            local = project(np.linalg.inv(cap.tile_to_truth[i]), center + offsets)
            if (local.min(0) < 0).any() or (local.max(0) > np.array(cap.tiles[i].shape[1::-1])-1).any():
                raise ValueError("Junction probes outside four-way overlap")
            pred.append(project(gauge @ est[i], local))
        sq = np.vstack([(a-b)**2 for a, b in combinations(pred, 2)])
        out.append(float(np.sqrt(np.mean(sq.sum(axis=1)))))
    return out


def quality(gt: np.ndarray, im: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Three-channel DN metrics; uniform 7x7-window SSIM on valid centers only."""
    delta = im[valid].astype(np.float64) - gt[valid]
    mse = float(np.mean(delta**2))
    full_window = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    ssim = []
    for c in range(3):
        _, field = structural_similarity(gt[:, :, c], im[:, :, c], data_range=255, full=True)
        ssim.append(field[full_window].mean())
    return {"ssim": float(np.mean(ssim)), "psnr_db": float(10*np.log10(255**2/mse)),
            "mae_dn": float(np.mean(abs(delta))), "scored_pixels": int(valid.sum()),
            "ssim_window_centers": int(full_window.sum()), "gt_area_fraction": float(valid.mean())}


def anchor_quality(cap: Capture, mst: Mosaic2DResult, opt: Mosaic2DResult,
                   H_mst: np.ndarray, H_opt: np.ndarray) -> list[dict]:
    """Additional diagnostic: compare native output samples against GT warped ONCE.

    The anchor is unchanged between these two solves. Only the translated canvas
    origin can change; assert this before moving the baseline onto the opt grid.
    This extra score does not replace the primary native-reference evaluation.
    """
    shift = np.linalg.solve(H_opt, H_mst)
    shift /= shift[2,2]
    integer_shift = np.eye(3)
    integer_shift[:2, 2] = np.rint(shift[:2, 2])
    if not np.allclose(shift, integer_shift, atol=1e-6):
        raise ValueError("The two arms did not share the anchor pixel lattice")
    wh = opt.mosaic_bgr.shape[1::-1]
    a = cv2.warpPerspective(mst.mosaic_bgr, integer_shift, wh, flags=cv2.INTER_NEAREST)
    m = cv2.warpPerspective(np.uint8(mst.valid_mask != 0), integer_shift, wh,
                            flags=cv2.INTER_NEAREST).astype(bool)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    gt = cv2.warpPerspective(cap.truth, H_opt, wh, flags=flags)
    valid_gt = cv2.warpPerspective(np.full(cap.truth.shape[:2], 255, np.uint8),
                                   H_opt, wh, flags=flags) == 255
    valid = m & (opt.valid_mask != 0) & valid_gt
    output = []
    for im in (a, opt.mosaic_bgr):
        all_scores = quality(gt, im, valid)
        output.append({"anchor_" + k: all_scores[k] for k in
                       ("ssim", "psnr_db", "mae_dn", "scored_pixels", "ssim_window_centers")})
    return output


def topology(result: Mosaic2DResult, order: list[int]) -> list[list[int]]:
    return sorted(sorted((order[e["i"]], order[e["j"]])) for e in result.tile_graph["edges"])


def expected(s: Scene) -> list[list[int]]:
    return [[i, j] for i, j in combinations(range(s.rows*s.cols), 2)
            if abs(i//s.cols-j//s.cols)+abs(i%s.cols-j%s.cols) == 1]


def graph_checks(s: Scene, cap: Capture, pairs: list[list[int]]) -> dict:
    """Evaluate rectangular face cycles separately from genuine diagonal overlaps."""
    pairs_set = set(map(tuple, pairs))
    axial = expected(s)
    faces = []
    for r in range(s.rows-1):
        for c in range(s.cols-1):
            i = r*s.cols + c
            ring = [i, i+1, i+s.cols+1, i+s.cols]
            intact = all(tuple(sorted(v)) in pairs_set for v in zip(ring, ring[1:]+[i]))
            faces.append({"gt_cycle": ring, "all_four_edges_found": intact})
    th, tw = cap.tiles[0].shape[:2]
    corners = np.float64([[0, 0], [tw-1, 0], [tw-1, th-1], [0, th-1]])
    footprints = [np.float32(project(H, corners)) for H in cap.tile_to_truth]
    true_pairs = [[i, j] for i, j in combinations(range(len(footprints)), 2)
                  if cv2.intersectConvexConvex(footprints[i], footprints[j])[0] > 0.]
    return {"expected_axial_edges_gt_ids": axial, "rectangular_faces": faces,
            "intact_face_count": sum(f["all_four_edges_found"] for f in faces),
            "gt_intersecting_pairs": true_pairs,
            "spurious_edges_gt_ids": [e for e in pairs if e not in true_pairs],
            "missed_axial_edges_gt_ids": [e for e in axial if e not in pairs],
            "missed_overlaps_gt_ids": [e for e in true_pairs if e not in pairs]}


def stitch(tiles: list[np.ndarray], order: list[int], baseline: bool) -> tuple[Mosaic2DResult, float]:
    images = [tiles[i] for i in order]
    t0 = perf_counter()
    result = stitch_mosaic_2d(images, baseline=baseline)
    return result, perf_counter()-t0


def evaluate(s: Scene, out: Path) -> tuple[dict, list[dict], PlateRow]:
    cap = capture(s)
    n = len(cap.tiles)
    seeds = [s.seed+110, s.seed+209]
    order, repeat = (np.random.default_rng(k).permutation(n).tolist() for k in seeds)
    assert order != repeat and order != list(range(n)) and repeat != list(range(n))
    runs = [stitch(cap.tiles, order, b) for b in (True, False)]
    r2, t2 = stitch(cap.tiles, repeat, False)
    mst, opt = (q[0] for q in runs)
    obs, obs2 = topology(opt, order), topology(r2, repeat)
    if topology(mst, order) != obs:
        raise ValueError("Compared arms discovered different graphs")
    checks = graph_checks(s, cap, obs)
    repeat_same_frame = (opt.mosaic_bgr.shape == r2.mosaic_bgr.shape and
                         order[opt.tile_graph["anchor"]] == repeat[r2.tile_graph["anchor"]] and
                         np.array_equal(opt.valid_mask, r2.valid_mask))
    repeat_mae = (float(np.mean(cv2.absdiff(opt.mosaic_bgr, r2.mosaic_bgr)[opt.valid_mask != 0]))
                  if repeat_same_frame else None)
    if len(opt.tile_graph["nodes"]) != n or len(mst.tile_graph["nodes"]) != n:
        raise ValueError("Partial mosaic: cannot score as complete scene")
    aligned = [placed(cap, result, order) for result, _ in runs]
    support = aligned[0][1] & aligned[1][1]
    anchor_scores = anchor_quality(cap, mst, opt, aligned[0][2], aligned[1][2])
    rows, arms = [], {}
    for ((result, seconds), (im, mask, H), name, key) in zip(runs, aligned,
            ("MST + mean", "Global + multiband"), ("mst", "global")):
        j = junction(cap, result, order, H)
        scores = quality(cap.truth, im, support)
        row = {"scene": s.key, "grid": f"{s.rows}x{s.cols}", "arm": name,
               "loop_rmse_px": result.metrics[f"{key}_loop_rmse_px"],
               "gt_junction_rmse_px": float(np.sqrt(np.mean(np.square(j)))), **scores,
               **anchor_scores[len(rows)], "elapsed_s": seconds, "axial_edges_found": sum(e in obs for e in expected(s)),
               "axial_edges_expected": len(expected(s)), "all_edges": len(obs),
               "shuffle_graph_equal": obs == obs2,
               "intact_rectangular_faces": checks["intact_face_count"],
               "spurious_edge_count": len(checks["spurious_edges_gt_ids"])}
        rows.append(row)
        arms[key] = {"scores": row, "gt_junctions_rmse_px": j, "own_valid_pixels": int(mask.sum()),
                     "output_to_gt": H.tolist(), "engine_metrics": result.metrics,
                     "graph": result.tile_graph}
    # Keep just final renders, with masks available directly by PNG alpha.
    rgba = np.dstack((opt.mosaic_bgr, (opt.valid_mask != 0).astype("uint8")*255))
    render = Path("mosaics") / f"{s.key}.png"
    write_image(out / render, rgba)
    record = {"scene": s.key, "source": s.source, "source_sha256": sha(ROOT/s.source),
              "provenance": s.description, "native_wh": cap.source_wh,
              "reference_crop_xyxy": s.crop, "reference_wh": list(cap.truth.shape[1::-1]),
              "tile_wh": list(cap.tiles[0].shape[1::-1]), "simulation_seed": s.seed,
              "gt_tile_to_reference": [x.tolist() for x in cap.tile_to_truth], "gt_gains": cap.gains,
              "gt_junctions": [{"gt_tile_ids": ids, "xy": pt.tolist()} for ids, pt in cap.junctions],
              "input_tile_sha256_row_major": [hashlib.sha256(t.tobytes()).hexdigest() for t in cap.tiles],
              "order_seeds": seeds, "shuffled_gt_ids": order, "repeat_gt_ids": repeat,
              "topology_checks": checks, "edges_gt_ids": obs,
              "repeat_edges_gt_ids": obs2, "shuffle_graph_equal": obs == obs2,
              "repeat_same_anchor_shape_and_support": repeat_same_frame,
              "repeat_mosaic_mae_dn_on_common_frame": repeat_mae,
              "repeat_seconds": t2, "arms": arms, "final_rgba": render.as_posix()}
    plate = PlateRow(s.label, s.rows, s.cols, [cap.tiles[i] for i in order], opt.tile_graph,
                     opt.mosaic_bgr, opt.valid_mask, [q[0] for q in aligned],
                     cap.junctions[0][1], rows, aligned[1][2])
    return record, rows, plate


def fingerprints() -> dict[str, str]:
    files = [*sorted((ROOT/"xiyuan_mvp").glob("mosaic_2d*.py")), Path(__file__),
             ROOT/"scripts/order22_plate.py"]
    # Hash normalized source; git's checkout newline policy is not part of algorithm identity.
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(
            p.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest() for p in files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    source_hashes = fingerprints()
    records, metrics, plates = [], [], []
    for scene in SCENES:
        print(f"Running {scene.label}: two arms + fresh shuffled rerun", flush=True)
        rec, rows, row_plate = evaluate(scene, out)
        records.append(rec)
        metrics.extend(rows)
        plates.append(row_plate)
        for r in rows:
            print({k: r[k] for k in ("arm", "loop_rmse_px", "gt_junction_rmse_px", "ssim", "elapsed_s")}, flush=True)
    if source_hashes != fingerprints():
        raise RuntimeError("Code changed during evaluation; rerun before reporting metrics")
    report = {"schema_version": 1, "platform": platform.system(), "python": platform.python_version(),
              "opencv": cv2.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
              "protocol": {
                  "input": "Only shuffled uint8 BGR arrays enter stitch_mosaic_2d, no row/col, paths, transforms, IDs or reference.",
                  "baseline": "Independent full rematch, maximum spanning tree transforms, arithmetic mean; no gains.",
                  "optimized": "Independent full rematch, all-edge robust adjustment, global exposure, 2D seam/multiband.",
                  "gauge": "One output-to-reference homography fixed by the engine anchor tile's capture GT; no additional photometric/geometric fit.",
                  "sampling": "Capture: bilinear from original native raster into tiles. Both engine arms: cubic tile-to-canvas RGB, nearest-neighbor geometric mask. Primary score: bilinear output-to-native-reference warp.",
                  "quality": "Reference-domain common fully bilinear-supported pixels over the entire footprint, no local ROI. Equal-channel SSIM (7x7 valid windows), RGB-equivalent PSNR & MAE. No post-hoc brightness adjustment.",
                  "anchor_quality": "Secondary shared anchor lattice: warp GT once to the optimized output frame. Baseline shifts by validated pure integer offset, no additional interpolation of either prediction. Common valid support and complete 7x7 SSIM windows. Contrasts with the primary scores resampled back onto native GT.",
                  "loop": "Symmetric forward/reverse transfer RMSE (tile-native pixels), pooled verified inliers on every non-tree edge; fit constraints, not held-out GT.",
                  "gt_junction": "3x3 probes (8px spacing) around each true four-way center. RMS of all 6 pairwise transformed positions in reference pixels; independent of feature inliers.",
                  "shuffle": "Two independently seeded permutations; rerun full optimized stitch; compare all undirected edges after relabeling to source identities.",
                  "elapsed_s": "CPU wall time of each independent public stitch call including rematch/render, excluding input generation, GT evaluation and disk I/O. No warmup.",
                  "limits": "Planar resampled real rasters; not independent aerial camera captures, no parallax, moving objects, georeferencing or absolute radiometry. Resampling and saturation limit fidelity."
              }, "opencv_threads": cv2.getNumThreads(),
              "source_sha256_utf8_lf": source_hashes,
              "scenes": records}
    (out/"mosaic_2d_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                        allow_nan=False)+"\n", encoding="utf-8")
    with (out/"mosaic_2d_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    draw_overview(plates, out/"mosaic_2d_overview.png")


if __name__ == "__main__":
    main()
