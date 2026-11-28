"""Black-box tests: the engine sees pixels only. Grid coordinates stay in this file."""
from __future__ import annotations

from dataclasses import dataclass
import json
from itertools import combinations

import cv2
import numpy as np
import pytest
from skimage.metrics import structural_similarity

from xiyuan_mvp.cli import main
from xiyuan_mvp.image_io import read_image, write_image
from xiyuan_mvp.mosaic_2d import (
    discover_2d_overlap_graph, optimize_2d_global_transforms, stitch_mosaic_2d,
)
from xiyuan_mvp.mosaic_2d_geometry import OverlapEdge, TileGraph


@dataclass
class Fixture:
    truth: np.ndarray
    tiles: list[np.ndarray]
    cells: list[tuple[int, int]]
    step: int


def _scene(n: int, seed: int) -> Fixture:
    rng = np.random.default_rng(22)
    tile, step = 224, 126
    size = tile + (n-1)*step
    # Isotropic band-limited color texture with many locally distinctive points.
    field = rng.integers(10, 195, (size, size, 3), np.uint8)
    coarse = rng.integers(8, 210, (size//5, size//5, 3), np.uint8)
    truth = cv2.addWeighted(field, .25, cv2.resize(coarse, (size, size),
                            interpolation=cv2.INTER_CUBIC), .75, 0)
    cells = [(i//n, i%n) for i in np.random.default_rng(seed).permutation(n*n)]
    gains = np.exp(np.linspace(-.18, .18, n*n))  # geometric-mean gauge = 1
    tiles = []
    for row, col in cells:
        y, x = step*row, step*col
        crop = truth[y:y+tile, x:x+tile]
        tiles.append(np.rint(np.clip(crop*gains[row*n+col], 0, 255)).astype(np.uint8))
    return Fixture(truth, tiles, cells, step)


@pytest.fixture(scope="module", params=[2, 3], ids=["2x2", "3x3"])
def solved(request):
    scene = _scene(request.param, 861)
    return scene, stitch_mosaic_2d(scene.tiles)


def test_recovers_every_cardinal_edge_and_no_distant_edges(solved):
    scene, result = solved
    edges = {frozenset((i["i"], i["j"])) for i in result.tile_graph["edges"]}
    cells = np.array(scene.cells)
    for i, j in combinations(range(len(cells)), 2):
        d = abs(cells[i] - cells[j])
        if d.sum() == 1:
            assert frozenset((i, j)) in edges
        if d.max() >= 2:
            assert frozenset((i, j)) not in edges
    assert result.metrics["cycle_rank"] >= (int(len(cells)**.5)-1)**2


def test_reference_gauge_and_centers_recover_true_positions(solved):
    scene, result = solved
    predicted = np.array([n["center"] for n in result.tile_graph["nodes"]])
    real = np.array(scene.cells)[:, ::-1] * scene.step
    np.testing.assert_allclose(predicted-predicted[0], real-real[0], atol=.35)
    assert sum(e["tree"] for e in result.tile_graph["edges"]) == len(real)-1


def test_whole_image_and_every_junction_against_truth(solved):
    scene, result = solved
    a = result.tile_graph["anchor"]
    # Remove ONE global translation using the fixed anchor; no per-tile correction.
    A = np.asarray(result.tile_graph["nodes"][a]["transform"])
    x, y = np.array(scene.cells[a])[::-1]*scene.step - A[:2, 2].round().astype(int)
    h, w = scene.truth.shape[:2]
    M = np.float32([[1, 0, x], [0, 1, y]])
    aligned = cv2.warpAffine(result.mosaic_bgr, M, (w,h))
    support = cv2.warpAffine(result.valid_mask, M, (w,h))
    assert np.all(support[2:-2, 2:-2] == 255)
    assert structural_similarity(scene.truth[2:-2, 2:-2], aligned[2:-2, 2:-2],
                                 channel_axis=2, data_range=255) >= .95
    half_overlap = (scene.tiles[0].shape[0]-scene.step)//2
    for i in range(1, max(c[0] for c in scene.cells)+1):
        for j in range(1, max(c[1] for c in scene.cells)+1):
            cy, cx = scene.step*i+half_overlap, scene.step*j+half_overlap
            roi = np.s_[cy-18:cy+18, cx-18:cx+18]
            assert np.abs(aligned[roi].astype(float)-scene.truth[roi]).mean() < 2
    assert result.metrics["exposure_mae_after"] < .2*result.metrics["exposure_mae_before"]


def test_report_is_finite_and_self_consistent(solved):
    scene, result = solved
    json.dumps([result.tile_graph, result.metrics], allow_nan=False)
    assert len(result.tile_graph["nodes"]) == len(scene.tiles)
    assert result.metrics["loop_match_count"] > 0
    assert result.metrics["junction_match_count"] > 0
    assert result.metrics["optimizer_nfev"] > 0
    assert result.metrics["elapsed_s"] >= result.metrics["compose_seconds"]


def test_permutation_changes_only_input_identifiers():
    s, t = _scene(3, 11), _scene(3, 92)
    a, b = [discover_2d_overlap_graph(scene.tiles) for scene in (s,t)]
    def signature(g, scene):
        return {frozenset([scene.cells[e.i], scene.cells[e.j]]): e.inliers for e in g.edges}
    assert signature(a, s) == signature(b, t)
    p, q = map(optimize_2d_global_transforms, (a,b))
    assert s.cells[p.anchor] == t.cells[q.anchor]
    for i, cell in enumerate(s.cells):
        np.testing.assert_allclose(p.transforms[i], q.transforms[t.cells.index(cell)], atol=2e-5)


def _biased_square(model: str) -> TileGraph:
    origins = np.array([(0,0), (100,0), (0,100), (100,100)])
    rng = np.random.default_rng(3421)
    edges = []
    for i, j, weight in [(0,1,12), (1,3,10), (0,2,11), (2,3,8)]:
        world = rng.uniform(np.maximum(origins[i], origins[j])+3,
                            np.minimum(origins[i], origins[j])+196, size=(72, 2))
        delta = np.array([1.8,-1.2]) if (i,j) == (1,3) else np.zeros(2)
        H = np.eye(3)
        H[:2,2] = origins[i]-origins[j]+delta
        edges.append(OverlapEdge(i,j,H,world-origins[i],world-origins[j]+delta,72,weight))
    return TileGraph([(200,200)]*4, edges, model, [bytes([i]) for i in range(4)])


@pytest.mark.parametrize("model", ["similarity", "affine", "homography"])
def test_joint_refinement_reduces_known_loop_misclosure(model):
    graph = _biased_square(model)
    pose = optimize_2d_global_transforms(graph)
    m = pose.metrics
    assert m["loop_edge_count"] == 1 and m["loop_match_count"] == 72
    assert m["mst_loop_rmse_px"] == pytest.approx(np.hypot(1.8, 1.2))
    assert m["global_loop_rmse_px"] < .6*m["mst_loop_rmse_px"]
    np.testing.assert_allclose(pose.transforms[pose.anchor], np.eye(3), atol=1e-9)


def test_tree_only_has_no_spurious_loop_metrics():
    g = _biased_square("similarity")
    g.edges.pop()
    pose = optimize_2d_global_transforms(g, refine=False)
    assert pose.metrics["mst_loop_rmse_px"] is None
    assert pose.metrics["optimizer_nfev"] == 0


@pytest.mark.parametrize("model", ["affine", "homography"])
def test_auto_lifts_dof_when_held_out_pixels_require_it(model):
    gt = _scene(2, 0).truth
    # The second view is tilted/sheared relative to the first. The solver
    # must recognize the family, not just expose three names for translations.
    H = np.array([[1.08, .075, 16], [-.035, .94, 11], [0., 0., 1.]])
    if model == "homography":
        H[2, :2] = [.00038, -.00024]
    tile = cv2.warpPerspective(gt, H, (264, 274), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    graph = discover_2d_overlap_graph([gt, tile])
    assert graph.model == model
    result = optimize_2d_global_transforms(graph)
    relative = np.linalg.inv(result.transforms[0]) @ result.transforms[1]
    pts = np.float32([[[20, 20], [230, 30], [180, 210], [40, 235]]])
    np.testing.assert_allclose(cv2.perspectiveTransform(pts, relative),
                               cv2.perspectiveTransform(pts, H), atol=.45)


def test_disconnected_input_rejected_without_dropping_node():
    scene = _scene(2, 5)
    with pytest.raises(ValueError, match="(?i)disconnect"):
        stitch_mosaic_2d(scene.tiles + [np.zeros_like(scene.tiles[0])])


def test_baseline_runs_without_global_fit_or_exposure_compensation():
    result = stitch_mosaic_2d(_scene(2, 2).tiles, baseline=True)
    assert result.metrics["optimizer_nfev"] == 0
    assert result.metrics["blend"] == "average"
    assert result.metrics["exposure_gains"] == [1.]*4


@pytest.mark.parametrize("argv", ["folder", "list"])
def test_cli_both_forms_produce_a_readable_mosaic(tmp_path, argv):
    folder = tmp_path/"分块"
    out = tmp_path/"out"
    paths = [folder/f"{c}.png" for c in "azhg"]
    for path, tile in zip(paths, _scene(2, 43).tiles):
        write_image(path, tile)
    inputs = [str(folder)] if argv == "folder" else list(map(str, paths))
    assert main([*inputs, "--mosaic-2d", "--mosaic-model", "similarity",
                 "--output-dir", str(out)]) == 0
    report = json.loads((out/"mosaic.json").read_text("utf-8"))
    assert report["metrics"]["model"] == "similarity"
    assert report["metrics"]["cycle_rank"] >= 1
    assert read_image(out/"valid_mask.png").shape == read_image(out/"mosaic.png").shape


def test_cli_does_not_mix_panorama_ai_and_planar_mosaic(tmp_path):
    assert main(["--mosaic-2d", "a", "b", "--auto-router", "--output-dir", str(tmp_path)]) == 2
    assert "--auto-router" in json.loads((tmp_path/"error.json").read_text("utf-8"))["error"]
