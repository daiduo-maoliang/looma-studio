"""Numerical regressions for repeated-patch ambiguity and native-pixel scoring."""
import numpy as np
import pytest

from xiyuan_mvp.mosaic_2d_geometry import (
    OverlapEdge, TileGraph, _verify_cycles, optimize_2d_global_transforms,
)


def _chain(bias: float = 61., alias_confidence: float = 4.) -> TileGraph:
    origins = np.array([[0., 0.], [80., 0.], [160., 0.], [240., 0.]])
    edges = []
    rng = np.random.default_rng(8641)
    # 0--3 is real but weaker and longer-range than the incorrect 0--2 alias.
    for i, j, w, err in ((0, 1, 70., 0.), (1, 2, 72., 0.), (2, 3, 71., 0.),
                         (0, 3, 3., .8), (0, 2, alias_confidence, bias)):
        xx = rng.uniform(origins[j, 0]+5, origins[i, 0]+310, 50)
        yy = rng.uniform(80, 210, 50)
        a = np.c_[xx, yy] - origins[i]
        t = origins[i]-origins[j]+[0, err]
        H = np.eye(3)
        H[:2, 2] = t
        edges.append(OverlapEdge(i, j, H, a, a+t, len(a), w))
    return TileGraph([(320, 320)]*4, edges, "similarity", [bytes([i]) for i in range(4)])


def test_cycle_alias_rejected_only_with_evidence():
    g = _verify_cycles(_chain())
    assert {(e.i, e.j) for e in g.edges} == {(0, 1), (1, 2), (2, 3), (0, 3)}
    assert g.cycle_rejections == 1
    assert optimize_2d_global_transforms(g).metrics["loop_edge_count"] == 1


@pytest.mark.parametrize("bias,confidence", [(2.5, 4.), (61., 55.)])
def test_cycle_check_preserves_small_drift_and_inconclusive_ties(bias, confidence):
    g = _verify_cycles(_chain(bias, confidence))
    assert len(g.edges) == 5 and g.cycle_rejections == 0


def test_bidirectional_rmse_uses_both_tile_pixel_scales():
    xy = np.array([[i, j] for i in (30., 40., 50.) for j in (30., 45., 60.)])
    H = np.diag([1.4, 1.4, 1.])
    edges = [OverlapEdge(0, 1, H, xy, xy*1.4, len(xy), 70),
             OverlapEdge(1, 2, np.eye(3), xy*1.4, xy*1.4, len(xy), 80),
             OverlapEdge(0, 2, H, xy, xy*1.4+[3., 4.], len(xy), 20)]
    g = TileGraph([(200, 200)]*3, edges, "similarity", [bytes([i]) for i in range(3)])
    metrics = optimize_2d_global_transforms(g, refine=False).metrics
    # Forward error 5px vs inverse 5/1.4px in the smaller tile's native pixels.
    assert metrics["mst_loop_rmse_px"] == pytest.approx(np.sqrt((25+25/1.4**2)/2))
