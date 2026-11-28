"""Unordered planar mosaics. Coordinates are pixel centres; images are uint8 BGR.

All estimation uses only the supplied pixels (no filenames, EXIF, grid dimensions
or ground truth). For more control, call the three pipeline stages individually.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np

from .mosaic_2d_compose import compose_2d_mosaic
from .mosaic_2d_geometry import discover_2d_overlap_graph, optimize_2d_global_transforms

__all__ = ["discover_2d_overlap_graph", "optimize_2d_global_transforms", "compose_2d_mosaic",
           "stitch_mosaic_2d", "Mosaic2DResult"]


@dataclass
class Mosaic2DResult:
    """Image, geometric support mask (0/255), serializable topology and diagnostics."""

    mosaic_bgr: np.ndarray
    valid_mask: np.ndarray
    tile_graph: dict[str, Any]
    metrics: dict[str, Any]


def stitch_mosaic_2d(images: Sequence[np.ndarray], *, model: str = "auto",
                     baseline: bool = False, max_features: int = 3500, levels: int = 5,
                     max_canvas_pixels: int = 64_000_000) -> Mosaic2DResult:
    """Register and blend unordered views of one plane.

    Set baseline=True for a *separate* MST-only + uncorrected average run.
    Node IDs always refer to the original input list. Each node's transform maps
    its tile directly to the returned image, including canvas translation.
    Disconnected inputs raise ValueError rather than silently dropping tiles.
    """
    start = perf_counter()
    graph = discover_2d_overlap_graph(images, model=model, max_features=max_features)
    discovered = perf_counter()
    result = optimize_2d_global_transforms(graph, refine=not baseline)
    solved = perf_counter()
    mosaic, valid, photo = compose_2d_mosaic(
        images, result.transforms, blend="average" if baseline else "multiband",
        levels=levels, max_canvas_pixels=max_canvas_pixels)
    dx, dy = photo["canvas_offset"]
    shift = np.array([[1., 0., dx], [0., 1., dy], [0., 0., 1.]])
    nodes = []
    for i, ((h, w), matrix) in enumerate(zip(graph.shapes, result.transforms, strict=True)):
        transform = shift @ matrix
        center = transform @ [(w-1)/2, (h-1)/2, 1]
        nodes.append(dict(id=i, shape=[h, w], center=(center[:2] / center[2]).tolist(),
                          transform=transform.tolist()))
    tree = {tuple(sorted(edge)) for edge in result.tree_edges}
    edges = [dict(i=int(e.i), j=int(e.j), inliers=int(e.inliers), confidence=float(e.confidence),
                  H_ij=e.H_ij.tolist(), tree=tuple(sorted((e.i, e.j))) in tree) for e in graph.edges]
    topology = dict(nodes=nodes, edges=edges, anchor=int(result.anchor), model=graph.model)
    metrics = dict(result.metrics, **photo)
    metrics.update(mode="mst_average" if baseline else "global_multiband", model=graph.model,
                   graph_s=discovered-start, geometry_s=solved-discovered,
                   elapsed_s=perf_counter()-start, cycle_rank=len(edges)-len(nodes)+1)
    return Mosaic2DResult(mosaic, valid, topology, metrics)
