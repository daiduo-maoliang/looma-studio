"""Exposure equalization, two-dimensional ownership, and tiled N-way fusion.

Transforms map *pixel centres* in each uint8 BGR tile into one reference
frame. Geometry is never inferred from filenames, black pixels, or grid IDs.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from time import perf_counter

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr

from .multi_photometry import Patch

Rect = tuple[int, int, int, int]
_BLOCK = 512


def _project_bounds(im: np.ndarray, H: np.ndarray) -> Rect:
    if im.ndim != 3 or im.shape[2] != 3 or im.dtype != np.uint8 or not im.size:
        raise ValueError("expected non-empty uint8 BGR tiles")
    h, w = im.shape[:2]
    if max(h, w) >= 32767:
        raise ValueError("tile exceeds OpenCV warp dimension limit")
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError("invalid/singular tile transform")
    # Pixel footprints, not just their centres: at 4x scale the first
    # source column alone can cover several canvas columns to its left.
    p = H @ np.array([[-.5, w-.5, w-.5, -.5], [-.5, -.5, h-.5, h-.5], [1]*4])
    if not (np.all(p[2] > 0) or np.all(p[2] < 0)):
        raise ValueError("projective horizon intersects a tile")
    u, v = p[:2] / p[2]
    if not np.isfinite([u, v]).all() or np.max(np.abs([u, v])) > 2**43:
        raise ValueError("unsafe canvas coordinates")
    box = math.ceil(min(u)), math.ceil(min(v)), math.floor(max(u))+1, math.floor(max(v))+1
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("tile projects below one output pixel")
    return box


def _warp(images: Sequence[np.ndarray], transforms: Sequence[np.ndarray],
          limit: int) -> tuple[list[Patch], tuple[int, int], list[int]]:
    matrices = [np.asarray(m, np.float64) for m in transforms]
    boxes = [_project_bounds(im, H) for im, H in zip(images, matrices)]
    left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
    w, h = max(b[2] for b in boxes)-left, max(b[3] for b in boxes)-top
    if w*h > limit or any(max(r-x, b-y) >= 32767 for x,y,r,b in boxes):
        raise ValueError(f"unsafe mosaic canvas/patch dimensions: {w} x {h}")
    patches = []
    for im, H, (x,y,r,b) in zip(images, matrices, boxes):
        local = np.array([[1.,0,-x],[0,1,-y],[0,0,1]]) @ H
        size = (r-x,b-y)
        # Replication avoids interpolating against a fictitious black exterior;
        # support travels separately, so a legitimately black pixel stays valid.
        # Use the same cubic reconstruction in both arms: a second bilinear
        # interpolation attenuates fine scan texture even at the exact pose.
        tile = cv2.warpPerspective(im, local, size, flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
        mask = cv2.warpPerspective(np.full(im.shape[:2], 255, np.uint8), local, size,
                                   flags=cv2.INTER_NEAREST)
        patches.append(Patch(x-left, y-top, tile, mask))
    return patches, (h,w), [-left, -top]


def _intersection(a: Patch, box: Rect) -> Rect:
    return max(a.x,box[0]), max(a.y,box[1]), min(a.right,box[2]), min(a.bottom,box[3])


def _overlap_samples(patches: list[Patch]) -> Iterator[
        tuple[int, int, np.ndarray, np.ndarray, int]]:
    """Stream stratified samples; do not retain a pair-by-samples archive."""
    for i, a in enumerate(patches):
        for j in range(i):
            b = patches[j]
            x, y, r, d = _intersection(a, (b.x, b.y, b.right, b.bottom))
            if r <= x or d <= y:
                continue
            step = max(1, math.ceil(math.sqrt((r-x)*(d-y)/16384)))
            sa, sb = a.region(x,y,r,d,step), b.region(x,y,r,d,step)
            ok = (a.mask[sa] & b.mask[sb]) != 0
            if np.any(ok):
                yield i, j, a.image[sa][ok], b.image[sb][ok], step**2


def _photometry(patches: list[Patch], compensate: bool) -> dict:
    """Fit robust pairwise log-luminance ratios on every supported overlap.

    Sum(log gain) = 0 fixes the unobservable overall brightness. Report actual
    mean absolute *color sample* differences (DN), not differences of means.
    """
    n = len(patches)
    edges, obs, weights = [], [], []
    lum = np.array([.114, .587, .299], dtype=np.float32)
    if compensate:
        for i, j, u, v, weight in _overlap_samples(patches):
            # Clipped channels no longer provide a valid multiplicative ratio.
            l, m = u @ lum, v @ lum
            good = (l > 8) & (m > 8) & (u.max(1) < 251) & (v.max(1) < 251)
            if np.count_nonzero(good) < 12:
                continue
            ratios = np.log(m[good]/l[good])
            edges.append((i, j))
            obs.append(np.median(ratios))
            weights.append(math.sqrt(len(ratios)*weight))
    gains = np.ones(n)
    if edges:
        # Sparse signed incidence; minimum norm fixes the gauge even when a
        # fully clipped tile disconnects radiometry (but not geometry).
        weights = np.asarray(weights)
        indices = (np.repeat(np.arange(len(edges)), 2), np.ravel(edges))
        A = coo_matrix((np.column_stack((weights, -weights)).ravel(), indices),
                       shape=(len(edges), n)).tocsr()
        fit = lsqr(A, np.asarray(obs)*weights, atol=1e-10, btol=1e-10)[0]
        gains = np.exp(np.clip(fit, -np.log(2.5), np.log(2.5)))
    luts = [np.rint(np.clip(np.arange(256)*g, 0, 255)).astype(np.uint8) for g in gains]
    before = after = 0.
    count = pairs = 0
    for i, j, u, v, weight in _overlap_samples(patches):
        pairs += 1
        before += weight * cv2.norm(u,v,cv2.NORM_L1)
        after += weight * cv2.norm(luts[i][u],luts[j][v],cv2.NORM_L1)
        count += weight * u.size
    if compensate:
        for p, lut in zip(patches, luts):
            p.image = cv2.LUT(p.image, lut)
    return {"exposure_gains": gains.tolist(), "exposure_overlap_pairs": pairs,
            "exposure_mae_before": before/count if count else None,
            "exposure_mae_after": after/count if count else None}


def _owners(patches: list[Patch], shape: tuple[int,int]) -> tuple[np.ndarray, int, dict]:
    """Distance initialization, then color/gradient min-cuts in a 2D boundary band.

    Restricting graph cuts to a corridor about each Voronoi cell prevents a
    featureless tile from consuming its neighbours. OpenCV refines overlapping
    labels pairwise in spatial order; this is not an exact global N-label cut.
    """
    step = max(1, math.ceil(max(shape)/1200))
    h,w = (math.ceil(q/step) for q in shape)
    labels = np.full((h,w), -1, np.int32)
    best = np.full((h,w), -1., np.float32)
    items = []
    for i,p in enumerate(patches):
        x,y = math.ceil(p.x/step), math.ceil(p.y/step)
        r,b = math.ceil(p.right/step), math.ceil(p.bottom/step)
        if r <= x or b <= y:
            continue
        sample = p.region(x*step,y*step,r*step,b*step,step)
        mask = np.ascontiguousarray(p.mask[sample])
        dist = cv2.distanceTransform(np.pad(mask,1), cv2.DIST_L2,3)[1:-1,1:-1]
        roi = np.s_[y:b,x:r]
        improved = (mask != 0) & (dist > best[roi])
        best[roi][improved] = dist[improved]
        labels[roi][improved] = i
        items.append((i,(x,y),roi,mask,np.ascontiguousarray(p.image[sample],np.float32)))
    radius = max(3, math.ceil(28/step))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    masks = [cv2.dilate((labels[roi] == i).astype(np.uint8),kernel)*mask
             for i,_,roi,mask,_ in items]
    if len(items) >= 2:
        finder = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
        # Some older OpenCV Python bindings update the mutable UMats in
        # place; newer ones return the updated collection.
        mutable_masks = [cv2.UMat(mask) for mask in masks]
        cuts = finder.find([cv2.UMat(a[-1]) for a in items],
                           [a[1] for a in items], mutable_masks)
        if cuts is None:
            cuts = mutable_masks
    else:
        cuts = masks
    refined = labels.copy()
    for (i,_,roi,_,_),cut in zip(items,cuts):
        mask = cut.get() if isinstance(cut,cv2.UMat) else cut
        refined[roi][mask != 0] = i
    return refined,step,{"seam_grid_stride":step,"seam_pixels_changed":
                        int(np.count_nonzero(labels != refined))}


def _local_sources(patches: list[Patch], box: Rect) -> Iterator[tuple[int, Patch, tuple, tuple]]:
    """Yield patch index and aligned slice pair, without a per-source canvas."""
    for i, p in enumerate(patches):
        x,y,r,b = _intersection(p, box)
        if x >= r or y >= b:
            continue
        src = p.region(x,y,r,b)
        dst = np.s_[y-box[1]:b-box[1], x-box[0]:r-box[0]]
        yield i,p,src,dst


def _local_owner(patches: list[Patch], box: Rect, labels: np.ndarray,
                 step: int) -> np.ndarray:
    x,y,r,b = box
    candidate = labels[np.ix_(np.arange(y,b)//step, np.arange(x,r)//step)]
    owner = np.full_like(candidate, -1)
    for i,p,src,dst in _local_sources(patches, box):
        good = (p.mask[src] != 0) & ((candidate[dst] == i) | (owner[dst] < 0))
        owner[dst][good] = i
    return owner


def _multiband_cell(patches: list[Patch], box: Rect, owner: np.ndarray,
                    levels: int) -> np.ndarray:
    """Accumulate N masked Laplacian pyramids one source at a time, locally.

    Normalized reduction of supported colors avoids dark halos at oblique
    tile edges. Gaussian ownership is normalized across *all* labels at each
    band; the finest band remains hard (no four-way double edge).
    """
    h,w = owner.shape
    # Decompose deviations from a hard composite, not black-padded source
    # intensities. Perfectly agreeing tiles then reconstruct exactly even if
    # a seam lies at a support edge and its low bands have partial kernels.
    hard = np.zeros((h,w,3), np.uint8)
    for i,p,src,dst in _local_sources(patches, box):
        cv2.copyTo(p.image[src], (owner[dst] == i).astype(np.uint8), hard[dst])
    owners = np.unique(owner)
    if np.count_nonzero(owners >= 0) <= 1:
        return hard

    sizes = [(w,h)]
    for _ in range(levels-1):
        w,h = (w+1)//2,(h+1)//2
        sizes.append((w,h))
    bands = [np.zeros((h,w,3),np.float32) for w,h in sizes]
    mass = [np.zeros((h,w),np.float32) for w,h in sizes]
    for i,p,src,dst in _local_sources(patches, box):
        vote = (owner == i).astype(np.float32)
        if not vote.any():
            continue
        support = np.zeros(owner.shape,np.float32)
        support[dst] = p.mask[src] != 0
        color = np.zeros((*owner.shape,3),np.float32)
        color[dst] = cv2.subtract(p.image[src], hard[dst], dtype=cv2.CV_32F)
        for k in range(levels-1):
            numerator = cv2.pyrDown(color*support[...,None])
            support = cv2.pyrDown(support)
            low = numerator / np.maximum(support[...,None],1e-12)
            bands[k] += vote[...,None]*(color-cv2.pyrUp(low,dstsize=sizes[k]))
            mass[k] += vote
            vote,color = cv2.pyrDown(vote),low
        mass[-1] += vote
        bands[-1] += vote[...,None]*color
    for band,total in zip(bands,mass):
        band /= np.maximum(total[...,None],1e-12)
    result = bands[-1]
    for k in range(levels-2,-1,-1):
        result = bands[k] + cv2.pyrUp(result,dstsize=sizes[k])
    return np.rint(np.clip(hard + result,0,255)).astype(np.uint8)


def compose_2d_mosaic(images: Sequence[np.ndarray], transforms: Sequence[np.ndarray],
                      *, blend: str = "multiband", levels: int = 5,
                      max_canvas_pixels: int = 64_000_000
                      ) -> tuple[np.ndarray,np.ndarray,dict]:
    """Warp into compact patches and return (BGR, 0/255 union, diagnostics).

    `average` gives the uncompensated arithmetic mean baseline. Combine
    `canvas_offset` with the input transforms to recover tile→output maps.
    Scratch space: compact warped patches + low-res seam proxy + fixed-size
    halo-padded pyramid block, rather than N full-canvas float images.
    """
    start = perf_counter()
    if len(images) == 0 or len(images) != len(transforms):
        raise ValueError("expected one transform per tile")
    if blend not in {"average","multiband"} or not isinstance(levels,int) or not 1 <= levels <= 7:
        raise ValueError("expected average/multiband and 1 to 7 pyramid levels")
    raw, shape, offset = _warp(images,transforms,max_canvas_pixels)
    # Spatial processing order, independent of a shuffled input list.
    keys = [(p.y, p.x, p.bottom, p.right) for p in raw]
    ties = Counter(keys)
    order = sorted(range(len(raw)), key=lambda i: (
        keys[i], hashlib.sha256(raw[i].image).digest() if ties[keys[i]] > 1 else b""))
    patches = [raw[i] for i in order]
    metrics = _photometry(patches, blend == "multiband")
    metrics["exposure_gains"] = np.asarray(metrics["exposure_gains"])[np.argsort(order)].tolist()
    if blend == "multiband":
        labels,step,seam = _owners(patches,shape)
        metrics.update(seam)
    h,w = shape
    mosaic = np.zeros((h,w,3),np.uint8)
    valid = np.zeros(shape,np.uint8)
    # Halo covers both analysis and synthesis filters; all cells start on
    # the same dyadic lattice to avoid periodic seams at chunk boundaries.
    halo = 4*(1 << (levels-1))
    for y in range(0,h,_BLOCK):
        for x in range(0,w,_BLOCK):
            r,b = min(w,x+_BLOCK),min(h,y+_BLOCK)
            dst = np.s_[y:b,x:r]
            if blend == "average":
                accum = np.zeros((b-y,r-x,3),np.float32)
                count = np.zeros((b-y,r-x),np.float32)
                for _,p,src,to in _local_sources(patches,(x,y,r,b)):
                    ok = p.mask[src] != 0
                    accum[to] += p.image[src]*ok[...,None]
                    count[to] += ok
                valid[dst] = (count > 0).astype(np.uint8)*255
                mosaic[dst] = np.rint(accum/np.maximum(count[...,None],1)).astype(np.uint8)
            else:
                l,t = max(0,x-halo),max(0,y-halo)
                box = (l,t,min(w,r+halo),min(h,b+halo))
                owner = _local_owner(patches,box,labels,step)
                inner = np.s_[y-t:b-t,x-l:r-l]
                valid[dst] = (owner[inner] >= 0).astype(np.uint8)*255
                mosaic[dst] = _multiband_cell(patches,box,owner,levels)[inner]
    mosaic[valid == 0] = 0
    metrics.update(canvas_offset=offset, compose_seconds=perf_counter()-start,
                   blend=blend, levels=levels if blend == "multiband" else None)
    return mosaic,valid,metrics
