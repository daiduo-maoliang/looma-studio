"""Two projective depth layers on one continuous, checked inverse mesh.

All landmarks are in native pixels (B -> A). Rendering and scoring share the
same bilinear mesh and globally rectified chart as APAP, not an oracle that
selects the better homography separately for every evaluation point.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .apap_registration import APAPModel, _corner_determinants, _gradient_norms, _project, _render
from .errors import RegistrationError


@dataclass
class DualPlanes:
    H1: np.ndarray | None
    H2: np.ndarray | None
    inliers1: np.ndarray
    inliers2: np.ndarray
    fallback_reason: str | None = None


def _paired(pts_a, pts_b):
    a, b = (np.asarray(x, np.float64).reshape(-1, 2) for x in (pts_a, pts_b))
    if a.shape != b.shape:
        raise ValueError("Expected paired native A/B coordinates")
    return a, b


def _unique_indices(a, b):
    # Multiple scales/orientations and many-to-one matches are not votes.
    ids = np.flatnonzero(np.isfinite(a).all(1) & np.isfinite(b).all(1))
    for p in (a, b):
        _, keep = np.unique(np.rint(p[ids]), axis=0, return_index=True)
        ids = ids[np.sort(keep)]
    return ids


def _fit(a, b, threshold):
    if len(a) < 4:
        return None
    h, _ = cv2.findHomography(b, a, cv2.USAC_MAGSAC, threshold, maxIters=6000, confidence=.999)
    if h is not None and np.isfinite(h).all() and np.linalg.matrix_rank(h) == 3:
        return h
    return None


def _residual(a, b, h):
    return np.linalg.norm(_project(h, b) - a, axis=1)


def _consensus(a, b, h, threshold, scale):
    return ((_residual(a, b, h) <= threshold) &
            (_residual(b, a, np.linalg.inv(h)) <= threshold * scale * 1.5))


def _cluster(p, scale):
    """Largest spatially connected component on an isotropic occupancy grid."""
    # The bounded grid avoids an O(matches^2) adjacency matrix.
    coords = np.rint((p - p.min(axis=0)) * (192. / max(scale, 1.))).astype(int)
    occupied = np.zeros(tuple(coords.max(axis=0)[::-1] + 3), np.uint8)
    x, y = (coords + 1).T
    occupied[y, x] = 255
    joined = cv2.dilate(occupied, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    _, labels = cv2.connectedComponents(joined)
    values = labels[y, x]
    return values == np.argmax(np.bincount(values))


def estimate_dual_planes(pts_a, pts_b, *, ransac_threshold=3., min_secondary=12):
    """Fit the dominant plane, then search *only its outliers* for a near layer.

    The additional RANSAC proposals use nested disparity tails. This avoids
    mistaking a second distant building facade for the nearby table. Proposals
    are scored on the original outlier set after symmetric transfer, distinct
    locations, noncollinearity and a connected-support check in both images.
    """
    threshold = float(ransac_threshold)
    minimum = max(12, int(min_secondary))
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("ransac_threshold must be positive and finite")
    a0, b0 = _paired(pts_a, pts_b)
    ids = _unique_indices(a0, b0)
    a, b = a0[ids], b0[ids]
    first = np.zeros(len(a0), bool)
    second = first.copy()
    h1 = _fit(a, b, threshold)
    if h1 is None:
        return DualPlanes(None, None, first, second, "no_primary_plane")
    diag_a, diag_b = (max(1., np.linalg.norm(np.ptp(p, axis=0))) for p in (a, b))
    scale = diag_b / diag_a
    primary = _consensus(a, b, h1, threshold, scale)
    if primary.sum() < 4:
        return DualPlanes(None, None, first, second, "no_primary_consensus")
    first[ids[primary]] = True
    out = np.flatnonzero(~primary)
    if len(out) < minimum:
        return DualPlanes(h1, None, first, second, "too_few_outliers")
    disparity = _residual(a, b, h1)
    best = None
    hull_area = lambda p: cv2.contourArea(cv2.convexHull(p.astype(np.float32)))
    for quantile in (0., .40, .70):
        proposal = out[disparity[out] >= np.quantile(disparity[out], quantile)]
        if len(proposal) < minimum:
            continue
        h2 = _fit(a[proposal], b[proposal], threshold)
        if h2 is None:
            continue
        candidates = out[_consensus(a[out], b[out], h2, threshold, scale)]
        for p, diag in ((a, diag_a), (b, diag_b)):
            if len(candidates) < minimum:
                break
            candidates = candidates[_cluster(p[candidates], diag)]
        if len(candidates) < minimum:
            continue
        # A near plane is local relative to the scene, not another set of
        # scattered labels on the same surface or a row of collinear features.
        if any(hull_area(p[candidates]) < max(4., .00010 * diag**2) or
               hull_area(p[candidates]) > .76 * max(1., hull_area(p[np.r_[np.flatnonzero(primary), candidates]]))
               for p, diag in ((a, diag_a), (b, diag_b))):
            continue
        h2, _ = cv2.findHomography(b[candidates], a[candidates], 0)
        if h2 is None or not np.isfinite(h2).all() or np.linalg.matrix_rank(h2) < 3:
            continue
        candidates = candidates[_consensus(a[candidates], b[candidates], h2, threshold, scale)]
        if len(candidates) < minimum:
            continue
        separation = float(np.median(disparity[candidates]))
        if separation <= 2. * threshold:
            continue
        score = len(candidates) * min(separation, .45 * diag_a)**.7
        if best is None or score > best[0]:
            best = score, h2, candidates
    if best is None:
        return DualPlanes(h1, None, first, second, "no_clustered_secondary_consensus")
    second[ids[best[2]]] = True
    return DualPlanes(h1, best[1], first, second)


def _nearest(q, p):
    index = cv2.flann_Index(np.ascontiguousarray(p, np.float32), dict(algorithm=1, trees=2))
    return np.sqrt(index.knnSearch(np.ascontiguousarray(q, np.float32), 1, params={"checks": 96})[1][:, 0])


def _support_field(vertices, bg, fg):
    q = vertices.reshape(-1, 2)
    # A table/ground plane often spans the image horizontally. If two
    # supported strips are separable, extend along the observed tangent,
    # instead of arbitrarily bending the tabletop between sparse SIFT points.
    angles = np.linspace(0, 2*np.pi, 180, endpoint=False)
    axes = np.array([np.cos(angles), np.sin(angles)])
    lo, hi = np.quantile(bg @ axes, .98, axis=0), np.quantile(fg @ axes, .02, axis=0)
    axis = np.argmax(hi-lo)
    cell = float(np.linalg.norm(vertices[1, 1] - vertices[0, 0]))
    if hi[axis] - lo[axis] > 1.25 * cell:
        t = np.clip((q @ axes[:, axis] - lo[axis]) / (hi[axis] - lo[axis]), 0, 1)
        method = "separating_strip"
    else:
        # For a foreground island, distance to nearby observations rather than
        # a single separating line determines the layer. Plateau inside the
        # supported convex hull unless a primary landmark also occupies it.
        db, df = _nearest(q, bg), _nearest(q, fg)
        hull = cv2.convexHull(fg.astype(np.float32))
        signed = np.array([cv2.pointPolygonTest(hull, tuple(p), True) for p in q])
        df = np.minimum(df, np.maximum(0., -signed) + .50*df)
        t = np.clip(.5 + (db-df) / np.maximum(1.6*cell, .78*(db+df)), 0, 1)
        method = "local_support"
    return (t*t*(3.-2.*t)).reshape(vertices.shape[:2]), method


def _appearance_support(a, b, matrices, vertices, prior, valid_a, valid_b):
    """Plane sweep at mesh nodes; confident local texture may extend a foreground
    above a tabletop. Compare small corresponding texture windows so flat
    regions and ambiguous repeated edges retain the geometric prior.
    This stage changes the mesh, never the landmark model used to score it.
    """
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        return prior
    gray_a, gray_b = (cv2.cvtColor(z, cv2.COLOR_BGR2GRAY) for z in (a,b))
    q = vertices.reshape(-1, 2)
    # Nodes are sparse; sample small 11x11 texture windows for all nodes in a
    # single batched remap. Sample in A units to compare the same ROI for H1/H2.
    u = np.linspace(-8,8,11)
    xy = np.stack(np.meshgrid(u,u), axis=-1).reshape(1,-1,2) + q[:,None,:]
    def samples(im, mat, xy, validity):
        pts = _project(mat, xy.reshape(-1,2)).reshape(xy.shape).astype(np.float32)
        keep = np.isfinite(pts).all(2) & ((pts >= 0) & (pts < np.array(im.shape[1::-1])-1)).all(2)
        if validity is not None:
            keep &= cv2.remap(np.asarray(validity != 0,np.uint8),pts,None,cv2.INTER_NEAREST) != 0
        return (cv2.remap(im,pts,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32),
                keep.all(1))
    Ti, P1, P2 = matrices
    pa, common = samples(gray_a, Ti, xy, valid_a)
    high_a = pa-pa.mean(1,keepdims=True)
    scale = np.sqrt((high_a**2).mean(1))
    scores = []
    for P in (P1,P2):
        pb, supported = samples(gray_b, P, xy, valid_b)
        common &= supported
        high_b = pb-pb.mean(1,keepdims=True)
        corr = (high_a*high_b).mean(1)/np.maximum(1.,scale*np.sqrt((high_b**2).mean(1)))
        # Color consistency matters on homogeneous foregrounds next to a dark
        # tree. Retain contrast invariance for modest exposure differences.
        diff = np.abs(pa-pb).mean(1)
        scores.append(corr - .20*np.minimum(2.,diff/24.))
    v = prior.ravel().copy()
    original = v.copy()
    for k in (0,1):
        diff = scores[k]-scores[1-k]
        conf = (np.clip((scores[k]-.35)/.30,0,1) * np.clip((diff-.16)/.32,0,1) *
                np.clip((scale-3.)/7.,0,1) * common)
        # Do not form unsupported islands far from a depth boundary.
        near_boundary = cv2.dilate(np.abs(prior-k),np.ones((5,5),np.uint8))
        adjacent = cv2.dilate(1.-np.abs(prior-k),np.ones((7,7),np.uint8))
        conf *= ((near_boundary > .05) & (adjacent > .35)).ravel()
        v += conf*(k-original)
    return np.clip(v,0,1).reshape(prior.shape)


def _boundary_simple(v):
    # A locally positive bilinear mesh is globally one-to-one if its outer
    # polygon is simple. Test all nonadjacent boundary segments, including
    # collinear/touching cases (<= 256 edges).
    p = np.concatenate((v[0], v[1:, -1], v[-1, -2::-1], v[-2:0:-1, 0]))
    end = np.roll(p, -1, axis=0)
    def cross(x, y):
        return x[..., 0]*y[..., 1] - x[..., 1]*y[..., 0]
    edges = end-p
    turn = cross(edges[:, None], p[None] - p[:, None])
    sign = turn * np.roll(turn, -1, axis=1) <= 0
    box_lo, box_hi = np.minimum(p, end), np.maximum(p, end)
    meet = (box_lo[:, None] <= box_hi[None]).all(axis=2)
    intersects = np.triu(sign & sign.T & meet & meet.T, 2)
    intersects[0, -1] = False
    return not np.any(intersects)


def _guard(vertices, displacement):
    area = np.prod(vertices[1, 1] - vertices[0, 0])
    base_ratio = _corner_determinants(vertices + displacement).min(-1) / area
    alpha = 1.
    for _ in range(28):
        candidate = vertices + alpha*displacement
        jac = _corner_determinants(candidate).min(-1) / area
        # Determinant is affine within a bilinear cell: corners certify the
        # entire continuous cell, not just a sparse sample of rendered pixels.
        if np.min(jac) >= .075 and _boundary_simple(candidate):
            return alpha*displacement, dict(folded_cells=int((jac <= 0).sum()),
                min_jacobian_ratio=float(np.min(jac)), guard_scale=alpha,
                proposed_folded_cells=int((base_ratio <= 0).sum()))
        alpha *= .85
    return np.zeros_like(displacement), dict(folded_cells=0, min_jacobian_ratio=1.,
        guard_scale=0., proposed_folded_cells=int((base_ratio <= 0).sum()))


def layered_optimal_seam(canvas_a, canvas_b, mask_a, mask_b, model, *, motion_mask=None):
    """Return the two owners and their seam, using only admissible samples."""
    return _layered_cut(canvas_a, canvas_b, mask_a, mask_b, model, motion_mask=motion_mask)[:3]


def _layered_cut(canvas_a, canvas_b, mask_a, mask_b, model, *, motion_mask=None):
    """Keep stretched B samples out of the cut, without changing camera support.

    Substantial shear can flatten an upright cup even when every Jacobian is
    positive. Treat high-strain B cells as an occlusion wherever A can provide
    an undistorted source. Keep the original union for pyramid blending.
    """
    from .optimal_seam import optimal_seam
    opts = {} if motion_mask is None else dict(motion_mask=motion_mask, bridge_motion=True)
    d = model.displacement
    if d is None:
        return (*optimal_seam(canvas_a, canvas_b, mask_a, mask_b, **opts), None)
    w, h = model.canvas_size
    rows, cols = np.array(d.shape[:2])-1
    strain = _gradient_norms(d, ((w-1)/cols, (h-1)/rows)).astype(np.float32)
    if strain.max() <= .65:
        return (*optimal_seam(canvas_a, canvas_b, mask_a, mask_b, **opts), None)
    risk = cv2.dilate(strain, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    veto = (cv2.resize(risk,(w,h),interpolation=cv2.INTER_LINEAR) > .65) & (mask_a != 0)
    admissible = mask_b.copy()
    admissible[veto] = 0
    owner, _, _ = optimal_seam(canvas_a, canvas_b, mask_a, admissible, **opts)
    owns_b = (mask_b != 0) & ~owner
    # The reliability constraint is not an acquisition hole. Report the whole
    # resulting ownership boundary, including cuts around a veto region.
    k = cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    seam = ((owner & cv2.dilate(owns_b.view(np.uint8), k).view(bool)) |
            (owns_b & cv2.dilate(owner.view(np.uint8), k).view(bool)))
    return owner, owns_b, seam & (mask_a != 0) & (mask_b != 0), veto


def _rigid_fringe(warped, valid, source, source_mask, covered, plane_maps, model, weight):
    """Visibility compositor, not an extra deformation of the certified mesh.

    Where no A pixel exists to cover a severely sheared transition, use actual
    B colors from the two rigid planes and put the near surface in front.
    GrabCut snaps the silhouette prior to edges of the near-plane photograph.
    Leave acquisition coverage and all doubly observed mesh samples untouched.
    """
    w, h = model.canvas_size
    rows, cols = np.array(weight.shape)-1
    cell = ((w-1)/cols, (h-1)/rows)
    strain = _gradient_norms(model.displacement, cell).astype(np.float32)
    if strain.max() < 1.2:
        return 0
    for mat in plane_maps:
        sh, sw = source.shape[:2]
        z = np.array([[0,0,1],[sw-1,0,1],[0,sh-1,1],[sw-1,sh-1,1]]) @ mat[2]
        if z.min() <= 0 <= z.max() or np.linalg.det(mat)/z[0]**3 <= 0:
            return 0
    risk = cv2.resize(cv2.dilate(strain,np.ones((3,3),np.uint8)),(w,h))
    target = (risk > 1.2) & (covered == 0) & (valid != 0)
    rect = cv2.boundingRect(target.view(np.uint8))
    if not rect[2]:
        return 0
    x,y,bw,bh = rect
    pad = int(2*max(cell))+4
    x0,y0,x1,y1 = max(0,x-pad),max(0,y-pad),min(w,x+bw+pad),min(h,y+bh+pad)
    roi = np.s_[y0:y1,x0:x1]
    size = x1-x0,y1-y0
    offset = np.array([[1.,0.,-x0],[0.,1.,-y0],[0.,0.,1.]])
    rigid = [cv2.warpPerspective(source, offset@m, size) for m in plane_maps]
    masks = [cv2.warpPerspective(source_mask,offset@m,size,flags=cv2.INTER_NEAREST) != 0 for m in plane_maps]
    prior = cv2.resize(weight.astype(np.float32),(w,h))[roi]
    cls = np.where(prior < .5, cv2.GC_PR_BGD, cv2.GC_PR_FGD).astype(np.uint8)
    cls[prior < .015] = cv2.GC_BGD
    cls[prior > .985] = cv2.GC_FGD
    cls[~masks[1]] = cv2.GC_BGD
    # Bound graph memory / work independently of native megapixels.
    scale = min(1., 640/max(size))
    small = tuple(max(1, round(s*scale)) for s in size)
    labels = cv2.resize(cls,small,interpolation=cv2.INTER_NEAREST)
    if np.count_nonzero(labels==cv2.GC_FGD)>=10 and np.count_nonzero(labels==cv2.GC_BGD)>=10:
        cv2.grabCut(cv2.resize(rigid[1],small,interpolation=cv2.INTER_AREA),labels,None,
                    np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv2.GC_INIT_WITH_MASK)
        near = cv2.resize((labels%2),size,interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        near = prior >= .5
    replace = target[roi]
    count = 0
    for i, choose in enumerate((~near,near)):
        change = replace & choose & masks[i]
        warped[roi][change] = rigid[i][change]
        count += np.count_nonzero(change)
    return int(count)


def warp_layered_parallax(img_a, img_b, pts_a, pts_b, H_global, canvas_transform, canvas_size,
                          config=None, valid_mask_b=None, *, return_model=False, valid_mask_a=None):
    """Warp B; returns (canvas_b, validity, metrics[, forward landmark model]).

    Use the same optimal seam and multiband stage as the global/APAP renderers.
    Each model RMSE is measured on exactly the same union of both consensuses.
    """
    cfg = config or {}
    a, b = _paired(pts_a, pts_b)
    H, T = np.asarray(H_global, np.float64), np.asarray(canvas_transform, np.float64)
    if any(m.shape != (3, 3) or not np.isfinite(m).all() or np.linalg.matrix_rank(m) < 3 for m in (H,T)):
        raise RegistrationError("Invalid global chart for layered registration")
    w, h = map(int, canvas_size)
    if min(w, h) < 1:
        raise ValueError("Expected positive canvas dimensions")
    G = T @ H
    bh, bw = img_b.shape[:2]
    z = np.array([[0, 0, 1], [bw-1, 0, 1], [bw-1, bh-1, 1], [0, bh-1, 1]]) @ G[2]
    if z.min() <= 0 <= z.max() or np.linalg.det(G) / z[0]**3 <= 0:
        raise RegistrationError("Global chart contains a pole or reverses orientation")
    mask = np.full(img_b.shape[:2], 255, np.uint8) if valid_mask_b is None else np.asarray(valid_mask_b)
    if mask.shape != img_b.shape[:2]:
        raise ValueError("Expected a native B validity mask")
    mask = np.where(mask, 255, 0).astype(np.uint8)
    if valid_mask_a is not None and np.asarray(valid_mask_a).shape != img_a.shape[:2]:
        raise ValueError("Expected a native A validity mask")
    model = APAPModel(H, T, (w, h))
    inside = np.ones(len(a), bool)
    for p, img, valid in ((a,img_a,valid_mask_a), (b,img_b,valid_mask_b)):
        local = ((p >= -.5) & (p < np.array(img.shape[1::-1]) - .5)).all(1)
        if valid is not None:
            pos = np.flatnonzero(local)
            xx, yy = np.floor(p[pos]+.5).astype(np.intp).T
            local[pos] &= np.asarray(valid)[yy,xx] != 0
        inside &= local
    a, b = a[inside], b[inside]
    plane = estimate_dual_planes(a, b, ransac_threshold=cfg.get("ransac_threshold", 3.),
                                 min_secondary=cfg.get("min_secondary", 12))
    bg, fg = plane.inliers1, plane.inliers2
    selected = bg | fg
    def score(model, select):
        d = model.project_b_to_a(b[select]) - a[select]
        return float(np.sqrt(np.mean(np.sum(d*d, axis=1)))) if len(d) else None

    baseline = score(model, selected)
    metrics = dict(warp_mode_applied="homography", primary_inliers=int(bg.sum()),
                   secondary_plane_inliers=int(fg.sum()), rmse_point_count=int(selected.sum()),
                   global_rmse_px=baseline, layered_rmse_px=baseline, folded_cells=0,
                   min_jacobian_ratio=1.)
    def finish(reason=None):
        if reason:
            model.displacement = None
            metrics.update(warp_mode_applied="homography", layered_fallback_reason=reason,
                           folded_cells=0, min_jacobian_ratio=1., layered_rmse_px=baseline)
            warped = cv2.warpPerspective(img_b, G, (w,h))
            valid = cv2.compare(cv2.warpPerspective(mask, G, (w,h)), 127, cv2.CMP_GT)
        else:
            warped, valid = _render(img_b, mask, model)
            source_a = np.full(img_a.shape[:2],255,np.uint8) if valid_mask_a is None else np.where(valid_mask_a,255,0).astype(np.uint8)
            covered = cv2.warpPerspective(source_a,T,(w,h),flags=cv2.INTER_NEAREST)
            metrics["rigid_fringe_pixels"] = _rigid_fringe(warped,valid,img_b,mask,covered,
                    (T@plane.H1,T@plane.H2),model,weight) if img_b.dtype==np.uint8 else 0
            metrics["rigid_fringe_method"] = "B-only H1/H2 visibility composite; not part of the mesh Jacobian"
        result = (warped, valid, metrics)
        return (*result, model) if return_model else result
    if plane.H2 is None:
        return finish(plane.fallback_reason)
    if min(w,h) < 3 or max(w,h,bh,bw) >= 32767:
        return finish("unsupported_remap_size")

    rows, cols = (int(cfg.get(k, 32)) for k in ("grid_rows", "grid_cols"))
    if not (2 <= rows <= 64 and 2 <= cols <= 64):
        raise ValueError("layered grid dimensions must be between 2 and 64 cells")
    xx, yy = np.meshgrid(np.linspace(0,w-1,cols+1), np.linspace(0,h-1,rows+1))
    vertices = np.stack((xx, yy), axis=-1)
    q = vertices.reshape(-1,2)
    bgpts, fgpts = _project(T, a[bg]), _project(T, a[fg])
    weight, method = _support_field(vertices, bgpts, fgpts)
    def local_displacement(plane_h, support):
        # Extend the *residual*, not the raw projectivity, beyond observations:
        # a pole in an unsupported extrapolation must not tear the sky apart.
        pt = np.clip(q, support.min(0), support.max(0))
        inv_layer = G @ np.linalg.inv(T @ plane_h)
        return (_project(inv_layer, pt) - pt).reshape(vertices.shape)
    d1, d2 = local_displacement(plane.H1, bgpts), local_displacement(plane.H2, fgpts)
    texture_weight = _appearance_support(img_a, img_b, (np.linalg.inv(T), np.linalg.inv(T @ plane.H1),
                                             np.linalg.inv(T @ plane.H2)), vertices, weight, valid_mask_a, valid_mask_b)
    # Do not allow a noisy patch classification to reduce the global
    # correction via guard attenuation. The geometric field remains an option.
    raw_texture = d1*(1.-texture_weight[...,None]) + d2*texture_weight[...,None]
    delta, texture_guard = _guard(vertices, raw_texture)
    displacement = d1*(1.-weight[...,None]) + d2*weight[...,None]
    if not np.isfinite(displacement).all():
        return finish("nonfinite_plane_extrapolation")
    model.displacement, guard = _guard(vertices, displacement)
    value = score(model, selected)
    geometry = model.displacement
    model.displacement = delta
    candidate = score(model, selected)
    if (texture_guard["guard_scale"] >= guard["guard_scale"]*.97 and
            np.isfinite(candidate) and candidate <= value*1.15+.15):
        value, guard = candidate, texture_guard
        method += "+patch_votes"
    else:
        model.displacement = geometry
    metrics.update(guard, layered_support_method=method, candidate_rmse_px=value)
    if not np.isfinite(value) or value >= baseline - max(.01, .002*baseline):
        return finish("no_joint_rmse_gain")
    metrics.update(warp_mode_applied="layered_parallax", layered_rmse_px=value,
                   layered_background_rmse_px=score(model,bg), layered_foreground_rmse_px=score(model,fg))
    return finish()

