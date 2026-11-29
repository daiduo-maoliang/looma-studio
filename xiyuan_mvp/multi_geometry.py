"""Order-independent camera graph and bounded, native-sampling panorama warps.

Only small feature rasters are downsampled. Each source is resampled *once*, into
its own footprint on the final canvas, never through an intermediate panorama.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from hashlib import blake2b
from itertools import combinations
import os
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from .errors import CancelledError, RegistrationError


def _wave_plan(valid_mask):
    """Fit a low-frequency centerline to robust bins of real camera coverage.

    A quadratic can describe roll and a shallow arch, but cannot track every
    notch in a camera footprint. Accept it only if *all* supported samples fit
    into a strictly shorter vertical extent after translation.
    """
    h, w = valid_mask.shape
    identity = np.zeros(w, np.int32), h
    if w <= h or w < 16:
        return identity
    valid = valid_mask != 0
    occupied = np.flatnonzero(valid.any(axis=0))
    if len(occupied) < 16:
        return identity
    top = np.argmax(valid, axis=0)
    bottom = h - 1 - np.argmax(valid[::-1], axis=0)
    span = bottom - top + 1
    # Ignore slivers at the corners of individual camera frames during
    # estimation, never during the subsequent copy.
    sample = occupied[span[occupied] >= .45 * np.median(span[occupied])]
    if len(sample) < 8:
        return identity
    x = np.linspace(-1., 1., w)
    bins = np.array_split(sample, min(41, max(5, len(sample)//8)))
    centers = np.array([np.median(x[b]) for b in bins])
    mids = np.array([np.median((top[b]+bottom[b]) / 2) for b in bins])
    weights = np.ones_like(centers)
    for _ in range(3):
        coefs = np.polynomial.polynomial.polyfit(centers, mids, 2, w=weights)
        residual = np.abs(mids - np.polynomial.polynomial.polyval(centers, coefs))
        weights = np.minimum(1., max(1., 2.5*np.median(residual)) / np.maximum(1., residual))
    curve = np.polynomial.polynomial.polyval(x, coefs)
    # Never extrapolate a large distortion based on an ambiguous outline.
    curve *= min(1., min(.35*h, .18*w) / max(1., np.ptp(curve[occupied])))
    dy = np.rint(np.median(curve[occupied]) - curve).astype(np.int32)
    lo = int(np.min((top+dy)[occupied]))
    height = int(np.max((bottom+dy)[occupied])) - lo + 1
    if height >= int(bottom[occupied].max()-top[occupied].min()+1):
        return identity
    return dy-lo, height


def _translate_columns(image, dy, height):
    """Integer gathers in constant-shift strips; no interpolation or wrapping."""
    out = np.zeros((height, image.shape[1], *image.shape[2:]), image.dtype)
    edges = np.r_[0, np.flatnonzero(np.diff(dy))+1, len(dy)]
    for left, right in zip(edges[:-1], edges[1:]):
        shift = int(dy[left])
        y0, y1 = max(0, -shift), min(image.shape[0], height-shift)
        if y1 > y0:
            out[y0+shift:y1+shift, left:right] = image[y0:y1, left:right]
    return out


def straighten_panorama(pano_bgr, valid_mask):
    """Level gentle tilt/arch on a wide panorama without losing a real pixel.

    Returns BGR and mask on the same new grid. The optional coordinate change
    precedes border editing; photographed samples are translated, not resampled.
    """
    if (pano_bgr.dtype != np.uint8 or pano_bgr.ndim != 3 or pano_bgr.shape[2] != 3
            or valid_mask.shape != pano_bgr.shape[:2] or valid_mask.dtype != np.uint8
            or not valid_mask.size):
        raise ValueError("Expected a uint8 BGR panorama and matching uint8 support mask")
    dy, h = _wave_plan(valid_mask)
    return _translate_columns(pano_bgr, dy, h), _translate_columns(valid_mask, dy, h)


def _translate(x, y):
    return np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])


def _homogeneous(points):
    return np.column_stack((points, np.ones(len(points))))


def _frame(shape):
    h, w = shape
    return _translate(-(w - 1) / 2, -(h - 1) / 2) / np.array([max(w, h), max(w, h), 1.])[:, None]


def _border(shape):
    h, w = shape
    x, y = np.linspace(0., w - 1, 97), np.linspace(0., h - 1, 97)
    return np.vstack([np.c_[x, 0*x], np.c_[x, 0*x+h-1], np.c_[0*y, y], np.c_[0*y+w-1, y]])


@dataclass
class _Features:
    small: np.ndarray
    scale: np.ndarray
    key: bytes
    points: np.ndarray | None
    descriptors: np.ndarray | None


def _features(image, method, size):
    h, w = image.shape[:2]
    scale = min(1., size / max(w, h))
    size = max(1, round(w*scale)), max(1, round(h*scale))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    key = blake2b(gray, digest_size=16).digest()
    points = desc = None
    if method != 'loftr':
        det = cv2.ORB_create(5000) if method == 'orb' else cv2.SIFT_create(nfeatures=4000)
        kp, desc = det.detectAndCompute(gray, None)
        points = np.asarray([k.pt for k in kp], np.float32).reshape(-1, 2)
    return _Features(small, np.diag([size[0]/w, size[1]/h, 1.]), key, points, desc)


@dataclass
class _Edge:
    i: int
    j: int
    h: np.ndarray                  # i -> j in native pixel coordinates
    similarity: np.ndarray         # stable extrapolation for non-photographic geometries
    count: int
    sample_a: np.ndarray
    sample_b: np.ndarray


def _edge(i, j, a, b, method, cfg):
    if method == 'loftr':
        from .loftr import detect_matches
        ka, kb, ms, _ = detect_matches(b.small, a.small, cfg)
        src = np.float32([kb[m.queryIdx].pt for m in ms])
        dst = np.float32([ka[m.trainIdx].pt for m in ms])
    else:
        if any(x is None or len(x) < 2 for x in (a.descriptors, b.descriptors)):
            return None
        norm = cv2.NORM_HAMMING if method == 'orb' else cv2.NORM_L2
        pairs = cv2.BFMatcher(norm).knnMatch(a.descriptors, b.descriptors, k=2)
        ratio = float(cfg.get('ratio_test', .76))
        ms = sorted((p[0] for p in pairs if len(p)==2 and p[0].distance < ratio*p[1].distance),
                    key=lambda m: m.distance)
        # Do not count many ambiguous queries matching the same train location.
        seen, unique = set(), []
        for m in ms:
            if m.trainIdx not in seen:
                unique.append(m)
                seen.add(m.trainIdx)
        src = a.points[[m.queryIdx for m in unique]]
        dst = b.points[[m.trainIdx for m in unique]]
    if len(src) < max(8, int(cfg.get('min_matches', 12))):
        return None
    threshold = float(cfg.get('ransac_threshold', 3.))
    H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, threshold,
                                 maxIters=3500, confidence=.999)
    if mask is None or H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        return None
    keep = mask.ravel() != 0
    src, dst = src[keep], dst[keep]
    n = len(src)
    if n < max(8, int(cfg.get('min_inliers', 10))) or n < len(keep) * float(cfg.get('min_inlier_ratio', .18)):
        return None
    for pts, s in ((src, a.small.shape), (dst, b.small.shape)):
        if cv2.contourArea(cv2.convexHull(pts)) < .001 * s[0] * s[1]:
            return None
    # Prefer a simpler model if it explains the inliers to subpixel precision.
    # In particular, a pure translated crop must not acquire projective drift.
    sim = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)[0]
    if sim is None or not np.isfinite(sim).all():
        return None
    sim = np.vstack([sim, [0., 0., 1.]])
    t = np.median(dst-src, axis=0)
    if np.percentile(np.linalg.norm(dst-src-t, axis=1), 75) < .33:
        H = sim = _translate(*(np.where(np.abs(t - np.rint(t)) < .035, np.rint(t), t)))
    elif np.percentile(np.linalg.norm(_homogeneous(src)@sim[:2].T-dst, axis=1), 75) < .5:
        H = sim
    # Reject a folded or mirrored overlap even if a repeated facade voted for it.
    centroid = np.r_[np.mean(src, axis=0), 1.]
    z = H[2] @ centroid
    if abs(z) < 1e-8 or np.linalg.det(H)/z**3 <= 0:
        return None
    unscale = np.linalg.inv(b.scale)
    indices = np.linspace(0, n-1, min(45,n)).astype(int)
    return _Edge(i, j, unscale @ H @ a.scale, unscale @ sim @ a.scale, n,
                 src[indices]/a.scale.diagonal()[:2], dst[indices]/b.scale.diagonal()[:2])


def _cached_weights(cfg):
    """Auto only upgrades a disconnected graph when *local* LoFTR weights exist."""
    explicit = cfg.get('loftr_weights')
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() else None
    variant = str(cfg.get('loftr_pretrained', 'outdoor'))
    if variant not in ('indoor', 'outdoor', 'indoor_new'):
        return None
    checkpoints = Path('hub') / 'checkpoints' / ('loftr_' + variant + '.ckpt')
    roots = [Path(os.environ.get('TORCH_HOME', Path.home() / '.cache' / 'torch')),
             Path(__file__).resolve().parents[1] / 'models' / 'torch']
    return next((root / checkpoints for root in roots if (root / checkpoints).is_file()), None)


def _components(n, edges):
    groups = list(range(n))
    for e in edges:
        left, right = groups[e.i],groups[e.j]
        groups = [left if g == right else g for g in groups]
    return groups


def _tree(n, edges, keys):
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    tree = []
    for e in sorted(edges, key=lambda e: (-e.count, keys[e.i], keys[e.j])):
        a, b = root(e.i), root(e.j)
        if a != b:
            tree.append(e)
            parent[b] = a
    if len(tree) != n - 1:
        raise RegistrationError("多图重叠图不连通：请补充有共同纹理的相邻照片。")
    adj = [[] for _ in range(n)]
    for e in tree:
        adj[e.i].append((e.j, e))
        adj[e.j].append((e.i, e))
    def bfs(start):
        queue = deque([(start, -1, 0, None)])
        out = []
        while queue:
            node, prev, dist, edge = queue.popleft()
            out.append((node, prev, dist, edge))
            for other, e in sorted(adj[node], key=lambda ne: keys[ne[0]]):
                if other != prev:
                    queue.append((other, node, dist+1, e))
        return out
    paths = [bfs(i) for i in range(n)]
    center = min(range(n), key=lambda i: (
        max(x[2] for x in paths[i]), sum(x[2] for x in paths[i]), keys[i]))
    return tree, center, paths[center]


def _compose(bfs, shapes, attribute):
    poses = [None]*len(bfs)
    for node, parent, _, edge in bfs:
        if parent == -1:
            poses[node] = np.eye(3)
        else:
            M = getattr(edge, attribute)
            M = M if node == edge.i else np.linalg.inv(M)
            # Homogeneous sign is meaningful after lifting onto the cylinder.
            # Both cameras view an ordinary finite overlap (forward hemisphere).
            h, w = shapes[node]
            depth = M[2] @ [(w-1)/2, (h-1)/2, 1.]
            if not np.isfinite(depth) or abs(depth)<1e-9:
                raise RegistrationError('多图相邻帧变换不稳定。')
            poses[node] = poses[parent] @ (M / depth)
    return poses


def _common_focal(tree, shapes):
    """Estimate a common focal/long-edge ratio from the orthogonality of rotations.

    Scale-free calibration: K_j^-1 H_ij K_i should have three equal singular
    values. Robust aggregate and a weak log-focal prior stabilize small pans.
    Supports mixed native resolutions from the same camera.
    """
    trial = np.geomspace(.42, 3., 81)
    errors = []
    for e in tree:
        H = _frame(shapes[e.j]) @ e.h @ np.linalg.inv(_frame(shapes[e.i]))
        v = np.broadcast_to(H,(len(trial),3,3)).copy()
        v[:, :2, 2] /= trial[:, None]
        v[:, 2, :2] *= trial[:, None]
        sv = np.linalg.svd(v, compute_uv=False)
        errors.append(np.log(sv[:, 0]/sv[:, -1]))
    cost = np.median(errors, axis=0) + .007*np.abs(np.log(trial/1.05))
    return trial[int(np.argmin(cost))]


def _lift(H, reference, focal):
    h, w = reference
    k_inv = np.diag([1./focal, 1./focal, 1.]) @ _translate(-(w-1)/2, -(h-1)/2)
    return k_inv @ H


def _level_cylinder(images, matrices, order):
    """Recover vertical vanishing direction from long lines on several cameras.

    A cylinder erected on a tilted reference camera curves building columns.
    Vertical candidates vote in *reference-ray* coordinates, weighted by their
    apparent length. Weak/inconsistent Manhattan evidence leaves the camera
    alone. Bound pitch to avoid moving the cylinder pole into an elevated view.
    """
    normals, weights = [], []
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
    for i in order:
        im = images[i]
        h,w = im.shape[:2]
        factor = min(1., 600/max(w,h))
        small = cv2.resize(im,(max(1,round(w*factor)),max(1,round(h*factor))),
                           interpolation=cv2.INTER_AREA)
        lines = detector.detect(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY))[0]
        if lines is None:
            continue
        a,b = lines.reshape(-1,4).reshape(-1,2,2).transpose(1,0,2)
        dx,dy = (a-b).T
        length = np.hypot(dx,dy)
        keep = (np.abs(dy) > 1.8*np.abs(dx)) & (length>max(small.shape[:2])*.045)
        hits = np.flatnonzero(keep)[np.argsort(-length[keep])[:90]]
        if len(hits)<2:
            continue
        scale = np.array([w/small.shape[1],h/small.shape[0]])
        ray_a = _homogeneous(a[hits]*scale) @ matrices[i].T
        ray_b = _homogeneous(b[hits]*scale) @ matrices[i].T
        n = np.cross(ray_a,ray_b)
        normals.extend(n/np.maximum(1e-12,np.linalg.norm(n,axis=1,keepdims=True)))
        weights.extend(np.sqrt(length[hits]))
    if len(normals)<16:
        return np.eye(3)
    N,W = np.asarray(normals), np.asarray(weights)
    # Local generator; feature matching and the caller's RNG state are untouched.
    pairs = np.random.default_rng(20261128).integers(0,len(N),(450,2))
    v = np.cross(N[pairs[:,0]], N[pairs[:,1]])
    length = np.linalg.norm(v,axis=1)
    v /= np.maximum(1e-12,length[:,None])
    v = v[(length>.13) & (np.abs(v[:,0])<.36) & (np.abs(v[:,1])>.55)]
    if not len(v):
        return np.eye(3)
    residual = np.abs(v @ N.T)
    vote = np.sum((residual<.021)*W,axis=1)
    if vote.max() < .4*W.sum():
        return np.eye(3)
    good = residual[np.argmax(vote)]<.025
    up = np.linalg.svd(N[good]*np.sqrt(W[good,None]), full_matrices=False)[2][-1]
    up *= np.sign(up[1])
    up[2] = np.clip(up[2],-.46,.46)
    up /= np.linalg.norm(up)
    right = np.cross(up,[0,0,1])
    right /= np.linalg.norm(right)
    return np.stack([right, up, np.cross(right, up)])


def _curve(rays, focal, origin_angle, equidistant=False):
    x,y,z = rays.T
    angle = np.arctan2(x,z)
    angle = origin_angle + (angle - origin_angle + np.pi) % (2*np.pi) - np.pi
    radius = np.maximum(1e-10, np.hypot(x,z))
    # Equidistant cylindrical latitude avoids tan(latitude) singular magnification
    # on multi-row sweeps (e.g. roof-to-street). Horizontal mapping is unchanged.
    latitude = np.arctan2(y,radius) if equidistant else y/radius
    return np.c_[focal*angle, focal*latitude]


@dataclass
class Geometry:
    size: tuple[int, int]
    center: int
    order: list[int]
    traversal: list[int]
    tree_edges: list[tuple[int, int, int]]
    projection: str
    transforms: list[np.ndarray] | None
    scale: float
    focal: float | None
    _matrices: list[np.ndarray]
    _boxes: list[tuple[int,int,int,int]]
    _offset: np.ndarray
    _shapes: list[tuple[int,int]]
    native_homographies: list[np.ndarray]
    match_image: np.ndarray
    vertical_model: str

    @property
    def warp_pixels(self):
        """Summed allocations for compact per-frame BGR patches and their masks."""
        return sum(w*h for _, _, w, h in self._boxes)

    def warp(self, index, image):
        """Return x, y, uint8 BGR, and a separate 0/255 support mask of this ROI."""
        x, y, w, h = self._boxes[index]
        if image.shape[:2] != self._shapes[index]:
            raise ValueError('warp input does not match the registered frame size')
        M = self._matrices[index]
        if self.projection != 'cylindrical':
            local = _translate(-x,-y) @ self.transforms[index]
            patch = cv2.warpPerspective(image, local, (w,h), borderMode=cv2.BORDER_REPLICATE)
            mask = cv2.warpPerspective(np.full(image.shape[:2],255,np.uint8), local, (w,h),
                                       flags=cv2.INTER_NEAREST)
            return x, y, patch, mask
        # Arithmetic is O(strip*width), not O(panorama*frames); all masks track
        # geometry, never image brightness. Negative ray depth is behind camera.
        sh, sw = image.shape[:2]
        inv = np.linalg.inv(M).astype(np.float32)
        f = self.focal
        angles = ((np.arange(x,x+w)/self.scale+self._offset[0])/f).astype(np.float32)
        sx, cz = np.sin(angles), np.cos(angles)
        components = [a*sx+c*cz for a,_,c in inv]
        patch = np.empty((h,w,3), np.uint8)
        mask = np.empty((h,w), np.uint8)
        for i in range(0, h, 128):
            span = slice(i,min(h,i+128))
            v = (((np.arange(y+span.start,y+span.stop)/self.scale+self._offset[1])/f)
                 .astype(np.float32)[:,None])
            if self.vertical_model == 'equidistant':
                v = np.tan(v)
            a,b,d = [term+row[1]*v for term,row in zip(components,inv)]
            with np.errstate(divide='ignore', invalid='ignore'):
                u, v = a/d, b/d
            valid = (d>0) & (u>=-.5) & (u<sw-.5) & (v>=-.5) & (v<sh-.5)
            mask[span] = valid.astype(np.uint8)*255
            patch[span] = cv2.remap(image,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        return x, y, patch, mask


def _match_preview(images, edge):
    halves = []
    for i, points in ((edge.i,edge.sample_a),(edge.j,edge.sample_b)):
        im = images[i]
        h,w = im.shape[:2]
        scale = min(1., 500/w, 360/h)
        preview = cv2.resize(im,(max(1,round(w*scale)),max(1,round(h*scale))),
                             interpolation=cv2.INTER_AREA)
        halves.append((preview,np.rint(points*scale).astype(int)))
    (a,pa),(b,pb) = halves
    out = np.zeros((max(len(a),len(b)),a.shape[1]+b.shape[1],3),np.uint8)
    out[:len(a),:a.shape[1]],out[:len(b),a.shape[1]:] = a,b
    for j,(p,q) in enumerate(zip(pa,pb)):
        color = (60+(37*j)%180, 120+(23*j)%136, 35+(73*j)%210)
        end = (int(q[0]+a.shape[1]),int(q[1]))
        cv2.line(out,tuple(p),end,color,1,cv2.LINE_AA)
        cv2.circle(out,tuple(p),2,color,-1,cv2.LINE_AA)
        cv2.circle(out,end,2,color,-1,cv2.LINE_AA)
    return out


def build_geometry(images: Sequence[np.ndarray], *, projection='auto', max_canvas_pixels=20_000_000,
                   max_canvas_side=14000, registration_config=None,
                   cancelled: Callable[[],bool] | None=None) -> Geometry:
    """Match all pairs, build a maximum-inlier spanning tree, and center its warp.

    Auto leaves scans/translations planar; wider rotating sweeps get calibrated
    cylindrical coordinates. Unstable fits are regularized *before* computing a
    canvas, which is separately bounded in area and longest dimension.
    """
    if not 2 <= len(images) <= 12:
        raise ValueError('Expected 2–12 images')
    if projection not in ('auto','planar','cylindrical'):
        raise ValueError('Unknown panorama projection: '+str(projection))
    if not (1 <= max_canvas_pixels <= 100_000_000 and 1 <= max_canvas_side <= 24000):
        raise ValueError('Invalid panorama canvas budget')
    cfg = dict(registration_config or {})
    method = cfg.get('method', 'sift')
    if method == 'auto':
        method = 'sift'
    if method not in ('sift', 'orb', 'loftr'):
        raise ValueError('Unknown panorama matcher: '+str(method))
    shapes = []
    for im in images:
        if (not isinstance(im,np.ndarray) or im.dtype != np.uint8 or im.ndim != 3 or im.shape[2]!=3
                or min(im.shape[:2])<8 or max(im.shape[:2])>=32767):
            raise ValueError('Expected uint8 BGR frames with sides in [8,32766]')
        shapes.append(im.shape[:2])
    def check():
        if cancelled and cancelled():
            raise CancelledError('已取消多图拼接。')
    feats = []
    for im in images:
        check()
        feats.append(_features(im, method, min(1400, int(cfg.get('max_feature_size', 1152)))))
    keys = [f.key for f in feats]
    edges = []
    pairs = list(combinations(sorted(range(len(images)), key=lambda i: keys[i]), 2))
    for i,j in pairs:
        check()
        edge = _edge(i,j,feats[i],feats[j],method,cfg)
        if edge is not None:
            edges.append(edge)
    if cfg.get('method') == 'auto':
        groups = _components(len(images), edges)
        if len(set(groups)) > 1 and (weights := _cached_weights(cfg)) is not None:
            local_cfg = {**cfg, 'loftr_weights': str(weights)}
            for i, j in pairs:
                if groups[i] == groups[j]:
                    continue
                check()
                edge = _edge(i,j,feats[i],feats[j],'loftr',local_cfg)
                if edge is not None:
                    edges.append(edge)
    del feats
    tree, center, bfs = _tree(len(images),edges,keys)
    poses = _compose(bfs,shapes,'h')
    ref = shapes[center]
    f = _common_focal(tree,shapes)*max(ref)
    centers = [np.r_[(w-1)/2,(h-1)/2,1.] for h,w in shapes]
    borders = [_homogeneous(_border(s)) for s in shapes]
    # Test poles & extreme perspective *before* converting bounds to integers.
    def plane():
        outlines, origins, stretch = [], [], 1.
        for H, boundary, middle, shape in zip(poses,borders,centers,shapes):
            p = boundary @ H.T
            z = p[:,2:]
            if z.min()<=1e-7:
                return [], [], np.inf
            xy = p[:,:2]/z
            q = H @ middle
            outlines.append(xy)
            origins.append(q[:2]/q[2])
            nominal = np.array(shape[::-1])*max(ref)/max(shape)
            stretch = max(stretch, float(np.max(np.ptp(xy,axis=0)/nominal)), float(z.max()/z.min()))
        return outlines, origins, stretch
    outlines, origins, stretch = plane()
    mode = 'planar'
    perspective = max(np.linalg.norm((_frame(shapes[e.j]) @ e.h @
                      np.linalg.inv(_frame(shapes[e.i])))[2,:2]) for e in tree)
    curved = projection == 'cylindrical' or (projection == 'auto' and
             (stretch > 1.55 or (len(images)>=4 and perspective > .045)))
    matrices = poses
    equidistant = False
    if curved:
        mode = 'cylindrical'
        matrices = [_lift(H,ref,f) for H in poses]
        leveling = _level_cylinder(images, matrices, sorted(range(len(images)),key=lambda i:keys[i]))
        matrices = [leveling @ M for M in matrices]
        elevation = []
        for boundary,M in zip(borders,matrices):
            x,y,z = (boundary @ M.T).T
            elevation.append(np.max(np.abs(np.arctan2(y,np.hypot(x,z)))))
        equidistant = max(elevation) > np.deg2rad(48.)
        angles = {}
        outlines, origins = [None]*len(images), [None]*len(images)
        for i, parent, _, _ in bfs:
            r = matrices[i] @ centers[i]
            angle = np.arctan2(r[0],r[2])
            if parent>=0:
                angle += 2*np.pi*np.rint((angles[parent]-angle)/(2*np.pi))
            angles[i] = angle
            outlines[i] = _curve(borders[i] @ matrices[i].T, f, angle, equidistant)
            origins[i] = _curve(r[None], f, angle, equidistant)[0]
        # A cylindrical pole inside an almost vertical view is not usable.
        excessive = any(np.max(np.ptp(q, axis=0)/(np.array(s[::-1])*max(ref)/max(s))) > 3.5
                        for q,s in zip(outlines,shapes))
    else:
        excessive = stretch > 3.
    if excessive:
        mode = 'similarity'
        matrices = poses = _compose(bfs,shapes,'similarity')
        outlines, origins, _ = plane()
    all_points = np.vstack(outlines)
    if not np.isfinite(all_points).all():
        raise RegistrationError('多图变换数值异常。')
    lo = np.floor(all_points.min(axis=0)) - 1
    hi = np.ceil(all_points.max(axis=0)) + 2
    ext = hi-lo
    if min(ext)<=0 or max(ext)>1e7:
        raise RegistrationError('多图投影范围异常。')
    scale = min(1., max_canvas_side/max(ext), np.sqrt(max_canvas_pixels/np.prod(ext)))
    # Floor strictly enforces both budgets, including at rounding boundaries.
    size = tuple(int(x) for x in np.maximum(1, np.floor(ext*scale)))
    boxes = []
    for xy in outlines:
        pixels = (xy-lo)*scale
        a = np.maximum(0, np.floor(pixels.min(axis=0)).astype(int)-1)
        b = np.minimum(size,np.ceil(pixels.max(axis=0)).astype(int)+2)
        if np.any(b<=a):
            raise RegistrationError('多图配准得到空投影。')
        boxes.append(tuple(map(int, [*a, *(b-a)])))
    coords = np.asarray(origins)
    axis = int(np.argmax(np.ptp(coords,axis=0)))
    order = sorted(range(len(images)),key=lambda i:(coords[i, axis], coords[i,1-axis], keys[i]))
    T = np.diag([scale,scale,1.]) @ _translate(*-lo)
    transforms = [T@H for H in poses] if mode!='cylindrical' else None
    return Geometry(size, center, order, [i for i,_,_,_ in bfs], [(e.i,e.j,e.count) for e in tree],
                    mode, transforms, scale, f if mode=='cylindrical' else None, matrices, boxes, lo, shapes, poses,
                    _match_preview(images,bfs[1][3]), 'equidistant' if equidistant else 'rectilinear')
