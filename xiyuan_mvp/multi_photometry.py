"""Photometry and measured baselines for registered, compact panorama patches."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class Patch:
    """An image and its 0/255 support at an integer canvas offset."""
    x: int
    y: int
    image: np.ndarray
    mask: np.ndarray

    @property
    def right(self):
        return self.x + self.mask.shape[1]

    @property
    def bottom(self):
        return self.y + self.mask.shape[0]

    def region(self, x, y, right, bottom, step=1):
        return np.s_[y-self.y:bottom-self.y:step, x-self.x:right-self.x:step]


def exposure_gains(patches, *, return_luts=False):
    """Brown–Lowe intensity equations on *all* supported intersections.

    Reject clipped samples and robustly trim moving/parallax outliers in ratio
    space. Area-weighted observations constrain relative gains; Tikhonov and
    a unit-mean gauge prevent the zero solution and overall exposure drift.
    The diagnostic is computed on the untrimmed samples, including clipping.
    """
    n = len(patches)
    rows, observations = [[] for _ in range(3)], []
    for i, a in enumerate(patches):
        for j in range(i):
            b = patches[j]
            l, t, r, d = max(a.x,b.x), max(a.y,b.y), min(a.right,b.right), min(a.bottom,b.bottom)
            if r <= l or d <= t:
                continue
            step = max(1, math.ceil(math.sqrt((r-l)*(d-t) / 32768)))
            ia, ib = a.region(l,t,r,d,step), b.region(l,t,r,d,step)
            ok = (a.mask[ia] & b.mask[ib]) != 0
            if np.count_nonzero(ok) < 12:
                continue
            aa, bb = a.image[ia][ok], b.image[ib][ok]
            observations.append((i, j, aa, bb, step**2))
            for c in range(3):
                u, v = aa[:, c].astype(float), bb[:, c].astype(float)
                valid = (u > 7) & (v > 7) & (u < 248) & (v < 248)
                if np.count_nonzero(valid) < 12:
                    continue
                u, v = u[valid], v[valid]
                log_ratio = np.log(u/v)
                dist = np.abs(log_ratio - np.median(log_ratio))
                keep = dist <= max(.045, 3 * 1.4826 * np.median(dist))
                # Scale DN to comparable magnitudes across data and priors.
                row = np.zeros(n)
                row[i], row[j] = u[keep].mean()/128, -v[keep].mean()/128
                rows[c].append((row, int(np.count_nonzero(keep)) * step**2))

    gains = np.ones((n, 3))
    for c, equations in enumerate(rows):
        if not equations:
            continue
        weights = np.array([w for _, w in equations], dtype=float)
        A = np.stack([row for row, _ in equations]) * np.sqrt(weights / weights.max())[:,None]
        anchors = .018 * np.eye(n)
        design = np.vstack([A, anchors, np.ones(n)])
        target = np.r_[np.zeros(len(A)), np.full(n, .018), float(n)]
        gains[:, c] = np.clip(np.linalg.lstsq(design, target, rcond=None)[0], .45, 2.2)
    # All cameras use ONE highlight response after the linear solve. Hard
    # clipping a brightened sky destroys cloud detail even if overlap means
    # are perfect. Estimate headroom on full source supports (not overlaps).
    peak = 255.
    for p,g in zip(patches,gains):
        stride = max(1, math.ceil(math.sqrt(p.mask.size/48000)))
        samples = p.image[::stride,::stride][p.mask[::stride,::stride]!=0]
        if len(samples):
            peak = max(peak, float(np.percentile(samples*g,99.95,axis=0).max()))
    knee = max(140., 245.-.75*(peak-255.))
    luts = []
    for g in gains:
        u = np.arange(256)[:,None]*g
        if peak>255.5:
            # C1 shoulder at the knee, reaching 255 at the robust peak.
            v = np.maximum(0.,u-knee)
            u = np.minimum(u,knee)+v/(1.+v*(1/(255.-knee)-1/(peak-knee)))
        luts.append(np.clip(np.rint(u),0,255).astype(np.uint8)[:,None,:])
    before = after = count = 0.
    for i, j, aa, bb, weight in observations:
        area = len(aa)*weight
        before += area*np.abs(aa.mean(0)-bb.mean(0)).mean()
        ac = cv2.LUT(aa[:,None],luts[i]).mean(axis=(0,1))
        bc = cv2.LUT(bb[:,None],luts[j]).mean(axis=(0,1))
        after += area*np.abs(ac-bc).mean()
        count += area
    metrics = {"exposure_dn_before": before/max(count,1), "exposure_dn_after": after/max(count,1),
               "exposure_overlap_pairs": len(observations),"sequence_highlight_peak": peak,
               "sequence_highlight_knee": knee if peak>255.5 else None}
    return (gains,metrics,luts) if return_luts else (gains,metrics)


def smooth_color_fields(patches, size, luts):
    """Consensus for the very lowest band in smooth shared surfaces (e.g. sky).

    A single gain cannot compensate for vignetting that changes across a
    frame. Estimate small signed color corrections on a <= 720px long-edge
    canvas. Distance weighting takes corrections to zero in exclusive regions.
    Local contrast and cross-view agreement gates reject textures and motion.
    """
    scale = min(1.,720/max(size))
    gw,gh = (max(1,int(math.ceil(k*scale))) for k in size)
    sums,mass = np.zeros((gh,gw,3),np.float32),np.zeros((gh,gw),np.float32)
    data = []
    for p,lut in zip(patches,luts):
        x,y = int(p.x*scale),int(p.y*scale)
        r,b = min(gw,math.ceil(p.right*scale)),min(gh,math.ceil(p.bottom*scale))
        dims = (r-x,b-y)
        small = cv2.LUT(cv2.resize(p.image,dims,interpolation=cv2.INTER_AREA),lut).astype(np.float32)
        support = cv2.resize(p.mask,dims,interpolation=cv2.INTER_AREA) > 220
        avg = cv2.GaussianBlur(small,(0,0),1.8)
        var = cv2.GaussianBlur(small*small,(0,0),1.8)-avg*avg
        contrast = np.sqrt(np.maximum(var.max(axis=2),0))
        confidence = np.clip((14.-contrast)/9.,0.,1.) * support
        pad = cv2.copyMakeBorder(support.view(np.uint8),1,1,1,1,cv2.BORDER_CONSTANT,value=0)
        weight = cv2.distanceTransform(pad,cv2.DIST_L2,3)[1:-1,1:-1]*confidence
        roi = np.s_[y:b,x:r]
        sums[roi] += avg*weight[...,None]
        mass[roi] += weight
        data.append((roi,confidence,avg))
    consensus = sums/np.maximum(mass[...,None],1e-8)
    fields = []
    for roi,confidence,avg in data:
        delta = consensus[roi]-avg
        gate = np.clip((40.-np.abs(delta).max(axis=2))/18.,0.,1.)
        delta *= (confidence*gate*(mass[roi]>0))[...,None]
        delta = cv2.GaussianBlur(delta,(0,0),1.3)
        fields.append((np.rint(delta)+128).astype(np.uint8))
    return fields


def feather_reference(patches, crop, checkpoint):
    """N-way raw-source distance feather; no gains and no recursive rewarps.

    RGB float accumulation is strip-local. Distances are compact integer maps
    (1/8 pixel precision near the edge), not N full-canvas float pyramids.
    """
    left, top, right, bottom = crop
    weights = []
    for p in patches:
        padded = cv2.copyMakeBorder(p.mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1,1:-1]
        np.minimum(dist, 8191, out=dist)
        weights.append(np.rint(dist*8).astype(np.uint16))
    out = np.empty((bottom-top, right-left, 3), np.uint8)
    for y in range(top,bottom,128):
        checkpoint()
        end = min(bottom,y+128)
        accum = np.zeros((end-y,right-left,3),np.float32)
        mass = np.zeros(accum.shape[:2],np.float32)
        for p, dist in zip(patches,weights):
            l,t,r,b = max(left,p.x), max(y,p.y), min(right,p.right), min(end,p.bottom)
            if l>=r or t>=b:
                continue
            src = p.region(l,t,r,b)
            dest = np.s_[t-y:b-y,l-left:r-left]
            w = dist[src].astype(np.float32)
            accum[dest] += p.image[src]*w[...,None]
            mass[dest] += w
        np.divide(accum, np.maximum(mass,1)[...,None], out=accum)
        out[y-top:end-top] = np.rint(accum).astype(np.uint8)
    return out


def _grad_at(image, y, x):
    # Native 3x3 Sobel / 8 in luminance DN. Normalize both outputs and *the
    # very same* source reference to 128 DN, making the proxy gain invariant.
    dx, dy, mean = (np.zeros(len(y), np.float32) for _ in range(3))
    for j in (-1,0,1):
        for i in (-1,0,1):
            values = image[y+j,x+i]
            gray = cv2.cvtColor(values[:,None], cv2.COLOR_BGR2GRAY).ravel()
            dx += (i*(2-abs(j)))*gray.astype(np.float32)
            dy += (j*(2-abs(i)))*gray.astype(np.float32)
            mean += gray
    factor = 16/np.maximum(mean/9,16)
    return np.stack([dx*factor,dy*factor],axis=1)


def gradient_residual(patches, crop, region, baseline, final):
    """Nearest single-source gradient on identical textured overlap sites.

    A feathered double edge has a slope matching neither source. This proxy
    does not claim to measure motion ground truth or detect repeated objects.
    """
    h,w = region.shape
    step = max(1, math.ceil(math.sqrt(h*w/180000)))
    yy,xx = np.nonzero(region[1:h-1:step,1:w-1:step])
    y, x = yy*step+1, xx*step+1
    if not y.size:
        return {"ghost_gradient_before": 0., "ghost_gradient_after": 0., "ghost_sample_count": 0}
    refs = [_grad_at(im,y,x) for im in (baseline,final)]
    best = np.full((2,len(y)),np.inf,np.float32)
    texture = np.zeros(len(y),np.float32)
    supports = np.zeros(len(y),np.uint8)
    for p in patches:
        px,py = x+crop[0]-p.x,y+crop[1]-p.y
        ix = np.flatnonzero((px>0)&(py>0)&(px<p.mask.shape[1]-1)&(py<p.mask.shape[0]-1))
        if not ix.size:
            continue
        ok = np.ones(len(ix),bool)
        for j in (-1,0,1):
            for i in (-1,0,1):
                ok &= p.mask[py[ix]+j,px[ix]+i] != 0
        ix = ix[ok]
        if not ix.size:
            continue
        ref = _grad_at(p.image,py[ix],px[ix])
        supports[ix] += 1
        texture[ix] = np.maximum(texture[ix],np.linalg.norm(ref,axis=1))
        for k,g in enumerate(refs):
            best[k,ix] = np.minimum(best[k,ix],np.linalg.norm(g[ix]-ref,axis=1))
    keep = (supports>=2)&(texture>=4.)
    means = best[:,keep].mean(axis=1) if keep.any() else (0.,0.)
    return {"ghost_gradient_before": float(means[0]), "ghost_gradient_after": float(means[1]),
            "ghost_sample_count": int(keep.sum())}
