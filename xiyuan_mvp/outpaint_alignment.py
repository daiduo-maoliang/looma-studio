"""Correct small geometry drift in a generated square using photographed context only."""
from __future__ import annotations

import cv2
import numpy as np


def _initial_similarity(target, generated, alpha):
    """Estimate only a near-identity initialization; reject anisotropy and large motion."""
    identity = np.eye(2, 3, dtype=np.float32)
    detector = cv2.SIFT_create(nfeatures=4500)
    a, da = detector.detectAndCompute(target, cv2.erode(alpha, np.ones((9, 9), np.uint8)))
    b, db = detector.detectAndCompute(generated, None)
    if da is None or db is None or len(da) < 32 or len(db) < 32:
        return identity
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [one for one, two in pairs if one.distance < .75*two.distance]
    if len(good) < 32:
        return identity
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    sim, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if sim is None or inliers is None:
        return identity
    accepted = inliers.ravel() != 0
    if (accepted.sum() < max(32, .4*len(src)) or np.ptp(src[accepted], axis=0).min() < 100
            or not .97 < np.hypot(*sim[0, :2]) < 1.03 or abs(sim[0, 1]) > .03
            or np.max(np.abs(sim[:, 2])) > 32):
        return identity
    return sim.astype(np.float32)


def align_generated_tile(image, alpha, generated):
    """Inverse-map the *generated* tile, never alter or return a warped real photograph.

    Work only on the bounded model grid. Confident NCC patches on the real side
    constrain a smooth residual displacement. Keep identity unless the warp improves
    a near-edge band, including the immediate 4-14px strip (never a patch center).
    """
    info = {"applied": False, "matches": 0}
    if image.shape[:2] != (1024, 1024) or alpha.shape != image.shape[:2]:
        return generated, info
    # Ignore untextured/no-evidence cases before feature extraction.
    distance = cv2.distanceTransform((alpha != 0).astype(np.uint8), cv2.DIST_L2, 3)
    near = (distance > 4) & (distance < 80)
    close = near & (distance < 14)
    if np.count_nonzero(close) < 120 or np.count_nonzero(near) < 600:
        return generated, info
    src_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gen_gray = cv2.cvtColor(generated, cv2.COLOR_BGR2GRAY)
    # No features from the invalid black silhouette: every full 31x31 NCC
    # measurement must lie inside real support.
    safe = cv2.erode(alpha, np.ones((31, 31), np.uint8))
    eligible = (distance > 16) & (distance < 160) & (safe != 0)
    corners = cv2.goodFeaturesToTrack(src_gray, maxCorners=1500, qualityLevel=.003, minDistance=7,
                                      mask=eligible.astype(np.uint8))
    if corners is None or len(corners) < 32:
        return generated, info
    sim = _initial_similarity(src_gray, gen_gray, alpha)
    affine = cv2.warpAffine(gen_gray, sim, (1024,1024), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE)
    pts, residuals = [], []
    for x, y in np.rint(corners[:, 0]).astype(int):
        if x < 16 or x > 1007 or y < 16 or y > 1007:
            continue
        l,t,r,b = max(0,x-54),max(0,y-54),min(1024,x+55),min(1024,y+55)
        scores = cv2.matchTemplate(affine[t:b,l:r], src_gray[y-15:y+16,x-15:x+16], cv2.TM_CCOEFF_NORMED)
        _, best, _, (i,j) = cv2.minMaxLoc(scores)
        if best < .65:
            continue
        scores[max(0,j-6):j+7,max(0,i-6):i+7] = -1
        if best - scores.max() < .08:
            continue  # Nonunique or repetitive structure.
        pts.append((x,y))
        residuals.append((i+l+15-x, j+t+15-y))
    info["matches"] = len(pts)
    if len(pts) < 32:
        return generated, info
    pts = np.float32(pts)
    delta = np.float32(residuals)
    # A 65x65 regular grid extrapolates only modest deformations beyond support.
    axis = np.linspace(0., 1023., 65, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis,axis), axis=-1)
    field = np.zeros_like(grid)
    for nodes,row in zip(grid, field):
        r2 = np.sum((nodes[:,None]-pts[None])**2,axis=2)
        k = np.argpartition(r2,6,axis=1)[:,:7]
        offsets = delta[k]
        median = np.median(offsets,axis=1,keepdims=True)
        weights = np.exp(-.5*(np.take_along_axis(r2,k,axis=1)/60**2 +
                               np.sum((offsets-median)**2,axis=2)/6**2))
        row[:] = np.sum(offsets*weights[:,:,None],axis=1)/(weights.sum(axis=1)[:,None]+.01)
    field = cv2.GaussianBlur(field, (3,3), .9)
    src = (grid+field) @ sim[:,:2].T + sim[:,2]
    # Suppress extreme local strain (e.g. an isolated false match).
    if (np.linalg.norm(np.diff(src-grid, axis=0),axis=2).max() > 14 or
            np.linalg.norm(np.diff(src-grid, axis=1),axis=2).max() > 14):
        return generated, info
    dyx = cv2.resize(src-grid,(1024,1024),interpolation=cv2.INTER_CUBIC)
    if np.max(np.abs(dyx)) < .75:
        return generated, info
    dyx[:,:,0] += np.arange(1024,dtype=np.float32)
    dyx[:,:,1] += np.arange(1024,dtype=np.float32)[:,None]
    candidate = cv2.remap(generated,dyx,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # Some scene structures cannot be corresponded reliably (leaves, shadows).
    # A measurable improvement is required *before* Lab anchoring/compositing.
    ref = cv2.GaussianBlur(image,(5,5),0)
    def errors(tile):
        err = cv2.absdiff(ref,cv2.GaussianBlur(tile,(5,5),0))
        return float(err[near].mean()), float(err[close].mean())
    before, close_before = errors(generated)
    after, close_after = errors(candidate)
    info.update(ring_before=round(before,3),ring_candidate=round(after,3))
    if before-after >= max(.5,.035*before) and close_after <= close_before:
        info["applied"] = True
        return candidate, info
    return generated, info

