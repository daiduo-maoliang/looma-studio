"""Comparators and paired, held-out measurements (pixel-centred B -> A)."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from skimage.metrics import structural_similarity
from xiyuan_mvp.lens_undistort import distort_points_radial, undistort_points_radial
from .geometry import corners, grid, project, radial, sample


@dataclass
class Fit:
    H: np.ndarray | None
    a: np.ndarray  # inlier coordinates in A
    b: np.ndarray
    matches: int
    rmse: float | None
    elapsed_ms: float

    def summary(self) -> dict:
        return dict(accepted=self.H is not None, matches=self.matches, inliers=len(self.a),
                    inlier_ratio=len(self.a)/max(1,self.matches), rmse_px=self.rmse,
                    elapsed_ms=self.elapsed_ms, H_b_to_a=self.H.tolist() if self.H is not None else None)


def sift(a: np.ndarray, b: np.ndarray, ma: np.ndarray|None = None, mb: np.ndarray|None = None) -> Fit:
    """Repository default: up to 8000 standard SIFT, BF ratio .75, 4px RANSAC.

    Apply the default gates (12 / 8 / .25). Preserve counts of rejected models,
    rather than dropping failed cases or reporting the failure as a perfect fit.
    """
    start=perf_counter()
    detector=cv2.SIFT_create(nfeatures=8000)
    ka,da=detector.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),ma)
    kb,db=detector.detectAndCompute(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),mb)
    pa=pb=np.empty((0,2),"f")
    H,rmse,n=None,None,0
    if da is not None and db is not None and len(da)>=2:
        pairs=cv2.BFMatcher(cv2.NORM_L2).knnMatch(db,da,k=2)
        matches=sorted((r[0] for r in pairs if len(r)==2 and r[0].distance<.75*r[1].distance),key=lambda x:x.distance)
        n=len(matches)
        if n>=4:
            aa=np.float32([ka[m.trainIdx].pt for m in matches])
            bb=np.float32([kb[m.queryIdx].pt for m in matches])
            H,mask=cv2.findHomography(bb,aa,cv2.RANSAC,4.)
            if H is not None and mask is not None:
                pa,pb=aa[mask.ravel()!=0],bb[mask.ravel()!=0]
                if len(pa):
                    rmse=float(np.sqrt(np.mean(np.sum((pa-project(pb,H))**2,axis=1))))
            if n<12 or len(pa)<8 or len(pa)/n<.25:
                H=None
    return Fit(H,pa,pb,n,rmse,1000*(perf_counter()-start))


def truth_eval(f: Fit, H: np.ndarray, shape: tuple) -> dict:
    # Use one vote per rounded pixel site on BOTH images, including baseline.
    sa,sb=set(),set()
    for a,b in zip(f.a,f.b):
        ia,ib=tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int))
        if ia not in sa and ib not in sb and np.linalg.norm(a-project(b,H))<=3.:
            sa.add(ia)
            sb.add(ib)
    corner=None
    if f.H is not None:
        c=corners(shape[1],shape[0])
        corner=float(np.sqrt(np.mean(np.sum((project(c,f.H)-project(c,H))**2,axis=1))))
    return dict(**f.summary(), truth_inliers=len(sa),corner_rmse_px=corner,
                success=bool(corner is not None and corner<=5.))


def overlap_scores(da: np.ndarray, db: np.ndarray, truth_H: np.ndarray, k: float,
                   runs: tuple[tuple[Fit,float,float],...]) -> tuple[list[dict],list]:
    """Sample both methods once from the same observed photos in ideal-A grid.

    Compose corrections analytically, then intersect masks and erode 3px for
    full 7x7 SSIM and Sobel support. No different crops/extra blur for a method.
    Lattice error on identical analytically projected B sites does not use matches.
    """
    h,w=da.shape[:2]
    p=grid(w,h)
    pda=radial(p,da.shape,k)
    anchor=sample(da,pda)
    full=(pda[...,0]>=1)&(pda[...,0]<w-2)&(pda[...,1]>=1)&(pda[...,1]<h-2)
    true_b=project(p,np.linalg.inv(truth_H))
    full &= (true_b[...,0]>=2)&(true_b[...,0]<w-3)&(true_b[...,1]>=2)&(true_b[...,1]<h-3)
    images,maps=[],[]
    for fit,k1,k2 in runs:
        if fit.H is None:
            return [{} for _ in runs],[]
        ra=undistort_points_radial(pda,da.shape,k1,k2)
        rb=project(ra,np.linalg.inv(fit.H))
        # Outside the overlap strong barrel lenses may cross their first fold;
        # those samples are never used. Only forward-map points inside B.
        good=(rb[...,0]>=1)&(rb[...,0]<w-2)&(rb[...,1]>=1)&(rb[...,1]<h-2)
        rb[~good]=[.5*(w-1),.5*(h-1)]
        pdb=distort_points_radial(rb,db.shape,k1,k2)
        full &= good & (pdb[...,0]>=1)&(pdb[...,0]<w-2)&(pdb[...,1]>=1)&(pdb[...,1]<h-2)
        images.append(sample(db,pdb))
        maps.append(pdb)
    keep=cv2.erode(full.astype("B"),np.ones((7,7),"B"),borderType=cv2.BORDER_CONSTANT,borderValue=0)!=0
    if not np.any(keep):
        return [{} for _ in runs],[]
    ag=cv2.cvtColor(anchor,cv2.COLOR_BGR2GRAY)
    gradient=lambda g,dx,dy:cv2.Sobel(g,cv2.CV_32F,dx,dy,ksize=3,scale=1/8)
    ax,ay=gradient(ag,1,0),gradient(ag,0,1)
    truth_d=radial(true_b,db.shape,k)
    gy,gx=np.nonzero(keep[::28,::28]); gy*=28; gx*=28
    rows,panels=[],[]
    for image,pdb in zip(images,maps):
        bg=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        ghost=cv2.magnitude(ax-gradient(bg,1,0),ay-gradient(bg,0,1))
        _,ss=structural_similarity(ag,bg,data_range=255,win_size=7,full=True)
        rows.append(dict(common_pixels=int(keep.sum()),overlap_ssim=float(ss[keep].mean()),
                         ghost_gradient_dn_px=float(ghost[keep].mean()),lattice_sites=len(gy),
                         grid_rmse_observed_B_px=float(np.sqrt(np.mean(np.sum((pdb[gy,gx]-truth_d[gy,gx])**2,axis=1))))))
        panels.append(cv2.addWeighted(anchor,.5,image,.5,0))
    # Choose one textured co-located 230x155 overlap window without scoring either method.
    cw,ch=230,155
    score=cv2.boxFilter(cv2.magnitude(ax,ay),-1,(cw,ch))
    valid=cv2.erode(keep.astype("B"),np.ones((ch,cw),"B"),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    score[valid==0]=-1
    y,x=np.unravel_index(np.argmax(score),score.shape)
    if score[y,x]<0:
        y,x=np.array(np.nonzero(keep))[:,len(gy)//2]
    x=int(np.clip(x-cw//2,0,w-cw)); y=int(np.clip(y-ch//2,0,h-ch))
    for row in rows:
        row["detail_xywh"]=[x,y,cw,ch]
    return rows,[im[y:y+ch,x:x+cw] for im in panels]
