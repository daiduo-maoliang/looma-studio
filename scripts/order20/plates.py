"""Deterministic PIL plates from measured rows and real registration pixels."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .geometry import corners, project, shift
from .metrics import Fit

PAPER,INK,MUTED,TEAL,ORANGE,RULE="#f8f8f5","#162e3b","#4f6466","#00776c","#a94f28","#c6d1d0"
WIDTH=2200


@lru_cache
def font(size: int,bold: bool=False):
    for name in (("segoeuib.ttf","DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf","DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(d: ImageDraw.ImageDraw,x: int,y: int,s: str,n: int=25,color: str=INK,b: bool=False) -> None:
    d.text((x,y),s,anchor="lt",font=font(n,b),fill=color)


def paste(canvas: Image.Image,img: np.ndarray|None, rect: tuple[int,int,int,int]) -> None:
    x,y,w,h=rect
    d=ImageDraw.Draw(canvas)
    d.rectangle((x,y,x+w-1,y+h-1),fill="#e2e8e7")
    if img is None:
        label(d,x+16,y+h//2-12,"No valid registration",21,MUTED)
        return
    im=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    rw,rh=im.size
    ratio=min(w/rw,h/rh)
    tw,th=max(1,round(ratio*rw)),max(1,round(ratio*rh))
    canvas.paste(im.resize((tw,th),Image.Resampling.LANCZOS),(x+(w-tw)//2,y+(h-th)//2))


def header(c: Image.Image, tag: str, title: str, subtitle: str) -> None:
    d=ImageDraw.Draw(c)
    d.rectangle((0,0,WIDTH,12),fill=TEAL)
    label(d,48,40,"XIYUAN   /   FIELD NOTES     •     ORDER 20",23,TEAL,True)
    d.text((WIDTH-48,39),tag,fill=MUTED,font=font(24,True),anchor="rt")
    label(d,45,85,title,62,INK,True)
    label(d,49,173,subtitle,27,MUTED)


def lens_plate(rows: list[dict],panels: list[list],dest: Path) -> None:
    c=Image.new("RGB",(WIDTH,2000),PAPER); d=ImageDraw.Draw(c)
    header(c,"PLATE 01  /  OPTICS","Straightening a wide field",
           "Four real-photo planes, known Brown injection. No camera parameters or source features supplied to the estimator.")
    cols=[(48,470),(540,470),(1032,540),(1594,558)]
    for (x,_),t in zip(cols,("01    Distorted view A","02    Estimated correction","03    SIFT blend  /  detail","04    Rectified blend  /  same detail")):
        label(d,x,240,t,23,TEAL,True)
    for i,(row,ims) in enumerate(zip(rows,panels)):
        y=284+i*319
        d.line((48,y,WIDTH-48,y),fill=RULE,width=2)
        label(d,48,y+12,f"{i+1:02}   {row['scene']}",26,INK,True)
        s=(f"k1    {row['true_k1']:+.3f}  /  est. {row['estimate']['k1']:+.3f}       "
           f"SSIM    {row['baseline']['overlap_ssim']:.3f}  to  {row['auto']['overlap_ssim']:.3f}       "
           f"Gradient disagreement    {row['baseline']['ghost_gradient_dn_px']:.2f}  to  {row['auto']['ghost_gradient_dn_px']:.2f}  DN/px")
        label(d,540,y+14,s,23,MUTED)
        for (x,w),im in zip(cols,ims):
            paste(c,im,(x,y+56,w,246))
    y=1584
    d.line((48,y,WIDTH-48,y),fill=RULE,width=3)
    label(d,48,y+21,"Estimated k1   /   signed coefficients",30,INK,True)
    label(d,1130,y+21,"Registration RMSE   /   native inlier px",30,INK,True)
    label(d,48,y+68,"Gray = injection, teal = estimate; center tick is zero.",22,MUTED)
    label(d,1130,y+68,"Orange = distorted, teal = corrected; each fit uses its own inliers.",22,MUTED)
    maxrm=max(r[k]["rmse_px"] for r in rows for k in ("baseline","auto"))
    for j,r in enumerate(rows):
        yy=y+122+j*55
        label(d,48,yy,r["scene"],22)
        label(d,1130,yy,r["scene"],22)
        label(d,820,yy,f"{r['true_k1']:+.3f} / {r['estimate']['k1']:+.3f}",21,MUTED)
        label(d,1920,yy,f"{r['baseline']['rmse_px']:.3f} / {r['auto']['rmse_px']:.3f}",21,MUTED)
        d.line((570,yy-3,570,yy+25),fill=INK,width=2)
        for z,v,col in [(0,r["true_k1"],"#8d9da1"),(14,r["estimate"]["k1"],TEAL)]:
            x=int(570+1100*v)
            d.rectangle((min(x,570),yy+z,max(570,x),yy+z+8),fill=col)
        for z,k,col in [(0,"baseline",ORANGE),(14,"auto",TEAL)]:
            d.rectangle((1320,yy+z,int(1320+565*r[k]["rmse_px"]/maxrm),yy+z+8),fill=col)
    label(d,48,1950,"Details are 50:50 blends at the same ideal-A scene locations. Numeric scores cover the full shared valid overlap, not selected crops.",23,MUTED)
    c.save(dest,compress_level=6)


def stretch(im: np.ndarray) -> np.ndarray:
    lo,hi=np.percentile(im,(1,99))
    return np.uint8(np.clip((im.astype("f")-lo)*(245/max(1,hi-lo))+5,0,255))


def match_panel(a: np.ndarray,b: np.ndarray,f: Fit) -> np.ndarray:
    """Truth never used to select lines; evenly sample sorted fit inliers."""
    h,w=a.shape[:2]; ww=465; hh=round(h*ww/w)
    im=np.hstack([cv2.resize(stretch(x),(ww,hh),interpolation=cv2.INTER_AREA) for x in (a,b)])
    ids=np.linspace(0,len(f.a)-1,min(len(f.a),30)).astype(int)
    for j in ids:
        x,y=np.rint(f.a[j]*[ww/w,hh/h]).astype(int)
        xb,yb=np.rint(f.b[j]*[ww/w,hh/h]).astype(int)
        col=(60,240,255) if f.H is not None else (65,148,245)
        cv2.line(im,(x,y),(ww+xb,yb),col,1,cv2.LINE_AA)
        cv2.circle(im,(x,y),2,col,-1);cv2.circle(im,(ww+xb,yb),2,col,-1)
    return im


def panorama(a: np.ndarray,b: np.ndarray,f: Fit) -> np.ndarray|None:
    if f.H is None:
        return None
    h,w=a.shape[:2]; c=corners(w,h)
    u=np.vstack([c,project(c,f.H)])
    lo=np.floor(u.min(0)); hi=np.ceil(u.max(0))
    # Bound display canvas without changing measured coordinates or fit.
    factor=min(1.,800/max(hi-lo+1))
    if not np.isfinite(factor) or factor < .005:
        return None
    shape=tuple(np.ceil((hi-lo+1)*factor).astype(int))
    T=np.diag([factor,factor,1.]) @ shift(*(-lo))
    mask=np.full((h,w),255,np.uint8)
    M,N=[cv2.warpPerspective(mask,m,shape)>254 for m in (T,T@f.H)]
    aa,bb=[cv2.warpPerspective(x,m,shape) for x,m in ((a,T),(b,T@f.H))]
    ov=M & N
    if ov.any():
        a0,a1=np.percentile(aa[ov],(10,90),axis=0)
        b0,b1=np.percentile(bb[ov],(10,90),axis=0)
        bb=(bb.astype("f")-b0)*np.clip((a1-a0)/np.maximum(1,b1-b0),.05,18)+a0
    def distance(m: np.ndarray)->np.ndarray:
        return cv2.distanceTransform(np.pad(m.astype("B"),1),cv2.DIST_L2,3)[1:-1,1:-1]
    x,y=distance(M)[...,None],distance(N)[...,None]
    out=(aa*x+bb*y)/np.maximum(x+y,1e-5)
    out[~(M|N)]=[231,232,226]
    return np.uint8(np.clip(out,0,255))


def extreme_plate(rows: list[dict],panels: list[list],dest: Path) -> None:
    c=Image.new("RGB",(WIDTH,2040),PAPER);d=ImageDraw.Draw(c)
    header(c,"PLATE 02  /  REGISTRATION","When ordinary features go missing",
           "Six shown; seventh trial in CSV/JSON. Success requires a returned homography and four-corner RMSE at most 5 px.")
    cols=[(48,290),(354,515),(885,515),(1416,360),(1792,360)]
    for (x,_),t in zip(cols,("Actual view B","Standard SIFT  /  inliers","Extreme  /  inliers","SIFT blend","Extreme blend")):
        label(d,x,241,t,23,TEAL,True)
    def show(v: float|None) -> str:
        return f"{v:.2f}" if v is not None else "n/a"
    for i,(r,ims) in enumerate(zip(rows,panels)):
        y=287+272*i
        d.line((48,y,WIDTH-48,y),width=2,fill=RULE)
        label(d,48,y+13,f"{i+1:02}   {r['condition']['name']}   /   {r['scene']}",27,INK,True)
        for (x,w),im in zip(cols,ims):
            paste(c,im,(x,y+54,w,156))
        s,e=r["standard"],r["extreme"]
        label(d,48,y+224,f"Selected stage {e['stage']}",20,TEAL,True)
        for (x,_),m in zip(cols[1:3],(s,e)):
            label(d,x,y+224,f"True inliers {m['truth_inliers']}    /    fit RMSE {show(m['rmse_px'])} px",20)
        for (x,_),m in zip(cols[3:],(s,e)):
            label(d,x,y+224,f"Corner {show(m['corner_rmse_px'])} px   /   {'PASS' if m['success'] else 'FAIL'}",20,TEAL if m["success"] else ORANGE,True)
    d.line((48,1931,WIDTH-48,1931),width=2,fill=RULE)
    label(d,48,1953,"Lines: up to 30 fitted inliers on display-stretched images; counts: unique truth-consistent sites (3 px). Blends: overlap exposure match + identical feather.",22,MUTED)
    c.save(dest,compress_level=6)
