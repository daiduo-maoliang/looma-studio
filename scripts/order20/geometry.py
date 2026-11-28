"""Truth renderer and scoring geometry; no truth is passed to either fitter."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

WIDTH, HEIGHT = 1024, 704
KS = (-.28, -.22, -.18, .16)


@dataclass(frozen=True)
class Condition:
    name: str
    exposure: float = 1.
    airlight: float = 0.
    noise_sd: float = 0.
    tilt_deg: float = 0.
    roll_deg: float = 0.
    zoom: float = 1.


CONDITIONS = (
    Condition("Night", .10, noise_sd=1.6),
    Condition("Dense haze", .095, 182, .5),
    Condition("Oblique 45 deg", tilt_deg=45, roll_deg=8),
    Condition("Zoom 2.2x", zoom=2.2),
    Condition("Night + tilt", .10, noise_sd=1.3, tilt_deg=60, roll_deg=9),
    Condition("Steep oblique", tilt_deg=68, roll_deg=18),
    Condition("Haze + tilt", .13, 164, .65, tilt_deg=35, roll_deg=-12),
)


def grid(w: int, h: int) -> np.ndarray:
    return np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).astype("f")


def shift(x: float, y: float) -> np.ndarray:
    return np.array([[1.,0.,x], [0.,1.,y], [0.,0.,1.]])


def project(xy: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.ascontiguousarray(xy.reshape(-1,1,2),dtype="d"),
                                    matrix.astype("d")).reshape(xy.shape)


def radial(xy: np.ndarray, shape: tuple[int, ...], k: float, *, inverse: bool = False) -> np.ndarray:
    """Independent scalar Newton reference for synthetic one-term Brown lenses."""
    if not k:
        return xy
    h,w = shape[:2]
    center = .5*np.array([w-1., h-1.])
    scale = .75*np.hypot(w-1, h-1)
    p = (xy-center)/scale
    r2 = np.sum(p*p, axis=-1)
    if inverse:
        # Solve ru + k ru**3 = rd on the monotone branch via a ratio ru/rd.
        factor = np.ones_like(r2)
        for _ in range(9):
            factor -= (factor+k*r2*factor**3-1.)/(1.+3.*k*r2*factor**2)
    else:
        factor = 1.+k*r2
    return center + (scale*factor[...,None])*p


def sample(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return cv2.remap(img, np.ascontiguousarray(xy,dtype="f"), None, cv2.INTER_LINEAR)


def corners(w: int, h: int) -> np.ndarray:
    return np.float64([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])


def views(photo: np.ndarray, condition: Condition, k: float, seed: int) -> tuple:
    """Render the same physical plane from two offset cameras with generous overscan.

    B-to-A maps centered B rays onto an inclined plane with focal length 2.5w;
    1/zoom models focal magnification. Offset, roll & projection are independent
    of texture. Fit union inside the real source (no black or reflected corners).
    """
    w,h = WIDTH,HEIGHT
    cx,cy=(w-1)*.5,(h-1)*.5
    t,r=np.radians([condition.tilt_deg,condition.roll_deg])
    ct,st,cr,sr=np.cos(t),np.sin(t),np.cos(r),np.sin(r)
    tilt=np.array([[ct,0,0],[0,1.,0],[0,-st/(2.5*w),ct]])
    rot=np.array([[cr,-sr,0],[sr,cr,0],[0,0,1.]])
    H=shift(cx+.26*w,cy+.045*h) @ rot @ tilt @ np.diag([1/condition.zoom]*2+[1.]) @ shift(-cx,-cy)
    H /= H[2,2]
    g=grid(w,h)
    d=radial(g,(h,w),k,inverse=True)
    guides=radial(corners(w,h),(h,w), min(-.28,k), inverse=True)
    union=np.vstack([guides,project(guides,H)])
    lo,hi=union.min(0),union.max(0)
    ph,pw=photo.shape[:2]
    s=min((pw-4)/(hi[0]-lo[0]),(ph-4)/(hi[1]-lo[1]))
    M=shift(.5*(pw-1),.5*(ph-1)) @ np.diag([s,s,1]) @ shift(*(-.5*(hi+lo)))
    a,b=(sample(photo,project(d,T)) for T in (M,M@H))
    clean=sample(photo,project(g,M))
    if condition.exposure != 1. or condition.noise_sd:
        noise=np.random.default_rng(seed).normal(0.,condition.noise_sd,b.shape)
        b=np.uint8(np.clip(np.rint(b*condition.exposure+condition.airlight+noise),0,255))
    return a,b,H,clean,M


def line_bend(clean: np.ndarray, k: float, kh: float, k2h: float) -> dict:
    """Bend of *transported reference segments*, not a re-detected contour residual."""
    from xiyuan_mvp.lens_undistort import undistort_points_radial
    lsd=cv2.createLineSegmentDetector()
    lines=lsd.detect(cv2.cvtColor(clean,cv2.COLOR_BGR2GRAY))[0]
    if lines is None:
        return dict(line_segments=0, line_rms_px=None, line_rms_after_px=None, line_reduction=None)
    lines=lines.reshape(-1,2,2)
    lengths=np.linalg.norm(lines[:,1]-lines[:,0],axis=1)
    lines=lines[np.argsort(-lengths)[:80]]
    lines=lines[np.linalg.norm(lines[:,1]-lines[:,0],axis=1) >= .055*min(clean.shape[:2])]
    if len(lines)==0:
        return dict(line_segments=0, line_rms_px=None,line_rms_after_px=None,line_reduction=None)
    p=lines[:,:1] + (lines[:,1:]-lines[:,:1])*np.linspace(0,1,41)[None,:,None]
    d=radial(p,clean.shape,k)
    u=undistort_points_radial(d,clean.shape,kh,k2h)
    def rms(x: np.ndarray) -> float:
        sv=np.linalg.svd(x-x.mean(axis=1,keepdims=True),compute_uv=False)[:,1]
        return float(np.sqrt(np.mean(sv**2)/x.shape[1]))
    before,after=rms(d),rms(u)
    return dict(line_segments=len(lines),line_rms_px=before,line_rms_after_px=after,
                line_reduction=1-after/before if before>1e-7 else None)
