"""Reference-free endpoint attachment for generated seam crops.

All deformation anchors and acceptance measurements originate on *valid protected*
pixels. The generated interior is sampled, never used as the registration target.
"""
import cv2
import numpy as np


def _gradient_error(target_gray, candidate, selection):
    """Truncated Sobel residual, avoiding domination by a few specular edges."""
    g = cv2.GaussianBlur(target_gray, (3, 3), 0)
    h = cv2.GaussianBlur(cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    return float(np.mean([np.minimum(60., np.abs(cv2.Sobel(g, -1, i, 1-i)[selection] -
                                                  cv2.Sobel(h, -1, i, 1-i)[selection])).mean() for i in (0, 1)]))


def _profile_anchors(a,b,ctx,coords):
    """1-D masked patch profiles for grained materials: follow a plank edge,
    not an accidental match between two noise grains. Test both orientations.
    """
    R,P=32,19
    result=[]
    for x,y in coords:
        if not (R+P<=x<a.shape[1]-R-P and R+P<=y<a.shape[0]-R-P):
            continue
        best=None
        for axis in (0,1):
            u,v=(x,y) if axis==0 else (y,x)
            src,gen,m=(a,b,ctx) if axis==0 else (a.T,b.T,ctx.T)
            sl=np.s_[v-P:v+P+1,u-P:u+P+1]
            weight=m[sl].astype(np.float32); count=weight.sum(1)
            good=count>=6
            if good.sum()<24:
                continue
            weight /= np.maximum(count,1)[:,None]
            pa=(src[sl]*weight).sum(1)[good]
            if np.ptp(pa)<6 or pa.std()<1.55:
                continue
            patches=np.lib.stride_tricks.sliding_window_view(gen[v-P-R:v+P+R+1,u-P:u+P+1],2*P+1,axis=0)
            pb=np.einsum('ijk,kj->ik', patches,weight)[:,good]
            # Remove a ramp so a monotonic exposure slope cannot masquerade as a line.
            t=np.nonzero(good)[0].astype(np.float32); t-=t.mean();t/=np.linalg.norm(t)
            pa-=pa.mean(); pa-=t*(pa@t)
            pb-=pb.mean(1)[:,None]; pb-=(pb@t)[:,None]*t
            sd=float(np.linalg.norm(pa))
            if sd<1.3*np.sqrt(len(pa)):
                continue
            corr=(pb@pa)/(sd*np.maximum(np.linalg.norm(pb,axis=1),1e-5))
            prior=.0035*np.abs(np.arange(2*R+1)-R)
            i=int((corr-prior).argmax());score=float(corr[i]-prior[i])
            if corr[i]>.81 and (best is None or score>best[0]):
                dx,dy=(0,i-R) if axis==0 else (i-R,0)
                best=(score,(x,y,dx,dy,float(corr[i])))
        if best:
            result.append(best[1])
    return result


def attach_endpoints(base, candidate, hard, valid):
    """Fit boundary displacement from masked NCC; reject weak or folding fields."""
    height, width = hard.shape
    stats = dict(applied=False, anchors=0)
    if max(hard.shape) > 1536 or np.array_equal(base, candidate):
        return candidate, stats
    inside = hard != 0
    ctx = (~inside) & (valid != 0)
    # Block centers hug the actual mask edge, not the (mostly stationary) outer scene.
    iy, ix = np.nonzero(ctx & (cv2.dilate(inside.astype(np.uint8), None) != 0))
    coords = np.column_stack((ix, iy))
    _, keep = np.unique(coords//8, axis=0, return_index=True)
    a, b = [cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.float32) for z in (base, candidate)]
    R, P = 33, 14
    yy, xx = np.indices((2*R+1, 2*R+1), dtype=np.float32)-R
    prior = .0035 * np.hypot(xx, yy)
    anchors = []
    for x, y in coords[keep]:
        if not (P+R <= x < width-P-R and P+R <= y < height-P-R):
            continue
        sl = np.s_[y-P:y+P+1, x-P:x+P+1]
        mask = ctx[sl].astype(np.uint8)
        if mask.sum() < 100 or a[sl][mask != 0].std() < 6:
            continue
        corr = cv2.matchTemplate(b[y-P-R:y+P+R+1, x-P-R:x+P+R+1], a[sl],
                                 cv2.TM_CCOEFF_NORMED, mask=mask)
        corr = np.nan_to_num(corr, nan=-1., neginf=-1., posinf=-1.)
        _, _, _, (u, v) = cv2.minMaxLoc(corr-prior)
        if corr[v, u] >= .60:
            anchors.append((x, y, u-R, v-R, float(corr[v, u])))
    stats["ncc_anchors"] = len(anchors)
    if len(anchors) < .29*len(keep):
        profiles = _profile_anchors(a,b,ctx,coords[keep])
        stats["profile_anchors"] = len(profiles)
        if profiles:
            # A reliable full 2-D patch match outranks a 1-D observation at that location.
            occupied = {(x,y) for x,y,*_ in anchors}
            anchors.extend(pt for pt in profiles if pt[:2] not in occupied)
    stats["anchors"] = len(anchors)
    if len(anchors) < 6:
        return candidate, stats
    anchors = np.array(anchors)
    coords, original = anchors[:, :2], anchors[:, 2:4].copy()
    # Reject isolated one-brick/one-rail aliases even when their NCC looks good.
    for i, pt in enumerate(coords):
        med = np.median(original[np.linalg.norm(coords-pt, axis=1) < 28], axis=0)
        if np.linalg.norm(original[i]-med) > 8:
            anchors[i, 2:4] = med
    X, Y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    mass = np.full_like(X, .035)
    fx, fy = np.zeros_like(X), np.zeros_like(Y)
    for x, y, dx, dy, c in anchors:
        sl = np.s_[max(0,int(y)-66):min(height,int(y)+67), max(0,int(x)-66):min(width,int(x)+67)]
        w = np.exp(-((X[sl]-x)**2+(Y[sl]-y)**2)/(2*18.**2)) * c**2
        mass[sl] += w
        fx[sl] += dx*w
        fy[sl] += dy*w
    # Harmonic extension across the hole: avoid a sharp switching layer halfway
    # between two opposing motions. A 4px grid rejects texture-scale jitter.
    wh = ((width+3)//4, (height+3)//4)
    low = cv2.resize(np.dstack((fx/mass, fy/mass)), wh, interpolation=cv2.INTER_AREA)
    edit = cv2.resize(inside.astype(np.uint8), wh, interpolation=cv2.INTER_NEAREST) != 0
    kernel = np.array([[0,.25,0],[.25,0,.25],[0,.25,0]], np.float32)
    for _ in range(150):
        low[edit] = cv2.filter2D(low, -1, kernel)[edit]
    fx, fy = cv2.split(cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC))
    p95 = float(np.percentile(np.hypot(fx, fy)[inside], 95))
    stats["displacement_p95_px"] = p95
    if p95 < 1.5:
        return candidate, stats
    # Reject foldovers or very large local compression (would smear texture).
    fx = cv2.GaussianBlur(fx, (0,0), 3.)
    fy = cv2.GaussianBlur(fy, (0,0), 3.)
    def jacobian(u,v):
        vy,vx=np.gradient(v); uy,ux=np.gradient(u)
        return ((1+ux)*(1+vy)-uy*vx)[inside]
    det = jacobian(fx,fy)
    if float(np.percentile(det,1)) < .35 or det.min() <= 0:
        # In a highly nonrigid case, integrate the estimated displacement as
        # a smooth velocity field instead of folding texture over itself.
        fx /= 32
        fy /= 32
        for _ in range(5):
            qx,qy=X+fx,Y+fy
            fx += cv2.remap(fx,qx,qy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            fy += cv2.remap(fy,qx,qy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        det = jacobian(fx,fy)
    p01=float(np.percentile(det,1))
    stats.update(jacobian_p01=p01, displacement_p95_px=float(np.percentile(np.hypot(fx,fy)[inside],95)))
    if p01 < .30 or det.min() <= 0:
        return candidate, stats
    warped = cv2.remap(candidate, X+fx, Y+fy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    ring = cv2.dilate(inside.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))) != 0
    # Every contributing derivative has wholly protected 5x5 support.
    sel = ring & (cv2.erode(ctx.astype(np.uint8), np.ones((5,5), np.uint8)) != 0)
    if sel.sum() < 64:
        return candidate, stats
    before, after = [_gradient_error(a, z, sel) for z in (candidate, warped)]
    stats.update(gradient_before=before, gradient_after_proposed=after)
    profile_supported = stats.get("profile_anchors",0) >= 8
    if after > (.96 if profile_supported else .94)*before or before-after < .5:
        return candidate, stats
    stats["applied"] = True
    return warped, stats


def match_context_sharpness(base, candidate, hard, valid):
    """Attenuate over-sharp photographic detail only when matched ring edges support it."""
    band = (cv2.dilate((hard != 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(57,57))) != 0)
    protected = ((hard == 0) & (valid != 0)).astype(np.uint8)
    # Real image samples only: reject mask edges plus blur/derivative support.
    ring = band & (cv2.erode(protected, np.ones((19,19), np.uint8)) != 0)
    a, b = [cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.float32) for z in (base,candidate)]
    def gradient(z, sigma):
        g = cv2.GaussianBlur(z,(0,0),sigma)
        return cv2.Sobel(g,-1,1,0), cv2.Sobel(g,-1,0,1)
    ax,ay=gradient(a,2.); bx,by=gradient(b,2.)
    ma,mb=np.hypot(ax,ay),np.hypot(bx,by)
    sel=ring & (ma>20) & (mb>20) & ((ax*bx+ay*by) > .94*ma*mb)
    stats=dict(sigma_px=0., aligned_edge_samples=int(sel.sum()))
    if stats["aligned_edge_samples"] < 64:
        return candidate, stats
    k=np.ones((5,5),np.uint8)
    def edge_ratio(z):
        def peak(sigma):
            return cv2.dilate(np.hypot(*gradient(z,sigma)),k)[sel]
        return float(np.median(peak(.5)/np.maximum(peak(2.),1.)))
    ref, raw = edge_ratio(a), edge_ratio(b)
    stats.update(ratio_base=ref,ratio_raw=raw)
    if raw <= ref*1.12 or raw-ref < .12:
        return candidate, stats
    errors = [(abs(edge_ratio(cv2.GaussianBlur(b,(0,0),s))-ref),s) for s in (.55,.8,1.1,1.4,1.7)]
    err,sigma=min(errors)
    if err < .65*(raw-ref):
        stats["sigma_px"]=sigma
        return cv2.GaussianBlur(candidate,(0,0),sigma), stats
    return candidate, stats

def match_flank_detail(base, candidate, hard, valid):
    """Match *excess* two-band texture amplitude to adjacent real material.

    Measure beyond the 24px color ring (both flanks), not against the blurry
    defective pixels in the hole. Robustly cap strong edges during the estimate;
    only scale excess detail, retaining the model's own phase and geometry.
    """
    mask=hard!=0
    dist=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    flank=(dist>24) & (dist<=72) & (valid!=0)
    if flank.sum()<128 or mask.sum()<128:
        return candidate, {}
    # Native-resolution bands; local statistics can be pooled on a 1/4 grid.
    wh=((hard.shape[1]+3)//4,(hard.shape[0]+3)//4)
    def smooth(q):
        low=cv2.resize(q.astype(np.float32),wh,interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(low,(0,0),10),hard.shape[::-1],interpolation=cv2.INTER_LINEAR)
    photo=candidate.astype(np.float32)
    b0=photo; b1=cv2.GaussianBlur(b0,(0,0),1.4); b2=cv2.GaussianBlur(b1,(0,0),3.8)
    a0=cv2.cvtColor(base,cv2.COLOR_BGR2GRAY).astype(np.float32)
    a1=cv2.GaussianBlur(a0,(0,0),1.4);a2=cv2.GaussianBlur(a1,(0,0),3.8)
    # Scene edges/sky next to a building are not interchangeable texture samples.
    # The aligned-structural-edge blur guard handles such high-dynamic-range ROIs.
    span=float(np.percentile(a0[flank],90)-np.percentile(a0[flank],10))
    if span>62:
        return candidate,dict(flank_span=span, skipped="mixed_tonal_classes")
    near=(dist>3)&(dist<=20)&(valid!=0)
    den_near=smooth(near);den_a=smooth(flank);den_b=smooth(mask)
    out=photo.copy();stats={}
    for name,ar,br in (("fine",a0-a1,b0-b1),("middle",a1-a2,b1-b2)):
        aa=np.abs(ar);bb=np.abs(cv2.cvtColor(br,cv2.COLOR_BGR2GRAY))
        cap_a=max(1.,float(np.percentile(aa[flank],88)))
        cap_b=max(1.,float(np.percentile(bb[mask],88)))
        av=smooth(np.minimum(aa,cap_a)*flank)/np.maximum(den_a,1e-6)
        nv=smooth(np.minimum(aa,cap_a)*near)/np.maximum(den_near,1e-6)
        aa=np.where(den_near>.018,.70*nv+.30*av,av)
        bb=smooth(np.minimum(bb,cap_b)*mask)/np.maximum(den_b,1e-6)
        # Skip unusual geometry when no nearby real flank was observed, and
        # suppress only excess (never invent missing high-frequency content).
        target=(aa+.10)*1.06
        gain=np.where((den_a>.018) & (den_b>.015),np.clip(target/(bb+.01),.13,1),1).astype(np.float32)
        out += (gain-1)[...,None]*br
        stats[name+"_median_gain"]=float(np.median(gain[mask]))
    return np.rint(out).clip(0,255).astype(np.uint8),stats
