"""Order 15: offline, paired, fixed-geometry color/exposure benchmark.

From the worktree (PYTHONPATH=.): python outputs/order15-hdr-exposure-20261128/eval_hdr_exposure.py
Optional --assets-root selects the read-only checkout containing midterm-survey and the source JPGs.
No downloads. No truth images or camera transforms are available to the algorithms.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from xiyuan_mvp.blending import feather_blend
from xiyuan_mvp.clear_fusion import fuse_optimal
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.types import RegistrationResult

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[1]
REAL = (
    'openpano-example-data-cmu0-ca577bf1',
    'ges-apap-01-garden-b6f9916a',
    'ges-cave-01-atrium-bad372c8',
)
CONTROL = ('brick_wall_003', 'dark_wooden_planks', 'fine_grained_wood')
NAMES = ('CMU campus', 'Garden path', 'Atrium', 'Brick wall', 'Dark planks', 'Fine-grain wood')
NOTES = ('Outdoor | backlit sky', 'Outdoor | sun & canopy', 'Interior | glass roof',
         'Bracket | cold vs warm', 'Local sun vs deep shade', 'Gradient EV + drifting WB')
METHODS = ('feather', 'order1', 'hdr')
COLORS = ('#93A1B1', '#4F77A2', '#007868')
MAX_EDGE = 1800
BANDS = {'multiband_levels': 5}


@dataclass
class Case:
    key: str
    reg: RegistrationResult
    truth: np.ndarray | None
    sources: dict


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def registration(a, b, ma, mb):
    # No fitting: the real pairs already have archived geometry; controls are
    # crops of exactly the same coordinate system. Masks, not pixel colors, define support.
    return RegistrationResult(a, b, a, b, ma, mb, cv2.bitwise_and(ma, mb),
                              np.eye(3), np.eye(3), np.empty((0, 0, 3), np.uint8))


def real_case(root, key):
    folder = root / 'outputs' / 'midterm-survey' / key
    files = [folder / name for name in ('02_warped_a.png', '03_warped_b.png', 'mask_a.png', 'mask_b.png')]
    a, b = map(read_image, files[:2])
    ma, mb = (cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE) for p in files[2:])
    h, w = a.shape[:2]
    if b.shape != a.shape or any(m is None or m.shape != (h, w) for m in (ma, mb)):
        raise ValueError(f'{key}: invalid archived registration/masks')
    if max(h, w) > MAX_EDGE:
        ratio = MAX_EDGE / max(h, w)
        size = (round(w * ratio), round(h * ratio))
        def resize(im):
            return cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        a, b = resize(a), resize(b)
        # Require the entire resampling footprint inside a photograph.
        ma, mb = (np.uint8(resize(np.float32(m != 0)) > .99999) * 255 for m in (ma, mb))
    a[ma == 0] = 0
    b[mb == 0] = 0
    meta = dict(native_wh=[w, h], sha256={str(p.relative_to(root).as_posix()): sha(p) for p in files},
                geometry='archived registered BGR + explicit valid masks')
    return Case(key, registration(a, b, ma, mb), None, meta)


def camera(linear_bgr, ev, wb_bgr, black_floor=0):
    measured = linear_bgr * np.exp2(ev)[..., None] * wb_bgr
    measured = np.maximum(0, measured - np.asarray(black_floor)[..., None])
    code = np.where(measured <= .0031308, 12.92 * measured,
                    1.055 * measured ** (1 / 2.4) - .055)
    return np.uint8(np.rint(np.clip(code, 0, 1) * 255))


def controlled_case(root, key):
    src = root / 'data' / 'neural-validation' / 'sources' / (key + '.jpg')
    original = read_image(src)
    # Unaltered central 1024x640 crop, chosen before any histogram measurements.
    clean = original[192:832].copy()
    h, w = clean.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    y /= h - 1
    x /= w - 1
    code = clean.astype(np.float32) / 255
    linear = np.where(code <= .04045, code / 12.92, ((code + .055) / 1.055) ** 2.4)
    if key == 'brick_wall_003':
        a = camera(linear, 1.95, [1.28, 1., .73])
        b = camera(linear, -1.95, [.78, 1., 1.36], .009)
    elif key == 'dark_wooden_planks':
        sun = np.exp(-.5 * (((x - .44) / .15)**2 + ((y - .33) / .28)**2))
        shade = np.exp(-.5 * (((x - .57) / .17)**2 + ((y - .74) / .23)**2))
        a = camera(linear, .40 + 4.65 * sun, [1.06, 1., .95])
        b = camera(linear, -.4 - 3.50 * shade, [.95, 1., 1.06], .012 * shade)
    else:
        # Opposing, nonlinear camera responses and spatially drifting gains.
        drift = .72 + .30 * x + .20 * np.sin(np.pi * y)
        wb = np.stack((1 + .64 * drift, 1 + 0 * x, 1 - .34 * drift), 2)
        a = camera(linear, .60 + 2.60 * x**1.7 + .55 * np.sin(np.pi*y), wb)
        b = camera(linear, -.55 - 2.20 * x**1.4 - .45 * np.sin(np.pi*y), 1. / wb, .002 * x)
    # A left camera and a right camera; missing support includes a black surround.
    ma = np.full((h, w), 255, np.uint8); ma[:, int(.77*w):] = 0
    mb = np.full((h, w), 255, np.uint8); mb[:, :int(.23*w)] = 0
    a[ma == 0] = 0; b[mb == 0] = 0
    def pad(im):
        return cv2.copyMakeBorder(im, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=0)
    a, b, ma, mb, truth = map(pad, (a, b, ma, mb, clean))
    meta = dict(sha256={src.relative_to(root).as_posix(): sha(src)}, crop_xywh=[0, 192, w, h],
                native_wh=list(original.shape[1::-1]), geometry='integer crop; 54% overlap; pad=12',
                truth='unmodified BGR crop before either independent exposure transform')
    return Case(key, registration(a, b, ma, mb), truth, meta)


def seam_pairs(owner, overlap, union):
    """Probe output at offsets -4/+4 from opposite ends of a cut edge.

    The crossing is anchored in overlap; both endpoint windows must be inside
    valid support (one side may be exclusive if the cut runs on its boundary).
    """
    valid = cv2.erode(np.uint8(union), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT,
                      borderValue=0).astype(bool)
    endpoints = []
    for dy, dx in ((0, 1), (1, 0)):
        h, w = owner.shape
        s, t = np.s_[:h-dy, :w-dx], np.s_[dy:, dx:]
        cross = (owner[s] != owner[t]) & (overlap[s] | overlap[t]) & union[s] & union[t]
        y, x = np.nonzero(cross)
        y0, y1, x0, x1 = y - 4*dy, y + 5*dy, x - 4*dx, x + 5*dx
        inside = (y0 >= 0) & (x0 >= 0) & (y1 < h) & (x1 < w)
        y0, x0, y1, x1 = (q[inside] for q in (y0, x0, y1, x1))
        ok = valid[y0, x0] & valid[y1, x1] & (owner[y0, x0] != owner[y1, x1])
        endpoints.append(np.stack((y0[ok], x0[ok], y1[ok], x1[ok])))
    coords = np.concatenate(endpoints, axis=1)
    if not coords.shape[1]:
        raise ValueError('no cross-seam probes inside acquisition support')
    return coords


def ssim_map(truth, image):
    # Wang et al., population moments, Gaussian 11x11 sigma 1.5, RGB mean (data range 255).
    def smooth(im):
        return cv2.GaussianBlur(im, (11, 11), 1.5)
    total = np.zeros(truth.shape[:2], np.float32)
    for k in range(3):
        a, b = truth[:, :, k].astype(np.float32), image[:, :, k].astype(np.float32)
        ma, mb = smooth(a), smooth(b)
        aa, ab, bb = ma*ma, ma*mb, mb*mb
        total += ((2*ab + 6.5025) * (2*(smooth(a*b)-ab) + 58.5225)
                  / ((aa+bb+6.5025) * (smooth(a*a)-aa + smooth(b*b)-bb + 58.5225)))
    return total / 3.


def entropy(pixels):
    hist = np.bincount(pixels, minlength=256)
    prob = hist[hist > 0] / pixels.size
    return float(-np.sum(prob * np.log2(prob)))


def erode(mask, k):
    return cv2.erode(np.uint8(mask), np.ones((k, k), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).view(bool)


def evaluate(im, truth, ov, union, endpoints, boundary_endpoints):
    # Float OpenCV uses standard D65 Lab units (not 8-bit OpenCV L).
    lab = cv2.cvtColor(im.astype(np.float32)/255, cv2.COLOR_BGR2Lab)
    lab = cv2.blur(lab, (5, 5))
    def cross_delta(coords):
        y0, x0, y1, x1 = coords
        return float(np.linalg.norm(lab[y0, x0] - lab[y1, x1], axis=1).mean())
    y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    yf = y.astype(np.float32)
    rms = np.sqrt(np.maximum(0, cv2.blur(yf*yf, (9, 9)) - cv2.blur(yf, (9, 9))**2))
    bits = count = 0
    for i in range(0, y.shape[0], 32):
        for j in range(0, y.shape[1], 32):
            mask = ov[i:i+32, j:j+32]
            n = int(mask.sum())
            if n >= 32*32*.8:
                bits += n * entropy(y[i:i+32, j:j+32][mask])
                count += n
    out = dict(seam_delta_e76=cross_delta(endpoints), support_boundary_delta_e76=cross_delta(boundary_endpoints),
               cross_seam_probes=endpoints.shape[1],
               highlight_pct=100*float(np.mean(y[ov] > 248)), black_pct=100*float(np.mean(y[ov] < 8)),
               contrast_rms=float(rms[erode(ov, 9)].mean()), detail_entropy_bits=bits/count,
               luma_entropy_bits=entropy(y[ov]), ssim=None, mae=None, ssim_union=None, mae_union=None,
               outside_nonzero=int(np.count_nonzero(np.any(im != 0, 2) & ~union)))
    if truth is not None:
        sim, diff = ssim_map(truth, im), cv2.absdiff(truth, im)
        for mask, suffix in ((ov, ''), (union, '_union')):
            out['ssim'+suffix] = float(sim[erode(mask, 11)].mean())
            out['mae'+suffix] = float(diff[mask].mean())
    if out['outside_nonzero']:
        raise AssertionError(f"{out['outside_nonzero']} nonblack pixels outside union")
    return out


def roi_from_sources(reg):
    """Select a common wide loupe using INPUT clipping and recoverable detail only."""
    ov = reg.overlap_mask != 0
    y1, y2 = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (reg.canvas_a, reg.canvas_b)]
    hp = [cv2.absdiff(y, cv2.GaussianBlur(y, (9, 9), 1.6)).astype(np.float32) for y in (y1, y2)]
    def weight(y):
        return np.maximum(np.clip((y.astype(np.float32)-225)/25, 0, 1), np.clip((35.-y)/27., 0, 1))
    diff = cv2.absdiff(y1, y2).astype(np.float32)
    target = (weight(y1)*hp[1]+weight(y2)*hp[0] + .003*diff * np.maximum(hp[0],hp[1]))
    h,w = ov.shape
    for rw in (240, 180, 120, 72, 48):
        rh = round(rw * .45)
        options = []
        for i in range(0, h-rh+1, max(1, rh//3)):
            for j in range(0, w-rw+1, max(1, rw//5)):
                region = np.s_[i:i+rh,j:j+rw]
                if ov[region].all():
                    options.append((float(target[region].mean()), i, j))
        if options:
            _,i,j = max(options)
            return j,i,rw,rh
    raise ValueError('no detail loupe in overlap')


def wb_diagnostic(reg):
    """Independent readout on the identical raw, paired, non-clipped sample set."""
    from xiyuan_mvp.hdr_exposure_fusion import align_white_balance_lab
    a, b = reg.canvas_a, reg.canvas_b
    valid = reg.overlap_mask != 0
    aa, bb = align_white_balance_lab(a, b, valid)
    for im in (a, b):
        valid &= (im.min(axis=2) >= 8) & (im.max(axis=2) <= 248)
    ids = np.flatnonzero(valid)
    # Deterministic equal-rank sampling over the valid pixels, independent of
    # either method's output or downstream metrics.
    ids = ids[np.linspace(0, ids.size - 1, min(32000, ids.size), dtype=int)]
    def paired_de(u, v):
        def samples(im):
            codes = np.float32(im.reshape(-1, 3)[ids, None, :]) / 255
            return cv2.cvtColor(codes, cv2.COLOR_BGR2Lab).reshape(-1, 3)
        return float(np.median(np.linalg.norm(samples(u) - samples(v), axis=1))) if ids.size else None
    return dict(sample_count=ids.size, raw_delta_e76_median=paired_de(a, b),
                aligned_delta_e76_median=paired_de(aa, bb))


def case_run(case):
    from xiyuan_mvp.hdr_exposure_fusion import fuse_hdr_pair
    reg = case.reg
    union = (reg.mask_a != 0) | (reg.mask_b != 0)
    ov = reg.overlap_mask != 0
    start = perf_counter()
    feather = feather_blend(reg)
    t1 = perf_counter()
    optimal, line1, _ = fuse_optimal(reg, BANDS)
    t2 = perf_counter()
    hdr, line2, _ = fuse_hdr_pair(reg, BANDS)
    t3 = perf_counter()
    if not np.array_equal(line1 != 0, line2 != 0):
        raise AssertionError('Order 1 and HDR used different cuts; comparisons are no longer paired')
    owner, _, _ = optimal_seam(reg.canvas_a, reg.canvas_b, reg.mask_a, reg.mask_b)
    probes = seam_pairs(owner, ov, union)
    boundary_probes = seam_pairs(ov, ov, union)
    outputs = [feather, optimal, hdr]
    rows = []
    for name, im, seconds in zip(METHODS, outputs, [t1-start, t2-t1, t3-t2]):
        rows.append(dict(scene=case.key, kind='real' if case.truth is None else 'controlled',
                         method=name, width=im.shape[1], height=im.shape[0], valid_px=int(union.sum()),
                         overlap_px=int(ov.sum()), seconds=seconds,
                         **evaluate(im, case.truth, ov, union, probes, boundary_probes)))
    roi = roi_from_sources(reg)
    case.sources['loupe_xywh'] = roi
    case.sources['white_balance'] = wb_diagnostic(reg)
    for name, im in [('a', reg.canvas_a), ('b', reg.canvas_b)]:
        y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[ov]
        case.sources['input_'+name] = dict(highlight_pct=100*float(np.mean(y > 248)), black_pct=100*float(np.mean(y < 8)))
    return rows, outputs, roi


# Pillow-only figures: no web fonts, no matplotlib font-cache writes.
def font(size, bold=False):
    choices = ['C:/Windows/Fonts/'+('segoeuib.ttf' if bold else 'segoeui.ttf'),
               '/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf']
    return ImageFont.truetype(next(p for p in choices if Path(p).exists()), size)


def as_rgb(im):
    return Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))


def contain(sheet, im, box, fill='#142026'):
    x,y,w,h = box
    ImageDraw.Draw(sheet).rectangle((x,y,x+w-1,y+h-1), fill=fill)
    pw,ph = im.size
    ratio = min(w/pw, h/ph)
    new = (max(1, round(pw*ratio)),max(1, round(ph*ratio)))
    ox,oy = x+(w-new[0])//2, y+(h-new[1])//2
    sheet.paste(im.resize(new, Image.Resampling.LANCZOS),(ox,oy))
    return ox, oy, new[0]/pw, new[1]/ph


def draw_overview_row(i, case, rows, outputs, roi):
    w,h = 2240, 368
    panel = Image.new('RGB', (w,h), '#F3F5F3' if i%2==0 else '#E6ECE9')
    d = ImageDraw.Draw(panel)
    fg,fg2 = '#13282D','#40595B'
    d.text((30,14),f'{i+1:02d}   {NAMES[i]}',font=font(30,True),fill=fg)
    d.text((31,59),NOTES[i],font=font(20),fill=fg2)
    d.text((31,95),'CAPTURES   A / B',font=font(18,True),fill=fg2)
    for im,y in ((case.reg.canvas_a,128),(case.reg.canvas_b,241)):
        contain(panel, as_rgb(im),(30,y,264,103))
    x,y,rw,rh = roi
    for k,(im,r) in enumerate(zip(outputs,rows)):
        left = 326 + 636*k
        pil = as_rgb(im)
        mx,my,sx,sy = contain(panel,pil,(left,18,611,190))
        d.rectangle((round(mx+x*sx), round(my+y*sy), round(mx+(x+rw)*sx), round(my+(y+rh)*sy)),
                    outline='#FFD064',width=2)
        contain(panel,pil.crop((x,y,x+rw,y+rh)),(left,218,288,127))
        d.text((left+308,220),'OVERLAP LOUPE',font=font(17,True),fill=fg2)
        d.text((left+308,249),f"Clip   {r['highlight_pct']+r['black_pct']:.2f}%",font=font(23),fill=fg)
        value = f"SSIM   {r['ssim']:.3f}" if r['ssim'] is not None else f"Seam ΔE   {r['seam_delta_e76']:.2f}"
        d.text((left+308,285),value,font=font(23),fill=fg)
    return panel


def save_overview(panels):
    w, head, foot = 2240, 191, 68
    im = Image.new('RGB',(w, head+sum(p.height for p in panels)+foot),'#14282D')
    d = ImageDraw.Draw(im)
    d.text((30,10),'FIELD NOTES    /    PANORAMA LAB     •     ORDER 15',font=font(22,True),fill='#8ADACB')
    d.text((30,39),'Exposure recovery across six registered scenes',font=font(46,True),fill='#FAFBF9')
    d.text((32,104),'Same geometry in every column.  Amber box = native detail window.  Clip = highlight + black rate inside overlap.',font=font(23),fill='#C6D9D6')
    for k,title in enumerate(('01     Distance feather','02     Obstacle cut + multiband','03     HDR + color harmony')):
        d.text((326+636*k,149),title,font=font(24,True),fill='#8ADACB' if k==2 else '#D6E4E2')
    y=head
    for p in panels:
        im.paste(p,(0,y)); y += p.height
    d.text((30,y+14),'01–03    Archived photographs, no reference      /      04–06    Held-out clean texture reference, exact integer registration',font=font(22),fill='#C6D9D6')
    im.save(HERE/'hdr_exposure_6_overview.png',dpi=(150,150))


def save_chart(rows):
    """Per-scene small multiples, no pooling ground truth with unlabelled data."""
    im = Image.new('RGB',(3300,2580),'#F4F6F3')
    d = ImageDraw.Draw(im)
    fg, muted = '#192D31','#4B6262'
    d.text((96,47),'COLOR / EXPOSURE     •     MEASUREMENTS',font=font(35,True),fill='#007868')
    d.text((90,99),'Paired image quality, scene by scene',font=font(77,True),fill=fg)
    d.text((95,208),'Shared photometric canvas  /  3 real captures + 3 controlled exposure pairs  /  Measurements inside registration overlap',font=font(37),fill=muted)
    for i,method in enumerate(('Feather', 'Order 1', 'HDR harmony')):
        x = 100 + i*465
        d.rounded_rectangle((x,304,x+66,335),radius=8,fill=COLORS[i])
        d.text((x+84,289),method,font=font(36,True),fill=fg)
    blocks = [
        ('seam_delta_e76', 'Cross-seam ΔE76', 'lower', '.1f'), ('highlight_pct', 'Clipped highlights  (%)', 'lower', '.2f'),
        ('black_pct', 'Crushed shadows  (%)', 'lower', '.2f'), ('detail_entropy_bits', 'Local entropy  (bits)', 'higher', '.2f'),
        ('contrast_rms', 'Local RMS contrast', 'higher', '.1f'), ('seconds', 'Processing time  (s)', 'lower', '.2f'),
        ('ssim', 'Truth SSIM', 'higher', '.3f'), ('mae', 'Truth MAE  (0–255)', 'lower', '.1f')]
    for k,(metric,title,direction,fmt) in enumerate(blocks):
        left = 80 + (k%2)*1585
        top = 395 + (k//2)*505
        d.rounded_rectangle((left,top,left+1540,top+471),radius=22,fill='white',outline='#C7D4CF',width=2)
        d.text((left+34,top+14),title,font=font(45,True),fill=fg)
        d.text((left+1498,top+26),direction+' is better',font=font(30),fill=muted,anchor='ra')
        groups = []
        for i,key in enumerate(REAL+CONTROL):
            vals = [r[metric] for r in rows if r['scene']==key]
            if None not in vals:
                groups.append((i,vals))
        ymax = 1. if metric=='ssim' else max(.005,1.07*max(max(v) for _,v in groups))
        by, span = top+367, 205
        xaxis,xend = left+86,left+1500
        for f in (0, .5, 1):
            yy = round(by-f*span)
            d.line((xaxis,yy,xend,yy),fill='#DDE5E3',width=2)
            d.text((xaxis-8,yy),f'{ymax*f:.2g}',font=font(21),fill=muted,anchor='rm')
        groupw = (xend-xaxis)/len(groups)
        for j,(index,vals) in enumerate(groups):
            cx = round(xaxis+(j+.5)*groupw)
            bw = min(52,round(groupw*.21))
            for m,val in enumerate(vals):
                mid = cx + (m-1)*(bw+9)
                bytop = by - round(span*val/ymax)
                d.rectangle((mid-bw//2,bytop,mid+bw//2,by),fill=COLORS[m])
                d.text((mid,bytop-6),format(val,fmt),font=font(20),anchor='mb',fill=fg)
            d.text((cx,by+17),NAMES[index],font=font(26),fill=fg,anchor='ma')
    d.text((94,2450),'ΔE = output color difference across the frozen Order 1 cut; real edges can contribute. Clip rates use Rec.601 luma >248 and <8.',font=font(32),fill=muted)
    d.text((94,2500),'Truth metrics exclude exterior pixels. Higher detail proxies alone do not establish better fidelity. Times exclude disk I/O, metrics, and figures.',font=font(32),fill=muted)
    (HERE/'charts').mkdir(exist_ok=True)
    im.save(HERE/'charts'/'chart_hdr_color_metrics.png',dpi=(300,300))


def main():
    default = CHECKOUT if (CHECKOUT/'outputs'/'midterm-survey').is_dir() else CHECKOUT.parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-root', type=Path, default=default)
    assets = parser.parse_args().assets_root.resolve()
    cv2.setNumThreads(4)
    # Initialize OpenCV's Lab LUT before clocking the first graph-cut call.
    cv2.cvtColor(np.zeros((5,5,3),np.uint8),cv2.COLOR_BGR2Lab)
    rows, meta, panels = [],{},[]
    for i,key in enumerate(REAL+CONTROL):
        case = real_case(assets,key) if key in REAL else controlled_case(assets,key)
        subset, outputs, roi = case_run(case)
        panels.append(draw_overview_row(i,case,subset,outputs,roi))
        rows.extend(subset); meta[key] = case.sources
        print(f"{key}: {[(r['method'], round(r['seconds'],3), round(r['seam_delta_e76'],2)) for r in subset]}",flush=True)
    save_overview(panels)
    save_chart(rows)
    with (HERE/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    method_notes = dict(
        processing='OpenCV CPU, 4 threads. Feather and Order 1 use production functions; HDR uses the production pair wrapper; wall time for each fusion independently including its own seam search, excluding I/O, diagnostics, and registration.',
        resolution='Native canvas size unless longest edge exceeds 1800; shared INTER_AREA resampling, exact acquisition masks; no real-camera exposures are modified.',
        metrics_region='Registration overlap by default. Local windows erode the overlap footprint; ssim_union and mae_union additionally score all acquired pixels.',
        seam_delta_e76='Mean distance between 5x5 mean CIE Lab samples across cut edges centered inside overlap. Centers 9 pixels apart in x or y, opposite owners, both windows on valid support; line identical for all three methods. Includes real scene gradients.',
        support_boundary_delta_e76='Same 9-pixel probes across overlap / single-camera boundaries, independent of graph-cut location. Detects jumps caused by a donor disappearing at its support edge.',
        white_balance='Per-scene diagnostic on up to 32000 paired overlap pixels sampled at fixed sorted-index ranks, all six RAW channel codes in [8,248]. Median paired CIE76 before and after white balance. Excluded from timings.',
        clipping='8-bit OpenCV BGR→GRAY (Rec.601): percentage of overlap luma >248 (highlight) or <8 (black).',
        contrast_rms='Mean of 9x9 population standard deviation of 8-bit luma over valid interior windows.',
        detail_entropy_bits='Pixel-count weighted mean of local 256-bin luma Shannon entropy in fixed 32x32 blocks with ≥80% overlap support; luma_entropy_bits is global overlap entropy.',
        truth='Original unmodified clean JPG crop, not either exposure. Standard 11x11 sigma=1.5 SSIM averaged over BGR channels and valid window centers; MAE over BGR code values. No fitting to references, no metric for unlabelled real pairs.')
    summary = dict(benchmark='order15-hdr-exposure', opencv=cv2.__version__, numpy=np.__version__,
                   protocol=method_notes, sources=meta, rows=rows)
    (HERE/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf8')


if __name__ == '__main__':
    main()
