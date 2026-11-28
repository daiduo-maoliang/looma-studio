"""Offline midterm replay. Run with .venv/Scripts/python.exe from any directory."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'outputs/midterm-survey'
sys.path.insert(0, str(ROOT))
from xiyuan_mvp.optimal_seam import optimal_seam
from xiyuan_mvp.multiband import multiband_blend

# Native-image approximate subject coordinates, localized on the archived
# feather and source-pair previews BEFORE looking at the new result. ROI search
# refines these centers by source disagreement only, never by method scores.
FOCUS = {
    'lpc-cup-e95e0f77': ('庭院 · 杯子', .366, .58),
    'rew-apap-railtracks-76259972': ('铁轨 · 吊车与楼体', .443, .326),
    'rew-anap-intersection-88514d1e': ('路口 · 楼顶与标线', .40, .31),
    'rew-fcase-guardbar-e6936384': ('弯道 · 隔离桩', .50, .55),
    'ges-ges-22-wandaindoor-1-e6cdae8f': ('万达室内 · 人物', .535, .465),
    'ges-ges-18-railstation-1-3afa9293': ('站台 · 盲道砖', .49, .77),
    'openpano-example-data-myself-3780a5b9': ('操场 · 运动人物', .50, .676),
    'rew-rew-wall-de776f7d': ('石墙 · 拱洞', .36, .42),
    'ges-apap-01-garden-b6f9916a': ('花园 · 建筑与树冠', .48, .405),
    'openpano-example-data-cmu0-ca577bf1': ('校园 · 草坪树影', .51, .53),
}
CONTROLS = {
    'controlled-brick': 'neural-validation/cases/brick_wall_005_local_11',
    'controlled-wood': 'neural-validation/cases/fine_grained_wood_local_11',
    'controlled-planks': 'neural-validation/cases/dark_wooden_planks_gradient',
    'controlled-coffee': 'gpt-fusion-library/coffee-clean',
    'controlled-text': 'gpt-fusion-library/text-grid-clean',
}
METHODS = ('feather', 'clear', 'optimal')


def read(path, gray=False):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    return im


def save(path, im):
    path.parent.mkdir(exist_ok=True, parents=True)
    ok, buf = cv2.imencode('.png', im, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise IOError(path)
    buf.tofile(path)


def center_line(ma, mb):
    # The old methods have soft weights rather than a thin cut. An explicitly
    # defined comparison line is the 50% distance-feather decision boundary.
    da = cv2.distanceTransform(ma, cv2.DIST_L2, 5)
    db = cv2.distanceTransform(mb, cv2.DIST_L2, 5)
    owner = (ma > 0) & ((da >= db) | (mb == 0))
    del da, db
    other = ~owner & (mb > 0)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return (ma > 0) & (mb > 0) & (
        (owner & (cv2.dilate(other.view(np.uint8), cross) > 0))
        | (other & (cv2.dilate(owner.view(np.uint8), cross) > 0)))


def gradient(image):
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.dstack([cv2.Sobel(y, cv2.CV_16S, i, 1-i) for i in (1, 0)])


def evaluate(a, b, ma, mb, outputs, line, center):
    """Native resolution; bounded scratch. L1 distance to nearer *vector*
    gradient of the two observations is a ghosting proxy, not ground truth.
    """
    ov = cv2.bitwise_and(ma, mb)
    valid = cv2.erode(ov, np.ones((3, 3), np.uint8))
    sums = np.zeros(3); n = 0
    cost_sums = np.zeros(2); lengths = np.zeros(2, np.int64)
    exterior_errors = 0; outside_errors = 0
    for y in range(0, ma.shape[0], 128):
        end = min(y + 128, ma.shape[0])
        roi = np.s_[y:end, :]
        start, stop = max(y-1, 0), min(end+1, ma.shape[0])
        sel = np.s_[start:stop, :]
        inner = slice(y-start, end-start)
        aa, bb = gradient(a[sel]), gradient(b[sel])
        m = valid[roi] > 0
        n += m.sum()
        for j, im in enumerate(outputs):
            f = gradient(im[sel])
            e = np.minimum(np.abs(aa-f).sum(2, dtype=np.int32),
                           np.abs(bb-f).sum(2, dtype=np.int32))
            sums[j] += e[inner][m].sum(dtype=np.float64) / 8.
        for j, mask in enumerate((center, line)):
            chosen = mask[roi]
            lengths[j] += chosen.sum()
            cost_sums[j] += cv2.absdiff(a[roi], b[roi])[chosen].sum(dtype=np.float64) / 3.
        va, vb = ma[roi]>0, mb[roi]>0
        final = outputs[-1][roi]
        for im, exclusive in ((a, va & ~vb), (b, vb & ~va)):
            exterior_errors += np.any(final[exclusive] != im[roi][exclusive], axis=1).sum()
        outside_errors += np.any(final[~(va|vb)] != 0, axis=1).sum()
    return {
        **dict(zip(('ghost_'+s for s in METHODS), (sums/n).tolist())),
        **{k: float(t/l) if l else None for k,t,l in zip(
            ('seam_rgb_mae_center','seam_rgb_mae_optimal'), cost_sums, lengths)},
        'center_pixels':int(lengths[0]), 'seam_pixels':int(lengths[1]),
        'overlap_pixels':cv2.countNonZero(ov), 'gradient_pixels':int(n),
        'exclusive_changed':int(exterior_errors), 'outside_nonblack':int(outside_errors),
    }


def truth_scores(cid, case, outputs, a, overlap):
    ref = read(ROOT/'data'/CONTROLS[cid]/'reference.png')
    run = json.loads((case/'run.json').read_text('utf8'))
    canvas = cv2.warpPerspective(ref, np.array(run['canvas_transform']), a.shape[1::-1])
    assert np.array_equal(a[overlap], canvas[overlap]), 'GT does not align with anchor'
    scores = {f'truth_mae_{name}': float(cv2.absdiff(im,canvas)[overlap].mean())
              for name, im in zip(METHODS, outputs)}
    scores['truth_no_regression'] = scores['truth_mae_optimal'] <= scores['truth_mae_clear']
    return scores


def roi_for(case_id, a, b, overlap):
    # Select the largest available 4:3 native rectangle wholly inside overlap
    # and containing the identified subject. Among nearby candidates choose
    # high input high-pass + color disagreement, not low output ghost energy.
    title, xf, yf = FOCUS[case_id]
    h, w = overlap.shape
    ax, ay = int(w*xf), int(h*yf)
    for size in range(640, 31, -16):
        rw,rh = size, size*3//4
        if rw > w or rh > h:
            continue
        options = []
        for dy in np.linspace(-.36,.36,13):
            for dx in np.linspace(-.36,.36,13):
                x = min(max(0,round(ax+(dx-.5)*rw)), w-rw)
                y = min(max(0,round(ay+(dy-.5)*rh)), h-rh)
                ov = overlap[y:y+rh,x:x+rw]
                if not ov.all():
                    continue
                sel = np.s_[y:y+rh:3,x:x+rw:3]
                l,r = (cv2.cvtColor(im[sel], cv2.COLOR_BGR2GRAY).astype(np.float32) for im in (a,b))
                diff = l-r
                v = np.abs(diff-cv2.GaussianBlur(diff,(7,7),0)).mean() + .2*np.abs(diff).mean()
                options.append((v/(1 + .8*(dx*dx+dy*dy)), x, y))
        if options:
            _, x, y = max(options)
            return int(x), int(y), rw, rh
    raise ValueError(f'No overlap rectangle near target in {case_id}')


def font(size,bold=False):
    paths = ([Path('C:/Windows/Fonts/msyhbd.ttc')] if bold else []) + [
        Path('C:/Windows/Fonts/msyh.ttc'),
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
    return ImageFont.truetype(str(next(p for p in paths if p.exists())), size)


def triptych(case_id, roi, outputs, row, *, secondary=None, archive_window=False):
    x,y,w,h = roi
    disp_w, disp_h = 640, 480
    sheet = Image.new('RGB', (disp_w*3,disp_h+111), '#142335')
    pen = ImageDraw.Draw(sheet)
    pen.text((16,5), (secondary or FOCUS[case_id][0])+'    /    '+case_id, fill='white', font=font(25,True))
    info = (f"原图裁窗 ({x},{y}) {w}×{h}　｜　全重叠梯度残差 ↓   "
            f"{row['ghost_feather']:.2f} / {row['ghost_clear']:.2f} / {row['ghost_optimal']:.2f}　｜　"
            f"线位 RGB MAE（等权线 → 新缝） {row['seam_rgb_mae_center']:.2f} → {row['seam_rgb_mae_optimal']:.2f}"
            f"　｜　新算法 {row['algorithm_seconds']:.3f} s")
    pen.text((16,40), info, fill='#c2d4e6', font=font(20))
    for i,(im,name) in enumerate(zip(outputs,('传统羽化 Feather','旧 0.5.1 清晰融合','新 · 避障切缝 + 多频段'))):
        col = i*disp_w
        pen.rectangle((col,76,col+disp_w-1,110),fill=('#354557','#344957','#0a6561')[i])
        pen.text((col+12,77), name, fill='white', font=font(22,True))
        crop = Image.fromarray(cv2.cvtColor(im[y:y+h,x:x+w],cv2.COLOR_BGR2RGB))
        sheet.paste(crop.resize((disp_w,disp_h),Image.Resampling.LANCZOS),(col,111))
    target=HERE/'figures'
    if secondary:
        target=target/('archived_window' if archive_window else 'secondary')
    target.mkdir(exist_ok=True,parents=True)
    sheet.save(target/(case_id+'.png'))


def run_case(case):
    cid = case.name
    a,b = (read(case/s) for s in ('02_warped_a.png','03_warped_b.png'))
    ma,mb = (read(case/s,True) for s in ('mask_a.png','mask_b.png'))
    before = perf_counter()
    la,lb,seam = optimal_seam(a,b,ma,mb)
    middle = perf_counter()
    result = multiband_blend(a,b,ma,mb,la)
    end = perf_counter()
    overlap = (ma>0) & (mb>0)
    assert not np.any(la & lb) and np.array_equal(la|lb,(ma|mb)>0)
    assert not np.any(seam & ~overlap)
    del la,lb
    dest = HERE/'cases'/cid
    save(dest/'08_optimal_multiband.png',result)
    save(dest/'08_seam_mask.png',255*seam.astype(np.uint8))
    vis=result.copy()
    vis[cv2.dilate(seam.view(np.uint8),np.ones((3,3),np.uint8))>0]=[40,235,255]
    save(dest/'08_seam_overlay.png',vis); del vis
    images = [read(case/s) for s in ('06_traditional.png','06_initial.png')]+[result]
    row = dict(case_id=cid, seam_seconds=middle-before, blend_seconds=end-middle,
               algorithm_seconds=end-before)
    row.update(evaluate(a,b,ma,mb,images,seam,center_line(ma,mb)))
    assert row['exclusive_changed']==row['outside_nonblack']==0
    if cid in CONTROLS:
        row.update(truth_scores(cid,case,images,a,overlap))
    if cid in FOCUS:
        roi = roi_for(cid,a,b,overlap)
        triptych(cid,roi,images,row)
        # Off-target but important visual audit: the 640px blind-tile crop
        # cannot simultaneously show the parallax step on the opposite platform.
        if cid == 'ges-ges-18-railstation-1-3afa9293':
            extra=(1820,2168,640,480)
            x,y,w,h=extra
            assert overlap[y:y+h,x:x+w].all()
            triptych(cid,extra,images,row,secondary='站台补窗 · 沟盖与对侧台沿断阶')
            # Register the right panel in docs/中期汇报/figures/10-站台砖两套方向.jpg
            # to archived B (SIFT similarity, scale 0.99998); this specific
            # historical audit straddles the A boundary, unlike all main crops.
            triptych(cid,(1280,2774,640,480),images,row,
                     secondary='站台 · 中期原热点复核（跨重叠边界）',archive_window=True)
        elif cid == 'rew-anap-intersection-88514d1e':
            extra=(547,519,608,456)
            x,y,w,h=extra
            assert overlap[y:y+h,x:x+w].all()
            triptych(cid,extra,images,row,secondary='路口补窗 · 路面标线')
        row.update(dict(zip(('roi_x','roi_y','roi_w','roi_h'),roi)))
    print(f"{cid}: {row['algorithm_seconds']:.3f}s; truth={row.get('truth_mae_optimal','n/a')}",flush=True)
    return row


def main():
    cv2.setNumThreads(4)
    cases = sorted(p for p in ARCHIVE.iterdir() if p.is_dir() and p.name!='previews')
    assert len(cases)==30 and set(FOCUS)|set(CONTROLS) <= {p.name for p in cases}
    start=perf_counter()
    rows=[run_case(p) for p in cases]
    hero = list(FOCUS)[:7]
    with Image.open(HERE/'figures'/(hero[0]+'.png')) as first:
        w,h = first.size
    canvas=Image.new('RGB',(w,h*len(hero)))
    for i,cid in enumerate(hero):
        with Image.open(HERE/'figures'/(cid+'.png')) as panel:
            canvas.paste(panel,(0,i*h))
    canvas.save(HERE/'ghosting_7_overview.png')
    paired=[r for r in rows if None not in (r['seam_rgb_mae_center'],r['seam_rgb_mae_optimal'])]
    mean=lambda key,items:statistics.mean(r[key] for r in items)
    aggregate=dict(cases=len(rows), wall_seconds=perf_counter()-start,
                   algorithm_total_seconds=sum(r['algorithm_seconds'] for r in rows),
                   algorithm_mean_seconds=mean('algorithm_seconds',rows),
                   algorithm_median_seconds=statistics.median(r['algorithm_seconds'] for r in rows),
                   algorithm_max_seconds=max(r['algorithm_seconds'] for r in rows),
                   valid_seam_comparisons=len(paired),
                   truth_nonregressions=sum(bool(r.get('truth_no_regression')) for r in rows),
                   truth_cases=len(CONTROLS),
                   changed_exclusive_pixels=sum(r['exclusive_changed'] for r in rows),
                   nonblack_exterior_pixels=sum(r['outside_nonblack'] for r in rows),
                   **{k:mean(k,paired) for k in ('seam_rgb_mae_center','seam_rgb_mae_optimal')},
                   **{('ghost_'+k):mean('ghost_'+k,rows) for k in METHODS})
    definitions={
        'aggregate':'Unweighted means over cases, evaluated at native resolution.',
        'ghost':'Gray Sobel gradient vector L1 distance to nearer of A/B vectors, /8; normalized by pixel count of 3x3-eroded full overlap. Proxy for blended edges, not a semantic detector.',
        'seam_rgb_mae':'Input RGB absolute difference in DN averaged along cut; comparator = 50% distance-feather ownership boundary (not the feather transition area). Missing lines have null cost.',
        'truth':'Independent reference.png from named fixture warped with archived A-to-canvas transform. MAE in RGB DN across whole overlap. Exact check vs warped A before scoring. No-regression iff <= archived 0.5.1 MAE.',
        'roi':'All ten crops contain a manually identified semantic anchor, are selected solely on input disagreement, entirely inside valid overlap, then identically displayed at 640x480 per panel.',
        'timing':'perf_counter wall time: optimal_seam + multiband only, no disk I/O, registration, scoring or graphics. wall_seconds includes decoded input, metrics and written visual outputs.',
    }
    impl={s:hashlib.sha256((ROOT/'xiyuan_mvp'/s).read_bytes()).hexdigest()
          for s in ('optimal_seam.py','multiband.py')}
    report=dict(aggregate=aggregate,definitions=definitions,
                control_reference_dirs=CONTROLS,algorithm_sha256=impl,rows=rows)
    (HERE/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False,ensure_ascii=False),'utf8')
    with (HERE/'summary.csv').open('w',newline='',encoding='utf-8-sig') as file:
        writer=csv.DictWriter(file,fieldnames=dict.fromkeys(k for r in rows for k in r))
        writer.writeheader();writer.writerows(rows)
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__':
    main()

