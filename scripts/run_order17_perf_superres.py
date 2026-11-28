"""Reproduce Order 17 on CPU: python scripts/run_order17_perf_superres.py

Run from the repository root with PYTHONPATH set to that root. Experiment B/C
require the pinned library inputs (see scripts/order17_detail_eval.py). Each A
measurement uses a fresh process; temporary full-size arrays stay in the worktree.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import PIL
import skimage

from xiyuan_mvp.image_io import read_image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'outputs/order17-perf-superres-20261128'
PHOTO = Path('outputs/order1-seam-cut-20261127/cases/rew-apap-railtracks-76259972/08_optimal_multiband.png')
Json = dict[str, Any]


def _json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def canvases(width: int) -> tuple[np.ndarray, ...]:
    """Center-crop a real panorama to 2:1, scale, then introduce a known residual.

    Even at 8K this is a *scaling* workload, not a native 8K camera capture.
    Both methods see identical masks, exposure offset and fractional-pixel warp.
    """
    image = read_image(ROOT / PHOTO)
    h, w = image.shape[:2]
    h2, w2 = min(h, w // 2), min(w, h * 2)
    y, x = (h-h2)//2, (w-w2)//2
    a = cv2.resize(image[y:y+h2, x:x+w2], (width, width//2),
                   interpolation=cv2.INTER_AREA if width <= w2 else cv2.INTER_CUBIC)
    matrix = np.float32([[1, 0, .65], [0, 1, .35]])
    b = cv2.warpAffine(a, matrix, a.shape[1::-1], flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    cv2.add(b, (3, 4, 5, 0), dst=b)
    ma = np.zeros(a.shape[:2], np.uint8)
    mb = ma.copy()
    ma[:, :3*width//4] = 1
    mb[:, width//4:] = 1
    a[:, 3*width//4:] = b[:, :width//4] = 0
    return a, b, ma, mb


def measure_variant(width: int, variant: str, work: Path, save: bool) -> None:
    from xiyuan_mvp.perf_engine import (
        StageProfiler, fast_hierarchical_optimal_seam, full_canvas_multiband_blend,
        full_resolution_optimal_seam, tiled_multiband_blend,
    )

    cv2.setNumThreads(4)
    seam, blend = ((full_resolution_optimal_seam, full_canvas_multiband_blend)
                   if variant == 'baseline' else (fast_hierarchical_optimal_seam, tiled_multiband_blend))
    a, b, ma, mb = canvases(width)
    gc.collect()
    profiler = StageProfiler()
    with profiler.stage('seam'):
        owner, _, edge = seam(a, b, ma, mb)
    del _, edge
    with profiler.stage('blend'):
        result = blend(a, b, ma, mb, owner, levels=5)
    records = profiler.records
    row = {r['name']+'_ms': r['elapsed_ms'] for r in records}
    peak = max(r['peak_rss_mib'] for r in records)
    row.update(total_ms=row['seam_ms']+row['blend_ms'], stage_peak_rss_mib=peak,
               process_peak_rss_mib=max(r['process_peak_rss_mib'] for r in records),
               incremental_rss_mib=max(0, peak-records[0]['start_rss_mib']), stages=records)
    _json(work/f'{variant}.json', row)
    if save:
        np.save(work/f'{variant}.npy', result, allow_pickle=False)
        if variant == 'baseline':
            np.save(work/'owner.npy', owner, allow_pickle=False)


def quality(a: np.ndarray, b: np.ndarray) -> Json:
    """BGR MAE/PSNR + luminance SSIM. Exact valid-window mean, stripe bounded.

    Uniform 7x7 window, K1=0.01, K2=0.03, sample covariance and 255 DN range
    match skimage's default grayscale SSIM. No resize or seam-only sampling.
    """
    h, w = a.shape[:2]
    l1, l2, ssim = 0., 0., 0.
    c1, c2 = (.01*255)**2, (.03*255)**2
    for y in range(0, h, 128):
        y1 = min(y+128, h)
        d = cv2.absdiff(a[y:y1], b[y:y1])
        l1 += float(np.sum(d, dtype=np.uint64))
        l2 += cv2.norm(d, normType=cv2.NORM_L2SQR)
        lo, hi = max(3, y), min(y1, h-3)
        if lo >= hi:
            continue
        sl = np.s_[lo-3:hi+3]
        xx, yy = (cv2.cvtColor(v[sl], cv2.COLOR_BGR2GRAY).astype(np.float64) for v in (a, b))
        def mean(x: np.ndarray) -> np.ndarray:
            return cv2.blur(x, (7, 7))[3:-3, 3:-3]
        mx, my = mean(xx), mean(yy)
        var = (mean(xx*xx)-mx*mx + mean(yy*yy)-my*my) * (49/48)
        cov = (mean(xx*yy)-mx*my) * (49/48)
        ssim += float(np.sum(((2*mx*my+c1)*(2*cov+c2))/((mx*mx+my*my+c1)*(var+c2))))
    mse = l2 / a.size
    return {'mae_dn': l1/a.size, 'psnr_db': 10*math.log10(255**2/mse) if mse else None,
            'pixel_identical': l1 == 0, 'ssim_y': ssim / ((w-6)*(h-6))}


def scaling(work: Path, repeats: int) -> tuple[list[Json], tuple[np.ndarray, ...], tuple[int,int]]:
    from xiyuan_mvp.perf_engine import tiled_multiband_blend

    rows = []
    for width in (1024, 2048, 4096, 8192):
        raw: dict[str, list[Json]] = {'baseline': [], 'accelerated': []}
        for n in range(repeats):
            for variant in (list(raw) if n%2 == 0 else list(reversed(raw))):
                cmd = [sys.executable, __file__, '--worker', variant, '--width', str(width),
                       '--work', str(work)]
                if n == 0:
                    cmd.append('--save')
                subprocess.run(cmd, check=True, cwd=ROOT)
                raw[variant].append(json.loads((work/f'{variant}.json').read_text(encoding='utf-8')))
        base, fast, owner = (np.load(work/f'{k}.npy', mmap_mode='r')
                             for k in ('baseline','accelerated','owner'))
        row: Json = {'width':width, 'height':width//2, 'trials':raw}
        for name, trials in raw.items():
            row[name] = {k: (max if k.endswith('mib') else statistics.median)(t[k] for t in trials)
                         for k in trials[0] if k != 'stages'}
        for part in ('seam', 'blend', 'total'):
            row[part+'_speedup'] = row['baseline'][part+'_ms'] / row['accelerated'][part+'_ms']
        row['fidelity'] = quality(base, fast)
        # Separate boundary errors from changing the DP solution. Never timed.
        same = tiled_multiband_blend(*canvases(width), owner, levels=5)
        row['same_owner_blend'] = quality(base, same)
        rows.append(row)
        if width == 8192:
            y = width//4-46
            # Center at the actual baseline cut, not a convenient black corner.
            transitions = np.flatnonzero(owner[y+46,1:] != owner[y+46,:-1])
            x = int(transitions[0])-73
            crops = tuple(np.array(im[y:y+92,x:x+146]) for im in (base,fast))
        del base, fast, owner, same
        print(f'A/{width}: {row["total_speedup"]:.2f}x, SSIM {row["fidelity"]["ssim_y"]:.6f}', flush=True)
    return rows, crops, (x, y)


def digest_features(outputs: list) -> list[str]:
    """Hash ordered coordinates AND all keypoint metadata AND descriptor bytes."""
    hashes = []
    for kp, desc in outputs:
        digest = hashlib.sha256()
        digest.update(struct.pack('<I',len(kp)))
        for k in kp:
            digest.update(struct.pack('<5f2i', *k.pt,k.size,k.angle,k.response,k.octave,k.class_id))
        if desc is not None:
            digest.update(str((desc.shape,desc.dtype)).encode())
            digest.update(desc.tobytes())
        hashes.append(digest.hexdigest())
    return hashes


def features(repeats: int) -> Json:
    from xiyuan_mvp.perf_engine import parallel_extract_features

    from scripts.order17_photo_sources import prepare_photos

    cases = prepare_photos(ROOT, indices=(0,3,4,24,25))
    files = [f for case in cases for f in case['files']]
    images, manifest = [], []
    for item in files:
        p = Path('data/gpt-fusion-library') / item['local_source']
        if hashlib.sha256((ROOT/p).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Source hash mismatch: ' + p.as_posix())
        im = read_image(ROOT/p)
        orig = im.shape[:2]
        scale = min(1., 1920/max(orig))
        if scale < 1.:
            im = cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        images.append(im)
        manifest.append({'file':p.as_posix(),'sha256':item['sha256'], 'source_hw':list(orig),
                         'processed_hw':list(im.shape[:2])})
    cv2.setNumThreads(1)  # Fixed on both sides; no nested OpenCV worker pool.
    nthreads = min(4, os.cpu_count() or 1)
    rows = {}
    for method in ('ORB','SIFT'):
        parallel_extract_features(images[:1],method,max_workers=1)
        ms: dict[str,list[float]] = {'serial':[], 'parallel':[]}
        canonical = None
        match = True
        for n in range(repeats):
            for mode in (list(ms) if n%2 == 0 else list(reversed(ms))):
                start = time.perf_counter()
                res = parallel_extract_features(images, method, max_workers=1 if mode=='serial' else nthreads)
                ms[mode].append((time.perf_counter()-start)*1000)
                hashes = digest_features(res)
                if canonical is None:
                    canonical = hashes
                match &= hashes == canonical
                counts = [len(r[0]) for r in res]
        s, p = (statistics.median(ms[k]) for k in ('serial','parallel'))
        rows[method] = dict(trials_ms=ms, serial_ms=s, parallel_ms=p, speedup=s/p,
                            identical=match, feature_counts=counts, ordered_output_sha256=canonical)
        print(f'B/{method}: {s/p:.2f}x, identical={match}',flush=True)
    return {'inputs':manifest,'workers':nthreads,'opencv_threads':1,'methods':rows}


def detail_summary(rows: list[Json]) -> list[Json]:
    """Macro median: one vote per pair, not weighted by warped region size."""
    groups = ['all', *sorted({r['kind'] for r in rows})]
    result = []
    for name in groups:
        group = [r for r in rows if name == 'all' or r['kind'] == name]
        summary = {'case':name,'pair_count':len(group),
                   'auto_disabled':sum(r['gain'] == 0 for r in group),
                   'anchor_changed_pixels':sum(r['anchor_changed_pixels'] for r in group),
                   'anchor_max_abs_diff':max(r['anchor_max_abs_diff'] for r in group),
                   'halo_overshoot_ratio_max':max(r['halo_overshoot_ratio'] for r in group)}
        for metric in ('tenengrad','lap_var'):
            for suffix in ('recovery_ratio','raw_to_anchor','enhanced_to_anchor'):
                key = metric+'_'+suffix
                values = [r[key] for r in group if r[key] is not None]
                summary['median_'+key] = statistics.median(values) if values else None
        result.append(summary)
    return result


def write_report(out: Path, report: Json) -> None:
    """One comparable row per resolution, extractor or scene; raw trials in JSON."""
    report['C_summary'] = detail_summary(report['C'])
    _json(out/'perf_superres_report.json', report)
    records = []
    for a in report['A']:
        row = {'experiment':'A', 'case':f"{a['width']}x{a['height']}"}
        for name in ('baseline','accelerated','fidelity','same_owner_blend'):
            row.update({f'{name}_{k}': v for k, v in a[name].items()})
        row.update({k:v for k,v in a.items() if k.endswith('_speedup')})
        records.append(row)
    for method, b in report['B']['methods'].items():
        records.append({'experiment':'B','case':method,'image_count':len(report['B']['inputs']),
                        **{k:v for k,v in b.items() if not isinstance(v,(list,dict))}})
    for c in report['C']:
        records.append({'experiment':'C', **{k:v for k,v in c.items()
                                             if not isinstance(v,(list,dict))}})
    records.extend({'experiment':'C_summary', **row} for row in report['C_summary'])
    columns = list(dict.fromkeys(k for row in records for k in row))
    with (out/'perf_superres_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def source_snapshot() -> dict[str,str]:
    """Hash normalized source (checkout CRLF does not change the run identity)."""
    paths = ['scripts/run_order17_perf_superres.py','scripts/order17_scaling_chart.py',
             'scripts/order17_photo_sources.py','scripts/order17_detail_eval.py',
             'xiyuan_mvp/perf_engine.py','xiyuan_mvp/hierarchical_seam.py',
             'xiyuan_mvp/multiband.py','xiyuan_mvp/stage_profiler.py',
             'xiyuan_mvp/seam_detail_enhancer.py']
    return {k:hashlib.sha256((ROOT/k).read_text(encoding='utf-8').encode()).hexdigest()
            for k in paths}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--worker',choices=['baseline','accelerated'],help=argparse.SUPPRESS)
    p.add_argument('--width',type=int,help=argparse.SUPPRESS)
    p.add_argument('--work',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--save',action='store_true',help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        measure_variant(args.width,args.worker,args.work,args.save)
        return
    if args.repeats < 1:
        p.error('--repeats must be positive')
    out = args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    from scripts.order17_scaling_chart import render_scaling
    snapshot = source_snapshot()
    cv2.setNumThreads(4)
    with tempfile.TemporaryDirectory(prefix='a17-',dir=out) as temp:
        a, crops, xy = scaling(Path(temp),args.repeats)
    with tempfile.TemporaryDirectory(prefix='report17-',dir=out) as staging:
        stage = Path(staging)
        render_scaling(a,crops,xy,stage/'perf_8k_scaling.png')
        from scripts.order17_detail_eval import run_detail_eval
        c = run_detail_eval(ROOT,stage)
        b = features(args.repeats)
        report = {'protocol':{
            'python':platform.python_version(),'os':platform.system()+' '+platform.release(),
            'pillow':PIL.__version__,'skimage':skimage.__version__,
            'logical_cpus':os.cpu_count(),'opencv':cv2.__version__,'numpy':np.__version__,
            'trials_per_mode':args.repeats,'opencv_threads_A':4,'levels':5,'band':24,'tile_size':512,
            'source_A':PHOTO.as_posix(),'source_A_sha256':hashlib.sha256((ROOT/PHOTO).read_bytes()).hexdigest(),
            'construction_A':'2:1 center crop; rescale; right view: +0.65,+0.35px bilinear shift; BGR offset 3,4,5; horizontal overlap: middle half.',
            'time':'A: median of separate processes per trial/variant; stage sums exclude input construction, verification and disk I/O. B: warmed, alternating serial/parallel; median; excludes decode and hashing.',
            'rss':'MiB. Max across trials: process peak is OS lifetime high-water, including input preparation; incremental = stage peak less RSS at seam entry, floored at zero.',
            'quality':'Full canvas. BGR MAE and PSNR; SSIM on OpenCV gray, uniform 7x7 sample covariance, valid pixels. Null PSNR denotes bit-exact (+infinity). same_owner_blend isolates tiling from seam path changes.',
            'source_B':'Five real photographed pairs (manifest indices 0,3,4,24,25) in pinned research-cases.json; aspect preserved; native or downsampled to long side 1920.'
        },'A':a,'B':b,'C':c}
        if snapshot != source_snapshot():
            raise RuntimeError('Source changed during execution; rerun for consistent evidence')
        report['protocol']['source_sha256'] = snapshot
        write_report(stage,report)
        for filename in ('perf_8k_scaling.png','detail_enhancement_overview.png',
                         'perf_superres_metrics.csv','perf_superres_report.json'):
            (stage/filename).replace(out/filename)



if __name__ == '__main__':
    main()
