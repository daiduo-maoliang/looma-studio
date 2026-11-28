"""Pillow-rendered plate for the measured scaling experiment (no matplotlib)."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font_path() -> tuple[str, bool]:
    candidates = [
        Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts/msyh.ttc',
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
    ]
    for path in candidates:
        if path.is_file():
            return str(path), True
    return 'DejaVuSans.ttf', False


def render_scaling(rows: list[dict[str, Any]], crops: tuple[np.ndarray, ...],
                   xy: tuple[int,int], target: Path) -> None:
    """Render legible bilingual labels when a CJK font is available."""
    im = Image.new('RGB',(2020,1440),'#f3f6f8')
    draw = ImageDraw.Draw(im)
    face, cjk = _font_path()
    fonts = {s:ImageFont.truetype(face,s) for s in (18,20,22,24,25,28,31,45)}
    navy, orange, teal, grey = '#19334a', '#ae5922','#007574','#536c78'

    def tx(x: int|float, y: int|float, value: str, size: int=24, color: str=navy,
           anchor: str='lt') -> None:
        draw.text((x,y),value,fill=color,font=fonts[size],anchor=anchor)

    def label(cn: str, en: str) -> str:
        return cn+' / '+en if cjk else en

    def card(box: tuple[int,int,int,int]) -> None:
        draw.rounded_rectangle(box,radius=18,fill='white',outline='#d9e3e6',width=2)

    draw.rectangle((0,0,2020,145),fill=navy)
    tx(46,24,label('全景拼接','CPU scaling study'),45,'white')
    tx(48,95,'ORDER 17     /     FULL-RES DP + WHOLE CANVAS    vs.    HIERARCHICAL DP + STREAMED TILES',
       22,'#b7d7db')

    for panel,start in enumerate((38,694,1350)):
        card((start,174,start+632,570))
        bx,by = start+80,502
        xs = [bx+50+117*i for i in range(4)]
        ytop = 274
        ylabel = ['ms  (log scale)', 'ratio', 'MiB'][panel]
        title = [label('总耗时','Total time'),label('加速比','Speedup'),
                 label('进程峰值','Peak RSS')][panel]
        tx(start+24,201,title,31)
        tx(start+564,231,ylabel,18,grey,'rt')
        if panel == 1:
            v1,v2 = [[r[k+'_speedup'] for r in rows] for k in ('seam','total')]
        else:
            key = 'total_ms' if panel == 0 else 'process_peak_rss_mib'
            v1,v2 = [[r[mode][key] for r in rows] for mode in ('baseline','accelerated')]
        if panel == 0:
            lo,hi = math.floor(math.log10(min(v1+v2))), math.ceil(math.log10(max(v1+v2)))
            ticks = [10**i for i in range(lo,hi+1)]
            def ypos(v: float) -> float:
                return by-(by-ytop)*(math.log10(v)-lo)/max(1,hi-lo)
        else:
            high = max(v1+v2)
            unit = 10**math.floor(math.log10(high/4))
            step = math.ceil(high/(unit*4))*unit
            ticks = [step*i for i in range(5)]
            def ypos(v: float) -> float:
                return by-(by-ytop)*v/(4*step)
        for tick in ticks:
            py = ypos(tick)
            draw.line((bx,py,start+597,py),fill='#d5dfe3',width=1)
            tx(bx-10,py,f'{tick:g}',18,grey,'rm')
        for x,r in zip(xs,rows):
            tx(x,by+12,f'{r["width"]//1024}K',20,grey,'mt')
        for k,series,col in ((0,v1,orange),(1,v2,teal)):
            if panel == 0:
                pts = [(x,ypos(v)) for x,v in zip(xs,series)]
                draw.line(pts,fill=col,width=5)
                for x,y in pts:
                    draw.ellipse((x-6,y-6,x+6,y+6),fill=col)
            else:
                for x,v in zip(xs,series):
                    left = x-30+32*k
                    draw.rectangle((left,ypos(v),left+26,by),fill=col)
        tx(start+35,245,'Seam' if panel == 1 else 'Full',18,orange)
        tx(start+136,245,'Total' if panel == 1 else 'Tiled',18,teal)

    card((38,593,1982,868))
    tx(64,615,label('分项实测','Measurements'),28)
    columns = (73,310,565,840,1094,1360,1575,1773)
    headers = ('Canvas','DP (ms)','Blend (ms)','Total (ms)','Peak (MiB)','MAE (DN)','PSNR (dB)','SSIM (Y)')
    for x,s in zip(columns,headers):
        tx(x,663,s,22,grey)
    for i,r in enumerate(rows):
        y = 702+i*39
        if i%2==0:
            draw.rectangle((58,y-5,1963,y+26),fill='#f3f7f8')
        vals = [f'{r["width"]} × {r["height"]}']
        for key in ('seam_ms','blend_ms','total_ms','process_peak_rss_mib'):
            vals.append(' / '.join(f'{r[m][key]:.0f}' for m in ('baseline','accelerated')))
        q = r['fidelity']
        vals.extend([f'{q["mae_dn"]:.4f}','∞' if q['psnr_db'] is None else f'{q["psnr_db"]:.2f}',
                     f'{q["ssim_y"]:.6f}'])
        for x,s in zip(columns,vals):
            tx(x,y,s,22)
    card((38,891,1982,1403))
    tx(64,913,label('8K 拼缝局部','8K seam crop'),31)
    tx(1949,920,f'Source ROI: x={xy[0]}, y={xy[1]}, 146 × 92 px   |   4× nearest-neighbor',
       20,grey,'rt')
    diff = np.minimum(cv2.absdiff(*crops).astype(np.uint16)*16,255).astype(np.uint8)
    tiles = (*crops,diff)
    for i,(tile,name) in enumerate(zip(tiles,('Full-res reference','Hierarchical + tiled',
                                                'Absolute difference ×16'))):
        x = 74+i*643
        rgb = cv2.cvtColor(tile,cv2.COLOR_BGR2RGB)
        im.paste(Image.fromarray(rgb).resize((584,368),Image.Resampling.NEAREST),(x,994))
        tx(x,961,name,22,orange if i == 0 else teal if i == 1 else grey)
    tx(41,1413,'Paired values: full / tiled.   RSS: maximum across isolated processes.   Time: median of stage sums.',18,grey)
    im.save(target)
