"""Raster report from actual measured outputs only; no generated imagery."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

NAVY="#101b29"
PANEL="#192a3c"
PAPER="#f2f6fa"
MUTED="#a8bbcb"
ON="#41d4b2"
AMBER="#ffc875"
OFF="#354a60"
MODULES = [
    ("extreme_matching","救援"),("auto_lens_undistort","镜头"),("apap","APAP"),("layered_parallax","分层"),
    ("hdr_color_harmony","HDR"),("dynamic_ghost_cleaner","动态"),("fast_hierarchical_seam","快缝"),
    ("tiled_multiband","分块"),("detail_enhance_warped","细节"),("cloud_seam_repair","云修")]


def _font(size):
    for name in ("msyh.ttc","NotoSansCJK-Regular.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default(size)


def _text(d,xy,content,size=22,fill=PAPER):
    d.text(xy,content,font=_font(size),fill=fill)


def _thumb(canvas,row,out,xy,wh):
    x,y=xy
    w,h=wh
    draw=ImageDraw.Draw(canvas)
    draw.rectangle((x,y,x+w-1,y+h-1),fill="#0a121b")
    if not row["success"]:
        _text(draw,(x+24,y+h//2-17),"未通过配准守卫",22,AMBER)
        return
    with Image.open(out/row["preview"]) as im:
        fitted=ImageOps.contain(im,(w,h),method=Image.Resampling.LANCZOS)
        canvas.paste(fitted,(x+(w-fitted.width)//2,y+(h-fitted.height)//2))


def _matrix(d,rows,x,y):
    pitch,step=58,62
    left=x+224
    _text(d,(x,y),"诊断矩阵  /  10 场景 × 10 可选引擎",28)
    _text(d,(x,y+52),"绿：实际执行    ·    灰：跳过    /    不含必跑诊断与体检",19,MUTED)
    for c,(_,title) in enumerate(MODULES):
        _text(d,(left+c*pitch,y+111),title,18,MUTED)
    for j,r in enumerate(rows):
        yy=y+160+step*j
        _text(d,(x,yy),f"{j+1:02d}   "+r["title"].split(" · ")[0],23)
        mods=r["auto_pro"]["enabled_modules"]
        for c,(name,_) in enumerate(MODULES):
            xx=left+pitch*c
            d.rounded_rectangle([xx,yy+2,xx+39,yy+29],6,fill=ON if name in mods else OFF)


def make_plates(report,out):
    rows=report["cases"]
    image=Image.new("RGB",(2390,1830),NAVY)
    d=ImageDraw.Draw(image)
    _text(d,(46,31),"曦源  /  SMART AUTO-PRO",38)
    _text(d,(47,91),"零配置双图拼接：同一输入、默认对照、逐项核验",35)
    _text(d,(48,151),"ORDER 29    /    六类典型场景预览     ·     完整画幅等比展示     ·     不将无参考分数当成真值",23,MUTED)
    _text(d,(46,222),"场景 / 疼点",23,MUTED)
    _text(d,(270,222),"01   默认基础模式",25)
    _text(d,(866,222),"02   Smart Auto-Pro",25)
    for j,i in enumerate((0,2,4,6,8,9)):
        r=rows[i]
        y=283+j*247
        d.line((44,y-13,1403,y-13),fill=OFF,width=1)
        _text(d,(46,y+9),f"{i+1:02d}",23,ON)
        scene,pain=r["title"].split(" · ")
        _text(d,(45,y+50),scene,32)
        _text(d,(46,y+100),pain,22,MUTED)
        for x,k in ((270,"baseline"),(842,"auto_pro")):
            it=r[k]
            _thumb(image,it,out,(x,y),(543,173))
            val=f"{it['audit']['overall_score']:.2f}" if it["audit"] else "—"
            _text(d,(x,y+181),f"体检  {val}  /  100      {it['seconds']:.2f} s",20,MUTED)
    d.rounded_rectangle((1440,223,2344,1719),radius=20,fill=PANEL)
    _matrix(d,rows,1480,267)
    stat=report["summary"]
    _text(d,(1480,1136),"判定与读法",32)
    lines=[
        "左侧为同一对输入两次独立运行的实际成片。",
        "右侧只计真正执行的高级模块，不计候选尝试。",
        "手工预设主要痛点；视差接受 APAP 或双层。",
        "实拍可能含多个未标注痛点，额外触发按 FP。",
        "两种方法均在成片上运行相同的六维体检。",
        f"模块家族微平均：P {stat['precision']:.1%}   /   R {stat['recall']:.1%}",
        f"整组决策与预设完全相同：{stat['exact']} / {len(rows)}",
    ]
    for j,txt in enumerate(lines):
        _text(d,(1480,1205+54*j),txt,22,ON if j>=5 else MUTED)
    _text(d,(46,1774),"依据：auto_pro_report.json + auto_pro_metrics.csv    /    单次 CPU 实测，无云端修图、无手工蒙版。",21,MUTED)
    image.save(out/"smart_auto_pro_overview.png",optimize=True)
    panel=Image.new("RGB",(950,900),PANEL)
    _matrix(ImageDraw.Draw(panel),rows,40,38)
    panel.save(out/"auto_pro_decision_matrix.png",optimize=True)
