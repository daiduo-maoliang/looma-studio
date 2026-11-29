"""Build Order 31 publication plates from archived pixels and measurements, offline.

Run at the repository root: python -m scripts.build_readme_plates
Crops of comparison panels always share the same rectangle/scale. No image
synthesis, retouching or AI super-resolution is used to make these plates.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/assets"
INK, PAPER, LIME, MUTED, LINE = "#142321", "#F3F1E7", "#D9FA78", "#A9BBB2", "#455450"
SERIF, SANS, MONO, BOLD, ITALIC = "serif", "sans", "mono", "bold", "italic"


@lru_cache
def font(face, size):
    fonts = {SERIF: ("georgia.ttf", "DejaVuSerif.ttf"),
             ITALIC: ("georgiai.ttf", "DejaVuSerif-Italic.ttf"),
             SANS: ("segoeui.ttf", "DejaVuSans.ttf"),
             MONO: ("consola.ttf", "DejaVuSansMono.ttf"),
             BOLD: ("seguisb.ttf", "DejaVuSans-Bold.ttf")}
    for name in fonts[face]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError(f"Missing TrueType face for {face}")


def source(order, path):
    return next((ROOT / "outputs").glob(f"order{order}-*/{path}"))


def rgb(order, name):
    with Image.open(source(order, name)) as original:
        if original.mode == "RGBA":
            im = Image.new("RGB", original.size, INK)
            im.paste(original, mask=original.getchannel("A"))
            return im
        return original.convert("RGB")


def txt(im, x, y, words, size, face=SANS, color=PAPER, right=None):
    # Fit to the declared column and validate glyph bounds, including italics.
    draw = ImageDraw.Draw(im)
    right = im.width-24 if right is None else right
    while size > 10:
        f = font(face, size)
        if draw.textlength(words, font=f) <= right-x-2:
            break
        size -= 1
    bbox = draw.textbbox((x,y), words, font=f, anchor="lt")
    assert 0 <= bbox[0] and bbox[2] <= right+2 and bbox[3] < im.height, (words, bbox)
    draw.text((x,y), words, font=f, fill=color, anchor="lt")


def line(im, box, color=LINE):
    ImageDraw.Draw(im).line(box, fill=color, width=1)


def rect(im, box, color):
    ImageDraw.Draw(im).rectangle(box, fill=color)


def fit(im, src, box, contain=False):
    x,y,w,h = box
    if contain:
        rect(im, (x,y,x+w-1,y+h-1), "#101916")
        a = ImageOps.contain(src,(w,h), Image.Resampling.LANCZOS)
        im.paste(a,(x+(w-a.width)//2,y+(h-a.height)//2))
    else:
        im.paste(ImageOps.fit(src,(w,h), Image.Resampling.LANCZOS), (x,y))


def save(im, name, limit=1_200_000):
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / (name+".png")
    im.save(path, optimize=True)
    if path.stat().st_size >= limit:
        im.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)
    assert path.stat().st_size < limit, (name, path.stat().st_size)
    print(f"{path.name}: {im.width} x {im.height}, {path.stat().st_size:,} bytes")


TABS = ("tab1_pair_brush", "tab2_multi_360", "tab3_video_pano", "tab4_mosaic_audit")
TAB_LABELS = ("Pair retouch", "Spherical", "Video sweep", "Mosaic + audit")


def hero():
    im = Image.new("RGB",(1600,520),INK)
    txt(im,48,36,"FUDAN    /    XIYUAN",20,MONO,LIME)
    line(im,(48,77,667,77))
    txt(im,46,104,"Xiyuan",96,BOLD,right=673)
    txt(im,43,205,"Panorama Studio",71,ITALIC,right=675)
    txt(im,49,303,"Geometry-First + Surgical AI",31,SANS)
    txt(im,49,345,"Panorama Suite · v3.0",26,SANS,MUTED)
    line(im,(48,399,667,399))
    for x,w,big,small in [(48,109,"14","ENGINES"),(162,135,"840+","TESTS"),(311,158,"0 px","PROTECTED DRIFT"),(489,178,"< 8 GiB","OFFLINE GPU / T4")]:
        txt(im,x,421,big,37,BOLD,right=x+w)
        txt(im,x,472,small,16,MONO,MUTED,right=x+w)
    # Crop the central, observed portion of the field stitch; omit black canvas.
    field=rgb(1,"cases/rew-apap-railtracks-76259972/08_optimal_multiband.png").crop((120,300,3100,1620))
    # Area integration for the >3x reduction in the lead photograph.
    fh = round(field.width * 328 / 896)
    top = (field.height - fh) // 2
    observed = np.asarray(field)[top:top+fh]
    im.paste(Image.fromarray(cv2.resize(observed, (896, 328), interpolation=cv2.INTER_AREA)), (704, 0))
    rect(im,(704,0,1106,29),INK)
    txt(im,721,8,"FIG. A   /   RAILWORKS  ·  FIELD STITCH",15,MONO,LIME)
    # A framed polar inset, not a synthetic illustration: leave the unobserved pole black.
    rect(im,(1464,185,1581,314),INK)
    fit(im,rgb(16,"building12/planet.png"),(1469,190,108,103))
    txt(im,1470,299,"POLAR STUDY",12,MONO,LIME)
    rect(im,(704,328,1599,519),"#1B2B28")
    for i, stem in enumerate(TABS):
        x = 716+221*i
        fit(im,rgb(30,stem+".png"),(x,345,209,126))
        txt(im,x,484,f"0{i+1}   {TAB_LABELS[i].upper()}",16,MONO,LIME,right=x+209)
    save(im,"readme-hero-v3")


def plate(number, title, deck, height):
    im = Image.new("RGB",(1400,height),PAPER)
    txt(im,40,24,"XIYUAN   /   PANORAMA STUDIES",18,MONO,INK)
    txt(im,1131,24,f"FIELD NOTES   /   {number:02}",18,MONO,INK)
    line(im,(40,54,1360,54),"#9CA79D")
    txt(im,38,76,title,51,SERIF,INK)
    txt(im,41,147,deck,23,SANS,"#42574D")
    return im


def cap(im,x,y,s,end=1360):
    txt(im,x,y,s,19,MONO,INK,end)


def studio():
    im=plate(1,"One workbench, four ways in.","Local Web Studio   /   Four archived Chromium captures, shown at the same scale.",1054)
    for i,stem in enumerate(TABS):
        x=40+(i%2)*670; y=200+(i//2)*426
        cap(im,x,y,f"0{i+1}   /   {TAB_LABELS[i].upper()}")
        fit(im,rgb(30,stem+".png"),(x,y+30,648,377),contain=True)
    save(im,"showcase-web-studio-v3")


def flow_panel(q,k):
    a=rgb(27,f"detail/{q}_full_4x.png")
    w=(a.width-80)//4
    x=16+k*(w+16)
    return a.crop((x,60,x+w,a.height-38))


def flow():
    im=plate(2,"A seam, under the loupe.","Five archived blind-test windows replayed from the original observations. No new vote.",765)
    for i,(q,name) in enumerate([("q05","BRICK 03"),("q06","BRICK 05"),("q07","WOOD"),("q09","PLATFORM"),("q12","CAMPUS")]):
        x=40+i*267
        cap(im,x,205,f"{q.upper()}  /  {name}",x+254)
        for j,k in enumerate((0,2)):
            fit(im,flow_panel(q,k),(x,242+j*193,250,180))
    rect(im,(40,629,1358,723),INK)
    txt(im,60,649,"TOP  /  BASELINE",20,MONO,LIME)
    txt(im,60,681,"BOTTOM  /  LOCAL ALIGNMENT",20,MONO,PAPER)
    txt(im,525,648,"9 px → 0 px",39,SANS)
    txt(im,823,650,"Platform edge step on a fixed profile.",24,SANS)
    txt(im,824,685,"Texture replays (1–3)  ·  field pairs (4–5)",20,SANS,MUTED)
    save(im,"showcase-blind5-flow")


def brush():
    im=plate(3,"Keep the pixels you meant to keep.","Two editing stages on photographs: steer ownership before fusion, or retouch the finished canvas.",759)
    brush=rgb(18,"interactive_brush_steering_overview.png")
    for i,(ox,name) in enumerate(zip((48,527,1006),("Automatic cut","Brush request","Guided cut"))):
        x=40+i*446
        cap(im,x,205,f"0{i+1}   /   {name.upper()}")
        fit(im,brush.crop((ox,324,ox+459,569)),(x,238,427,223))
    txt(im,41,478,"Shopping gallery  ·  24 ms cached CPU recut; excludes registration and transport.",22,SANS,INK)
    line(im,(40,521,1360,521),"#A1AEA6")
    post=rgb(23,"upright_and_eraser_overview.png")
    for x,box,lab in [(40,(407,276,1117,500),"Native tilt"),(376,(1134,276,1844,500),"Upright"),(712,(48,1312,485,1534),"Pedestrian / source"),(1048,(954,1312,1391,1534),"Masked cloud edit")]:
        cap(im,x,548,lab.upper())
        fit(im,post.crop(box),(x,583,311,140),contain=True)
    save(im,"showcase-brush-upright")


def outpaint():
    im=plate(4,"Lighter borders, not straighter lines.",
             "Offline SDXL v2   /   Three registered detail windows. Rates are measured over the entire original void, not these crops.",1240)
    # Order 28's four-column overview uses one registered 1100-pixel-wide
    # thumbnail per arm. Use the first preselected Order 12 window for every
    # arm, never a crop picked separately to flatter an individual method.
    overview=rgb(28,"offline_outpaint_v1_vs_v2_overview.png")
    review=json.loads(source(12,"visual_review.json").read_text("utf-8"))
    windows={r["scene"]:r["viewed_boxes_native_xyxy"][0] for r in review["scenes"]}
    with source(28,"offline_outpaint_v2_metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    labels=(("01  /  OFFLINE","SDXL v1"),("02  /  OFFLINE","SDXL v2"),("03  /  CLOUD","GPT-2.6"))
    for j,(tag,lab) in enumerate(labels):
        y=246+j*201
        txt(im,41,y+62,tag,18,MONO,"#42574D",219)
        txt(im,40,y+93,lab,32,SERIF,INK,219)
    src_y=215+65
    for i,row in enumerate(rows):
        scene=row["scene"]
        x=234+381*i
        cap(im,x,208,scene.upper(),x+363)
        w,h=int(row["width"]),int(row["height"])
        thumb_h=round(1100*h/w)
        l,t,r,b=windows[scene]
        for j in range(3):
            src_x=44+(j+1)*(1100+18)
            region=(src_x+round(l*1100/w),src_y+round(t*thumb_h/h),
                    src_x+round(r*1100/w),src_y+round(b*thumb_h/h))
            fit(im,overview.crop(region),(x,246+j*201,363,188),contain=True)
        src_y+=thumb_h+96+18+65
        v1,v2=map(float,(row["v1_void_near_black_pct"],row["v2_void_near_black_pct"]))
        txt(im,x,865,f"{v1:.2f}% → {v2:.{4 if v2<.01 else 2}f}%",29,BOLD,INK,x+363)
    cap(im,40,870,"v1 → v2",220)
    rect(im,(40,930,1359,1028),INK)
    txt(im,57,943,"Near-black: max(R,G,B) ≤ 16   /   T4 peak allocated: 5442.9 MiB < 8 GiB   /   Valid pixels changed: 0",22,MONO,LIME)
    txt(im,57,988,"The CPU texture prior already fills most dark wedges. Deep corners still bend more than in the cloud result; neither is ground truth.",22,SANS,PAPER)
    hdr=rgb(15,"hdr_exposure_6_overview.png")
    y=191+3*368+218
    for x,ox,lab in ((40,326,"FEATHER"),(370,1598,"HDR + HARMONY")):
        cap(im,x,1057,lab)
        fit(im,hdr.crop((ox,y,ox+288,y+127)),(x,1087,308,120))
    txt(im,724,1089,"HDR is a different operation.",34,SERIF,INK)
    txt(im,726,1141,"The same observed brickwork; only its white balance differs.",21,SANS,"#42574D",1360)
    save(im,"showcase-outpaint-hdr",limit=1_000_000)


def formats():
    im=plate(5,"Beyond the two-frame stitch.","Projection, layout and scaling each have a different test. Do not read these as a single 8K capture.",664)
    cap(im,40,205,"01   /   POLAR PROJECTION")
    cap(im,493,205,"02   /   SHUFFLED GRID")
    cap(im,946,205,"03   /   8K SCALING")
    fit(im,rgb(16,"garden8/planet.png"),(40,240,414,306),contain=True)
    fit(im,rgb(22,"mosaics/rail.png"),(493,240,414,306),contain=True)
    rect(im,(946,240,1359,545),INK)
    txt(im,971,267,"−78.5%",57,SERIF,LIME)
    txt(im,974,351,"Peak stage RSS · MiB",21,SANS)
    for y,v,name in [(414,2073,"BASE   2,073"),(478,445,"TILED    445")]:
        txt(im,974,y-25,name,17,MONO,PAPER)
        rect(im,(975,y,975+int(v/2073*355),y+8),MUTED if y==414 else LIME)
    for x,l1,l2 in [(40,"Garden · resampled ring","Black pole = unobserved area."),(493,"3 × 3 photo-derived tiles","Estimated layout; rail scene."),(946,"8192 × 4096 · controlled pair","Seam + blend, CPU, three trials.")]:
        txt(im,x,568,l1,26,SANS,INK,x+416)
        txt(im,x,611,l2,21,SANS,"#42574D",x+416)
    save(im,"showcase-360-mosaic-8k")


def auto():
    report=json.loads(source(29,"auto_pro_report.json").read_text(encoding="utf-8"))
    im=plate(6,"Ten scenes, ten routing decisions.","Green = engine executed. Grey = skipped. Registration success is not the same as a correct routing decision.",813)
    mods=["extreme_matching","auto_lens_undistort","apap","layered_parallax","hdr_color_harmony","dynamic_ghost_cleaner","fast_hierarchical_seam","tiled_multiband","detail_enhance_warped","cloud_seam_repair"]
    names=["Rescue","Lens","APAP","Layer","HDR","Ghost","Seam","Tiles","Detail","Cloud"]
    for c,s in enumerate(names):
        txt(im,192+c*54,218,s,14,MONO,INK,244+c*54)
    for j,row in enumerate(report["cases"]):
        y=258+j*42
        txt(im,41,y,row["id"].capitalize(),22,SANS,INK,185)
        for k,m in enumerate(mods):
            x=195+k*54
            rect(im,(x,y,x+32,y+19),"#27705D" if m in row["auto_pro"]["enabled_modules"] else "#CCD3CA")
    cap(im,798,211,"CONTROLLED WARM CAST   /   SAME INPUT")
    for j,(variant,s) in enumerate([("baseline","DEFAULT"),("auto_pro","AUTO-PRO")]):
        y=250+219*j
        a=rgb(29,f"previews/warm_{variant}.jpg")
        fit(im,a,(798,y,562,177),contain=True)
        cap(im,798,y+184,s)
    line(im,(40,705,1360,705),"#A1AEA6")
    txt(im,40,733,"10/10 registered",32,SERIF,INK)
    txt(im,415,733,"6/10 exact routing",32,SERIF,INK)
    txt(im,837,739,"2 clean controls: identical to baseline.",24,SANS,"#42574D")
    save(im,"showcase-auto-pro")


if __name__ == "__main__":
    hero(); studio(); flow(); brush(); outpaint(); formats(); auto()
