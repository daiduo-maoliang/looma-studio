"""Native-evidence contact sheet. No invented pixels, sharpening or AI upscaling."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PAPER = "#eff3f4"
INK = "#102d3a"
TEAL = "#007b74"
MUTED = "#426270"


def font(size, bold=False):
    for name in (("msyhbd.ttc","arialbd.ttf") if bold else ("msyh.ttc","arial.ttf")):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def rgb(im):
    return Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))


def heat(magnitude):
    # One fixed scale across cases, with true zero visibly dark.
    norm = np.uint8(np.rint(np.minimum(magnitude/24,1)*255))
    return rgb(cv2.applyColorMap(norm,cv2.COLORMAP_INFERNO))


def render_review(out, items):
    col, gap, margin = 660, 22, 44
    width = margin*2 + 4*col + 3*gap
    header, footer = 205, 76
    row_heights = [142+max(260,t[1].shape[0])+270+66 for t in items]
    sheet = Image.new("RGB",(width,header+sum(row_heights)+footer),PAPER)
    draw = ImageDraw.Draw(sheet)
    def label(x,y,s,size,fill=INK,bold=False):
        draw.text((x,y),s,font=font(size,bold),fill=fill)
    draw.rectangle((0,0,width,header-8),fill=INK)
    label(margin,16,"曦源  /  CPU 配准实验                         ORDER 27      •      NATIVE PIXEL REVIEW",26,"#82dace",True)
    label(margin,59,"五道「都不好」原题：先看结构，再看分数",52,"white",True)
    label(margin,140,"上图保留完整原题；白框是固定中央细节，下图精确放大 4×。右列只显示实际采纳的位移，亮不等于好。",28,"#e6f2f3")
    yy = header
    metadata = {}
    for (q,old,ai,new,mag,info),rh in zip(items,row_heights):
        h,w = new.shape[:2]
        istex = "new" in info["methods"]
        native = [rgb(old),rgb(ai),rgb(new),heat(mag)]
        labels = ["旧版  /  泊松" if istex else "旧版  /  Global-H ＋ 最优缝",
                  "原题 AI  /  "+("SD1.5 + Canny + LCM8" if q=="q06" else "GPT-Image-2.6"),
                  "新版  /  原始双观测弹性分摊 ＋ 多频段" if istex else "新版  /  APAP ＋ 锚定光流 ＋ 多频段",
                  "位移 (px)  /  0 黑 → 24 亮"]
        # Centre inset declared before rendering; never search for a better-looking region.
        dw,dh = min(156,w), min(62,h)
        x,y = (w-dw)//2,(h-dh)//2
        detail = [x,y,x+dw,y+dh]
        metadata[q] = {"inset_crop_relative_xyxy":detail,"inset_scale":4,"full_crop_scale":1,
                       "detail_plate":f"detail/{q}_full_4x.png"}
        label(margin,yy+10,f"{q.upper()}    /    {info['case']}",33,INK,True)
        label(margin,yy+62,f"原题 xyxy {info['crop_xyxy']}    •    {w} × {h} px    •    "+
              ("GT 同窗评分；新版使用原始左右照片" if istex else "无 GT；分数来自同景物窗内的共同双图覆盖区"),22,MUTED)
        display_h = max(260,h)
        for i,im in enumerate(native):
            left = margin+i*(col+gap)
            draw.rectangle((left,yy+103,left+col-1,yy+139), fill=TEAL if i==2 else INK)
            label(left+14,yy+105,labels[i],21,"white",True)
            y0 = yy+145
            draw.rectangle((left,y0,left+col-1,y0+display_h-1),fill="#21313a")
            px,py = left+(col-w)//2, y0+(display_h-h)//2
            sheet.paste(im,(px,py))
            draw.rectangle((px+x-1,py+y-1,px+x+dw,py+y+dh),outline="white", width=1)
            thumb = im.crop(detail).resize((4*dw,4*dh), Image.Resampling.NEAREST)
            sheet.paste(thumb,(left+(col-thumb.width)//2,y0+display_h+9))
        m = info["methods"]
        if istex:
            metric = "整窗 SSIM ↑     泊松 %.3f     原题 AI %.3f     新版 %.3f       |       MAE ↓     %.2f  /  %.2f  /  %.2f"%tuple(
                m[k][field] for field in ("ssim","mae") for k in ("baseline","candidate","new"))
        else:
            metric = "源图结构 NCC ↑     全局 H %.3f     仅 APAP %.3f     加光流 %.3f       |       归一化梯度残差 ↓     %.3f  /  %.3f  /  %.3f"%tuple(
                m[k][field] for field in ("structure_ncc","gradient_residual") for k in ("global_h","apap","local_flow"))
        bar = yy+rh-54
        draw.rectangle((margin,bar,width-margin,bar+37), fill="#d8e9e7")
        label(margin+12,bar+3,metric+f"       |       min det J {info['min_detJ']:.3f}     折叠 {info['folded_pixels']}",22,INK,True)
        yy += rh
        # Also deliver the complete crop at EXACT 4x in every column. No inset
        # rectangle or metric overlays touch the pixels on these per-case plates.
        pad=16
        plate = Image.new("RGB",(4*w*4+5*pad,4*h+98),INK)
        title = ImageDraw.Draw(plate)
        for i,(im,cap) in enumerate(zip(native,labels)):
            xx=pad+i*(4*w+pad)
            title.text((xx,12),q.upper()+"    "+cap,font=font(25,True),fill="white")
            plate.paste(im.resize((4*w,4*h),Image.Resampling.NEAREST),(xx,60))
        directory = out/"detail"
        directory.mkdir(exist_ok=True)
        plate.save(directory/f"{q}_full_4x.png",dpi=(192,192))
    label(margin,yy+10,"评读：纹理看砖缝和木纹是否接上；实拍看边缘台阶和重复轮廓。NCC 不是主观评分，零折叠也不代表直线毫无弯曲。",24,MUTED)
    sheet.save(out/"blind_5_failures_fixed_overview.png",dpi=(192,192))
    return metadata
