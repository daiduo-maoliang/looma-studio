"""Order 8 graphics: native matched views, scene-level measurements, no imputation."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#142d43"
MUTED = "#435c6a"
ACCENT = "#07756c"
COLORS = ("#bdcdd5", "#9eb5c2", "#839eb0", "#6f9fbd", "#3788a0", "#39a49a")
TITLES = {"hard_8": "Hard seams", "lighting_4": "Lighting + deformation", "all_12": "All cases"}


def pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError:
        # This project's Windows workstation has matplotlib in the base interpreter.
        sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
        import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plots(folder, ix, subsets, methods, labels, summaries, tests):
    plt = pyplot()
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    comparison = {(t["subset"], t["method"], t["comparator"]): t for t in tests if t["metric"] == "lpips"}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK}):
        fig, axes = plt.subplots(1, 3, figsize=(15.7, 5.9))
        fig.subplots_adjust(left=.076, right=.982, bottom=.21, top=.75, wspace=.38)
        fig.text(.024, .933, "XIYUAN   /   ORDER 08     •     PAIRED BENCHMARK", color=ACCENT, weight="bold")
        fig.text(.024, .845, "Perceptual error inside the frozen seam", fontsize=22, weight="bold")
        max_x = max(float(row["lpips"]) for row in ix.values()) or 1.0
        for ax, (sub, cases) in zip(axes, subsets.items()):
            ax.set_title(f"{TITLES[sub]}   /   n = {len(cases)}", loc="left", weight="bold", fontsize=12)
            for i, m in enumerate(methods):
                s = summaries[sub][m]["lpips"]
                vals = [float(ix[c,m]["lpips"]) for c in cases]
                ax.barh(i, s["mean"], height=.65, color=COLORS[i], alpha=.78)
                ax.scatter(vals, i+np.linspace(-.22, .22, len(cases)), color=INK, s=11,
                           alpha=.6, linewidths=0, zorder=3)
                ax.plot([s["ci_low"], s["ci_high"]], [i, i], color=INK, linewidth=1.3, zorder=4)
                ax.vlines([s["ci_low"], s["ci_high"]], i-.08, i+.08, color=INK, linewidth=1.1, zorder=4)
                ax.plot(s["mean"], i, marker="D", markersize=4, markerfacecolor="white",
                        markeredgecolor=INK, zorder=5)
                if m == "poisson":
                    label = "ref."
                else:
                    t = comparison.get((sub,m,"poisson"), comparison.get((sub,"poisson",m)))
                    p = t["p_holm"]
                    label = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
                ax.text(max_x * 1.09, i, label, ha="center", va="center", fontsize=8, color=MUTED)
            ax.set_yticks(range(len(methods)), [labels[m] for m in methods], fontsize=8.5)
            ax.set_ylim(len(methods)-.48, -.55)
            ax.set_xlim(0, max_x*1.17)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="x", alpha=.17)
            ax.set_axisbelow(True)
            ax.spines[["left", "top", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#aebec5")
            ax.tick_params(axis="y", length=0)
            ax.set_xlabel("Masked AlexNet LPIPS   ↓", fontsize=9)
        fig.text(.024, .091, "Bar / diamond: case mean     |     Whisker: 95% case-bootstrap interval (10,000 draws)     |     Dot: one scene", fontsize=10)
        fig.text(.024, .045, "Labels vs Poisson: exact two-sided paired Wilcoxon, Holm-adjusted over 15 pairs per panel. * p < .05; ** p < .01; *** p < .001; n.s. = not significant.", color=MUTED, fontsize=9)
        fig.savefig(folder / "chart_mega_lpips_ci.png", dpi=300)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(16.4, 6))
        fig.subplots_adjust(left=.082, right=.977, bottom=.23, top=.745, wspace=.46)
        fig.text(.023, .925, "XIYUAN   /   ORDER 08     •     PAIRED BENCHMARK", color=ACCENT, weight="bold")
        fig.text(.023, .833, "How often does the row method win?", fontsize=22, weight="bold")
        cmap = LinearSegmentedColormap.from_list("balance", ["#f2dbbe","#f4f5ee","#80b7ac","#08685e"])
        cmap.set_bad("#f2f4f5")
        for ax, (sub, cases) in zip(axes, subsets.items()):
            grid = np.full((len(methods),len(methods)), np.nan)
            for i, a in enumerate(methods):
                for j, b in enumerate(methods):
                    if i == j:
                        continue
                    forward = (sub,a,b) in comparison
                    t = comparison[sub,a,b] if forward else comparison[sub,b,a]
                    w,l = (t["wins"],t["losses"]) if forward else (t["losses"],t["wins"])
                    tie = t["ties"]
                    grid[i,j] = w / len(cases)
                    ax.text(j,i,f"{w}/{tie}/{l}", ha="center", va="center", fontsize=8.7,
                            color="white" if grid[i,j] >= .79 else INK)
            for i in range(len(methods)):
                ax.text(i,i,"—", color=MUTED, ha="center", va="center")
            ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{TITLES[sub]}   /   n = {len(cases)}", fontsize=12, loc="left", weight="bold", pad=10)
            ax.set_xticks(range(len(methods)), [labels[m] for m in methods], rotation=33, ha="right", fontsize=9)
            ax.set_yticks(range(len(methods)), [labels[m] for m in methods], fontsize=9)
            ax.tick_params(length=0)
            for side in ax.spines.values():
                side.set_visible(False)
        fig.text(.023, .075, "Cell = wins / ties / losses for lower LPIPS.  Green intensity increases with wins ÷ all paired scenes; ties stay in the denominator.", fontsize=10, color=MUTED)
        fig.savefig(folder / "chart_winrate_heatmap.png", dpi=300)
        plt.close(fig)


def font(size, bold=False):
    names = [Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"/("segoeuib.ttf" if bold else "segoeui.ttf"),
             Path("/usr/share/fonts/truetype/dejavu")/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")]
    return ImageFont.truetype(str(next(p for p in names if p.is_file())), size)


def checked_box(fx, cid, case):
    with Image.open(fx / "inputs" / cid / "hard.png") as im:
        mask = np.asarray(im.convert("L"))
    h,w = mask.shape
    box = case.get("zoom_xyxy")
    if box is not None:
        a,b,c,d = box
        if not (0 <= a < c <= w and 0 <= b < d <= h):
            raise ValueError("detail crop lies outside native window: "+cid)
        return tuple(box)
    y,x = np.nonzero(mask)
    cy = int(np.median(y))
    cx = int(np.median(x[np.abs(y-cy) <= max(1,h//30)]))
    width, height = min(w,242), min(h,157)
    x0, y0 = np.clip(cx-width//2, 0, w-width), np.clip(cy-height//2, 0, h-height)
    return tuple(map(int,(x0,y0,x0+width,y0+height)))


def overview(fx, ids, methods, labels, save, real):
    """Every column uses the same frozen crop in the same native coordinate system."""
    cases = {c["id"]: c for c in json.loads((fx / "manifest.json").read_bytes())["cases"]}
    card, pad, gap, header, step = (510 if real else 445), 30, 10, 113, 436
    width = 2*pad+len(methods)*card+(len(methods)-1)*gap
    height = header+len(ids)*step+48
    sheet = Image.new("RGB", (width,height), "#ecf1f2")
    draw = ImageDraw.Draw(sheet)
    fonts = {(s,b):font(s,b) for s,b in [(16,False),(19,False),(21,True),(23,True),(37,True)]}
    def write(x,y,s,size,bold=False,color=INK):
        draw.text((x,y),s,fill=color,font=fonts[size,bold])
    write(pad,9,"ORDER 08    /    FIELD PHOTOGRAPHS" if real else "ORDER 08    /    CONTROLLED TEXTURES",21,True,ACCENT)
    write(pad,36,"Eight real scenes with large parallax" if real else "Four new hard-seam cases • six methods",37,True)
    write(pad,84,"Native working window above; identical magnified detail below. Real scenes have no independent reference." if real else "Full native frame above; identical seam detail below. Display crops do not define the scoring mask.",19,False,MUTED)
    def paste(im,x,y,w,h):
        ratio = min(w/im.width,h/im.height)
        size = (max(1,round(im.width*ratio)),max(1,round(im.height*ratio)))
        pos = (x+(w-size[0])//2, y+(h-size[1])//2)
        sheet.paste(im.resize(size,Image.Resampling.LANCZOS),pos)
        return pos[0],pos[1],size[0]/im.width,size[1]/im.height
    for i, cid in enumerate(ids):
        top = header+i*step
        subtitle = ("    •    Neural repair base: " + cases[cid]["repair_base"]) if real else ""
        write(pad,top,f"{i+1:02d}    /    {cid}{subtitle}",23,True)
        box = checked_box(fx,cid,cases[cid])
        for j,m in enumerate(methods):
            x = pad+j*(card+gap)
            draw.rounded_rectangle((x,top+35,x+card,top+step-7),radius=6,fill="white")
            write(x+12,top+39,labels[m],21,True,ACCENT if m in ("sdxl25","gpt26") else INK)
            with Image.open(fx/"eval"/cid/(m+".png")) as pix:
                pic = pix.convert("RGB")
            ox,oy,sx,sy = paste(pic,x+10,top+73,card-20,151)
            a,b,c,d = box
            draw.rectangle((ox+int(a*sx),oy+int(b*sy),ox+max(int(c*sx)-1,int(a*sx)),oy+max(int(d*sy)-1,int(b*sy))),outline="#01e6bc",width=2)
            paste(pic.crop(box),x+10,top+233,card-20,185)
    write(pad,height-37,"Outline: matched detail region. Originals and pixel hashes are retained in the fixture directory.",19,False,MUTED)
    sheet.save(save,dpi=(300,300))
