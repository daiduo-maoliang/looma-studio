"""Manual landmarks recorded while viewing only the two raw images per scene."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/order13-dynamic-parallax-20261128"
CASES = {
    "lpc-cup-e95e0f77": [
        ("F1", "Cup rim, rightmost bright tip", [42,223],[236,219],1.5),
        ("F2", "Lower-right cup wall meets tabletop", [36,262],[230,258],2.0),
        ("B1", "White circular wall fitting, bright center", [320,188],[369,185],2.0),
        ("B2", "Far right tip of bright horizontal interior light", [503,139],[557,135],1.5),
        ("B3", "Far left tip of same light", [441,139],[491,135],1.5)],
    "rew-fcase-guardbar-e6936384": [
        ("F1","Nearest bollard: highest visible cap pixels, midpoint", [1051,398],[677,377],3.0),
        ("F2","Nearest bollard: left edge of dark chipped spot at concrete base", [1041,860],[672,810],3.0),
        ("F3","Nearest bollard: light chipped paint inside lower red band", [1040,771],[668,728],2.5),
        ("B1","Distant double lamp: upper coupling of right shade", [459,287],[161,255],2.0),
        ("B2","Double lamp: Y arms meet shaft", [447,298],[145,265],2.5),
        ("B3","Slender single lamp: far left tip of light-colored arm", [618,218],[342,184],2.5)]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey",type=Path,default=ROOT.parents[1]/"outputs/midterm-survey")
    survey=parser.parse_args().survey
    for case,pts in CASES.items():
        imgs=[]; dims=[]; hashes=[]
        for i,v in enumerate("ab"):
            path=survey/case/f"input_{v}.png"
            raw=Image.open(path).convert("RGB"); dims.append(raw.size)
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            im=raw.copy(); im.thumbnail((770,600), Image.Resampling.LANCZOS)
            sw,sh=im.width/raw.width,im.height/raw.height
            d=ImageDraw.Draw(im)
            strip=Image.new("RGB",(len(pts)*100,100))
            for j,(k,desc,a,b,tol) in enumerate(pts):
                x,y=(a,b)[i];xx,yy=round(x*sw),round(y*sh)
                c="#f9ee21" if k[0]=="F" else "#44ffff"
                d.ellipse((xx-5,yy-5,xx+5,yy+5),outline=c);d.text((xx+5,yy-13),k,fill=c,stroke_width=1,stroke_fill="#000")
                rad=15 if case.startswith("lpc") else 24
                chip=raw.crop((x-rad,y-rad,x+rad+1,y+rad+1)).resize((100,100),Image.Resampling.NEAREST)
                pen=ImageDraw.Draw(chip)
                for line in [(50,40,50,46),(50,54,50,60),(40,50,46,50),(54,50,60,50)]:pen.line(line,fill=c)
                pen.text((2,2),k,fill=c,stroke_width=1,stroke_fill="#000")
                strip.paste(chip,(j*100,0))
            imgs.append((im,strip))
        w=max(p.width for pair in imgs for p in pair)+12;h=imgs[0][0].height
        plate=Image.new("RGB",(w*2,h+151),"#162433");d=ImageDraw.Draw(plate)
        for j,(photo,strip) in enumerate(imgs):
            x=w*j+5;d.text((x,4),f"Raw {'AB'[j]}  /  yellow: foreground   cyan: background",fill="white")
            plate.paste(photo,(x,24));plate.paste(strip,(x,h+39))
        fig=OUT/"figures"/f"{case}_manual_landmarks.jpg"
        fig.parent.mkdir(exist_ok=True,parents=True);plate.save(fig,quality=94)
        folder=OUT/"cases"/case;folder.mkdir(parents=True,exist_ok=True)
        row=dict(id=case,
            protocol="Manually picked on raw A/B images with nearest-neighbor zoom and native coordinate grids. No fitted labels, transforms, projected points or panoramas viewed. Small nonrandom diagnostic set, not a RANSAC score.",
            coordinates="Native (x,y), zero-based, top-left origin, pixel-center convention.",
            limitations="Approximate manual localization. Shared light fixtures yield correlated points. Cap summit is mildly viewpoint-dependent.",
            source_wh=dims, source_sha256=hashes,
            points=[dict(id=k,plane=("foreground" if k[0]=="F" else "background"),description=d,a_xy=a,b_xy=b,visual_tolerance_px=t) for k,d,a,b,t in pts],
            figure=fig.relative_to(OUT).as_posix())
        (folder/"manual_landmarks.json").write_text(json.dumps(row,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
