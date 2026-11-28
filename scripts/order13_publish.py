"""Offline publication: verify native outputs, then join both experiments."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from xiyuan_mvp.image_io import read_image

OUT = Path(__file__).resolve().parents[1] / "outputs/order13-dynamic-parallax-20261128"
CASES = {
    "openpano-example-data-myself-3780a5b9": "Track field",
    "ges-ges-22-wandaindoor-1-e6cdae8f": "Cinema walkways",
    "lpc-cup-e95e0f77": "Cup and teaching building",
    "rew-fcase-guardbar-e6936384": "Roadside bollards",
}


def verify_edit(root, row):
    directory = root / "cases" / row["id"]
    before, after, mask = (read_image(directory / (s + ".png"))
                           for s in ("before_erase", "after_erase", "clone_mask"))
    old, new = hashlib.sha256(), hashlib.sha256()
    inside = outside = 0
    for y in range(0, len(mask), 256):
        a, b, m = before[y:y+256], after[y:y+256], mask[y:y+256,:,0] != 0
        d = np.any(a != b, axis=2)
        old.update(a[~m]); new.update(b[~m])
        inside += int(np.count_nonzero(d & m)); outside += int(np.count_nonzero(d & ~m))
    if (outside or outside != row["protected_changed_pixels"] or inside != row["editable_changed_pixels"]
            or not inside or old.digest() != new.digest() or new.hexdigest() != row["protected_sha256_bgr_after"]):
        raise ValueError(f"Native protection audit failed: {row['id']}")


def font(size, bold=False):
    for family in (("seguisb.ttf" if bold else "segoeui.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            pass
    return ImageFont.load_default()


def overview(root, rows):
    ink, teal, grey = "#142e34", "#136a65", "#516b70"
    page = Image.new("RGB", (1512,2800), "#faf8f2")
    pen = ImageDraw.Draw(page)
    def label(x,y,text,size=23,color=ink,bold=False):
        pen.text((x,y),text,fill=color,font=font(size,bold))
    pen.rectangle((0,0,page.width,142), fill=ink)
    label(32,13,"XIYUAN   /   REGISTRATION FIELD NOTES                                      LAB REPORT   •   2026.11.28",22,"#9de2d0",True)
    label(32,45,"One subject. Two depth planes.",52,"white",True)
    label(34,109,"ORDER 13    /    Four photographed stress cases    /    Native-pixel comparisons",20,"#cad9d4")
    W, GAP, X = 474, 12, 32
    y = 165
    for idx, row in enumerate(rows,1):
        cid = row["id"]
        metrics = (f"{row['editable_changed_pixels']:,} edited   /   0 px drift outside mask"
                   if row["kind"] == "dynamic" else
                   f"Held-out joint RMSE   {row['global_rmse_px']:.2f}  →  {row['layered_rmse_px']:.2f} px"
                   f"   /   {row['folded_cells']} folds")
        label(X,y,f"{idx:02d}   {CASES[cid]}",30,ink,True)
        pen.text((page.width-X,y+8), metrics, font=font(21,True),fill=teal,anchor="ra")
        y += 51
        if row["kind"] == "dynamic":
            tags = ["0.5.1   /   archived fusion","Motion-aware seam","Order 13   /   locked background edit"]
            # These are the reviewed, same-coordinate crops in the native case plate.
            with Image.open(root / row["figure"]) as plate:
                tiles = [plate.crop((8+i*520,108,520+i*520,plate.height-10)) for i in range(3)]
            tiles = [t.resize((W,round(W*t.height/t.width)), Image.Resampling.LANCZOS) for t in tiles]
        else:
            a = row["methods"][1]
            tags = ["Global homography",
                    "APAP   /   " + ("global fallback" if a["applied"] == "homography" else "active"),
                    "Order 13   /   two planes + seam"]
            tiles = []
            for method in row["methods"]:
                with Image.open(root / "figures" / f"{cid}_{method['method']}_pano.png") as im:
                    tiles.append(ImageOps.pad(im.convert("RGB"),(W,286),color=ink,method=Image.Resampling.LANCZOS))
        for j,(tag,tile) in enumerate(zip(tags,tiles)):
            x = X+j*(W+GAP)
            label(x,y,tag,20,grey,True)
            page.paste(tile,(x,y+33))
        y += 53+max(t.height for t in tiles)
        if row["kind"] == "layered_parallax":
            scores = [m["manual_check"]["joint_rmse_px"] for m in row["methods"]]
            label(X,y-9,f"Independent manual landmarks (n={row['manual_foreground'] + row['manual_background']})"
                        f"   /   global {scores[0]:.2f}   ·   APAP {scores[1]:.2f}   ·   two planes {scores[2]:.2f} px",
                  19,grey)
            y += 28
        pen.line((X,y,page.width-X,y),fill="#c4d1cc",width=2)
        y += 22
    label(X,y,"Geometry: same held-out, two-plane-consistent correspondences in native A pixels; not a dense depth benchmark.",19,grey)
    label(X,y+30,"Edits: protected pixels verified on exported lossless PNGs; subject counts from visual inspection. Full diagnostics in figures/.",19,grey)
    page.crop((0,0,page.width,y+70)).save(root / "dynamic_parallax_4_overview.png")


def publish(root=OUT):
    read = lambda f: json.loads((root/f).read_text(encoding="utf-8"))
    scenes = read("dynamic_cases.json")
    for row in scenes:
        verify_edit(root,row)
    for layer in read("layer_cases.json"):
        row = dict(layer, id=layer["case_id"], kind="layered_parallax")
        if row["folded_cells"] or row["methods"][-1]["applied"] != "layered_parallax":
            raise ValueError(f"Layered warp not accepted: {row['id']}")
        scenes.append(row)
    if [s["id"] for s in scenes] != list(CASES):
        raise ValueError("Expected all four scenes in acquisition order")
    overview(root, scenes)
    payload = dict(order=13, units={"geometry":"native A px","protected_changed_pixels":"native canvas pixels"},
                   overview="dynamic_parallax_4_overview.png", cases=scenes)
    (root/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    records = []
    for row in scenes:
        record = {k:row[k] for k in ("id","kind","figure","engine","edit_mask_px","editable_changed_pixels",
            "protected_changed_pixels","final_roi_mae","holdout_foreground","holdout_background","holdout_excluded",
            "global_rmse_px","apap_rmse_px","layered_rmse_px","joint_improvement_pct","folded_cells") if k in row}
        for method in row.get("methods",[]):
            record.update({method["method"]+"_"+k:method[k] for k in ("foreground_rmse_px","background_rmse_px","applied")})
            record[method["method"]+"_manual_joint_rmse_px"] = method["manual_check"]["joint_rmse_px"]
        records.append(record)
    with (root/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=dict.fromkeys(k for r in records for k in r))
        writer.writeheader(); writer.writerows(records)


if __name__ == "__main__":
    publish()
