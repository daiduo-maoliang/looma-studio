"""Local CPU checks of the frozen prior, dark components and matched review crops.

Only consumes the already verified native inputs and predictions; never starts
an editor. Crop coordinates are Order 12's preselected regions, not selected on v2.
"""
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.order28.kaggle import OUT, WORK, read
from scripts.order28.report import OLD, CLOUD, checked_hash, read_png
from xiyuan_mvp.offline_sdxl_outpaint_v2 import initialize_outpaint_prior, measure_outpaint_border_quality


def component(im, void):
    dark = (np.max(im, axis=-1) <= 16) & void
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    if n == 1:
        return dict(near_black_px=0, largest_px=0, largest_xywh=None)
    x,y,w,h,area = map(int, stats[1+np.argmax(stats[1:,cv2.CC_STAT_AREA])])
    return dict(near_black_px=int(dark.sum()), largest_px=area, largest_xywh=[x,y,w,h])


def review():
    summary = read(OUT/"summary.json")
    old = {r["scene"]:r for r in read(OLD/"visual_review.json")["scenes"]}
    review = {}
    for row in summary["scenes"]:
        cid = row["scene"]
        d = WORK/"native"/cid
        checked_hash(d/"source.png", row["source_sha256"])
        checked_hash(d/"valid.png", row["mask_sha256"])
        source, mask = read_png(d/"source.png"), read_png(d/"valid.png")
        audit = read(d/"audit.json")["engine"]
        prior = initialize_outpaint_prior(source, mask, seed=audit["prior_seed"])
        views = {"source":source, "prior":prior}
        for arm,path in (("v1",OLD/f"kaggle-out/results/outpaints/{cid}.png"),
                         ("v2",OUT/row["v2_result"]),("cloud",CLOUD/f"results/{cid}_full_outpainted.png")):
            checked_hash(path, row["image_sha256"][arm])
            views[arm] = read_png(path)
        boxes = old[cid]["viewed_boxes_native_xyxy"]
        depth = cv2.distanceTransform(np.uint8(mask == 0), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        report = dict(prior_quality=measure_outpaint_border_quality(source, prior, mask),
                      max_native_depth_px=float(depth.max()), ring_count=audit["ring_count"],
                      balanced_width_px=float(depth.max())/audit["ring_count"], review_boxes_xyxy=boxes,
                      components={arm:component(im, mask == 0) for arm,im in views.items() if arm != "source"})
        assert all(report["components"][arm]["near_black_px"] == row["arms"][arm]["void_near_black_rgb_max_le16_px"]
                   for arm in ("v1","v2","cloud"))
        review[cid] = report
        # Equal-scale, matched review details. These are working views, not evaluation images.
        for idx, (x1,y1,x2,y2) in enumerate(boxes):
            width = x2-x1
            height = y2-y1
            plate = Image.new("RGB",(width*len(views),height+26),"#172d41")
            draw = ImageDraw.Draw(plate)
            for j,(key,im) in enumerate(views.items()):
                img = Image.fromarray(cv2.cvtColor(im[y1:y2,x1:x2],cv2.COLOR_BGR2RGB))
                draw.text((j*width+8,7), f"{cid} / {key}    [{x1},{y1}:{x2},{y2}]", fill="white")
                plate.paste(img,(j*width,26))
            plate.save(WORK/f"{cid}-detail-{idx}.jpg",quality=93)
    (OUT/"review.json").write_text(json.dumps(dict(near_black_components="8-connected, native original void only",
        prior="CPU initializer only, identical inputs and seed. Not an SDXL output or a controlled single-factor trial.",
        scenes=review), indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    review()
