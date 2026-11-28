"""Load frozen *candidate* pixels, not reference pixels, from public Order 1/8/10 assets.

Coordinates follow the original packers (build_final_showcase.py, run_outpaint_5.py).
No cloud service, local private cache or external drive is consulted.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
O1 = ROOT / "outputs/order1-seam-cut-20261127"
O8 = ROOT / "outputs/order8-mega-benchmark-20261128"
O10 = ROOT / "outputs/order10-outpaint-20261128"
SHOW = ROOT / "deliverables/final-showcase"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def bgr(im):
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def source(path, **extra):
    return dict(path=path.relative_to(ROOT).as_posix(), file_sha256=file_sha(path), **extra)


def order1_rois():
    """Lossless corresponding native crops of the five originally published triplets."""
    provenance = read_json(SHOW / "provenance.json")["assets"]
    for stem in ("rail", "wanda", "posts", "tiles", "cup"):
        for method, suffix in (("feather", "feather"), ("clear", "clear"), ("optimal_seam", "seam")):
            rel = f"assets/{stem}-{suffix}.png"
            rec = provenance[rel]
            scene = Path(rec["file"]).parent.name
            im = rgb(SHOW / rel)
            l, t, r, b = rec["xyxy"]
            if im.size != (r-l, b-t):
                raise ValueError("Wrong native crop: " + rel)
            yield scene, method, bgr(im), source(SHOW / rel, parent_png_sha256=rec["sha256"],
                                                 parent_xyxy=rec["xyxy"])


def order8_atlases():
    """Unscaled, unannotated, native detail frames; same view for all five arms."""
    provenance = read_json(SHOW / "provenance.json")["assets"]
    methods = dict(poisson="poisson", cloud="gpt26", xl="sdxl25", seam="optimal_seam", cfg="sd15")
    for stem, scene in (("brick03","brick_wall_003"), ("brick05","brick_wall_005"),
                        ("planks","dark_wooden_planks"), ("grain","fine_grained_wood")):
        rel = f"assets/{stem}-atlas.png"
        rec = provenance[rel]
        path = SHOW / rel
        common = source(path)
        if common["file_sha256"] != rec["sha256"]:
            raise ValueError("Changed published atlas: " + rel)
        sheet = rgb(path)
        rects = {tuple(rec["frames"][m]["xyxy"]) for m in methods}
        if len(rects) != 1:
            raise ValueError("Inconsistent native coordinates: " + rel)
        for key, method in methods.items():
            frame = rec["frames"][key]
            xyxy = frame["atlas_xyxy"]
            im = sheet.crop(xyxy)
            yield scene, method, bgr(im), dict(**common, atlas_xyxy=xyxy,
                    parent_xyxy=frame["xyxy"], parent_png_sha256=frame["sha256"])


def order10_views():
    """The git archive omits before.png but publishes the pre-outpaint view on each plate.

    Compare at the plate's FIRST (not hero) scale. Match the exact native packer's crop
    guide in both arms so the after arm gets no benefit from its absence. Also supply
    the untouched full-resolution output for independent controls; never pretend the
    annotated panels are pristine rasters.
    """
    for row in read_json(O10 / "summary.json")["scenes"]:
        scene, ow, oh = row["scene"], row["width"], row["height"]
        cloud = row["cloud_gpt26"]
        path = O10 / "results" / f"{scene}_full_outpainted.png"
        plate = O10 / "figures" / f"{scene}.png"
        dest_meta = source(path)
        if dest_meta["file_sha256"] != cloud["result_sha256"]:
            raise ValueError("Full-frame outpaint digest mismatch: " + scene)
        native = rgb(path)
        if native.size != (ow, oh):
            raise ValueError("Full-frame outpaint size mismatch: " + scene)
        size = 904, round(oh * 904 / ow)
        area = [44, 232, 44+size[0], 232+size[1]]
        before = rgb(plate).crop(area)
        after = native.resize(size, Image.Resampling.LANCZOS)
        x, y, w, h = cloud["crop_xywh"]
        f = size[0] / ow
        outline = [round(x*f), round(y*f), round((x+w)*f)-1, round((y+h)*f)-1]
        draw = ImageDraw.Draw(after)
        draw.rectangle(outline, outline="#231813", width=4)
        draw.rectangle(outline, outline="#ff5148", width=2)
        # Check actual plate layout, not just the source-code constants.
        if before.getpixel(tuple(outline[:2])) != (255,81,72):
            raise ValueError("Unexpected archived before crop marker: " + scene)
        yield (scene, bgr(before), source(plate, plate_xyxy=area, guide_xyxy=outline),
               bgr(after), dict(**dest_meta, resize_wh=size, guide_xyxy=outline),
               bgr(native), dest_meta, cloud["crop_xywh"], row["valid_changed_pixels"])


def local_fill_pair():
    """Full-field experiment on the tracked railtracks PNG; no synthetic black border."""
    from xiyuan_mvp.outpaint_borders import outpaint_borders

    path = O1 / "cases/rew-apap-railtracks-76259972/08_optimal_multiband.png"
    original = bgr(rgb(path))
    # Exterior-connected RGB zeros only, to avoid filling enclosed dark objects.
    black = np.pad(np.uint8(np.max(original, axis=2) == 0), 1, constant_values=1)
    cv2.floodFill(black, None, (0, 0), 2, flags=8)
    valid = np.uint8(black[1:-1, 1:-1] != 2)*255
    after, qc = outpaint_borders(original, valid, mode="fast_local")
    if qc["remaining_black_pixels"] or not np.array_equal(after[valid != 0], original[valid != 0]):
        raise ValueError("Local fill failed pixel preservation check")
    return original, after, source(path), dict(mode="fast_local", valid_mask="8-connected exterior RGB zero",
            filled_pixels=int((valid == 0).sum()), changed_in_valid_pixels=0)
