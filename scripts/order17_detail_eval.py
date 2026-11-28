"""Order 17 experiment C: registered captures and controlled texture reprojections.

Real photographs have no aligned ground truth. Texture controls are two crops
of one known reference, with projective extraction and bilinear reconstruction.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

from scripts.order17_photo_sources import prepare_photos
from xiyuan_mvp.blending import feather_blend
from xiyuan_mvp.image_io import read_image
from xiyuan_mvp.registration import register_images
from xiyuan_mvp.seam_detail_enhancer import enhance_warped_overlap_detail, region_sharpness


@dataclass
class Scene:
    name: str
    raw: np.ndarray
    anchor: np.ndarray
    warped: np.ndarray
    overlap: np.ndarray
    metadata: dict
    reference: np.ndarray | None = None


def _scene_capture(root: Path, case: dict) -> Scene:
    def read(item: dict) -> np.ndarray:
        image = read_image(root / "data/gpt-fusion-library" / item["local_source"])
        scale = min(1., 1400 / max(image.shape[:2]))
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    a, b = (read(f) for f in case["files"])
    reg = register_images(a, b, {"method": "sift", "seed": 2026})
    left = reg.mask_a != 0
    right = reg.mask_b != 0
    return Scene(case["id"], feather_blend(reg), left & ~right, right & ~left, left & right, {
        "kind": "registered_capture_pair", "manifest": "data/research-cases.json",
        "inliers": reg.metrics["inliers"], "H_b_to_a": reg.homography_b_to_a.tolist(),
        "sources": ["data/gpt-fusion-library/" + f["local_source"] for f in case["files"]],
        "sha256": [f["sha256"] for f in case["files"]],
    })


def _scene_control(root: Path, relative: str) -> Scene:
    path = root / relative
    ref = read_image(path)
    h, w = ref.shape[:2]
    # Extract a second offset, slightly tilted camera view, then register it
    # back into the reference canvas. No Gaussian blur/noise/contrast injection.
    src = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    dst = src + np.float32([[1.35, -.5], [-2.4, 1.6], [1.6, -2.35], [-1.45, .7]])
    homography = cv2.getPerspectiveTransform(src, dst)
    extract = cv2.warpPerspective(ref, homography, (w, h))
    right_input = np.zeros((h, w), np.uint8)
    right_input[:, int(.42*w):] = 255
    valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), homography, (w, h))
    valid &= right_input
    inv = np.linalg.inv(homography)
    warped = cv2.warpPerspective(extract, inv, (w, h))
    # Reject any pixels whose bilinear footprint mixed invalid padding.
    b = cv2.warpPerspective(np.uint8(valid == 255)*255, inv, (w, h)) == 255
    a = np.zeros((h, w), bool)
    a[:, :int(.56*w)] = True
    da = cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform(b.astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.divide(db, np.maximum(da + db, 1e-6))[..., None]
    raw = np.rint(ref * (1. - weight) + warped * weight).astype(np.uint8)
    raw[~(a | b)] = 0
    return Scene(path.stem, raw, a & ~b, b & ~a, a & b, {
        "kind": "controlled_photographic_crops", "H_ref_to_camera": homography.tolist(),
        "sources": [relative], "sha256": [hashlib.sha256(path.read_bytes()).hexdigest()],
    }, ref)


def _ground_truth(scene: Scene, img: np.ndarray) -> tuple[float, float]:
    ref = scene.reference
    mask = scene.warped
    diff = ref[mask].astype(np.float32) - img[mask].astype(np.float32)
    mse = float(np.mean(diff**2))
    y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    y_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    _, score = structural_similarity(y_ref, y, data_range=255, full=True)
    # SSIM windows must lie entirely within the warped-only mask.
    m = cv2.erode(mask.astype(np.uint8), np.ones((7,7), np.uint8),
                  borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    return float(score[m].mean()), 10. * math.log10(255**2 / mse) if mse else math.inf


def _evaluate(scene: Scene) -> tuple[dict, np.ndarray]:
    raw = scene.raw
    out, info = enhance_warped_overlap_detail(raw, scene.anchor, scene.warped, scene.overlap,
                                              return_info=True)
    valid = scene.warped | scene.overlap
    delta = cv2.absdiff(out, raw)
    kernel = np.ones((3, 3), np.uint8)
    exceeds = ((out > cv2.dilate(raw, kernel)) | (out < cv2.erode(raw, kernel))).any(axis=2)
    r = {"case": scene.name, **scene.metadata, "width": raw.shape[1], "height": raw.shape[0],
         "gain": info["gain"], "warped_pixels": int(scene.warped.sum()),
         "anchor_pixels": int(scene.anchor.sum()), "overlap_pixels": int(scene.overlap.sum()),
         "anchor_changed_pixels": int(delta[scene.anchor].any(axis=1).sum()),
         "anchor_max_abs_diff": int(delta[scene.anchor].max()),
         "halo_overshoot_ratio": float(exceeds[valid].mean()),
         "edited_pixels": int(delta[valid].any(axis=1).sum())}
    enhanced = region_sharpness(out, scene.warped)
    for key in ("tenengrad", "lap_var"):
        a, b, e = info["anchor"][key], info["warped"][key], enhanced[key]
        r.update({key + "_anchor": a, key + "_raw": b, key + "_enhanced": e,
                  key + "_raw_to_anchor": b/a if a else None,
                  key + "_enhanced_to_anchor": e/a if a else None,
                  key + "_recovery_ratio": e/b if b else None})
    if scene.reference is not None:
        r["raw_ssim"], r["raw_psnr_db"] = _ground_truth(scene, raw)
        r["enhanced_ssim"], r["enhanced_psnr_db"] = _ground_truth(scene, out)
    else:
        r.update(raw_ssim=None, enhanced_ssim=None, raw_psnr_db=None, enhanced_psnr_db=None)
    return r, out


def _crop(img: np.ndarray, mask: np.ndarray) -> tuple[slice, slice]:
    """A fully supported 72x45 texture crop picked solely from the raw image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    energy = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    valid = cv2.erode(mask.astype(np.uint8), np.ones((45, 72), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    score = cv2.boxFilter(energy, -1, (72, 45))
    if not np.any(valid):
        raise ValueError("no fully supported 4x review crop")
    y, x = np.unravel_index(np.argmax(np.where(valid > 0, score, -1)), score.shape)
    return slice(y-22, y+23), slice(x-36, x+36)


def _panels(scene: Scene, out: np.ndarray) -> list[Image.Image]:
    w = _crop(scene.raw, scene.warped)
    a = _crop(scene.raw, scene.anchor)
    diff = cv2.convertScaleAbs(cv2.absdiff(scene.raw, out), alpha=12.)
    return [Image.fromarray(cv2.cvtColor(img[region], cv2.COLOR_BGR2RGB)).resize((288, 180),
            Image.Resampling.NEAREST) for img, region in ((scene.raw,w), (out,w), (diff,w), (diff,a))]


def _font(size: int) -> tuple[ImageFont.FreeTypeFont, bool]:
    for name in ("msyh.ttc", "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size), name != "DejaVuSans.ttf"
        except OSError:
            pass
    return ImageFont.load_default(size=size), False


def _chart(rows: list[tuple[str, dict, list]], path: Path) -> None:
    page = Image.new("RGB", (1500, 206 + 218*len(rows)), "#f4f6f7")
    draw = ImageDraw.Draw(page)
    title, zh = _font(33)
    small, _ = _font(17)
    body, _ = _font(20)

    def label(en: str, cn: str) -> str:
        return en + "  /  " + cn if zh else en

    draw.rectangle((0,0,1500,108), fill="#132f3d")
    draw.text((30,14), label("Warped texture recovery", "变形区纹理恢复"), font=title, fill="white")
    draw.text((31,69), label("Order 17  |  Native-pixel crops at 4x (nearest neighbour)", "原始像素局部放大"), font=small, fill="#bce6df")
    xs = [235,550,865,1180]
    for x, (en, cn) in zip(xs, [("Before","增强前"),("After","增强后"),("Warp |delta| x12","变形差值"),("Anchor |delta| x12","锚区差值")]):
        draw.text((x,131), label(en,cn), font=body, fill="#142d3a")
    for i,(name,r,panels) in enumerate(rows):
        top = 180 + i*218
        draw.line((30,top-12,1470,top-12),fill="#ced8df")
        draw.text((30,top+4), name, font=body, fill="#193641")
        draw.text((30,top+55), f"Gain   {r['gain']:.2f}", font=small, fill="#285d68")
        draw.text((30,top+84), f"Tenengrad   {r['tenengrad_recovery_ratio']:.3f}x", font=small, fill="#285d68")
        draw.text((30,top+113), f"Anchor drift   {r['anchor_changed_pixels']} px", font=small, fill="#285d68")
        for x,panel in zip(xs,panels):
            page.paste(panel,(x,top))
    page.save(path)


def run_detail_eval(root: Path, out: Path) -> list[dict]:
    """Return all per-case records; write figure from measured pixels, never AI."""
    cases = prepare_photos(root, count=8)
    controlled = ("data/benchmark/sources/brick.png", "data/benchmark/sources/grass.png",
                  "data/benchmark/sources/gravel.png", "data/neural-validation/sources/fine_grained_wood.jpg")
    names = {"brick": "01  Brick", "fine_grained_wood": "02  Wood grain",
             cases[1]["id"]: "03  Atrium", cases[2]["id"]: "04  Times Square"}
    scene_iters = ((_scene_control(root, src) for src in controlled),
                   (_scene_capture(root, case) for case in cases))
    rows, panels = [], []
    for it in scene_iters:
        for scene in it:
            row, enhanced = _evaluate(scene)
            rows.append(row)
            if scene.name in names:
                panels.append((names[scene.name], row, _panels(scene, enhanced)))
    out.mkdir(parents=True, exist_ok=True)
    _chart(panels, out / "detail_enhancement_overview.png")
    return rows
