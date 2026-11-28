"""Explicit, non-destructive finishing for an already stitched, planar image."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from .config import load_config
from .image_io import read_image, write_image
from .pano_postprocess import COLOR_PRESETS, apply_color_preset
from .run_io import write_json
from .smart_eraser import erase_object_in_panorama
from .upright_geometry import auto_upright_perspective, warp_upright_mask


def main(argv):
    parser = argparse.ArgumentParser(prog="xiyuan_mvp postprocess", description=__doc__)
    parser.add_argument("image", help="已拼好的图片；建筑扶正仅适用于平面透视图")
    parser.add_argument("--output-dir", required=True, type=Path, help="新的空目录")
    parser.add_argument("--config")
    parser.add_argument("--upright-mode", choices=("off", "level_only", "vertical_only", "auto_full"))
    parser.add_argument("--color-preset", choices=COLOR_PRESETS)
    parser.add_argument("--erase-mask", help="原输入坐标系的同尺寸二值 PNG，白色标记移除区")
    parser.add_argument("--eraser-backend", choices=("offline", "cloud_gpt26"))
    parser.add_argument("--allow-cloud", action="store_true", help="仅本次授权发送目标方形裁窗")
    args = parser.parse_args(argv)
    out = args.output_dir
    cloud = args.eraser_backend == "cloud_gpt26"
    if args.allow_cloud != cloud or (args.eraser_backend and not args.erase_mask):
        parser.error("云端消除需要 --erase-mask、--eraser-backend cloud_gpt26 和 --allow-cloud 同时指定。")
    try:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError("输出目录非空或不是目录。")
        options = load_config(args.config)["postprocess"]
        mode, preset = args.upright_mode or options["upright_mode"], args.color_preset or options["color_preset"]
        image = read_image(args.image)
        mask = None
        if args.erase_mask:
            raw = read_image(args.erase_mask)
            mask = raw[:, :, 0]
            if (raw.shape != image.shape or not np.all(raw == mask[..., None])
                    or not np.isin(mask, [0, 1, 255]).all()):
                raise ValueError("擦除掩膜必须与原图尺寸一致，且为二值灰度图。")
        report = {"upright_mode": mode, "color_preset": preset}
        if mode != "off":
            image, report["upright"] = auto_upright_perspective(image, mode=mode)
            if mask is not None and report["upright"]["applied"]:
                mask = warp_upright_mask(mask, report["upright"], image.shape[1::-1])
        if mask is not None:
            image, report["eraser"] = erase_object_in_panorama(image, mask, args.eraser_backend or "offline")
        if preset != "natural":
            image = apply_color_preset(image, preset)
        write_image(out / "finished.png", image)
        write_json(out / "postprocess.json", report)
        return 0
    except Exception as exc:
        # Do not echo provider HTTP details or include the source path in a receipt.
        print("云端精修未完成。" if cloud else f"精修失败：{exc}", file=sys.stderr)
        return 2
