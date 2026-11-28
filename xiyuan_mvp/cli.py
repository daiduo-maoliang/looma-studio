from __future__ import annotations

import argparse
from pathlib import Path
import sys

from . import __version__
from .config import load_config
from .image_io import read_image, write_image
from .pipeline import StitchPipeline
from .run_io import save_failure, save_run, write_json


def _run_mosaic(args: argparse.Namespace, output: Path) -> None:
    """Local planar mosaic mode. Never invoke the AI/panorama pipeline."""
    from .mosaic_2d import stitch_mosaic_2d

    incompatible = ("config", "ai", "auto_router", "router_policy", "defect_overlay",
                    "allow_cloud", "outpaint", "mask", "projection", "straighten", "seed")
    for name in incompatible:
        value = getattr(args, name)
        if value is not None and (value is not False or name == "straighten"):
            raise ValueError(f"--{name.replace('_', '-')} 不适用于 --mosaic-2d。")
    paths = [Path(p) for p in (args.image_a, args.image_b, *args.more_images) if p]
    if len(paths) == 1 and paths[0].is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
        paths = sorted(p for p in paths[0].iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if len(paths) < 2 or any(p.is_dir() for p in paths):
        raise ValueError("二维拼图需要至少两张有重叠的图片，或一个包含这些图片的目录。")
    result = stitch_mosaic_2d([read_image(p) for p in paths], model=args.mosaic_model or "auto")
    write_image(output / "mosaic.png", result.mosaic_bgr)
    write_image(output / "valid_mask.png", result.valid_mask)
    write_json(output / "mosaic.json", dict(tile_graph=result.tile_graph, metrics=result.metrics))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="曦源 · 双图拼接 / 3–8 张全景 / 无序二维平面拼图")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("image_a", help="首张照片，或在 --mosaic-2d 模式下给出图片目录")
    parser.add_argument("image_b", nargs="?")
    parser.add_argument("more_images", nargs="*", help="其他重叠照片，3–8 张将自动配对排序")
    parser.add_argument("--output-dir", default="outputs/latest")
    parser.add_argument("--config")
    parser.add_argument("--mosaic-2d", action="store_true",
                        help="无序二维平面拼图：输入一个目录或多张重叠图像")
    parser.add_argument("--mosaic-model", choices=("auto", "similarity", "affine", "homography"),
                        help="二维拼图几何模型（默认自动）")
    parser.add_argument("--ai", action="store_true")
    parser.add_argument("--auto-router", action="store_true",
                        help="全自动智能路由（推荐）：使用避障底图，仅对检出的缺陷调度修复")
    parser.add_argument("--router-policy", choices=("local_only", "hybrid_auto"),
                        help="纯本地 SDXL，或端云分级（须与自动路由一起使用）")
    parser.add_argument("--defect-overlay", action="store_true",
                        help="扫描接缝并输出 defect_overlay.png；单独使用不调用 AI")
    parser.add_argument("--allow-cloud", action="store_true",
                        help="仅本次智能路由或云端去黑边允许发送局部裁窗至付费云服务")
    parser.add_argument("--outpaint", choices=("off", "fast_local", "local_sdxl", "cloud_gpt26"),
                        help="全景一键去黑边；cloud_gpt26 还需 --allow-cloud，不需要启用接缝 --ai")
    parser.add_argument("--straighten", action=argparse.BooleanOptionalAction, default=None,
                        help="对 3–8 张宽幅全景估计并校正倾斜和拱弯")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mask", help="同一配准画布下的灰度 Mask")
    parser.add_argument("--projection", choices=("auto", "planar", "cylindrical"),
                        help="多图投影：自动、中心帧平面或柱面")
    args = parser.parse_intermixed_args(argv)
    if not args.mosaic_2d and not args.image_b:
        parser.error("image_b is required unless --mosaic-2d is specified")
    if args.mosaic_model and not args.mosaic_2d:
        parser.error("--mosaic-model requires --mosaic-2d")
    config = {}
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        print("输出目录已有文件，请指定一个新的目录，避免混淆实验。", file=sys.stderr)
        return 2
    try:
        if args.mosaic_2d:
            _run_mosaic(args, output)
            print(f"二维拼图已写入：{output}")
            return 0
        config = load_config(args.config)
        router = config["auto_router"]
        if args.auto_router:
            router["enabled"] = True
        if args.router_policy:
            if not router["enabled"]:
                raise ValueError("--router-policy 需要启用 --auto-router。")
            router["policy"] = args.router_policy
        if args.defect_overlay:
            router["preview_overlay"] = True
        if args.outpaint is not None:
            config["outpainting"]["mode"] = args.outpaint
        if args.straighten is not None:
            if not args.more_images:
                raise ValueError("--straighten 仅用于 3–8 张照片的多图全景。")
            config["multi_stitch"]["straighten"] = args.straighten
        if (args.allow_cloud and config["outpainting"]["mode"] != "cloud_gpt26" and
                not (router["enabled"] and router["policy"] == "hybrid_auto")):
            raise ValueError("--allow-cloud 仅用于 hybrid_auto 智能路由或云端去黑边。")
        run_options = dict(use_ai=args.ai or args.auto_router, cloud_confirmed=args.allow_cloud)
        if args.projection:
            if not args.more_images:
                raise ValueError("--projection 仅用于 3–8 张照片的多图全景。")
            config.setdefault("multi_stitch", {})["projection"] = args.projection
        if args.seed is not None:
            config["inpainting"]["seed"] = args.seed
        mask = read_image(args.mask)[:, :, 0] if args.mask else None
        pipe = StitchPipeline(config)
        progress = lambda message, percent: print(f"[{percent:3d}%] {message}", flush=True)
        extra = {"image_a": args.image_a, "image_b": args.image_b}
        if args.more_images:
            images = [args.image_a, args.image_b, *args.more_images]
            result = pipe.run_many(images, custom_mask=mask, progress=progress, **run_options)
            extra["sequence_inputs"] = images
        else:
            result = pipe.run(args.image_a, args.image_b, custom_mask=mask, progress=progress, **run_options)
        save_run(output, result, config, extra=extra)
        print(f"结果已写入：{output.resolve()}")
        return 0
    except Exception as exc:
        save_failure(output, exc, config)
        print(f"处理失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

