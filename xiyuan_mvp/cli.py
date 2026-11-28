from __future__ import annotations

import argparse
from pathlib import Path
import sys

from . import __version__
from .config import load_config
from .image_io import read_image, write_image
from .pipeline import StitchPipeline
from .run_io import save_failure, save_run, write_json


def _spherical(args: argparse.Namespace, output: Path) -> None:
    """Separate mode: do not silently apply or bypass legacy repair settings."""
    from .pano_viewer_export import export_spherical_viewer_html
    from .spherical_pano import stitch_spherical_360

    if (args.ai or args.auto_router or args.router_policy or args.defect_overlay
            or args.allow_cloud or args.outpaint or args.straighten is not None
            or args.seed is not None or args.mask or args.projection or args.config):
        raise ValueError("--spherical-360 为独立离线模式，不与旧版配准/修补配置混用。")
    names = [args.image_a, args.image_b, *args.more_images]
    viewer = Path(args.export_viewer_html) if args.export_viewer_html else None
    planet = Path(args.export_tiny_planet) if args.export_tiny_planet else None
    if viewer and viewer.suffix.lower() not in {".htm", ".html"}:
        raise ValueError("--export-viewer-html 需要 .html 或 .htm 文件。")
    if planet and planet.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
        raise ValueError("--export-tiny-planet 需要 PNG、JPEG、WebP 或 TIFF 文件。")
    equi = output / "equirectangular.png"
    mask = output / "coverage.png"
    report = output / "spherical.json"
    targets = [p.resolve() for p in (equi, mask, report, planet, viewer) if p is not None]
    if len(set(targets)) != len(targets) or any(p.exists() for p in targets):
        raise ValueError("球面导出文件已存在或路径互相冲突，请指定新的文件名。")
    options = {}
    if args.fov_deg is not None:
        options["fov_deg"] = args.fov_deg
    if args.pano_width is not None:
        options["width"] = args.pano_width
    result = stitch_spherical_360([read_image(p) for p in names], **options)
    write_image(equi, result.equirectangular)
    write_image(mask, (result.coverage_mask != 0).astype("uint8") * 255)
    if planet is not None:
        write_image(planet, result.tiny_planet)
    if viewer is not None:
        export_spherical_viewer_html(result.equirectangular, viewer, metadata=result.metrics)
    write_json(report, {"metrics": result.metrics, "cameras": result.cameras})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="曦源 · 双图拼接 / 多图宽幅全景 / 360° 球面拼接")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("image_a")
    parser.add_argument("image_b")
    parser.add_argument("more_images", nargs="*", help="其他重叠照片，3–8 张将自动配对排序")
    parser.add_argument("--output-dir", default="outputs/latest")
    parser.add_argument("--config")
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
    group = parser.add_argument_group("360° 球面全景（同一光心、按环拍顺序输入）")
    group.add_argument("--spherical-360", action="store_true", help="全局旋转平差并导出等距柱状图与有效覆盖蒙版")
    group.add_argument("--export-viewer-html", metavar="FILE", help="同时导出单文件离线 WebGL/Canvas 浏览器")
    group.add_argument("--export-tiny-planet", metavar="FILE", help="同时导出小行星立体投影图")
    group.add_argument("--fov-deg", type=float, help="已知的针孔相机水平视场角（度），默认从匹配估计")
    group.add_argument("--pano-width", type=int, help="球面全景输出宽度（像素）")
    args = parser.parse_intermixed_args(argv)
    config = {}
    output = Path(args.output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        print("输出目录已有文件，请指定一个新的目录，避免混淆实验。", file=sys.stderr)
        return 2
    try:
        if args.spherical_360:
            _spherical(args, output)
            print(f"球面全景已写入：{output.resolve()}")
            return 0
        if (args.export_viewer_html or args.export_tiny_planet or args.fov_deg is not None
                or args.pano_width is not None):
            raise ValueError("球面查看器、小行星、视场角与球面宽度选项需要 --spherical-360。")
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

