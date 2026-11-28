from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import __version__
from .config import load_config
from .image_io import read_image
from .pipeline import StitchPipeline
from .run_io import save_failure, save_run


def _audit_main(argv: list[str]) -> int:
    import cv2
    from .pano_quality_audit import audit_panorama, export_audit_report_html, render_audit_card_png

    parser = argparse.ArgumentParser(prog="xiyuan-stitch audit", description="离线全景质量体检（无需参考图）")
    parser.add_argument("image_path")
    parser.add_argument("--output-dir", default="outputs/audit")
    parser.add_argument("--valid-mask", help="当前成片的有效画幅，非零为有效")
    parser.add_argument("--seam-mask", help="当前成片的拼缝位置，非零为待检查区域")
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    try:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            print("体检输出目录非空，请另选目录。", file=sys.stderr)
            return 2
        image = read_image(args.image_path)
        valid = read_image(args.valid_mask)[:, :, 0] if args.valid_mask else None
        seam = read_image(args.seam_mask)[:, :, 0] if args.seam_mask else None
        result = audit_panorama(image, valid_mask=valid, seam_mask=seam)
        with TemporaryDirectory(dir=output) as staging:
            folder = Path(staging)
            (folder / "quality_audit.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            render_audit_card_png(image, result, folder / "quality_audit_card.png")
            export_audit_report_html(image, result, folder / "quality_certificate.html")
            for file in folder.iterdir():
                file.replace(output / file.name)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"体检失败：{exc}", file=sys.stderr)
        return 2
    print(f"体检完成：{result['overall_score']:.2f} / 100，等级 {result['grade']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # Keep the original intermixed positional/flag parser for all stitch calls.
    if argv[:1] == ["audit"]:
        return _audit_main(argv[1:])
    parser = argparse.ArgumentParser(description="曦源 · 双图拼接 / 3–8 张照片自动建图全景",
                                     epilog="离线质量体检：python -m xiyuan_mvp audit 成片.png --output-dir 目录")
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
    args = parser.parse_intermixed_args(argv)
    config = {}
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        print("输出目录已有文件，请指定一个新的目录，避免混淆实验。", file=sys.stderr)
        return 2
    try:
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

