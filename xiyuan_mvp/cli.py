from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import yaml

from . import __version__
from .config import PERF_FLAGS, load_config
from .image_io import read_image, write_image
from .pipeline import StitchPipeline
from .run_io import save_failure, save_run, write_json


def _auto_pro(args: argparse.Namespace, parser: argparse.ArgumentParser, output: Path) -> int:
    """Closed, opt-in CLI: no manual preset or persisted cloud grant is inherited."""
    allowed = {"image_a", "image_b", "auto_pro", "output_dir", "allow_cloud", "more_images"}
    conflicting = ["--" + k.replace("_", "-") for k, value in vars(args).items()
                   if k not in allowed and value != parser.get_default(k)]
    if args.more_images or not (args.image_a and args.image_b) or conflicting:
        msg = "Smart Auto-Pro 只接受两张照片、--output-dir 和可选的 --allow-cloud。"
        if conflicting:
            msg += " 请移除：" + "、".join(conflicting)
        print(msg, file=sys.stderr)
        return 2
    from .errors import RegistrationError
    from .smart_auto_pro import diagnose_and_stitch_auto_pro
    try:
        pro = diagnose_and_stitch_auto_pro(
            args.image_a, args.image_b, allow_cloud_ai=args.allow_cloud,
            progress=lambda message, percent: print(f"[{percent:3d}%] {message}", flush=True),
        )
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as staging:
            stage = Path(staging)
            write_image(stage / "panorama.png", pro.stitch_result.final_image)
            write_json(stage / "auto_pro_report.json", pro.to_report())
            for name in ("panorama.png", "auto_pro_report.json"):
                (stage / name).replace(output / name)
    except Exception as exc:
        # Input paths, credentials and raw provider exceptions never belong in the bill.
        reason = ("配准未通过，请检查照片重叠和纹理。" if isinstance(exc, RegistrationError)
                  else "请检查输入图像、输出目录和可用资源。")
        try:
            write_json(output / "auto_pro_report.json", {"status": "failed", "error_type": type(exc).__name__,
                                                          "message": reason})
        except OSError:
            pass  # Destination may itself be unwritable.
        print("Smart Auto-Pro 未完成：" + reason, file=sys.stderr)
        return 2
    print("Smart Auto-Pro 完成：panorama.png、auto_pro_report.json")
    return 0


def _run_mosaic(args: argparse.Namespace, output: Path, config: dict) -> None:
    """Local planar mosaic mode. Never invoke the AI/panorama pipeline."""
    from .mosaic_2d import stitch_mosaic_2d

    incompatible = ("ai", "auto_router", "router_policy", "defect_overlay",
                    "allow_cloud", "outpaint", "mask", "projection", "straighten", "seed",
                    "auto_lens_undistort", "extreme_matching", "spherical_360", "video",
                    "export_viewer_html", "export_tiny_planet", "export_gpano_jpeg", "fov_deg", "pano_width",
                    "warp_mode", "motion_aware_seam", "clone_mask", "hdr_color_harmony",
                    "optimal_seam", *PERF_FLAGS)
    for name in incompatible:
        value = getattr(args, name)
        if value is not None and (value is not False or name in (
                "straighten", "motion_aware_seam", "hdr_color_harmony", *PERF_FLAGS)):
            raise ValueError(f"--{name.replace('_', '-')} 不适用于 --mosaic-2d。")
    paths = [Path(p) for p in (args.image_a, args.image_b, *args.more_images) if p]
    if len(paths) == 1 and paths[0].is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
        paths = sorted(p for p in paths[0].iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if len(paths) < 2 or any(p.is_dir() for p in paths):
        raise ValueError("二维拼图需要至少两张有重叠的图片，或一个包含这些图片的目录。")
    result = stitch_mosaic_2d([read_image(p) for p in paths], model=args.mosaic_model or config["mosaic_2d"]["model"])
    write_image(output / "mosaic.png", result.mosaic_bgr)
    write_image(output / "valid_mask.png", result.valid_mask)
    write_json(output / "mosaic.json", dict(tile_graph=result.tile_graph, metrics=result.metrics))


def _spherical(args: argparse.Namespace, output: Path, config: dict) -> None:
    """Separate mode: do not silently apply or bypass legacy repair settings."""
    from .pano_viewer_export import export_spherical_viewer_html
    from .spherical_pano import stitch_spherical_360

    if (args.ai or args.auto_router or args.router_policy or args.defect_overlay
            or args.allow_cloud or args.outpaint or args.straighten is not None
            or args.seed is not None or args.mask or args.projection
            or args.video or args.hdr_color_harmony is not None or args.optimal_seam
            or args.motion_aware_seam is not None or args.warp_mode or args.clone_mask
            or any(getattr(args, key) is not None for key in PERF_FLAGS)):
        raise ValueError("--spherical-360 为独立离线模式，不与旧版配准/修补配置混用。")
    names = [args.image_a, args.image_b, *args.more_images]
    viewer = Path(args.export_viewer_html) if args.export_viewer_html else None
    planet = Path(args.export_tiny_planet) if args.export_tiny_planet else None
    sphere_jpeg = Path(args.export_gpano_jpeg) if args.export_gpano_jpeg else None
    if sphere_jpeg and sphere_jpeg.suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError("--export-gpano-jpeg 需要 .jpg 或 .jpeg 文件。")
    if viewer and viewer.suffix.lower() not in {".htm", ".html"}:
        raise ValueError("--export-viewer-html 需要 .html 或 .htm 文件。")
    if planet and planet.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
        raise ValueError("--export-tiny-planet 需要 PNG、JPEG、WebP 或 TIFF 文件。")
    equi = output / "equirectangular.png"
    mask = output / "coverage.png"
    report = output / "spherical.json"
    targets = [p.resolve() for p in (equi, mask, report, planet, viewer, sphere_jpeg) if p is not None]
    if len(set(targets)) != len(targets) or any(p.exists() for p in targets):
        raise ValueError("球面导出文件已存在或路径互相冲突，请指定新的文件名。")
    options = {k: config["spherical_360"][k] for k in ("fov_deg", "width")
               if config["spherical_360"].get(k) is not None}
    result = stitch_spherical_360([read_image(p) for p in names], **options)
    write_image(equi, result.equirectangular)
    write_image(mask, (result.coverage_mask != 0).astype("uint8") * 255)
    if sphere_jpeg is not None:
        from .pano_postprocess import export_photo_sphere
        export_photo_sphere(result.equirectangular, sphere_jpeg, SourcePhotosCount=len(names),
                            StitchingSoftware=f"Xiyuan Panorama Studio {__version__}")
    if planet is not None:
        write_image(planet, result.tiny_planet)
    if viewer is not None:
        export_spherical_viewer_html(result.equirectangular, viewer, metadata=result.metrics)
    write_json(report, {"metrics": result.metrics, "cameras": result.cameras})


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
    if argv[:1] == ["postprocess"]:
        from .finish_cli import main as finish
        return finish(argv[1:])
    if argv[:1] == ["serve"]:
        from .web_server import serve
        server = argparse.ArgumentParser(prog="xiyuan_mvp serve", description="启动本地拼缝画笔工作台")
        server.add_argument("--host", help="监听地址；默认仅本机可访问")
        server.add_argument("--port", type=int, help="监听端口（默认 8765，0 为自动分配）")
        server.add_argument("--config", help="从 YAML 的 web_studio 段读取默认地址和端口")
        options = server.parse_args(argv[1:])
        overrides = {k: v for k, v in (("host", options.host), ("port", options.port)) if v is not None}
        try:
            settings = load_config(options.config, overrides={"web_studio": overrides})["web_studio"]
        except (OSError, ValueError, yaml.YAMLError):
            # A YAML parser error may contain paths or neighboring private fields.
            server.error("配置无法读取；请检查 YAML 格式、web_studio.host 和端口（0–65535）。")
        try:
            serve(settings["host"], settings["port"])
        except OSError:
            print("无法绑定地址或端口；请检查地址，或使用 --port 0。", file=sys.stderr)
            return 2
        return 0
    parser = argparse.ArgumentParser(description="曦源 · 双图 / 多图宽幅 / 360° 球面 / 手机摇拍视频全景 / 无序二维拼图",
                                     epilog="另见：serve --help（画笔工作台）、audit --help, postprocess --help（成片后期）")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("image_a", nargs="?")
    parser.add_argument("image_b", nargs="?")
    parser.add_argument("more_images", nargs="*", help="其他重叠照片，3–8 张将自动配对排序")
    parser.add_argument("--output-dir", default="outputs/latest")
    parser.add_argument("--video", metavar="FILE", help="从 MP4 / AVI / MOV 自动选帧并生成全景")
    parser.add_argument("--target-overlap", type=float, help="视频目标重叠率（0.35–0.80，默认 0.57）")
    parser.add_argument("--reject-blur", "--deblur", action=argparse.BooleanOptionalAction,
                        default=None, help="按局部锐度剔除视频中的运动模糊帧（默认开启）")
    parser.add_argument("--config")
    parser.add_argument("--auto-pro", action="store_true",
                        help="双图一键 Pro 智能拼接并输出决策账单；仅搭配 --output-dir、可选 --allow-cloud，不混用手动配置")
    acceleration = parser.add_argument_group("性能引擎（双图、多图及视频，按需启用）")
    for flag, help_text in (
        ("fast_hierarchical_seam", "分层加速寻找避障切缝"),
        ("tiled_multiband", "分块执行内存有界的多频段融合"),
        ("detail_enhance_warped", "增强变形区域细节，保护锚区"),
    ):
        acceleration.add_argument("--" + flag.replace("_", "-"), action=argparse.BooleanOptionalAction,
                                  default=None, help=help_text)
    parser.add_argument("--hdr-color-harmony", action=argparse.BooleanOptionalAction, default=None,
                        help="为双图、多图或视频启用 HDR 曝光和色温融合")
    parser.add_argument("--optimal-seam", action="store_true", help="使用避障切缝与多频段融合")
    parser.add_argument("--motion-aware-seam", action=argparse.BooleanOptionalAction, default=None,
                        help="双图切缝避让运动物体（不自动抹除）")
    parser.add_argument("--warp-mode", choices=("homography", "apap", "layered_parallax"),
                        help="双图配准：全局、局部网格或双平面分层")
    parser.add_argument("--clone-mask", help="仅双图：显式指定要消除分身的全景画布掩膜")
    parser.add_argument("--auto-lens-undistort", action="store_true",
                        help="双图：从重叠区域估计并验证共享径向畸变，再配准")
    parser.add_argument("--extreme-matching", action="store_true",
                        help="双图：使用渐进式 RootSIFT、光度增强和仿射视图匹配")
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
                        help="仅本次 Auto-Pro / 智能路由、云端去黑边或显式分身消除允许发送局部裁窗至付费云服务")
    parser.add_argument("--outpaint", choices=("off", "fast_local", "local_sdxl", "cloud_gpt26"),
                        help="全景一键去黑边；cloud_gpt26 还需 --allow-cloud，不需要启用接缝 --ai")
    parser.add_argument("--straighten", action=argparse.BooleanOptionalAction, default=None,
                        help="对多图或视频全景估计并校正倾斜和拱弯（视频默认开启）")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mask", help="同一配准画布下的灰度 Mask")
    parser.add_argument("--projection", choices=("auto", "planar", "cylindrical"),
                        help="多图投影：自动、中心帧平面或柱面")
    group = parser.add_argument_group("360° 球面全景（同一光心、按环拍顺序输入）")
    group.add_argument("--spherical-360", action="store_true", help="全局旋转平差并导出等距柱状图与有效覆盖蒙版")
    group.add_argument("--export-viewer-html", metavar="FILE", help="同时导出单文件离线 WebGL/Canvas 浏览器")
    group.add_argument("--export-tiny-planet", metavar="FILE", help="同时导出小行星立体投影图")
    group.add_argument("--export-gpano-jpeg", metavar="FILE", help="同时导出带 GPano XMP 的 Photo Sphere JPEG")
    group.add_argument("--fov-deg", type=float, help="已知的针孔相机水平视场角（度），默认从匹配估计")
    group.add_argument("--pano-width", type=int, help="球面全景输出宽度（像素）")
    args = parser.parse_intermixed_args(argv)
    if args.video and args.image_a is not None:
        parser.error("--video 不能与照片输入同时使用")
    if not args.video and not args.mosaic_2d and not (args.image_a and args.image_b):
        parser.error("请提供两张或多张照片，或者使用 --video FILE")
    if not args.video and (args.target_overlap is not None or args.reject_blur is not None):
        parser.error("--target-overlap 和 --[no-]reject-blur 仅用于视频")
    if args.mosaic_model and not args.mosaic_2d:
        parser.error("--mosaic-model requires --mosaic-2d")
    config = {}
    output = Path(args.output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        print("输出目录已有文件，请指定一个新的目录，避免混淆实验。", file=sys.stderr)
        return 2
    if args.auto_pro:
        return _auto_pro(args, parser, output)
    try:
        overrides = {
            "perf_engine": {k: getattr(args, k) for k in PERF_FLAGS if getattr(args, k) is not None},
            "spherical_360": {k: v for k, v in (("width", args.pano_width), ("fov_deg", args.fov_deg))
                              if v is not None},
        }
        config = load_config(args.config, overrides=overrides)
        if args.mosaic_2d:
            _run_mosaic(args, output, config)
            print(f"二维拼图已写入：{output}")
            return 0
        if (args.more_images or args.video or args.spherical_360) and (args.auto_lens_undistort or args.extreme_matching):
            raise ValueError("--auto-lens-undistort 与 --extreme-matching 仅用于双图配准。")
        for flag in ("auto_lens_undistort", "extreme_matching"):
            if getattr(args, flag):
                config["registration"][flag] = True
        if args.spherical_360:
            _spherical(args, output, config)
            print(f"球面全景已写入：{output.resolve()}")
            return 0
        if (args.export_viewer_html or args.export_tiny_planet or args.export_gpano_jpeg or args.fov_deg is not None
                or args.pano_width is not None):
            raise ValueError("球面查看器、小行星、GPano JPEG、视场角与球面宽度选项需要 --spherical-360。")
        if (args.video or args.more_images) and (args.warp_mode or args.motion_aware_seam is not None or args.clone_mask):
            raise ValueError("--warp-mode、--motion-aware-seam、--clone-mask 仅用于双图。")
        if args.hdr_color_harmony is not None:
            config["hdr_color_harmony"] = args.hdr_color_harmony
        if args.motion_aware_seam is not None:
            config["dynamic_ghost"]["motion_aware_seam"] = args.motion_aware_seam
        if args.warp_mode:
            config["registration"]["warp_mode"] = args.warp_mode
        if args.optimal_seam:
            config["clear_fusion"].update(enabled=True, mode="optimal_multiband")
        progress = lambda message, percent: print(f"[{percent:3d}%] {message}", flush=True)
        if args.video:
            from .video_panorama import stitch_video_panorama

            if args.ai or args.auto_router or args.router_policy or args.defect_overlay or args.mask:
                raise ValueError("视频模式不接受照片接缝编辑或智能路由参数。")
            if args.projection:
                config["multi_stitch"]["projection"] = args.projection
            if args.seed is not None:
                config["inpainting"]["seed"] = args.seed
            mode = args.outpaint or config["video_panorama"]["outpaint_mode"]
            if args.allow_cloud and mode != "cloud_gpt26":
                raise ValueError("视频去黑边仅在 --outpaint cloud_gpt26 时接受 --allow-cloud。")
            stitch_video_panorama(
                args.video, output, config=config, progress=progress,
                target_overlap=args.target_overlap,
                reject_blur=args.reject_blur, straighten=args.straighten,
                outpaint_mode=mode, cloud_confirmed=args.allow_cloud,
            )
            print(f"视频全景已写入：{output.resolve() / 'panorama.png'}")
            return 0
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
                not (args.clone_mask and config["dynamic_ghost"]["engine"] == "cloud_gpt26") and
                not (router["enabled"] and router["policy"] == "hybrid_auto")):
            raise ValueError("--allow-cloud 仅用于 hybrid_auto 智能路由、云端去黑边或云端分身消除。")
        run_options = dict(use_ai=args.ai or args.auto_router, cloud_confirmed=args.allow_cloud)
        if args.projection:
            if not args.more_images:
                raise ValueError("--projection 仅用于 3–8 张照片的多图全景。")
            config.setdefault("multi_stitch", {})["projection"] = args.projection
        if args.seed is not None:
            config["inpainting"]["seed"] = args.seed
        mask = read_image(args.mask)[:, :, 0] if args.mask else None
        pipe = StitchPipeline(config)
        extra = {"image_a": args.image_a, "image_b": args.image_b}
        if args.more_images:
            images = [args.image_a, args.image_b, *args.more_images]
            result = pipe.run_many(images, custom_mask=mask, progress=progress, **run_options)
            extra["sequence_inputs"] = images
        else:
            if args.clone_mask:
                run_options["clone_mask"] = read_image(args.clone_mask)[:, :, 0]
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

