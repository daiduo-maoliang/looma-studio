"""Build a self-contained private notebook from an explicit source allowlist.

Run from the repository root with python -m scripts.build_kaggle_notebook --owner USER.
Only allowlisted source, static HTML and default configuration are embedded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "xiyuan_mvp/__init__.py", "xiyuan_mvp/types.py", "xiyuan_mvp/errors.py",
    "xiyuan_mvp/config.py", "xiyuan_mvp/image_io.py", "xiyuan_mvp/registration.py",
    "xiyuan_mvp/registration_enhancements.py", "xiyuan_mvp/extreme_matching.py",
    "xiyuan_mvp/_extreme_features.py", "xiyuan_mvp/lens_undistort.py",
    "xiyuan_mvp/lens_evidence.py", "xiyuan_mvp/lens_geometry.py",
    "xiyuan_mvp/seam_mask.py", "xiyuan_mvp/blending.py", "xiyuan_mvp/inpainting.py",
    "xiyuan_mvp/refinement.py", "xiyuan_mvp/loftr.py",
    "xiyuan_mvp/perf_engine.py", "xiyuan_mvp/hierarchical_seam.py",
    "xiyuan_mvp/stage_profiler.py", "xiyuan_mvp/seam_detail_enhancer.py",
    "xiyuan_mvp/mosaic_2d.py", "xiyuan_mvp/mosaic_2d_geometry.py", "xiyuan_mvp/mosaic_2d_compose.py",
    "xiyuan_mvp/neural_alignment.py", "xiyuan_mvp/structural_repair.py", "xiyuan_mvp/tiled_inpainting.py",
    # Optional two-plane and motion-aware workflows. Include their local CPU/
    # SDXL dependencies, never the desktop provider profile or credentials.
    "xiyuan_mvp/layered_parallax.py", "xiyuan_mvp/apap_registration.py",
    "xiyuan_mvp/dynamic_ghost_cleaner.py", "xiyuan_mvp/optimal_seam.py", "xiyuan_mvp/multiband.py",
    "xiyuan_mvp/cloud_seam_repair.py", "xiyuan_mvp/seam_attachment.py", "xiyuan_mvp/seam_flatfield.py",
    "xiyuan_mvp/outpaint_borders.py", "xiyuan_mvp/outpaint_alignment.py", "xiyuan_mvp/sdxl_inpainting.py",
    "xiyuan_mvp/local_gpu_runtime.py", "xiyuan_mvp/offline_sdxl_outpaint_v2.py",
    # Headless routes usable through the bundled CLI. No Qt workspace,
    # provider profile, model cache, photographs or sample video belongs here.
    "xiyuan_mvp/hdr_exposure_fusion.py", "xiyuan_mvp/auto_seam_router.py",
    "xiyuan_mvp/video_panorama.py", "xiyuan_mvp/_video_keyframes.py",
    "xiyuan_mvp/multi_stitch.py", "xiyuan_mvp/multi_geometry.py",
    "xiyuan_mvp/multi_input.py", "xiyuan_mvp/multi_photometry.py",
    "xiyuan_mvp/__main__.py", "xiyuan_mvp/spherical_pano.py", "xiyuan_mvp/spherical_pose.py",
    "xiyuan_mvp/spherical_render.py", "xiyuan_mvp/spherical_blend.py", "xiyuan_mvp/spherical_features.py",
    "xiyuan_mvp/pano_viewer_export.py", "xiyuan_mvp/spherical_viewer.html",
    "xiyuan_mvp/interactive_seam.py", "xiyuan_mvp/project_io.py", "xiyuan_mvp/web_server.py",
    "xiyuan_mvp/local_flow_align.py", "xiyuan_mvp/_flow_geometry.py", "xiyuan_mvp/hard_seam_snap.py",
    "xiyuan_mvp/smart_auto_pro.py", "xiyuan_mvp/auto_pro_geometry.py",
    "xiyuan_mvp/_auto_pro_lens_guard.py", "xiyuan_mvp/auto_pro_appearance.py",
    "xiyuan_mvp/web_codec.py", "xiyuan_mvp/web_finish.py",
    "xiyuan_mvp/web_workflows.py", "xiyuan_mvp/web_demos.py",
    "xiyuan_mvp/web_studio.html", "xiyuan_mvp/upright_geometry.py", "xiyuan_mvp/smart_eraser.py",
    "xiyuan_mvp/pano_postprocess.py", "xiyuan_mvp/finish_cli.py",
    "xiyuan_mvp/ai_guard.py", "xiyuan_mvp/clear_fusion.py", "xiyuan_mvp/pipeline.py", "xiyuan_mvp/cli.py", "xiyuan_mvp/run_io.py", "xiyuan_mvp/default.yaml", "configs/default.yaml",
    "configs/sdxl-inpaint-pro.yaml", "xiyuan_mvp/pano_quality_audit.py", "xiyuan_mvp/pano_quality_report.py",
    "scripts/generate_demo_pair.py", "scripts/kaggle_smoke.py",
)


def cell(kind: str, source: str, number: int) -> dict:
    result = {"id": f"xiyuan-{number}", "cell_type": kind, "metadata": {},
              "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build_notebook() -> tuple[dict, dict]:
    sources = {path: (ROOT / path).read_text(encoding="utf-8") for path in SOURCE_FILES}
    manifest = {path: hashlib.sha256(text.encode()).hexdigest() for path, text in sources.items()}
    bootstrap = (
        "from pathlib import Path\nimport sys\n"
        "ROOT = Path('/kaggle/working/xiyuan_source')\nROOT.mkdir(exist_ok=True)\n"
        f"SOURCES = {sources!r}\n"
        "for relative, text in SOURCES.items():\n"
        "    target = ROOT / relative\n    target.parent.mkdir(parents=True, exist_ok=True)\n"
        "    target.write_text(text, encoding='utf-8')\n"
        "sys.path.insert(0, str(ROOT))\n"
        f"print('Source bundle SHA256:', {hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()!r})\n"
    )
    cells = [
        cell("markdown", "# 曦源 MVP 云端 GPU 验证\n\n"
             "运行项目真实的 SD Inpainting 分支，使用程序生成的测试图；不包含本地照片或凭据。\n"
             "免费 GPU Notebook，非长期在线服务。批量运行上限由 push 的 --timeout 1800 设置。\n"
             "先完成下面的 GPU 检查，再安装依赖。结果保存在 /kaggle/working/results。\n", 0),
        cell("code", "import json\nfrom pathlib import Path\nimport torch\n"
             "assert torch.cuda.is_available(), 'CUDA unavailable: select a free GPU accelerator in Session options.'\n"
             "gpu = {'name': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'cuda': torch.version.cuda,\n"
             "       'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)}\n"
             "print(json.dumps(gpu, indent=2))\n"
             "Path('/kaggle/working/gpu.json').write_text(json.dumps(gpu, indent=2))\n"
             "# A CUDA presence check alone does not detect unsupported GPU architectures.\n"
             "assert (torch.ones(4, device='cuda') * 2).sum().item() == 8\n"
             "torch.cuda.synchronize()\nprint('CUDA arithmetic check passed')\n", 1),
        cell("code", "import subprocess, sys\n"
             "subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',\n"
             "    'diffusers==0.35.1', 'transformers==4.56.2', 'accelerate==1.10.1',\n"
             "    'safetensors>=0.4,<1', 'Pillow>=10', 'PyYAML>=6'], check=True, timeout=600)\n"
             "# Keep Kaggle's existing PyTorch/CUDA build. No local GUI dependencies are required.\n", 2),
        cell("code", bootstrap, 3),
        cell("markdown", "## 实验配置\n\n默认 512×512、20 步、两个不同强度的合成纹理测试。"
             "权重固定到运行时查询到的仓库 revision，并写入报告。此测试检查真实推理链路，不代表真实照片质量已达标。\n", 4),
        cell("code", "import runpy\nrunpy.run_path(str(ROOT / 'scripts/kaggle_smoke.py'), run_name='__main__')\n", 5),
        cell("code", "from IPython.display import display, Image\n"
             "for path in sorted(Path('/kaggle/working/results').glob('*/comparison.jpg')):\n"
             "    print(path.parent.name)\n    display(Image(filename=str(path)))\n"
             "print(Path('/kaggle/working/results/report.json').read_text())\n", 6),
    ]
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }, "nbformat": 4, "nbformat_minor": 5}
    return notebook, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", required=True, help="Kaggle username, never an API key")
    parser.add_argument("--output", type=Path, default=ROOT / "kaggle")
    args = parser.parse_args()
    if not args.owner.replace("_", "").isalnum():
        parser.error("Invalid Kaggle username")
    notebook, manifest = build_notebook()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "xiyuan_gpu.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "source-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    metadata = {"id": f"{args.owner}/xiyuan-stitch-gpu-mvp", "title": "Xiyuan Stitch GPU MVP",
                "code_file": "xiyuan_gpu.ipynb", "language": "python", "kernel_type": "notebook",
                "is_private": True, "enable_gpu": True, "enable_tpu": False,
                "machine_shape": "NvidiaTeslaT4",
                "enable_internet": True, "dataset_sources": [], "competition_sources": [],
                "kernel_sources": [], "model_sources": []}
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Prepared private notebook: {metadata['id']}; {len(manifest)} allowlisted source files")


if __name__ == "__main__":
    main()
