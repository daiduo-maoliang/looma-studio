from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from .image_io import read_image, write_image
from .types import MaskResult, RegistrationResult, StitchResult

_PAIR_KEYS = ("router_warped_a", "router_warped_b", "router_pair_valid")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def environment() -> dict:
    packages = {}
    for name in ("xiyuan-stitch", "numpy", "opencv-python", "Pillow", "PyYAML", "PySide6",
                 "torch", "torchvision", "diffusers", "transformers", "accelerate", "lpips"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def write_json(path: str | Path, data: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(target)


def save_run(output: str | Path, result: StitchResult, config: dict, *, extra: dict | None = None) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reg = result.registration
    images = {
        "input_a": reg.image_a, "input_b": reg.image_b,
        "01_matches": reg.match_image, "02_warped_a": reg.canvas_a,
        "03_warped_b": reg.canvas_b, "04_overlap_mask": reg.overlap_mask,
        "05_seam_mask": result.mask.binary_mask, "05_soft_mask": result.mask.soft_mask,
        "06_traditional": result.traditional_image, "mask_a": reg.mask_a, "mask_b": reg.mask_b,
    }
    if result.poisson_image is not None:
        images["06_poisson"] = result.poisson_image
    if result.router_source_pair is not None:
        images.update(zip(_PAIR_KEYS, result.router_source_pair, strict=True))
    else:
        for name in _PAIR_KEYS:
            (output / f"{name}.png").unlink(missing_ok=True)
    for name, image in (("defect_overlay", result.defect_overlay),
                        ("auto_repair_mask", result.auto_repair_mask),
                        ("clone_mask", result.clone_mask),
                        ("09_clone_cleaned", result.final_image if result.metrics.get("dynamic_clone") else None)):
        if image is not None:
            images[name] = image
        else:
            (output / f"{name}.png").unlink(missing_ok=True)
    if result.seam_mask is not None:
        images["05_ownership_seam"] = result.seam_mask
    else:
        (output / "05_ownership_seam.png").unlink(missing_ok=True)
    if result.seam_mask is not None and result.metrics.get("sequence_count", 2) > 2:
        images["combined_seam_mask"] = result.seam_mask
    else:
        (output / "combined_seam_mask.png").unlink(missing_ok=True)
    if result.repair_region is not None:
        images["repair_region"] = result.repair_region
    if result.repair_base_image is not None:
        images["06_initial"] = result.repair_base_image
    for index, source in enumerate(result.source_images,1):
        images[f"sequence_{index:03d}"] = source
    if result.metrics.get("use_ai"):
        images["07_ai_result"] = result.final_image
    else:
        # A previously generated image must not masquerade as this run's output.
        (output / "07_ai_result.png").unlink(missing_ok=True)
    if result.metrics.get("outpainting"):
        images["08_outpainted"] = result.final_image
    else:
        (output / "08_outpainted.png").unlink(missing_ok=True)
    if result.valid_mask is not None:
        images["valid_mask"] = result.valid_mask
    else:
        (output / "valid_mask.png").unlink(missing_ok=True)
    artifacts = {}
    for name, image in images.items():
        filename = name + ".png"
        write_image(output / filename, image)
        artifacts[name] = {"file": filename, "sha256": sha256(output / filename)}
    heatfile = output / "defect_heatmap.npy"
    if result.defect_heatmap is not None:
        np.save(heatfile, result.defect_heatmap, allow_pickle=False)
        artifacts["defect_heatmap"] = {"file": heatfile.name, "sha256": sha256(heatfile)}
    else:
        heatfile.unlink(missing_ok=True)
    report = {
        "schema_version": 1, "status": "success", "created_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": result.metrics, "config": config, "environment": environment(),
        "homography_b_to_a": reg.homography_b_to_a.tolist(),
        "canvas_transform": reg.canvas_transform.tolist(), "mask_bbox": list(result.mask.bbox), "mask_method": result.mask.method,
        "artifacts": artifacts, "extra": extra or {},
    }
    # H alone cannot project landmarks onto a saved APAP panorama. Retain
    # only the small inverse residual mesh; the full remap is never serialized.
    if reg.apap_model is not None and reg.apap_model.displacement is not None:
        report["apap_inverse_mesh"] = reg.apap_model.displacement.tolist()
    write_json(output / "run.json", report)
    return report


def save_failure(output: str | Path, exc: Exception, config: dict, *, extra: dict | None = None) -> None:
    write_json(Path(output) / "error.json", {
        "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "environment": environment(), "extra": extra or {},
    })


def load_run(path: str | Path) -> tuple[StitchResult, dict]:
    path = Path(path)
    if path.is_dir():
        path = path / "run.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "success" or report.get("schema_version") != 1:
        raise ValueError("只支持本程序保存的成功运行记录。")
    root = path.parent.resolve()
    def checked_path(name):
        artifact = report["artifacts"][name]
        item = (root / artifact["file"]).resolve()
        if not item.is_relative_to(root) or sha256(item) != artifact["sha256"]:
            raise ValueError(f"结果文件路径或校验值异常：{name}")
        return item

    def get(name, gray=False):
        image = read_image(checked_path(name))
        return image[:, :, 0] if gray else image
    reg = RegistrationResult(
        get("input_a"), get("input_b"), get("02_warped_a"), get("03_warped_b"),
        get("mask_a", True), get("mask_b", True), get("04_overlap_mask", True),
        np.asarray(report["homography_b_to_a"]), np.asarray(report["canvas_transform"]),
        get("01_matches"), report["metrics"],
    )
    if "apap_inverse_mesh" in report:
        from .apap_registration import APAPModel
        d = np.asarray(report["apap_inverse_mesh"], np.float64)
        if (d.ndim != 3 or d.shape[2] != 2 or not all(3 <= s <= 65 for s in d.shape[:2])
                or not np.isfinite(d).all()):
            raise ValueError("运行记录中的 APAP 网格无效。")
        reg.apap_model = APAPModel(reg.homography_b_to_a, reg.canvas_transform,
                                   reg.canvas_b.shape[1::-1], d)
    mask = MaskResult(get("05_seam_mask", True), get("05_soft_mask", True), tuple(report["mask_bbox"]), report.get("mask_method","center"))
    traditional = get("06_traditional")
    initial = get("06_initial") if "06_initial" in report["artifacts"] else traditional.copy()
    final = (get("09_clone_cleaned") if report["metrics"].get("dynamic_clone") else
             get("08_outpainted") if report["metrics"].get("outpainting") else
             get("07_ai_result") if report["metrics"]["use_ai"] else initial.copy())
    valid = get("valid_mask", True) if "valid_mask" in report["artifacts"] else None
    if valid is not None and valid.shape != traditional.shape[:2]:
        raise ValueError("全景覆盖掩膜与画布尺寸不同。")
    poisson = get("06_poisson") if "06_poisson" in report["artifacts"] else None
    region = get("repair_region",True) if "repair_region" in report["artifacts"] else reg.overlap_mask
    sources = [get(name) for name in sorted(report["artifacts"]) if name.startswith("sequence_")]
    # Old two-image and incremental archives predate the all-camera seam map.
    line_key = next((k for k in ("combined_seam_mask", "05_ownership_seam") if k in report["artifacts"]), None)
    line = get(line_key, True) if line_key else None
    heat = overlay = auto_mask = None
    if "defect_heatmap" in report["artifacts"]:
        heat = np.load(checked_path("defect_heatmap"), allow_pickle=False)
        if (heat.dtype != np.float32 or heat.shape != traditional.shape[:2]
                or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1):
            raise ValueError("损坏的缺陷热力图。")
    if "defect_overlay" in report["artifacts"]:
        overlay = get("defect_overlay")
    if "auto_repair_mask" in report["artifacts"]:
        auto_mask = get("auto_repair_mask", True)
    pair = None
    if any(k in report["artifacts"] for k in _PAIR_KEYS):
        if not all(k in report["artifacts"] for k in _PAIR_KEYS):
            raise ValueError("缺少配准源图或其有效掩膜。")
        pair = (get(_PAIR_KEYS[0]), get(_PAIR_KEYS[1]), get(_PAIR_KEYS[2], True))
        if any(v.shape[:2] != traditional.shape[:2] for v in pair):
            raise ValueError("配准源图与拼接画布尺寸不同。")
    return StitchResult(traditional, final, reg, mask, report["metrics"], poisson, region, sources,
                        initial, line, heat, overlay, auto_mask, pair, valid,
                        get("clone_mask", True) if "clone_mask" in report["artifacts"] else None), report
