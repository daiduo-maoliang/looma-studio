"""Model-free, serial panorama jobs; safe to call from a Qt worker thread."""
from __future__ import annotations

import csv
import html
import os
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from time import perf_counter
from typing import Callable
from urllib.parse import quote

import cv2

from .config import load_config
from .errors import CancelledError, StitchError
from .image_io import write_image
from .multi_input import MAX_SOURCE_PIXELS, MAX_SOURCE_SIDE, _header
from .pipeline import StitchPipeline


_IMAGES = frozenset((".jpg", ".jpeg", ".jpe", ".png", ".bmp", ".tif", ".tiff",
                     ".webp", ".jp2", ".ppm", ".pgm", ".pbm"))
_LABELS = {"ok": "已完成", "failed": "失败", "skipped": "已跳过", "cancelled": "已取消"}
_ENGINES = {"pair_apap": "双图 · APAP", "multi_stitch": "多图 · 宽幅", "": "—"}


@dataclass(frozen=True)
class Scene:
    name: str                       # relative to the selected input directory
    files: tuple[Path, ...]
    scan_error: str = ""

    @property
    def engine(self) -> str:
        n = len(self.files)
        return "pair_apap" if n == 2 else "multi_stitch" if 3 <= n <= 8 else ""


@dataclass(frozen=True)
class BatchProgress:
    scene: str
    index: int                      # 1-based, in stable discovery order
    total: int
    count: int
    engine: str
    status: str                     # queued, running, ok, failed, skipped, cancelled
    percent: int                    # within this scene
    overall_percent: int
    message: str


@dataclass(frozen=True)
class SceneResult:
    scene: str
    count: int
    engine: str
    status: str
    message: str
    seconds: float
    output: str = ""                # report-relative, not a machine-specific path
    warp: str = ""                  # actual geometry, including APAP fallbacks
    fusion: str = ""
    route: str = ""                 # offline recommendation, not an executed AI call
    outpaint: str = ""
    defect_score: float | None = None


@dataclass(frozen=True)
class BatchSummary:
    rows: list[SceneResult]
    csv_path: Path
    report_path: Path


def _key(name: str):
    return name.casefold(), name


def discover_scenes(input_dir: str | Path, *, recursive: bool = True,
                    output_dir: str | Path | None = None) -> list[Scene]:
    """Group direct child image files of *each* scene, never flattening nested scenes.

    Root-level photos do not constitute a subscene. Ignore links, directory
    junctions and the entire destination tree (including previous batches).
    """
    root = Path(input_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"输入目录不存在：{root}")
    dest = Path(output_dir).resolve() if output_dir is not None else None
    if dest is not None and root.is_relative_to(dest):
        raise ValueError("输出目录不能与输入目录相同，也不能是输入目录的上级。")
    scenes = []
    pending = [root]
    while pending:
        folder = pending.pop()
        name = folder.relative_to(root).as_posix()
        children, images = [], []
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    if entry.is_symlink() or path == dest:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if not recursive and folder != root:
                            continue
                        if os.name == "nt" and (entry.stat(follow_symlinks=False).st_file_attributes
                                                & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                            continue
                        children.append(path)
                    elif folder != root and path.suffix.lower() in _IMAGES and entry.is_file(follow_symlinks=False):
                        images.append(path)
        except OSError as exc:
            if folder == root:
                raise
            scenes.append(Scene(name, (), str(exc)))
            continue
        if images:
            scenes.append(Scene(name, tuple(sorted(images, key=lambda p: _key(p.name)))))
        pending.extend(children)
    return sorted(scenes, key=lambda item: _key(item.name))


@contextmanager
def _staged(path: Path):
    """A partial write never replaces a previously successful export."""
    handle, temp = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(handle)
    stage = Path(temp)
    try:
        yield stage
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def _run_scene(pipeline, scene, output_dir, progress, cancelled):
    if len(scene.files) == 2:
        # Legacy pair decoding has no header budget; do not allocate a giant
        # bitmap in the batch worker just because one bad folder contains it.
        for path in scene.files:
            w, h = _header(path)
            if min(w, h) < 16 or max(w, h) > MAX_SOURCE_SIDE or w*h > MAX_SOURCE_PIXELS:
                raise StitchError(f"图片尺寸超出预算：{path.name}（{w}×{h}）")
    result = pipeline.run_many(scene.files, use_ai=False, progress=progress, cancelled=cancelled)
    if cancelled and cancelled():
        raise CancelledError("已取消导出")
    folder = output_dir / "scenes" / scene.name
    if not folder.resolve().is_relative_to(output_dir):
        raise StitchError("场景输出目录不能指向所选输出目录以外的位置。")
    folder.mkdir(exist_ok=True, parents=True)
    destination = folder / "panorama.png"
    image = result.final_image
    h, w = image.shape[:2]
    scale = min(1., 360 / w, 160 / h)
    thumb = cv2.resize(image, (max(1, round(scale*w)), max(1, round(scale*h))), interpolation=cv2.INTER_AREA)
    with _staged(destination) as png, _staged(folder / "preview.jpg") as jpeg:
        write_image(png, image)
        write_image(jpeg, thumb)
    m = result.metrics
    return dict(output=destination.relative_to(output_dir).as_posix(),
                warp=m.get("warp_mode_applied", ""), fusion=m.get("clear_fusion_method", ""),
                route=m.get("auto_router_decision", ""), defect_score=m.get("auto_router_score"),
                outpaint=m.get("outpainting", {}).get("mode", "off"))


def _cell(value):
    # Avoid executing a user-controlled scene name or error message as an Excel formula.
    if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@"))
                                  or value.startswith(("\t", "\r", "\n"))):
        return "'" + value
    return value


def _write_reports(rows, output_dir):
    csv_path, report_path = output_dir / "batch_summary.csv", output_dir / "batch_report.html"
    keys = [f.name for f in fields(SceneResult)]
    with _staged(csv_path) as temp, temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        for row in rows:
            writer.writerow([_cell(getattr(row, key)) for key in keys])

    escape = html.escape
    parts = ['''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:">
<title>Looma Studio · 织幕 · 批量报告</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#102029;color:#e9f4f3;font:16px/1.5 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1000px;margin:auto;padding:44px 24px}header{border-bottom:2px solid #5ae1c9;padding-bottom:20px}
small,b,a{color:#79e7d6}h1{margin:6px 0}h2{font-size:19px;margin:0;overflow-wrap:anywhere}
article{margin:14px 0;padding:16px;background:#1b303a;border-radius:10px;display:flex;gap:20px;align-items:center}
img{width:145px;height:72px;object-fit:contain;background:#102029;border-radius:5px}p{margin:6px 0;overflow-wrap:anywhere}
.failed b{color:#ffacab}.skipped b,.cancelled b{color:#efc681}.muted{color:#b8c9cb;font-size:14px}
@media(max-width:520px){article{display:block}img{width:100%;height:90px}}</style>
<main><header><small>LOOMA STUDIO &nbsp; / &nbsp; BATCH EXPORT</small><h1>文件夹批量全景报告</h1>''']
    counts = {s: sum(r.status == s for r in rows) for s in _LABELS}
    parts.append(f'<p>共 {len(rows)} 个场景 · ' + " · ".join(f"{label} {counts[s]}" for s, label in _LABELS.items())
                 + '</p><a href="batch_summary.csv">下载 CSV 明细</a></header>')
    if not rows:
        parts.append("<p>未在子文件夹中发现支持的图片。请将每个场景的 2–8 张照片放在同一子文件夹。</p>")
    for r in rows:
        parts.append(f'<article class="{r.status}">')
        if r.output:
            link = escape(quote(r.output))
            thumb = escape(quote((Path(r.output).parent / "preview.jpg").as_posix()))
            parts.append(f'<a href="{link}"><img loading="lazy" src="{thumb}" alt="预览：{escape(r.scene)}"></a>')
        parts.append(f'<div><h2>{escape(r.scene)}</h2><p><b>{_LABELS[r.status]}</b> · {r.count} 张 · '
                     f'{_ENGINES[r.engine]} · {r.seconds:.2f} s</p><p class="muted">{escape(r.message)}</p>')
        if r.route:
            parts.append(f'<small>离线路由建议：{escape(r.route)}（未调用模型）</small><br>')
        if r.output:
            parts.append(f'<a href="{link}">查看全尺寸 PNG →</a>')
        parts.append('</div></article>')
    parts.append('</main></html>')
    with _staged(report_path) as temp:
        temp.write_text("\n".join(parts), encoding="utf-8")
    return BatchSummary(rows, csv_path, report_path)


def run_batch_queue(input_dir: str | Path, output_dir: str | Path, *, recursive: bool = True,
                    auto_route: bool = False, fast_outpaint: bool = False,
                    progress: Callable[[BatchProgress], None] | None = None,
                    cancelled: Callable[[], bool] | None = None) -> BatchSummary:
    """Build one local panorama at a time and always report individual failures.

    Optional routing *scans and recommends*; it never downloads a model,
    accesses credentials or sends a photo. Cancellation preserves completed
    scene files and still produces both reports for the discovered queue.
    """
    output_dir = Path(output_dir).resolve()
    scenes = discover_scenes(input_dir, recursive=recursive, output_dir=output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(overrides={
        "registration": {"method": "sift", "warp_mode": "apap"},
        "clear_fusion": {"enabled": True, "mode": "optimal_multiband"},
        "multi_stitch": {"straighten": True},
        "auto_router": {"enabled": bool(auto_route), "policy": "local_only"},
        "outpainting": {"mode": "fast_local" if fast_outpaint else "off"},
    })
    pipeline = StitchPipeline(cfg)
    total = len(scenes)

    def emit(index, scene, status, percent, message):
        if progress is not None:
            overall = 0 if status == "queued" else ((index-1)*100 + percent) // total
            progress(BatchProgress(scene.name, index, total, len(scene.files), scene.engine,
                                   status, percent, overall, message))

    for i, scene in enumerate(scenes, 1):
        emit(i, scene, "queued", 0, "等待处理")

    rows = []
    for i, scene in enumerate(scenes, 1):
        start, last = perf_counter(), 0
        detail = {}

        def on_stage(message, percent):
            nonlocal last
            # Reserve the final few percent for the actual PNG / thumbnail write.
            last = max(last, min(97, int(percent * .97)))
            emit(i, scene, "running", last, message)

        try:
            if cancelled and cancelled():
                raise CancelledError("队列已取消")
            if scene.scan_error:
                raise StitchError(scene.scan_error)
            if not scene.engine:
                status, message = "skipped", "场景需要 2–8 张图片"
            else:
                on_stage("开始处理", 0)
                detail = _run_scene(pipeline, scene, output_dir, on_stage, cancelled)
                status = "ok"
                message = f'{detail["warp"]} / {detail["fusion"]} · 全景已导出'
        except CancelledError as exc:
            status, message = "cancelled", str(exc)
        except Exception as exc:
            status, message = "failed", f"{type(exc).__name__}: {exc}"
        rows.append(SceneResult(scene.name, len(scene.files), scene.engine, status, message,
                                round(perf_counter() - start, 4), **detail))
        emit(i, scene, status, 100, message)

    return _write_reports(rows, output_dir)
