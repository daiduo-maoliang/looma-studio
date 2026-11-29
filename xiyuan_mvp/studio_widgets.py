"""Qt workspaces and background tasks for Looma Studio."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget, QVBoxLayout, QWidget,
)


class StudioTask(QThread):
    """One cancellable job; no widgets are accessed from the worker thread."""
    updated = Signal(object)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation

    def run(self):
        try:
            value = self.operation(self.updated.emit, self.isInterruptionRequested)
            self.succeeded.emit(value)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self.operation = None  # release image references even if this is the last worker


def stitch_auto_pro_pair(image_a, image_b, output, notify, cancelled):
    """The one-click studio job is offline, independent of manual/cloud settings."""
    from .config import load_config
    from .run_io import save_run, write_json
    from .smart_auto_pro import diagnose_and_stitch_auto_pro

    pro = diagnose_and_stitch_auto_pro(image_a, image_b, allow_cloud_ai=False,
                                       progress=lambda m, p: notify((m, p)), cancelled=cancelled)
    save_run(output, pro.stitch_result, load_config(), extra={"mode": "smart_auto_pro"})
    write_json(output / "auto_pro_report.json", pro.to_report())
    return pro.stitch_result


def describe_auto_pro(report):
    names = {"extreme_matching": "极端匹配", "auto_lens_undistort": "镜头矫正",
             "global_homography": "全局单应", "apap": "APAP 局部对齐", "layered_parallax": "双平面对齐",
             "hdr_color_harmony": "曝光与白平衡", "dynamic_ghost_cleaner": "运动避障",
             "fast_hierarchical_seam": "分层切缝", "tiled_multiband": "分块融合",
             "detail_enhance_warped": "细节恢复", "auto_seam_router": "拼缝诊断",
             "cloud_seam_repair": "云端精修", "audit_panorama": "六维体检"}
    enabled = [names.get(key, key) for key in report["plan"]["enabled_modules"]]
    summary = "Pro 自动启用：" + ("、".join(enabled) if enabled else "无重型引擎 · 保持基础模式")
    return summary, "\n".join(f"{d['status']} · {names.get(d['module'], d['module'])}：{d['reason']}"
                              for d in report["decision_trace"])


def inspect_defects(result, router):
    """Use the detector on native pixels, never on a colored display preview."""
    from .auto_seam_router import detect_seam_defects
    base = result.repair_base_image if result.repair_base_image is not None else result.traditional_image
    reg = result.registration
    if result.metrics.get("sequence_count", 2) > 2:
        a, b, overlap = result.router_source_pair or (None, None, None)
        support = result.valid_mask
    else:
        a, b, overlap = reg.canvas_a, reg.canvas_b, reg.overlap_mask
        support = cv2.bitwise_or(reg.mask_a, reg.mask_b)
    return detect_seam_defects(base, a, b,
                               result.seam_mask if result.seam_mask is not None else result.mask.binary_mask,
                               result.repair_region if result.repair_region is not None else reg.overlap_mask,
                               router, source_overlap_mask=overlap, base_valid_mask=support)["defect_overlay"]


def apap_reference(result, config, notify, cancelled):
    """Keep the comparison pane a reproducible APAP + optimal seam baseline."""
    from .pipeline import StitchPipeline
    # The stored camera frames are already rectified when lens correction was accepted.
    config["registration"].update(warp_mode="apap", method="sift", cross_check=False, auto_lens_undistort=False)
    config["clear_fusion"].update(enabled=True, mode="optimal_multiband")
    config["hdr_color_harmony"] = False
    config.setdefault("dynamic_ghost", {})["motion_aware_seam"] = False
    config["auto_router"].update(enabled=False, preview_overlay=False)
    config["outpainting"].update(mode="off")
    reg = result.registration
    masks = {}
    model = reg.metrics.get("radial_distortion", {})
    if model.get("accepted"):
        from .registration_enhancements import rectify_mask
        masks["valid_mask_a"] = cv2.warpPerspective(
            reg.mask_a, reg.canvas_transform, reg.image_a.shape[1::-1],
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        masks["valid_mask_b"] = rectify_mask(None, reg.image_b.shape, model["k1_b"], model["k2_b"])
    reference = StitchPipeline(config).run(reg.image_a, reg.image_b, **masks,
                                           progress=lambda m, p: notify((m, p)), cancelled=cancelled)
    return reference.repair_base_image, reference.metrics.get("warp_mode_applied", "homography")


def finish_borders(pipeline, source, config, output, notify, cancelled):
    """Retain the repaired pixels and immutable geometry of this particular edit."""
    from .run_io import save_run
    from .pipeline import _check_outpaint_consent
    started = perf_counter()
    # A one-shot cloud grant, if any, belongs to the task, never the archived config.
    _check_outpaint_consent(config, bool(config.pop("_cloud_confirmed", False)))
    result = replace(source, metrics=dict(source.metrics))
    pipeline._finish_borders(result, progress=lambda m, p: notify((m, p)), cancelled=cancelled)
    result.metrics["total_seconds"] = perf_counter() - started
    save_run(output, result, config)
    return result


def confirmed_call(grant, fn):
    """Bind a user's one-time confirmation inside the worker, including all tiles."""
    if grant is None:
        return fn()
    from .engine_settings import approved_provider
    from .errors import CancelledError
    try:
        with approved_provider(*grant):
            return fn()
    except CancelledError:
        raise
    except Exception:
        # Transport exceptions/response bodies must never reach StudioTask's
        # error signal or PipelineWorker's on-disk failure ledger.
        raise RuntimeError("本次云端操作未完成。请检查配置是否变更、模型权限和额度。") from None


def retouch_final(source, config, output, operation, mask, cloud_confirmed, notify, cancelled):
    """One post-edit of the delivered pixels (including Pro), never rerun registration.

    No provider settings or one-shot grants enter project records. A second
    native-grid lock protects against even a badly behaved external runtime.
    """
    from .errors import CancelledError
    from .pipeline import StitchPipeline, _mark_pro_audit_as_source
    from .run_io import save_run
    started = perf_counter()
    original = source.final_image
    progress = lambda message, percent: notify((message, percent))
    metrics = dict(source.metrics)
    _mark_pro_audit_as_source(metrics)
    result = replace(source, metrics=metrics, final_image=original.copy())
    if cancelled():
        raise CancelledError("已取消精修。")
    if operation == "border":
        config["outpainting"]["mode"] = "cloud_gpt26" if cloud_confirmed else "local_sdxl"
        try:
            StitchPipeline(config)._finish_borders(result, progress=progress, cancelled=cancelled)
        except CancelledError:
            raise
        except Exception:
            raise RuntimeError("补边未完成，原图未改变。请检查引擎配置、有效边界和本地模型。") from None
        protect = result.valid_mask != 0
        edited = result.final_image
    elif operation == "seam":
        allowed = source.repair_region
        if allowed is None:
            allowed = source.registration.overlap_mask
        hard = np.uint8((mask != 0) & (allowed != 0))*255
        if not hard.any():
            raise ValueError("接缝区为空；请在重叠区域内标记要精修的位置。")
        protect = hard == 0
        if cloud_confirmed:
            from .cloud_seam_repair import repair_seam
            progress("正在进行本次授权的云端局部修缝", 30)
            try:
                edited, diagnostics = repair_seam(result.final_image, hard)
            except Exception:
                # Never display provider exceptions, response bodies or headers.
                raise RuntimeError("云端修缝未完成，原图未改变。请在设置中检查模型、权限和额度。") from None
            metrics.update(use_ai=True, repair_engine="cloud", cloud_repair=diagnostics)
        else:
            from .sdxl_inpainting import SquareDiffusionInpainter, sdxl_options
            engine = SquareDiffusionInpainter(sdxl_options(config["inpainting"]))
            try:
                edited, _ = engine.repair(result.final_image, hard, progress=progress, cancelled=cancelled)
            finally:
                engine.close()
            metrics.update(use_ai=True, repair_engine="sdxl_inpaint", protected_changed_pixels=0)
    else:
        raise ValueError("未知精修操作。")
    if cancelled():
        raise CancelledError("已取消精修，原图未改变。")
    if edited.shape != original.shape or edited.dtype != original.dtype:
        raise ValueError("引擎返回的画幅或格式不符，已保留原图。")
    final = original.copy()
    np.copyto(final, edited, where=(~protect)[..., None])
    result.final_image = final
    if operation == "seam" and cloud_confirmed:
        metrics["cloud_repair"]["protected_changed_pixels"] = 0
    elif operation == "border":
        metrics["outpainting"].update(valid_changed_pixels=0, core_valid_changed_pixels=0)
    metrics.update(total_seconds=perf_counter()-started)
    save_run(output, result, config)
    return result


class QuadCompare(QWidget):
    """Independent scenes share immutable pixmaps and synchronized normalized navigation."""
    def __init__(self, view_type, parent=None):
        super().__init__(parent)
        self.views, self.badges, self.placeholders = [], [], []
        self.setObjectName("quadBoard")
        grid = QGridLayout(self)
        grid.setContentsMargins(1, 5, 1, 2)
        grid.setSpacing(8)
        for i, (tag, name) in enumerate((("01", "传统羽化"), ("02", "泊松融合"),
                                         ("03", "APAP · 避障切缝"), ("04", "最终成片"))):
            card = QFrame()
            card.setObjectName("proofCard")
            col = QVBoxLayout(card)
            col.setContentsMargins(1, 1, 1, 1)
            col.setSpacing(0)
            row = QHBoxLayout()
            row.setContentsMargins(10, 7, 10, 7)
            label = QLabel(f"{tag}   /   {name}")
            label.setObjectName("proofLabel")
            detail = QLabel()
            detail.setObjectName("proofBadge")
            row.addWidget(label)
            row.addStretch()
            row.addWidget(detail)
            col.addLayout(row)
            view = view_type()
            view.setMinimumSize(130, 70)
            view.setViewportMargins(2, 2, 2, 2)
            view.navigation_changed.connect(lambda source=view: self.sync_from(source))
            empty = QLabel("等待场景")
            empty.setAlignment(Qt.AlignCenter)
            empty.setObjectName("proofEmpty")
            col.addWidget(view, 1)
            col.addWidget(empty, 1)
            self.views.append(view)
            self.badges.append(detail)
            self.placeholders.append(empty)
            grid.addWidget(card, i//2, i%2)
        for i in range(2):
            grid.setRowStretch(i, 1)
            grid.setColumnStretch(i, 1)

    def sync_from(self, source):
        if source._image is None:
            return
        rect = source.sceneRect()
        center = source.mapToScene(source.viewport().rect().center())
        fx, fy = center.x()/rect.width(), center.y()/rect.height()
        factor = source.transform().m11() / max(source._fit_scale, 1e-9)
        for view in self.views:
            if view is source or view._image is None:
                continue
            view.fit_image()
            if not source._auto_fit:
                view.scale(factor, factor)
                view._auto_fit = False
                view.centerOn(fx*view.sceneRect().width(), fy*view.sceneRect().height())

    def cell(self, i, image, badge="", *, pixmap=None, empty="尚未生成"):
        view, placeholder = self.views[i], self.placeholders[i]
        self.badges[i].setText(badge)
        placeholder.setText(empty)
        placeholder.setVisible(image is None)
        view.setVisible(image is not None)
        if view._image is not image:
            view.set_image(image, shared_pixmap=pixmap)
        elif image is not None and view._auto_fit:
            view.fit_image()

    def clear(self):
        for i in range(4):
            self.cell(i, None)


class BatchPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)
        card = QFrame()
        card.setObjectName("batchCard")
        form = QGridLayout(card)
        form.setContentsMargins(20, 14, 20, 14)
        title = QLabel("队列设置")
        title.setObjectName("panelHeading")
        form.addWidget(title, 0, 0, 1, 3)
        form.addWidget(QLabel("每个子目录为一个场景；自动识别双图精修或 3–8 图全景。"), 1, 0, 1, 3)
        self.input, self.output = QLineEdit(), QLineEdit()
        for i, (title, edit, hint) in enumerate((("输入根目录", self.input, "包含场景子文件夹的目录"),
                                                ("输出目录", self.output, "成片、汇总 CSV 及离线报告"))):
            edit.setPlaceholderText(hint)
            choose = QPushButton("浏览…")
            choose.clicked.connect(lambda _, field=edit, caption=title: self.choose(field, caption))
            form.addWidget(QLabel(title), i+2, 0)
            form.addWidget(edit, i+2, 1)
            form.addWidget(choose, i+2, 2)
        self.recursive = QCheckBox("递归扫描")
        self.recursive.setChecked(True)
        self.auto_route = QCheckBox("离线缺陷扫描与路由")
        self.fast_outpaint = QCheckBox("极速去黑边")
        bar = QHBoxLayout()
        for item in (self.recursive, self.auto_route, self.fast_outpaint):
            bar.addWidget(item)
        bar.addStretch()
        self.start = QPushButton("启动批量队列")
        self.start.setObjectName("primaryAction")
        bar.addWidget(self.start)
        form.addLayout(bar, 4, 0, 1, 3)
        form.setColumnStretch(1, 1)
        self.controls_card = card
        col.addWidget(card)
        line = QHBoxLayout()
        label = QLabel("场景执行清单")
        label.setObjectName("panelHeading")
        line.addWidget(label)
        self.summary = QLabel("等待启动")
        line.addWidget(self.summary)
        line.addStretch()
        self.cancel = QPushButton("取消队列")
        self.report = QPushButton("打开离线报告 ↗")
        self.report.setEnabled(False)
        line.addWidget(self.cancel)
        line.addWidget(self.report)
        col.addLayout(line)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["场景", "输入", "拼接引擎", "状态", "执行详情"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        for i in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        col.addWidget(self.table, 1)

    def choose(self, field, caption):
        path = QFileDialog.getExistingDirectory(self, caption, field.text())
        if path:
            field.setText(path)
