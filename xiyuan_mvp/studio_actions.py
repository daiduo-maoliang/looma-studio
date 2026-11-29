"""Editor state transitions and queue actions. Widgets stay on the GUI thread."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import QListWidgetItem, QMessageBox, QTableWidgetItem

from .history_stack import HistoryStack
from .studio_widgets import StudioTask, apap_reference, confirmed_call, finish_borders, inspect_defects, stitch_auto_pro_pair


@dataclass(frozen=True)
class EditFrame:
    result: object
    packed_mask: bytes | None
    config: dict
    output: Path | None


def new_history():
    # Frames are immutable after capture. Do not deepcopy RGB images, geometry or GPU state.
    return HistoryStack(max_steps=8, clone=lambda frame: frame)


class StudioActions:
    def _snapshot(self):
        self._sync_config()
        result = self.result
        mask = self.mask_view._mask
        # The unmodified mask already lives inside the immutable result. Pack only edited masks.
        packed = None
        if result is not None and mask is not None and not np.array_equal(mask, result.mask.binary_mask):
            packed = np.packbits(mask, axis=None).tobytes()
        return EditFrame(result, packed, deepcopy(self.config), self.last_output)

    def _commit(self, *, reset=False):
        if self._restoring:
            return
        frame = self._snapshot()
        if reset or self.history.current is None:
            self.history.reset(frame)
        else:
            self.history.push(frame)
        self._history_buttons()

    def _history_buttons(self):
        edit = self.work_mode.currentData() != "batch" and not self._is_busy()
        self.undo_button.setEnabled(edit and self.history.can_undo)
        self.redo_button.setEnabled(edit and self.history.can_redo)

    def _restore_edit(self, frame):
        self.config = deepcopy(frame.config)
        self.pipeline.config = self.config
        self.result = None
        self._load_controls()
        self.last_output = frame.output
        if frame.result is None:
            self._sequence_reordered()
        else:
            self._on_result(frame.result)
            if frame.packed_mask is not None:
                self._restore_mask(frame.packed_mask)
        self._set_busy(False)

    def _restore_mask(self, packed):
        shape = self.result.mask.binary_mask.shape
        bits = np.unpackbits(np.frombuffer(packed, np.uint8), count=int(np.prod(shape)))
        self.mask_view._mask = bits.reshape(shape)*255
        self.mask_view._update_overlay()

    def _travel(self, redo=False):
        if self._is_busy() or self.work_mode.currentData() == "batch":
            return
        frame = self.history.redo() if redo else self.history.undo()
        if frame is None:
            return
        previous = self.result
        self._restoring = True
        try:
            self._restore_edit(frame)
            if frame.result is previous and previous is not None:
                self.quad_toggle.setChecked(False)
                self.tabs.setCurrentWidget(self.mask_view)
            self.status_label.setText("已重做 · Ctrl+Z 撤销" if redo else "已撤销 · Ctrl+Y 重做")
        finally:
            self._restoring = False
            self._history_buttons()

    def _change_mode(self):
        mode = self.work_mode.currentData()
        self.mode_buttons[mode].setChecked(True)
        if mode == "video":
            # A separate window owns the video worker: never snapshot over the
            # current photo document or switch it to the multi-frame pipeline.
            if self.video_dialog is None:
                self.open_video_panorama(prompt=False)
            return
        self._photo_or_batch_workspace = mode
        if self.video_dialog is not None:
            self.video_dialog.close()
        self.workspace.setCurrentWidget(self.batch_page if mode == "batch" else self.editor_workspace)
        self.workflow_hint.setText({"pair": "WORKFLOW    /    PAIR", "multi": "WORKFLOW    /    MULTI",
                                    "batch": "WORKFLOW    /    BATCH"}[mode])
        self.path_label.setVisible(mode != "batch")
        for i, action in enumerate(self.file_actions):
            action.setVisible(mode != "batch" and (i >= 3 or (i == 2) == (mode == "multi")))
        if mode != "batch" and mode != self._editor_mode:
            # The queue page never replaces the current edit. Pair/multi keep independent documents.
            self._documents[self._editor_mode] = (
                self._snapshot(), self.history, self.image_a_path, self.image_b_path,
                self.source_a_view._image, self.source_b_view._image, self.path_label.text(),
                [self.sequence_list.item(i).data(Qt.UserRole) for i in range(self.sequence_list.count())],
            )
            self._editor_mode = mode
            self._restoring = True
            try:
                self._derived_cache.clear()
                self.quad_toggle.setChecked(False)
                self.comparison_toggle.setChecked(False)
                self.sequence_list.clear()
                if mode in self._documents:
                    frame, self.history, self.image_a_path, self.image_b_path, a, b, label, sources = self._documents.pop(mode)
                    self._fill_sequence(sources)
                    self._restore_edit(frame)
                    if frame.result is None:
                        self.source_a_view.set_image(a)
                        self.source_b_view.set_image(b)
                    self.path_label.setText(label)
                else:
                    self.history = new_history()
                    self.image_a_path = self.image_b_path = None
                    self._sequence_reordered()
                    self.source_a_view.set_image(None)
                    self.source_b_view.set_image(None)
                    self.path_label.setText("请导入 3–8 张重叠照片（无需排序）" if mode == "multi"
                                            else "请导入具有重叠区域的图片 A / B")
                    self.tabs.setCurrentIndex(0)
            finally:
                self._restoring = False
            if self.history.current is None:
                self._commit(reset=True)
        self._set_busy(self._is_busy())
        if mode == "batch":
            self.status_label.setText(self.batch_page.summary.text())
        elif self.result is None:
            self.status_label.setText("就绪 · 请选择场景照片")

    def _fill_sequence(self, paths):
        self.sequence_list.clear()
        for path in paths:
            item = QListWidgetItem(Path(path).name)
            item.setData(Qt.UserRole, str(path))
            item.setToolTip(str(path))
            self.sequence_list.addItem(item)

    def _pick_mode(self, key):
        self.work_mode.setCurrentIndex(self.work_mode.findData(key))

    def _quad_changed(self, checked):
        self.canvas_stack.setCurrentWidget(self.quad_view if checked else self.tabs)
        if checked:
            self.comparison_toggle.setChecked(False)
            # Clear both layer flags atomically: a half-cleared combination must not
            # switch straight back to the diagnostics canvas during this transition.
            for layer in (self.defect_preview, self.seam_preview):
                blocked = layer.blockSignals(True)
                layer.setChecked(False)
                layer.blockSignals(blocked)
            self._show_defect_overlay()
            self._render_quad()
        else:
            self.quad_view.clear()

    def _render_quad(self):
        if not self.quad_toggle.isChecked():
            return
        r = self.result
        if r is None:
            self.quad_view.clear()
            return
        def pixmap(view):
            return view._image_item.pixmap() if view._image_item is not None else None
        quad = self.quad_view
        multi = r.metrics.get("sequence_count", 2) > 2
        quad.cell(0, r.traditional_image, "FEATHER", pixmap=pixmap(self.traditional_view))
        quad.cell(1, r.poisson_image, "POISSON", pixmap=pixmap(self.poisson_view),
                  empty="多图引擎不生成泊松基线" if multi else "记录未包含泊松图")
        target = (r.metrics.get("clear_fusion_method") == "optimal_multiband"
                  and not r.metrics.get("clear_motion_aware") and not r.metrics.get("hdr_color_harmony"))
        if multi or (target and r.metrics.get("warp_mode_requested") == "apap"):
            tag = ("多图 · HDR 融合" if multi and r.metrics.get("hdr_color_harmony") else
                   "多图 · 全局避障" if multi else
                   "APAP" if r.metrics.get("warp_mode_applied") == "apap" else "APAP · 全局回退")
            quad.cell(2, r.repair_base_image, tag, pixmap=pixmap(self.initial_view))
        elif entry := self._derived_cache.get("apap"):
            image, applied = entry
            quad.cell(2, image, "APAP" if applied == "apap" else "APAP · 全局回退")
        else:
            error = self._derived_cache.get("apap_error")
            quad.cell(2, None, "LOCAL", empty=error or "正在计算 APAP 对照…")
            if not error and not self._is_busy() and not self._restoring:
                cfg = deepcopy(self.config)
                self._preview_task("apap", r, lambda emit, stop: apap_reference(r, cfg, emit, stop))
        stages = []
        if r.metrics.get("warp_mode_applied") == "layered_parallax":
            stages.append("双平面")
        if r.metrics.get("hdr_color_harmony"):
            stages.append("HDR")
        if r.metrics.get("clear_motion_aware"):
            stages.append("运动避障")
        if r.metrics.get("use_ai"):
            stages.append("AI 修缝" if not r.metrics.get("diffusion_skipped") else "修缝已评估")
        if r.metrics.get("outpainting"):
            stages.append("去黑边")
        if r.metrics.get("dynamic_clone"):
            stages.append("消除分身")
        quad.cell(3, r.final_image, " + ".join(stages) or "底图 · 尚未修缝 / 补边",
                  pixmap=pixmap(self.final_view) if r.has_processed_output else None)

    def _preview_task(self, key, owner, operation):
        def install(value):
            if self.result is owner:
                self._derived_cache[key] = value
                if key == "apap":
                    self._render_quad()
                else:
                    self._show_defect_overlay()
                self.status_label.setText("诊断视图已就绪 · 原始成片不变")
        def failed(message):
            self._derived_cache[key+"_error"] = "诊断计算未完成，详见日志"
            self._on_error(message)
        self._launch_task(operation, install, failed=failed)

    def _show_defect_overlay(self):
        r = self.result
        heat, seam = self.defect_preview.isChecked(), self.seam_preview.isChecked()
        if (heat or seam) and self.sender() in (self.defect_preview, self.seam_preview):
            self.quad_toggle.setChecked(False)
        overlay = getattr(r, "defect_overlay", None)
        if overlay is None:
            overlay = self._derived_cache.get("heat")
        line = getattr(r, "seam_mask", None)
        if heat and r is not None and overlay is None and not self._derived_cache.get("heat_error"):
            if not self._is_busy() and not self._restoring:
                router = deepcopy(self.config["auto_router"])
                self._preview_task("heat", r, lambda emit, stop: inspect_defects(r, router))
        preview = overlay if heat and r is not None else None
        if seam and line is not None:
            if preview is None:
                preview = self.initial_view._image
            preview = preview.copy()
            width = max(2, min(10, round(max(line.shape)/450)))
            edge = cv2.dilate(line, np.ones((width, width), np.uint8)) > 0
            preview[edge] = (49, 241, 251)
        idx = self.tabs.indexOf(self.defect_view)
        if preview is not None:
            self.defect_view.set_image(preview)
            caption = ("缺陷热力图 + 切缝" if heat and seam and line is not None else
                       "切缝线预览" if not heat else "缺陷热力图")
            if idx < 0:
                idx = self.tabs.addTab(self.defect_view, caption)
            self.tabs.setTabText(idx, caption)
            self.tabs.setCurrentWidget(self.defect_view)
        elif idx >= 0:
            self.tabs.removeTab(idx)
            self.defect_view.set_image(None)
            if r is not None:
                self.tabs.setCurrentWidget(self.final_view if r.has_processed_output else self.initial_view)
        if seam and r is not None and line is None:
            self.status_label.setText("此底图没有避障切缝，请使用最优避障融合。")

    def _launch_task(self, operation, success, *, events=None, failed=None):
        worker = StudioTask(operation, self)
        self.worker = worker
        worker.updated.connect(events or self._task_progress)
        worker.succeeded.connect(success)
        worker.failed.connect(failed or self._on_error)
        worker.finished.connect(self._worker_finished)
        self.progress_bar.setValue(0)
        self._set_busy(True)
        worker.start()

    def _task_progress(self, event):
        self._on_progress(*event)

    def _toggle_auto_pro(self, checked):
        self._set_busy(self._is_busy())
        if checked:
            self._start_auto_pro()
        else:
            self.status_label.setText("已返回手动模式 · 当前成片不变")

    def _start_auto_pro(self):
        if self._is_busy() or self.work_mode.currentData() != "pair":
            return
        a, b = self.image_a_path, self.image_b_path
        if not (a and b):
            self._on_error("请先拖入两张重叠照片或导入图片 A 和 B。")
            return
        output = self.output_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")

        def complete(result):
            self.last_output = output
            self._on_result(result)

        self.status_label.setText("Pro 正在诊断这两张照片 · 纯离线")
        self._task_error = False
        self.task_hint.setText("正在自动对齐并融合照片…")
        self._launch_task(lambda emit, stop: stitch_auto_pro_pair(a, b, output, emit, stop), complete)

    def _apply_clone_tool(self):
        from PySide6.QtWidgets import QFileDialog, QInputDialog
        from .image_io import read_image
        from .run_io import save_run

        if self.result is None or self._is_busy():
            return
        source = self.result
        path, _ = QFileDialog.getOpenFileName(self, "选择分身掩膜（白色删除，黑色保留）", "", "PNG (*.png)")
        if not path:
            return
        try:
            mask = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2GRAY)
            if mask.shape != source.final_image.shape[:2] or not np.any(mask) or not np.isin(mask, [0, 255]).all():
                raise ValueError("请选择与全景同尺寸、含白色目标的黑白二值 PNG。")
        except (OSError, ValueError, RuntimeError) as exc:
            self._on_error(str(exc))
            return
        self._sync_config()
        engines = ["fast_local", "local_sdxl", "cloud_gpt26"]
        engine, ok = QInputDialog.getItem(self, "消除多余分身", "消除引擎", engines,
                                           engines.index(self.config["dynamic_ghost"].get("engine", "fast_local")), False)
        if not ok:
            return
        grant = None
        if engine == "cloud_gpt26":
            from .engine_settings import snapshot
            prefs = snapshot()
            grant = prefs["base_url"], prefs["model"]
            if QMessageBox.question(self, "单次云端分身消除",
                    f"将发送目标所在的正方形裁窗至 {grant[0]}。\n模型：{grant[1]}，可能产生费用。是否继续？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        self.config["dynamic_ghost"]["engine"] = engine
        config = deepcopy(self.config)
        output = self.output_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        edited = self.mask_view.mask
        def run(emit, stop):
            result = confirmed_call(grant, lambda: self.pipeline.erase_clone(
                source, mask, cloud_confirmed=grant is not None, cancelled=stop, progress=lambda m, p: emit((m, p))))
            save_run(output, result, config)
            return result
        def complete(result):
            self.last_output = output
            self._on_result(result, edited_mask=edited)
            self.status_label.setText("分身消除完成 · 掩膜外改动 " +
                                      str(result.metrics["dynamic_clone"]["protected_changed_pixels"]) + " px")
        self._launch_task(run, complete)

    def _apply_border_tool(self):
        if self.result is None or self._is_busy() or self.outpaint_mode.currentData() == "off":
            return
        from .gui import cloud_available
        self._sync_config()
        current = self.result
        if current.metrics.get("sequence_count", 2) > 2 and current.metrics.get("sequence_crop_mode") != "full_support":
            self._on_error("此旧记录已裁剪；请点击「生成全景」恢复完整边界后再去黑边。")
            return
        config = deepcopy(self.config)
        grant = None
        if self.outpaint_mode.currentData() == "cloud_gpt26":
            if not cloud_available():
                self.status_label.setText("云端未就绪：缺少 API Key；未发送图片。")
                return
            from .engine_settings import snapshot
            prefs = snapshot()
            grant = prefs["base_url"], prefs["model"]
            confirm = QMessageBox.question(self, "单次云端去黑边",
                       f"将发送覆盖黑边的分块至 {grant[0]}。\n模型：{grant[1]}，可能产生费用。是否继续？",
                       QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if confirm != QMessageBox.Yes:
                self.status_label.setText("已取消云端去黑边，未发送图片。")
                return
            config["_cloud_confirmed"] = True
        output = self.output_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        pipeline = self.pipeline
        def complete(result):
            # The tool changes the delivered image, not the editor's pending brush strokes.
            mask = self.mask_view.mask
            self.last_output = output
            self._on_result(result, edited_mask=mask)
        self.status_label.setText("正在处理全景边界…")
        self._launch_task(lambda emit, stop: confirmed_call(grant, lambda: finish_borders(
            pipeline, current, config, output, emit, stop)), complete)

    def _start_batch(self):
        if self._is_busy():
            return
        from .batch_queue import run_batch_queue
        source, dest = self.batch_input.text().strip(), self.batch_output.text().strip()
        if not source or not dest:
            self._on_error("请分别选择输入和输出目录。")
            return
        settings = dict(recursive=self.batch_recursive.isChecked(), auto_route=self.batch_auto_route.isChecked(),
                        fast_outpaint=self.batch_fast_outpaint.isChecked())
        self.batch_table.setRowCount(0)
        self.batch_summary = None
        self.batch_report_button.setEnabled(False)
        self.batch_page.summary.setText("正在扫描场景…")
        self.status_label.setText("正在扫描场景…")
        def success(summary):
            self.batch_summary = summary
            ok = sum(row.status == "ok" for row in summary.rows)
            msg = f"处理结束 · 共 {len(summary.rows)} 个场景 / {ok} 个成功"
            self.batch_page.summary.setText(msg)
            self.status_label.setText(msg)
            self.batch_report_button.setEnabled(summary.report_path.is_file())
            self.progress_bar.setValue(100)
            self.log.appendPlainText(f"离线报告：{summary.report_path}")
        def failure(message):
            self.batch_page.summary.setText("队列未完成")
            self._on_error(message)
        self._launch_task(lambda emit, stop: run_batch_queue(source, dest, progress=emit, cancelled=stop, **settings),
                          success, events=self._batch_progress, failed=failure)

    def _batch_progress(self, event):
        labels = {"queued": "等待", "running": "处理中", "ok": "已完成", "failed": "失败", "skipped": "已跳过",
                  "cancelled": "已取消"}
        engines = {"pair_apap": "APAP · 双图", "multi_stitch": "多图全景"}
        row = event.index-1
        if row < 0:
            return
        t = self.batch_table
        if row >= t.rowCount():
            t.setRowCount(row+1)
        for col, text in enumerate((event.scene, str(event.count), engines.get(event.engine, "—"),
                                    labels.get(event.status, event.status), event.message)):
            item = t.item(row, col)
            if item is None:
                item = QTableWidgetItem()
                t.setItem(row, col, item)
            item.setText(text)
            item.setToolTip(text)
            if col == 3:
                color = {"ok": "#087352", "failed": "#b74243", "running": "#176ab0"}.get(event.status, "#647782")
                item.setForeground(QColor(color))
                item.setData(Qt.UserRole, event.status)
        self._on_progress(f"{event.scene} · {event.message}", int(event.overall_percent))
        self.batch_page.summary.setText(f"{event.index:02d} / {event.total:02d}   ·   {labels.get(event.status, event.status)}")
        if event.status not in ("queued", "running"):
            self.log.appendPlainText(f"[{labels.get(event.status, event.status)}] {event.scene} · {event.message}")

    def _open_batch_report(self):
        if self.batch_summary is not None and self.batch_summary.report_path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.batch_summary.report_path.resolve())))
