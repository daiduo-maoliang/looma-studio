"""Offline video-panorama workspace. Decode, selection, stitching and disk IO run off the UI thread."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QListView, QListWidget,
    QListWidgetItem, QProgressBar, QPushButton, QSpinBox, QVBoxLayout,
)

from .studio_widgets import StudioTask


class VideoPanoramaDialog(QDialog):
    def __init__(self, parent, view_type):
        super().__init__(parent)
        self.setWindowTitle("视频抽帧全景")
        self.setWindowModality(Qt.WindowModal)
        self.resize(990, 650)
        self.worker = self.result = self.last_output = self.video_path = None
        self.frame_count = 0
        self._closing = False
        self.output_root = parent.output_root
        self.config = deepcopy(parent.config)
        defaults = self.config["video_panorama"]
        layout = QVBoxLayout(self)
        inputs = QHBoxLayout()
        self.pick = QPushButton("导入摇拍视频…")
        self.pick.clicked.connect(self.choose_video)
        self.path_label = QLabel("请选择一段连续横扫视频（MP4 / AVI / MOV）")
        self.path_label.setWordWrap(True)
        inputs.addWidget(self.pick)
        inputs.addWidget(self.path_label, 1)
        layout.addLayout(inputs)

        options = QHBoxLayout()
        options.addWidget(QLabel("目标重叠率"))
        self.overlap = QSpinBox()
        self.overlap.setRange(35, 80)
        self.overlap.setSuffix("%")
        self.overlap.setValue(round(100 * defaults["target_overlap"]))
        self.overlap.setAccessibleName("目标重叠率")
        self.reject_blur = QCheckBox("剔除运动模糊帧")
        self.remove_borders = QCheckBox("本地极速去黑边")
        self.hdr_color_harmony = QCheckBox("HDR 曝光与色温融合")
        self.hdr_color_harmony.setObjectName("videoHdrColorHarmony")
        self.hdr_color_harmony.setToolTip("对所有关键帧统一曝光与色温，并在重叠区选择保留细节的曝光。")
        self.hdr_color_harmony.setChecked(self.config["hdr_color_harmony"])
        self.reject_blur.setChecked(defaults["reject_blur"])
        # This offline workspace never opts into a cloud/model border editor.
        self.remove_borders.setChecked(defaults["outpaint_mode"] == "fast_local")
        for widget in (self.overlap, self.reject_blur, self.remove_borders, self.hdr_color_harmony):
            options.addWidget(widget)
        options.addStretch()
        self.start_button = QPushButton("生成全景")
        self.start_button.clicked.connect(self.start)
        self.start_button.setEnabled(False)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        options.addWidget(self.start_button)
        options.addWidget(self.cancel_button)
        layout.addLayout(options)

        layout.addWidget(QLabel("精选关键帧  /  原视频帧号（从 0 起）"))
        self.strip = QListWidget()
        self.strip.setViewMode(QListView.IconMode)
        self.strip.setFlow(QListView.LeftToRight)
        self.strip.setMovement(QListView.Static)
        self.strip.setWrapping(False)
        self.strip.setIconSize(QSize(132, 74))
        self.strip.setFixedHeight(116)
        layout.addWidget(self.strip)
        self.panorama_view = view_type()
        layout.addWidget(self.panorama_view, 1)
        self.status = QLabel("就绪 · 输出原始分辨率 PNG、关键帧条带及诊断曲线")
        self.status.setWordWrap(True)
        footer = QHBoxLayout()
        footer.addWidget(self.status, 1)
        self.open_output = QPushButton("打开结果目录")
        self.open_output.setEnabled(False)
        self.open_output.clicked.connect(self._open_output)
        footer.addWidget(self.open_output)
        layout.addLayout(footer)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)

    def choose_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "导入手机摇拍视频", "", "视频 (*.mp4 *.avi *.mov *.MP4 *.AVI *.MOV);;所有文件 (*)"
        )
        if path:
            self.set_video(path)

    def _clear_preview(self):
        self.result = self.last_output = None
        self.open_output.setEnabled(False)
        self.frame_count = 0
        self.strip.clear()
        self.panorama_view.set_image(None)
        self.progress.setValue(0)

    def set_video(self, path):
        if self.worker is None:
            self.video_path = Path(path)
            self.path_label.setText(str(self.video_path))
            self._clear_preview()
            self.start_button.setEnabled(True)
            self.status.setText("就绪 · 点击「生成全景」开始抽帧")

    def _set_busy(self, busy):
        for widget in (self.pick, self.overlap, self.reject_blur, self.remove_borders,
                       self.hdr_color_harmony, self.start_button):
            widget.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)

    def start(self):
        if self.worker is not None or self.video_path is None:
            return
        self._clear_preview()
        source = self.video_path
        output = self.output_root / ("video-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        options = dict(target_overlap=self.overlap.value() / 100, reject_blur=self.reject_blur.isChecked(),
                       outpaint_mode="fast_local" if self.remove_borders.isChecked() else "off",
                       config={**self.config, "hdr_color_harmony": self.hdr_color_harmony.isChecked()})

        def operation(notify, cancelled):
            from .video_panorama import stitch_video_panorama

            def preview(index, frame):
                h, w = frame.shape[:2]
                scale = min(132/w, 74/h, 1.)
                thumb = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))),
                                   interpolation=cv2.INTER_AREA)
                notify(("frame", index, thumb))

            result = stitch_video_panorama(
                source, output, **options, cancelled=cancelled, on_keyframe=preview,
                progress=lambda msg, percent: notify(("progress", msg, percent)),
            )
            return output, result

        self._set_busy(True)
        self.status.setText("正在读取视频…")
        self.worker = StudioTask(operation, self)
        self.worker.updated.connect(self._updated)
        self.worker.succeeded.connect(self._succeeded)
        self.worker.failed.connect(self.status.setText)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _updated(self, update):
        kind, first, second = update
        if kind == "frame":
            h, w = second.shape[:2]
            img = QImage(second.data, w, h, second.strides[0], QImage.Format_BGR888)
            self.strip.addItem(QListWidgetItem(QIcon(QPixmap.fromImage(img)), f"#{first}"))
            self.frame_count += 1
        else:
            self.status.setText(first)
            self.progress.setValue(second)

    def _succeeded(self, payload):
        self.last_output, self.result = payload
        self.panorama_view.set_source_photo(self.result.final_image)
        self.status.setText(f"完成 · {self.frame_count} 张关键帧 · 原尺寸全景：{self.last_output / 'panorama.png'}")
        self.open_output.setEnabled(True)
        self.progress.setValue(100)

    def _open_output(self):
        if self.last_output is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_output.resolve())))

    def _finished(self):
        self.worker.wait()
        self.worker.deleteLater()
        self.worker = None
        self._set_busy(False)
        if self._closing:
            self._closing = False
            self.reject()

    def _cancel(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.status.setText("正在取消…")

    def reject(self):
        if self.worker is not None:
            self._closing = True
            self._cancel()
        else:
            super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)
