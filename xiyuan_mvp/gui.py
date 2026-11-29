from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import cv2
import numpy as np
import yaml

from . import __version__
from .config import load_config, validate_config
from .image_io import read_image, write_image
from .multi_input import sequence_preview, validate_sources
from .pipeline import StitchPipeline
from . import desktop_workspace as ui
from .desktop_services import WebStudioLauncher
from .desktop_theme import STYLE
from .studio_actions import StudioActions, new_history
from .studio_widgets import BatchPage, QuadCompare, confirmed_call, describe_auto_pro
from .run_io import load_run, save_failure, save_run
from .seam_mask import generate_seam_mask, repair_mask_from_line

_SPHERE_FILTER = "Photo Sphere GPano JPEG — 仅限已投影的完整 2:1 等距柱状全景 (*.jpg *.jpeg)"

try:
    from PySide6.QtCore import Qt, QThread, Signal, QRectF, QPointF, QSize, QStandardPaths
    from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPen, QPixmap, QKeySequence, QFont, QFontDatabase, QIcon
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
        QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
        QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
        QScrollArea, QSpinBox, QSplitter, QTabWidget, QToolBar, QVBoxLayout, QWidget,
        QListWidget, QListWidgetItem, QFrame, QStackedWidget, QMenu,
    )
except ImportError as exc:
    raise SystemExit('缺少 PySide6，请先安装 .[gui] 可选依赖。') from exc


def _to_qimage(image_bgr):
    bgr = np.ascontiguousarray(image_bgr)
    h, w = bgr.shape[:2]
    return QImage(bgr.data, w, h, bgr.strides[0], QImage.Format_BGR888).copy()


def cloud_available():
    """Local-only credential preflight; never copy credentials into UI/config/logs."""
    from .engine_settings import cloud_available as available
    return available()


class ImageView(QGraphicsView):
    mask_changed = Signal()
    edit_finished = Signal()
    navigation_changed = Signal()
    # A one-byte mask can be rendered with a translucent red indexed palette.
    _overlay_colors = [((i * 122 // 255) << 24) | 0xF54B00 for i in range(256)]

    def __init__(self, editable=False):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#121c1e"))
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setAlignment(Qt.AlignCenter)
        self.setViewportMargins(10, 10, 10, 10)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setMinimumSize(240, 200)
        self._image = None
        self._mask = None
        self._editable = editable
        self._erase = False
        self._brush_size = 48
        self._drawing = False
        self._last_point = None
        self._pan = None
        self._history = []
        self._image_item = None
        self._mask_item = None
        self._auto_fit = True
        self._fit_scale = 1.
        self.external_history = False

    @property
    def mask(self):
        return None if self._mask is None else self._mask.copy()

    def set_image(self, image, mask=None, *, shared_pixmap=None):
        self.scene().clear()
        # Native output is immutable here. Only the editable mask needs a private copy.
        self._image = image
        self._mask = None if mask is None else mask.copy()
        self._history = []
        self._image_item = None
        self._mask_item = None
        if image is not None:
            pixmap = shared_pixmap if shared_pixmap is not None else QPixmap.fromImage(_to_qimage(image))
            self._image_item = self.scene().addPixmap(pixmap)
            self.scene().setSceneRect(0, 0, image.shape[1], image.shape[0])
            if self._editable and self._mask is None:
                self._mask = np.zeros(image.shape[:2], np.uint8)
            self._mask_item = self.scene().addPixmap(QPixmap())
            self._mask_item.setZValue(1)
            self._update_overlay()
        self.fit_image()

    def fit_image(self):
        if self._image is not None:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
            self._fit_scale = self.transform().m11()
        self._auto_fit = True

    def set_source_photo(self, image):
        """Source tabs aren't editors: keep native export, but not another 80 MP Qt pixmap."""
        h, w = image.shape[:2]
        scale = min(1., 1920 / max(w, h))
        preview = (cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
                   if scale < 1 else image)
        self.set_image(preview)
        self._image = image

    def _update_overlay(self):
        if self._mask_item is not None and self._mask is not None:
            h, w = self._mask.shape
            qim = QImage(self._mask.data, w, h, self._mask.strides[0], QImage.Format_Indexed8)
            qim.setColorTable(self._overlay_colors)
            self._mask_item.setPixmap(QPixmap.fromImage(qim))

    def set_brush(self, size, erase):
        self._brush_size = size
        self._erase = erase

    def _remember(self):
        if self._mask is not None and not self.external_history:
            self._history.append(self._mask.copy())
            # Fifteen full masks on an 8–12 MP panorama would dwarf the undo budget.
            capacity = min(15, max(1, (32 << 20) // self._mask.nbytes))
            self._history = self._history[-capacity:]

    def clear_mask(self):
        if self._mask is not None:
            self._remember()
            self._mask.fill(0)
            self._update_overlay()
            self.mask_changed.emit()
            self.edit_finished.emit()

    def undo_mask(self):
        if self._history:
            self._mask = self._history.pop()
            self._update_overlay()
            self.mask_changed.emit()

    def _paint_at(self, point):
        if not self._editable or self._mask is None:
            return
        p = self.mapToScene(point)
        current = (int(p.x()), int(p.y()))
        if not (0 <= current[0] < self._mask.shape[1] and 0 <= current[1] < self._mask.shape[0]):
            self._last_point = None
            return
        color = 0 if self._erase else 255
        if self._last_point is not None:
            cv2.line(self._mask, self._last_point, current, color, self._brush_size)
        cv2.circle(self._mask, current, max(1, self._brush_size//2), color, -1)
        self._last_point = current
        self._update_overlay()
        self.mask_changed.emit()

    def wheelEvent(self, event):
        if self._image is not None:
            factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
            if 0.02 < self.transform().m11() * factor < 30:
                self.scale(factor, factor)
                self._auto_fit = False
                self.navigation_changed.emit()
        event.accept()

    def mousePressEvent(self, event):
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._pan = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
        elif event.button() == Qt.LeftButton and self._editable:
            self._remember()
            self._drawing = True
            self._last_point = None
            self._paint_at(event.position().toPoint())
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        point = event.position().toPoint()
        if self._pan is not None:
            delta = point-self._pan
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-delta.y())
            self._pan = point
            self._auto_fit = False
            self.navigation_changed.emit()
        elif self._drawing:
            self._paint_at(point)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drawing:
            self.edit_finished.emit()
        self._drawing = False
        self._pan = None
        self._last_point = None
        self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.fit_image()
        self.navigation_changed.emit()
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit_image()


class ComparisonView(ImageView):
    """Draw both native-resolution pixmaps on one scene transform; dragging never recomposes arrays."""
    def __init__(self):
        super().__init__()
        self.split_ratio = .5
        self._left = None
        self._dragging = False
        self.setFocusPolicy(Qt.StrongFocus)

    def set_image(self, image, mask=None):
        self.set_comparison(None)
        super().set_image(image, mask)

    def set_comparison(self, baseline, *, shared_pixmap=None):
        if baseline is not None and (self._image is None or baseline.shape != self._image.shape):
            raise ValueError("对比图必须与当前画布尺寸一致。")
        if baseline is None:
            self._left = None
        else:
            self._left = shared_pixmap if shared_pixmap is not None else QPixmap.fromImage(_to_qimage(baseline))
        self._dragging = False
        self.viewport().setCursor(Qt.SplitHCursor if self._left is not None else Qt.ArrowCursor)
        self.viewport().update()

    def set_split_ratio(self, ratio):
        self.split_ratio = max(0., min(1., float(ratio)))
        self.viewport().update()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self._left is None:
            return
        w, h = self._left.width(), self._left.height()
        x = self.split_ratio * w
        painter.save()
        # Clipping draws from the cached pixmap, without allocating a 4K crop on every move.
        painter.setClipRect(QRectF(0, 0, x, h), Qt.IntersectClip)
        painter.drawPixmap(0, 0, self._left)
        painter.restore()
        painter.save()
        pen = QPen(QColor("#cae8d2"), 2)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawLine(QPointF(x, 0), QPointF(x, h))
        r = 12 / self.transform().m11()
        y = np.clip(self.mapToScene(self.viewport().rect().center()).y(), 0., h)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QColor("#26473e"))
        painter.drawEllipse(QPointF(x, y), r, r)
        for side in (-1, 1):
            a, b = x + side*r*.6, x + side*r*.25
            painter.drawLine(QPointF(b, y-r*.32), QPointF(a, y))
            painter.drawLine(QPointF(a, y), QPointF(b, y+r*.32))
        painter.restore()

    def _move_split(self, event):
        self.set_split_ratio(self.mapToScene(event.position().toPoint()).x() / self._left.width())
        event.accept()

    def mousePressEvent(self, event):
        if self._left is not None and event.button() == Qt.LeftButton:
            self._dragging = True
            self._move_split(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._move_split(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == Qt.LeftButton:
            self._move_split(event)
            self._dragging = False
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if self._left is not None and event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.set_split_ratio(self.split_ratio + (.02 if event.key() == Qt.Key_Right else -.02))
            event.accept()
        else:
            super().keyPressEvent(event)


class PipelineWorker(QThread):
    progress = Signal(str, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, pipeline, image_a, image_b, use_ai, custom_mask, prepared=None, output=None, sequence=None,
                 cloud_confirmed=False, provider_grant=None):
        super().__init__()
        self.pipeline, self.image_a, self.image_b = pipeline, image_a, image_b
        self.use_ai, self.custom_mask, self.prepared = use_ai, custom_mask, prepared
        self.output = output
        self.sequence = sequence
        self.cloud_confirmed = cloud_confirmed
        self.provider_grant = provider_grant
        self.config_snapshot = deepcopy(pipeline.config)

    def run(self):
        try:
            if self.sequence and len(self.sequence) > 2 and self.prepared is None:
                result = confirmed_call(self.provider_grant, lambda: self.pipeline.run_many(
                    self.sequence, use_ai=self.use_ai, custom_mask=self.custom_mask, keep_borders=True,
                    cancelled=self.isInterruptionRequested, progress=self.progress.emit,
                    cloud_confirmed=self.cloud_confirmed,
                ))
            else:
                result = confirmed_call(self.provider_grant, lambda: self.pipeline.run(
                    self.image_a, self.image_b, use_ai=self.use_ai, custom_mask=self.custom_mask,
                    prepared=self.prepared, cancelled=self.isInterruptionRequested,
                    cloud_confirmed=self.cloud_confirmed,
                    progress=lambda message, value: self.progress.emit(message, value),
                ))
            if self.output:
                save_run(self.output, result, self.config_snapshot)
            self.succeeded.emit(result)
        except Exception as exc:
            if self.output:
                try:
                    save_failure(self.output, exc, self.config_snapshot)
                except OSError:
                    pass
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(StudioActions, QMainWindow):
    def __init__(self, output_root=None):
        app = QApplication.instance()
        if app is not None and not app.property("looma_fonts_configured"):
            fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
            for name in ("msyh.ttc", "msyhbd.ttc", "georgia.ttf", "consola.ttf", "consolab.ttf"):
                if (fonts / name).is_file():
                    QFontDatabase.addApplicationFont(str(fonts / name))
            app.setFont(QFont("Microsoft YaHei", 9))
            app.setProperty("looma_fonts_configured", True)
        super().__init__()
        self.setWindowTitle(f"Looma Studio v{__version__} — 织幕全景工作室")
        self.setAcceptDrops(True)
        available = self.screen().availableGeometry().size()
        self.resize(QSize(1280, 800).boundedTo(available - QSize(18, 52)))
        self.setWindowIcon(ui.icon("brand"))
        self.config = load_config()
        # Flagship presets apply to *new desktop sessions*, never to historical CLI runs/configs.
        self.config['clear_fusion'].update(enabled=True, mode='optimal_multiband')
        self.config['registration']['cross_check'] = True
        self.config['inpainting'].update(engine='diffusion', controlnet='tile', use_lcm=True, steps=8, strength=1.,
                                        guidance_scale=1., patch_layout='native_tiled', local_files_only=True)
        self.config['blend']['ai_boundary_guard'] = True
        if getattr(sys,'frozen',False) and (Path(sys._MEIPASS)/'model_cache').is_dir():
            self.config['inpainting']['engine']='neural_alignment'
            if (Path(sys._MEIPASS)/'model_cache/hub/checkpoints/loftr_outdoor.ckpt').is_file():
                self.config['registration'].update(method='loftr',loftr_device='cpu')
        self.pipeline = StitchPipeline(self.config)
        self.image_a_path = None
        self.image_b_path = None
        self.result = None
        self.worker = None
        self.video_dialog = None
        self.demo_dialog = self.settings_dialog = None
        self._prefs = {}
        if output_root is None and getattr(sys, "frozen", False):
            output_root = Path(QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation)) / "Looma Studio" / "runs"
        self.output_root = Path(output_root or "outputs/gui")
        self._task_error = False
        self._demo_dir = None
        self.web_launcher = WebStudioLauncher(self)
        self.web_launcher.opened.connect(lambda url: self.footer_note.setText("网页工作台已在浏览器打开 · 保持桌面程序运行"))
        self.web_launcher.failed.connect(self._web_error)
        self.last_output = None
        self._closing = False
        self.history = new_history()
        self._restoring = False
        self._editor_mode = "pair"
        self._photo_or_batch_workspace = "pair"
        self._documents = {}
        self._derived_cache = {}
        self.batch_summary = None
        self._build_ui()
        self._refresh_preferences()
        self._load_controls()
        self._change_mode()
        self._commit(reset=True)

    def _about(self):
        QMessageBox.about(self, self.windowTitle(),
                          f"<b>{self.windowTitle()}</b><p>织幕全景图像拼接软件 V3.0</p>"
                          "<p>Geometry-First + Surgical AI</p>")

    def _build_ui(self):
        file_menu = QMenu("更多文件操作", self)
        file_menu.setObjectName("mainToolbar")
        self.file_actions = []
        for label, handler in (
            ("导入图片 A", lambda: self._choose_image("a")),
            ("导入图片 B", lambda: self._choose_image("b")),
            ("导入多图序列", self._choose_sequence),
            ("打开运行记录", self._open_run), ("导入配置", self._import_config),
            ("导出配置", self._export_config),
            ("视频抽帧全景", lambda: self.open_video_panorama()),
        ):
            action = QAction(label, self)
            action.triggered.connect(handler)
            file_menu.addAction(action)
            self.file_actions.append(action)
        file_menu.addSeparator()
        about = file_menu.addAction("关于织幕")
        about.triggered.connect(self._about)
        root = QWidget()
        root.setObjectName("appRoot")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 10, 16, 6)
        layout.setSpacing(10)
        # The historical combo remains the authoritative mode selector, including
        # its stable data/index order. The segmented buttons drive its signals.
        self.work_mode = QComboBox(root)
        self.work_mode.setObjectName("workspaceSelector")
        self.work_mode.setAccessibleName("工作模式")
        for title, key in (("双图拼接", "pair"), ("多图全景", "multi"), ("批量处理", "batch"), ("视频变全景", "video")):
            self.work_mode.addItem(title, key)
        self.work_mode.hide()
        ui.header(self, layout, file_menu)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        panel, controls = ui.sidebar(self)
        self.path_label = ui.label("未选择照片", "pathSummary")
        self.path_label.setWordWrap(True)
        controls.addWidget(self.path_label)
        trail = QHBoxLayout()
        self.undo_button, self.redo_button = QPushButton("撤销  Ctrl+Z"), QPushButton("重做  Ctrl+Y")
        for button, key, redo in ((self.undo_button, "Ctrl+Z", False), (self.redo_button, "Ctrl+Y", True)):
            action = QAction(button.text(), self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda checked=False, forward=redo: self._travel(forward))
            self.addAction(action)
            button.clicked.connect(lambda checked=False, forward=redo: self._travel(forward))
            trail.addWidget(button)
        controls.addLayout(trail)
        self.sequence_group = QGroupBox("多图序列 · 自动配对，无需排序")
        sequence_layout=QVBoxLayout(self.sequence_group)
        self.sequence_list=QListWidget()
        self.sequence_list.setMaximumHeight(105)
        sequence_layout.addWidget(self.sequence_list)
        self.multi_projection = QComboBox()
        for label, value in (("自动选择全景投影（推荐）", "auto"), ("中心帧平面投影", "planar"),
                             ("柱面投影（宽视野）", "cylindrical")):
            self.multi_projection.addItem(label, value)
        self.multi_projection.setAccessibleName("多图全景投影")
        self.multi_projection.currentIndexChanged.connect(self._warp_changed)
        controls.addWidget(self.multi_projection)
        self.straighten = QCheckBox("宽幅全景波浪拉直")
        self.straighten.toggled.connect(self._warp_changed)
        controls.addWidget(self.straighten)
        self.sequence_group.hide()
        panel.layout().insertWidget(2, self.sequence_group)
        fusion_heading = QLabel("01  ·  输入与融合")
        fusion_heading.setObjectName("sectionHeading")
        controls.addWidget(fusion_heading)
        self.geometry_group = QGroupBox("双图几何与运动避障")
        geometry = QVBoxLayout(self.geometry_group)
        controls.addWidget(self.geometry_group)
        self.fusion_mode = QComboBox()
        for label, value in (("最优避障切缝 + 多频段融合 (推荐)", "optimal_multiband"),
                             ("经典清晰融合 (0.5.1)", "adaptive_detail"), ("传统羽化", "feather"),
                             ("传统泊松", "poisson")):
            self.fusion_mode.addItem(label, value)
        self.fusion_mode.setAccessibleName("融合模式")
        self.fusion_mode.setToolTip("选择配准后使用的融合底图。切换后需重新配准。")
        self.warp_mode = QComboBox()
        self.warp_mode.addItem("全局单应性 (Homography)", "homography")
        self.warp_mode.addItem("APAP 局部网格自适应 (大视差推荐)", "apap")
        self.warp_mode.addItem("双平面分层对齐（近景 + 远景）", "layered_parallax")
        self.warp_mode.setAccessibleName("配准变形模式")
        self.warp_mode.setObjectName("pairWarpMode")
        self.warp_mode.setToolTip("APAP 或双平面模式在有可靠局部证据时校正视差，否则使用全局单应性。")
        self.warp_mode.currentIndexChanged.connect(self._warp_changed)
        geometry.addWidget(self.warp_mode)
        self.auto_lens_undistort = QCheckBox("自动广角矫正")
        self.extreme_matching = QCheckBox("极端夜景 / 大视角匹配")
        for option, key, hint in (
            (self.auto_lens_undistort, "auto_lens_undistort", "依据重叠区域估计径向畸变，证据不足时保留原图。"),
            (self.extreme_matching, "extreme_matching", "为弱光、重雾或倾斜视角启用渐进式匹配。"),
        ):
            option.setObjectName(key)
            option.setToolTip(hint)
            option.toggled.connect(self._warp_changed)
            geometry.addWidget(option)
        self.motion_aware = QCheckBox("运动感知避障切缝")
        self.motion_aware.setObjectName("pairMotionAwareSeam")
        self.motion_aware.setToolTip("使切缝绕开移动人物，不自动删除任何人。")
        self.motion_aware.toggled.connect(self._warp_changed)
        geometry.addWidget(self.motion_aware)
        color_group = QGroupBox("曝光与融合")
        color = QVBoxLayout(color_group)
        controls.addWidget(color_group)
        color.addWidget(self.fusion_mode)
        self.hdr_color_harmony = QCheckBox("大光比色彩与曝光融合（HDR）")
        self.hdr_color_harmony.setObjectName("photoHdrColorHarmony")
        self.hdr_color_harmony.setToolTip("由重叠区校正曝光与白平衡，配合多频段融合。视频工作区可独立调整。")
        self.hdr_color_harmony.toggled.connect(self._fusion_changed)
        color.addWidget(self.hdr_color_harmony)
        retouch_group = QGroupBox("成片修整")
        retouch = QVBoxLayout(retouch_group)
        controls.addWidget(retouch_group)
        self.clone_button = QPushButton("消除分身 · 选择目标掩膜…")
        self.clone_button.setObjectName("eraseMaskedClone")
        self.clone_button.setToolTip("导入全景同尺寸黑白 PNG：仅白色可编辑，黑色逐像素保留。")
        self.clone_button.clicked.connect(self._apply_clone_tool)
        retouch.addWidget(self.clone_button)
        self.outpaint_mode = QComboBox()
        self.outpaint_mode.setAccessibleName("一键去黑边（Outpainting）")
        for label, mode in (("关闭", "off"), ("极速本地", "fast_local"),
                            ("本地 SDXL", "local_sdxl"), ("云端 GPT-2.6", "cloud_gpt26"),
                            ("本地 SDXL v2 渐进环状", "local_sdxl_v2")):
            self.outpaint_mode.addItem("一键去黑边 · " + label, mode)
        self.outpaint_mode.setToolTip("生成全景时保留完整视野，只补黑边；云端会在发送前询问。")

        border_row = QHBoxLayout()
        border_row.addWidget(self.outpaint_mode, 1)
        self.outpaint_button = QPushButton("应用去黑边")
        self.outpaint_button.setToolTip("在当前成片上应用补边，保留 AI 修缝和可编辑蒙版；可撤销。")
        self.outpaint_button.clicked.connect(self._apply_border_tool)
        border_row.addWidget(self.outpaint_button)
        retouch.addLayout(border_row)
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.run_button = QPushButton("开始配准")
        self.run_button.setObjectName("primaryAction")
        self.run_button.setToolTip("读取两张图片，自动配准并生成融合底图")
        self.ai_button = QPushButton("运行修复")
        self.ai_button.setObjectName("accentAction")
        self.ai_button.setToolTip("使用当前接缝区域和修复设置生成结果")
        action_row.addWidget(self.run_button)
        action_row.addWidget(self.ai_button)
        controls.addLayout(action_row)
        self.run_button.clicked.connect(lambda: self._start(False))
        self.ai_button.clicked.connect(lambda: self._start(True))
        settings_heading = QLabel("02  ·  修复方式与参数")
        settings_heading.setObjectName("sectionHeading")
        controls.addWidget(settings_heading)
        self.settings_group = QGroupBox("修复参数")
        form = QFormLayout(self.settings_group)
        self.settings_form = form
        self.mode = QComboBox()
        self.repair_engine = QComboBox()
        self.auto_router = QCheckBox("全自动智能路由（推荐）")
        self.auto_router.setToolTip("在避障切缝上定位缺陷；无缺陷跳过，有缺陷才修补。")
        self.router_policy = QComboBox()
        self.router_policy.addItem("端云分级（云端需单次确认）", "hybrid_auto")
        self.router_policy.addItem("纯离线 · SDXL", "local_only")
        self.repair_engine.addItem('本地轻量扩散 (SD1.5 + ControlNet + LCM 8步 · 离线 4GB 显存)', 'diffusion')
        self.repair_engine.addItem('本地高精扩散 (SDXL Inpainting 1024px · 8GB Offload)', 'sdxl_inpaint')
        self.repair_engine.addItem('云端高精语义重绘 (GPT-Image-2.6 · 1:1 裁窗 + 色度锚定 + 像素锁)', 'cloud')
        self.repair_engine.addItem('轻量结构光流修复 (RAFT)','neural_alignment')
        self.repair_engine.addItem('结构＋生成（GPU，两图）','hybrid')
        self.repair_engine.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.repair_engine.setMinimumContentsLength(9)
        self.repair_engine.view().setMinimumWidth(445)
        self.engine_hint = QLabel()
        self.engine_hint.setWordWrap(True)
        self.engine_hint.setObjectName("helpCard")
        self.hybrid_policy = QComboBox()
        self.hybrid_policy.addItem('始终生成（对照）', 'always')
        self.hybrid_policy.addItem('仅结构有收益时生成（推荐）', 'on_structural_gain')
        self.hybrid_policy.setToolTip('门控策略会跳过没有确认结构收益、或残差已经很低的扩散生成，减少不必要的纹理改动。')
        self.hybrid_min_residual = QDoubleSpinBox()
        self.hybrid_min_residual.setRange(0, 128)
        self.hybrid_min_residual.setDecimals(2)
        self.hybrid_min_residual.setSingleStep(.5)
        self.protect_detail=QCheckBox('保护清晰细节')
        self.protect_detail.setToolTip('根据两图清晰度共同校正错位；已有可靠清晰纹理或无法确认改善时保留底图。关闭后可对照旧版 RAFT 修复。')
        for label, n in (("LCM 快速（8 步）", 8), ("质量（20 步）", 20), ("预览（10 步）", 10), ("自定义", None)):
            self.mode.addItem(label, n)
        self.steps = QSpinBox()
        self.steps.setRange(2, 150)
        self.mode.currentIndexChanged.connect(self._set_step_preset)
        self.steps.valueChanged.connect(self._refresh_step_label)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        self.strength = QDoubleSpinBox()
        self.strength.setRange(0.1, 1.0)
        self.strength.setSingleStep(0.05)
        self.strength.setToolTip("实际去噪步数 = 向下取整（设置步数 × 重绘强度）。旗舰预设 8 × 1.0 = 8 步；调低可保留更多底图。")
        self.seam_width = QSpinBox()
        self.seam_width.setRange(3, 512)
        self.patch_size = QComboBox()
        self.patch_size.addItems(["512", "768", "256"])
        self.patch_layout = QComboBox()
        self.patch_layout.addItem("单个 512 Patch（当前）", "single")
        self.patch_layout.addItem("原尺寸重叠分块（实验）", "native_tiled")
        self.prompt = QPlainTextEdit()
        self.prompt.setMaximumHeight(76)
        self.model_path = QLineEdit()
        self.model_path.setPlaceholderText("本地模型目录或模型标识")
        self.sdxl_model_path = QLineEdit()
        self.sdxl_model_path.setPlaceholderText("已缓存的 SDXL 标识或本地 Diffusers 模型目录")
        self.sdxl_use_lcm = QCheckBox("SDXL LCM-LoRA · 8 步")
        self.sdxl_use_lcm.setToolTip("关闭：25 步 / CFG 7.5；开启：8 步 / CFG 1.8，需要本地 LCM 权重。")
        self.allow_cpu = QCheckBox("允许较慢的 CPU 推理")
        self.registration_method = QComboBox()
        self.registration_method.addItems(["sift", "loftr", "auto"])
        self.controlnet = QComboBox()
        self.controlnet.addItems(["none", "canny", "tile"])
        self.controlnet.currentTextChanged.connect(self._update_controlnet_mask_control)
        self.controlnet_mask_mode = QComboBox()
        self.controlnet_mask_mode.addItem("原始边缘", "none")
        self.controlnet_mask_mode.addItem("抑制接缝内边缘", "context_edges")
        self.controlnet_mask_mode.addItem("渐弱接缝边缘", "faded_edges")
        self.use_lcm = QCheckBox("LCM 快速预览（8 步）")
        self.refinement = QCheckBox("实验性颜色 / 局部几何校正（需重新配准）")
        self.cross_check = QCheckBox("独立核验配准偏移（推荐）")
        self.cross_check.setToolTip("LoFTR 对照 SIFT；SIFT 对照快速 ORB。只在真实重叠区域测量偏移。")
        self.fusion_mode.currentIndexChanged.connect(self._fusion_changed)
        self.ai_opacity = QDoubleSpinBox()
        self.ai_opacity.setRange(0, 1)
        self.ai_opacity.setSingleStep(0.1)
        self.ai_boundary_guard = QCheckBox("接缝边界保护（实验）")
        self.ai_boundary_guard.setToolTip("检测生成结果是否让接缝边界变硬；发现退化时自动降低 AI 混合比例。")
        self.use_lcm.toggled.connect(lambda value: self.steps.setValue(8 if value else 20))
        self.allow_cpu.setToolTip("无 NVIDIA GPU 时建议导出 GPU 任务，使用免费笔记本运行。")
        for label, widget in (("配准算法",self.registration_method),("结构约束",self.controlnet),
                              ("Canny 接缝保护",self.controlnet_mask_mode),
                              ("模式", self.mode), ("步数", self.steps), ("随机种子", self.seed),
                              ("重绘强度", self.strength), ("接缝宽度", self.seam_width),
                              ("Patch 尺寸", self.patch_size), ("生成取样", self.patch_layout), ("提示词", self.prompt),
                              ("模型位置", self.model_path)):
            form.addRow(label, widget)
        form.addRow(self.allow_cpu)
        form.addRow("SDXL 模型位置", self.sdxl_model_path)
        form.addRow(self.sdxl_use_lcm)
        form.insertRow(0,'修复方式',self.repair_engine)
        form.insertRow(1,self.engine_hint)
        form.insertRow(2,'结构修复',self.protect_detail)
        form.insertRow(3,'结构＋生成策略',self.hybrid_policy)
        form.insertRow(4,'生成最低残差',self.hybrid_min_residual)
        form.addRow(self.cross_check)
        form.addRow(self.use_lcm)
        form.addRow(self.refinement)
        form.addRow("AI 混合比例", self.ai_opacity)
        form.addRow(self.ai_boundary_guard)
        form.insertRow(0, self.auto_router)
        form.insertRow(1, "智能路由策略", self.router_policy)
        self.auto_router.toggled.connect(self._auto_router_changed)
        self.outpaint_mode.currentIndexChanged.connect(self._update_engine_controls)
        self.outpaint_mode.currentIndexChanged.connect(self._border_controls_changed)
        self.repair_engine.currentIndexChanged.connect(self._engine_changed)
        self.hybrid_policy.currentIndexChanged.connect(self._hybrid_policy_changed)
        controls.addWidget(self.settings_group)
        mask_heading = QLabel("03  ·  接缝编辑")
        mask_heading.setObjectName("sectionHeading")
        controls.addWidget(mask_heading)
        self.mask_group = QGroupBox("接缝画笔")
        mask_layout = QVBoxLayout(self.mask_group)
        mask_layout.setSpacing(8)
        self.brush_size = QSpinBox()
        self.brush_size.setRange(2, 300)
        self.brush_size.setValue(48)
        self.brush_size.setPrefix("画笔像素  ")
        self.brush_size.valueChanged.connect(lambda v: self.mask_view.set_brush(v, self.mask_view._erase))
        mask_layout.addWidget(self.brush_size)
        row = QHBoxLayout()
        self.paint_button, self.erase_button = QPushButton("画笔"), QPushButton("橡皮")
        for button in (self.paint_button, self.erase_button):
            button.setCheckable(True)
            button.setAutoExclusive(True)
        self.paint_button.setChecked(True)
        self.paint_button.clicked.connect(lambda: self._set_brush_mode(False))
        self.erase_button.clicked.connect(lambda: self._set_brush_mode(True))
        row.addWidget(self.paint_button)
        row.addWidget(self.erase_button)
        mask_layout.addLayout(row)
        row = QHBoxLayout()
        self.clear_button = QPushButton("清空")
        self.reset_mask_button = QPushButton("自动区域")
        self.clear_button.clicked.connect(lambda: self.mask_view.clear_mask())
        self.reset_mask_button.clicked.connect(self._reset_mask)
        for widget in (self.clear_button, self.reset_mask_button):
            row.addWidget(widget)
        mask_layout.addLayout(row)
        controls.addWidget(self.mask_group)
        export_heading = QLabel("04  ·  导出与分享")
        export_heading.setObjectName("sectionHeading")
        controls.addWidget(export_heading)
        finishing = QFormLayout()
        self.upright_mode, self.color_preset = QComboBox(), QComboBox()
        for label, key in (("关闭", "off"), ("自动扶正", "auto_full"),
                           ("仅水平", "level_only"), ("仅竖直", "vertical_only")):
            self.upright_mode.addItem(label, key)
        for label, key in (("自然", "natural"), ("青橙电影", "cinematic_teal_orange"),
                           ("经典胶片", "classic_chrome"), ("建筑清晰", "architectural_crisp"),
                           ("细腻黑白", "monochrome_fine")):
            self.color_preset.addItem(label, key)
        for widget, label in ((self.upright_mode, "建筑扶正"), (self.color_preset, "胶片色彩")):
            finishing.addRow(label, widget)
            widget.setAccessibleName(label)
            widget.setToolTip("只作用于导出的成片副本，不修改底图、诊断图或蒙版。")
            widget.currentIndexChanged.connect(lambda _: self._commit())
        controls.addLayout(finishing)
        self.external_export_button = QPushButton("导入独立成片并导出…")
        self.external_export_button.setToolTip("导入二维拼图或完整等距柱状图；不替换当前编辑文档。")
        self.external_export_button.clicked.connect(self._export_external)
        controls.addWidget(self.external_export_button)
        self.save_button = QPushButton("导出当前查看的图片")
        self.save_button.setObjectName("secondaryAction")
        self.save_button.clicked.connect(self._save)
        self.job_button = QPushButton("导出免费 GPU 任务")
        self.job_button.setObjectName("secondaryAction")
        self.job_button.clicked.connect(self._export_job)
        controls.addWidget(self.save_button)
        controls.addWidget(self.job_button)
        hint = QLabel("操作提示\n先配准，再在接缝页调整红色区域。\n滚轮缩放，中键 / 右键拖动画布。\n双击画布适应窗口，Ctrl+Z / Ctrl+Y 撤销或重做编辑。")
        hint.setObjectName("helpCard")
        hint.setWordWrap(True)
        controls.addWidget(hint)
        self.side_scroll = scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(305)
        scroll.setMaximumWidth(365)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("resultTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.setUsesScrollButtons(True)
        self.source_a_view, self.source_b_view = ImageView(), ImageView()
        self.traditional_view, self.poisson_view = ImageView(), ImageView()
        self.initial_view = ComparisonView()
        self.mask_view, self.final_view = ImageView(True), ComparisonView()
        self.mask_view.external_history = True
        self.mask_view.edit_finished.connect(self._commit)
        tab_help = {
            "原图 A": "输入图片 A。双击画布适应窗口，滚轮缩放。",
            "原图 B": "输入图片 B。双击画布适应窗口，滚轮缩放。",
            "羽化融合": "快速、平滑的传统融合基线。",
            "泊松融合": "颜色连续性优先的传统融合基线。",
            "融合底图": "当前送入结构修复或生成修复的底图。",
            "接缝编辑": "用画笔添加、橡皮擦除需要处理的接缝区域。",
            "AI 结果": "当前 AI 修复结果；导出时使用原始画布尺寸。",
        }
        for view, label in ((self.source_a_view, "原图 A"), (self.source_b_view, "原图 B"),
                            (self.traditional_view, "羽化融合"), (self.poisson_view, "泊松融合"),
                            (self.initial_view, "融合底图"), (self.mask_view, "接缝编辑"), (self.final_view, "AI 结果")):
            self.tabs.addTab(view, label)
            self.tabs.setTabToolTip(self.tabs.count() - 1, tab_help[label])
        split.addWidget(scroll)
        self.defect_view = ImageView()
        self.seam_preview = QCheckBox("切缝线预览")
        self.seam_preview.setToolTip("高亮实际避障路径，不改变导出像素。")
        self.seam_preview.toggled.connect(self._show_defect_overlay)
        self.quad_toggle = QCheckBox("四宫格对比")
        self.quad_toggle.setObjectName("featureCheck")
        self.quad_toggle.setToolTip("四张视图共享缩放与拖动；双击恢复全景。")
        self.quad_view = QuadCompare(ImageView)
        self.defect_preview = QCheckBox("缺陷热力图叠加")
        self.defect_preview.setToolTip("配准时扫描；切换只影响预览，不会更改底图或最终结果。")
        self.defect_preview.toggled.connect(self._show_defect_overlay)

        self.comparison_baseline = QComboBox()
        self.comparison_baseline.addItem("左 · 传统羽化", "feather")
        self.comparison_baseline.addItem("左 · 传统泊松", "poisson")
        self.comparison_baseline.addItem("左 · 原图（仅对齐、未融合）", "source")
        self.comparison_baseline.setCurrentIndex(2)
        for control in (self.comparison_baseline, self.quad_toggle, self.defect_preview, self.seam_preview):
            controls.addWidget(control)
        self.canvas_stack = QStackedWidget()
        self.canvas_stack.addWidget(self.tabs)
        self.canvas_stack.addWidget(self.quad_view)
        self.tabs.tabBar().hide()
        self.viewer_page = ui.viewer(self)
        self.welcome_page = ui.welcome(self)
        self.stage = QStackedWidget()
        self.stage.addWidget(self.welcome_page)
        self.stage.addWidget(self.viewer_page)
        self.quad_toggle.toggled.connect(self._quad_changed)
        self.comparison_toggle.toggled.connect(self._refresh_comparison)
        self.comparison_baseline.currentIndexChanged.connect(self._refresh_comparison)
        self.tabs.currentChanged.connect(self._comparison_tab_changed)
        self.tabs.currentChanged.connect(self._sync_viewer)
        self.comparison_toggle.toggled.connect(self._sync_viewer)
        self.quad_toggle.toggled.connect(self._sync_viewer)
        split.addWidget(self.stage)
        split.setStretchFactor(1, 1)
        split.setSizes([305, 929])
        self.editor_workspace = split
        self.workspace = QStackedWidget()
        self.workspace.addWidget(split)
        self.batch_page = batch = BatchPage()
        self.workspace.addWidget(batch)
        self.batch_input, self.batch_output, self.batch_table = batch.input, batch.output, batch.table
        self.batch_start, self.batch_report_button = batch.start, batch.report
        self.batch_recursive, self.batch_auto_route, self.batch_fast_outpaint = batch.recursive, batch.auto_route, batch.fast_outpaint
        self.batch_start.clicked.connect(self._start_batch)
        batch.cancel.clicked.connect(self._cancel)
        batch.report.clicked.connect(self._open_batch_report)
        self.work_mode.currentIndexChanged.connect(self._change_mode)
        layout.addWidget(self.workspace, 1)
        self.status_label = ui.label("就绪", "statusLabel")
        self.status_label.setWordWrap(True)
        controls.addWidget(self.status_label)
        self.log = QPlainTextEdit()
        self.log.setObjectName("runLog")
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(60)
        self.log.setMaximumBlockCount(500)
        self.log.setPlaceholderText("运行记录与错误信息")
        controls.addWidget(self.log)
        bottom = QHBoxLayout()
        bottom.setContentsMargins(3, 0, 3, 0)
        self.footer_note = ui.label("●   本机工作区     /     照片默认留在这台电脑", "materialLabel")
        bottom.addWidget(self.footer_note)
        bottom.addStretch()
        bottom.addWidget(ui.label("LOOMA     /     DESKTOP      ·", "smallCaps"))
        bottom.addWidget(ui.label(f"v{__version__}", "versionBadge"))
        layout.addLayout(bottom)
        self.setCentralWidget(root)
        # Editors/scroll-area viewports otherwise consume a file drop as text.
        for child in root.findChildren(QWidget):
            if child.acceptDrops():
                child.setAcceptDrops(False)
        self.setStyleSheet(self._style_sheet())
        self.demo_button.setFocus(Qt.OtherFocusReason)
        self._set_busy(False)

    @staticmethod
    def _style_sheet():
        return STYLE

    def _load_controls(self):
        ai = self.config["inpainting"]
        router = self.config.get("auto_router", {})
        self.auto_router.blockSignals(True)
        self.auto_router.setChecked(router.get("enabled", False))
        self.auto_router.blockSignals(False)
        self.hdr_color_harmony.blockSignals(True)
        self.hdr_color_harmony.setChecked(self.config.get("hdr_color_harmony", False))
        self.hdr_color_harmony.blockSignals(False)
        self.router_policy.setCurrentIndex(max(0, self.router_policy.findData(router.get("policy", "hybrid_auto"))))
        self.defect_preview.setChecked(router.get("preview_overlay", False))
        self.multi_projection.blockSignals(True)
        projection = self.config.get("multi_stitch", {}).get("projection", "auto")
        self.multi_projection.setCurrentIndex(max(0, self.multi_projection.findData(projection)))
        self.multi_projection.blockSignals(False)
        self.straighten.blockSignals(True)
        self.straighten.setChecked(self.config.get("multi_stitch", {}).get("straighten", False))
        self.straighten.blockSignals(False)
        self.outpaint_mode.blockSignals(True)
        self.outpaint_mode.setCurrentIndex(self.outpaint_mode.findData(
            self.config.get("outpainting", {}).get("mode", "off")))
        self.outpaint_mode.blockSignals(False)
        self.warp_mode.blockSignals(True)
        self.warp_mode.setCurrentIndex(self.warp_mode.findData(self.config["registration"].get("warp_mode", "homography")))
        self.warp_mode.blockSignals(False)
        for key in ("auto_lens_undistort", "extreme_matching"):
            option = getattr(self, key)
            blocked = option.blockSignals(True)
            option.setChecked(self.config["registration"].get(key, False))
            option.blockSignals(blocked)
        for key, default in (("upright_mode", "off"), ("color_preset", "natural")):
            option = getattr(self, key)
            blocked = option.blockSignals(True)
            option.setCurrentIndex(option.findData(self.config.get("postprocess", {}).get(key, default)))
            option.blockSignals(blocked)
        self.motion_aware.blockSignals(True)
        self.motion_aware.setChecked(self.config.get("dynamic_ghost", {}).get("motion_aware_seam", False))
        self.motion_aware.blockSignals(False)
        clear = self.config["clear_fusion"]
        fusion = clear.get("mode", "adaptive_detail") if clear["enabled"] else self.config["blend"].get("baseline", "feather")
        # A 0.5.x experiment can contain a custom fusion mode not in the four presentation presets.
        if self.fusion_mode.findData(fusion) < 0:
            self.fusion_mode.addItem(f"导入方案 · {fusion}", fusion)
        self.fusion_mode.blockSignals(True)
        self.fusion_mode.setCurrentIndex(self.fusion_mode.findData("optimal_multiband" if self.auto_router.isChecked() else fusion))
        self.fusion_mode.setEnabled(not (self.auto_router.isChecked() or self.hdr_color_harmony.isChecked()))
        self.fusion_mode.blockSignals(False)
        self.repair_engine.blockSignals(True)
        self.protect_detail.setChecked(self.config.get('neural_alignment',{}).get('preserve_detail',True))
        self.repair_engine.setCurrentIndex(max(0,self.repair_engine.findData(ai.get('engine','diffusion'))))
        self.repair_engine.blockSignals(False)
        self.hybrid_policy.setCurrentIndex(max(0, self.hybrid_policy.findData(ai.get('hybrid_diffusion_policy', 'always'))))
        self.hybrid_min_residual.setValue(float(ai.get('hybrid_min_residual_error', 2.0)))
        self.steps.setValue(ai["steps"])
        self.seed.setValue(ai["seed"])
        self.strength.setValue(ai["strength"])
        self.seam_width.setValue(self.config["mask"]["seam_width"])
        self.patch_size.setCurrentText(str(ai["patch_size"]))
        self.patch_layout.setCurrentIndex(max(0, self.patch_layout.findData(ai.get("patch_layout", "single"))))
        self.prompt.setPlainText(ai["prompt"])
        self.model_path.setText(ai["model_id"])
        from .sdxl_inpainting import MODELS
        self.sdxl_model_path.setText(ai.get("sdxl", {}).get("model_id", MODELS["sdxl"][0]))
        self.sdxl_use_lcm.setChecked(ai.get("sdxl", {}).get("use_lcm", False))
        self.allow_cpu.setChecked(bool(ai["allow_cpu"]))
        self.registration_method.setCurrentText(self.config["registration"].get("method","sift"))
        self.cross_check.setChecked(bool(self.config["registration"].get("cross_check", False)))
        self.controlnet.setCurrentText(ai.get("controlnet","none"))
        self.controlnet_mask_mode.setCurrentIndex(max(0, self.controlnet_mask_mode.findData(ai.get("controlnet_mask_mode", "none"))))
        self.use_lcm.blockSignals(True)
        self.use_lcm.setChecked(bool(ai.get("use_lcm",False)))
        self.use_lcm.blockSignals(False)
        self._refresh_step_label()
        self.refinement.setChecked(self.config["refinement"]["enabled"])
        self.refinement.setEnabled(fusion == "feather" and not self.hdr_color_harmony.isChecked())
        self.ai_opacity.setValue(self.config["blend"]["ai_opacity"])
        self.ai_boundary_guard.setChecked(bool(self.config["blend"].get("ai_boundary_guard", False)))
        self._update_engine_controls()

    def _update_engine_controls(self):
        automatic = self.auto_router.isChecked()
        engine = "auto_router" if automatic else self.repair_engine.currentData()
        self.repair_engine.setEnabled(not automatic)
        self.settings_form.setRowVisible(self.router_policy, automatic)
        diffusion = engine in ('diffusion', 'hybrid')
        self.repair_engine.setToolTip(self.repair_engine.currentText())
        self.engine_hint.setText({
            "auto_router": "先扫描再决定：保留底图 / 本地 SDXL / 经确认的云端修补。候选劣化时自动回退。",
            "diffusion": "离线预设 · SD1.5 / ControlNet / LCM 8 步。切换 Tile 或 Canny，可开启边界保护。",
            "sdxl_inpaint": "离线 SDXL · 1024 × 1024 方窗，Lab 锚定、多频段贴回、保护区像素锁。默认 CPU Offload 和 VAE 分块。",
            "cloud": "在线选项 · GPT-Image-2.6。仅提交 1:1 局部裁窗；色度锚定，蒙版外像素锁定。单次确认后才发送。",
            "neural_alignment": "本机 RAFT · 从两张输入估计局部光流，不生成新纹理。",
            "hybrid": "兼容模式 · RAFT 校正后，按策略决定是否运行扩散。",
        }[engine])
        border_sdxl = self.outpaint_mode.currentData() in ("local_sdxl", "local_sdxl_v2")
        for control, active in ((self.sdxl_model_path, border_sdxl or engine in ("sdxl_inpaint", "auto_router")),
                                (self.sdxl_use_lcm, self.outpaint_mode.currentData() == "local_sdxl"
                                 or engine == "sdxl_inpaint")):
            control.setEnabled(active)
            self.settings_form.setRowVisible(control, active)
        self.protect_detail.setEnabled(engine in ('neural_alignment','hybrid'))
        for control in (self.controlnet,self.controlnet_mask_mode,self.mode,self.steps,self.seed,self.strength,self.patch_size,self.patch_layout,
                        self.prompt,self.model_path,self.allow_cpu,self.use_lcm,self.ai_opacity,self.ai_boundary_guard):
            control.setEnabled(diffusion)
            self.settings_form.setRowVisible(control, diffusion)
        hybrid = engine == 'hybrid'
        self.hybrid_policy.setEnabled(hybrid)
        self.settings_form.setRowVisible(self.protect_detail, self.protect_detail.isEnabled())
        self.settings_form.setRowVisible(self.hybrid_policy, hybrid)
        self.settings_form.setRowVisible(self.hybrid_min_residual, hybrid)
        self.hybrid_min_residual.setEnabled(hybrid and self.hybrid_policy.currentData() == 'on_structural_gain')
        self._update_controlnet_mask_control()

    def _auto_router_changed(self, enabled):
        if enabled:
            self.fusion_mode.setCurrentIndex(self.fusion_mode.findData("optimal_multiband"))
        if self.result is not None:
            self._sequence_reordered()
        self.fusion_mode.setEnabled(not (enabled or self.hdr_color_harmony.isChecked()))
        self._update_engine_controls()

    def _update_controlnet_mask_control(self):
        self.controlnet_mask_mode.setEnabled(
            self.repair_engine.currentData() in ('diffusion', 'hybrid')
            and self.controlnet.currentText() == 'canny'
        )

    def _engine_changed(self):
        self._update_engine_controls()
        if self.repair_engine.currentData() == 'diffusion':
            self.config['inpainting']['local_files_only'] = True
            self.controlnet.setCurrentText('tile')
            self.use_lcm.setChecked(True)
            self.steps.setValue(8)
            self.patch_layout.setCurrentIndex(self.patch_layout.findData("native_tiled"))
            self.ai_boundary_guard.setChecked(True)
            self.strength.setValue(1.)
            self.ai_opacity.setValue(1.)
            self._refresh_step_label()
        elif self.repair_engine.currentData() == 'hybrid':
            self.controlnet.setCurrentText('canny')
            self.use_lcm.setChecked(False)
            self.steps.setValue(20)
            self.strength.setValue(.25)
            self.ai_opacity.setValue(.05)

    def _set_step_preset(self):
        n = self.mode.currentData()
        if n:
            self.use_lcm.setChecked(n == 8)
            self.steps.setValue(n)

    def _refresh_step_label(self):
        n = self.steps.value()
        preset = 8 if self.use_lcm.isChecked() and n == 8 else n if n in (10, 20) and not self.use_lcm.isChecked() else None
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(self.mode.findData(preset) if preset else self.mode.count()-1)
        self.mode.blockSignals(False)

    def _warp_changed(self):
        if self.result is not None:
            self._sequence_reordered()
            self.status_label.setText("配准变形模式已更改，请点击「开始配准」重新计算。")
        self._commit()

    def _fusion_changed(self):
        hdr = self.hdr_color_harmony.isChecked()
        self.fusion_mode.setEnabled(not (hdr or self.auto_router.isChecked()))
        allow_refinement = self._editor_mode == "pair" and not hdr and self.fusion_mode.currentData() == "feather"
        if not allow_refinement:
            self.refinement.setChecked(False)
        self.refinement.setEnabled(allow_refinement)
        if self.result is not None:
            self._sequence_reordered()
            self.status_label.setText("融合模式已更改，请点击「开始配准」生成新底图。")
        self._commit()

    def _refresh_comparison(self):
        enabled = self.comparison_toggle.isChecked() and self.result is not None
        if enabled:
            self.quad_toggle.setChecked(False)
        self.comparison_baseline.setEnabled(enabled)
        # Only cache the additional native pixmap while the comparison is active.
        target = self.final_view if self.result is not None and self.result.has_processed_output else self.initial_view
        other = self.initial_view if target is self.final_view else self.final_view
        other.set_comparison(None)
        if not enabled:
            target.set_comparison(None)
            return
        if self.comparison_baseline.currentData() == "source":
            # Honest before/after: registered original pixels without blending;
            # use B outside A's footprint so the full canvas is navigable.
            reg = self.result.registration
            if reg.canvas_a.shape != target._image.shape:
                self.comparison_baseline.setCurrentIndex(0)
                return
            left = cv2.copyTo(reg.canvas_a, reg.mask_a, reg.canvas_b.copy())
            target.set_comparison(left)
            self.tabs.setCurrentWidget(target)
            target.setFocus()
            return
        left = self.result.traditional_image if self.comparison_baseline.currentData() == "feather" else self.result.poisson_image
        if left is None:  # Some early archives have only a feather baseline.
            self.comparison_baseline.setCurrentIndex(0)
            return
        view = self.traditional_view if self.comparison_baseline.currentData() == "feather" else self.poisson_view
        target.set_comparison(left, shared_pixmap=view._image_item.pixmap())
        self.tabs.setCurrentWidget(target)
        target.setFocus()

    def _comparison_tab_changed(self):
        if self.result is None or not self.comparison_toggle.isChecked():
            return
        target = self.final_view if self.result.has_processed_output else self.initial_view
        if self.tabs.currentWidget() is not target:
            self.comparison_toggle.setChecked(False)

    def _hybrid_policy_changed(self):
        self.hybrid_min_residual.setEnabled(
            self.repair_engine.currentData() == 'hybrid'
            and self.hybrid_policy.currentData() == 'on_structural_gain'
        )

    def _sync_config(self):
        self.config["hdr_color_harmony"] = self.hdr_color_harmony.isChecked()
        self.config.setdefault("outpainting", {})["mode"] = self.outpaint_mode.currentData()
        self.config.setdefault("multi_stitch", {})["straighten"] = self.straighten.isChecked()
        self.config["auto_router"].update(enabled=self.auto_router.isChecked(),
                                          policy=self.router_policy.currentData(),
                                          preview_overlay=self.defect_preview.isChecked())
        if self.sequence_list.count() >= 3:
            self.config.setdefault("multi_stitch", {})["projection"] = self.multi_projection.currentData()
        self.config["inpainting"].update(
            engine=self.repair_engine.currentData(),
            steps=self.steps.value(), seed=self.seed.value(), strength=self.strength.value(),
            patch_size=int(self.patch_size.currentText()), prompt=self.prompt.toPlainText(),
            patch_layout=self.patch_layout.currentData(),
            model_id=self.model_path.text().strip(), allow_cpu=self.allow_cpu.isChecked(),
            controlnet=self.controlnet.currentText(),use_lcm=self.use_lcm.isChecked(),
            controlnet_mask_mode=self.controlnet_mask_mode.currentData(),
            hybrid_diffusion_policy=self.hybrid_policy.currentData(),
            hybrid_min_residual_error=self.hybrid_min_residual.value(),
            guidance_scale=1.0 if self.use_lcm.isChecked() else 4.0,
        )
        if (self.repair_engine.currentData() == "sdxl_inpaint" or self.auto_router.isChecked()
                or self.outpaint_mode.currentData() in ("local_sdxl", "local_sdxl_v2")):
            self.config["inpainting"]["local_files_only"] = True
            self.config["inpainting"].setdefault("sdxl", {}).update(
                model_id=self.sdxl_model_path.text().strip(), use_lcm=self.sdxl_use_lcm.isChecked())
        self.config["mask"]["seam_width"] = self.seam_width.value()
        self.config["registration"]["method"] = self.registration_method.currentText()
        self.config["registration"]["warp_mode"] = self.warp_mode.currentData()
        for key in ("auto_lens_undistort", "extreme_matching"):
            self.config["registration"][key] = self._editor_mode == "pair" and getattr(self, key).isChecked()
        self.config.setdefault("postprocess", {}).update(
            upright_mode=self.upright_mode.currentData(), color_preset=self.color_preset.currentData())
        self.config.setdefault("dynamic_ghost", {})["motion_aware_seam"] = self.motion_aware.isChecked()
        self.config["registration"]["cross_check"] = self.cross_check.isChecked()
        self.config["refinement"]["enabled"] = self.refinement.isChecked()
        fusion = self.fusion_mode.currentData()
        self.config['clear_fusion']['enabled'] = fusion not in ('feather', 'poisson')
        if self.config['clear_fusion']['enabled']:
            self.config['clear_fusion']['mode'] = fusion
        self.config['blend']['baseline'] = 'poisson' if fusion == 'poisson' else 'feather'
        self.config['neural_alignment']['preserve_detail']=self.protect_detail.isChecked()
        self.config["blend"]["ai_opacity"] = self.ai_opacity.value()
        self.config["blend"]["ai_boundary_guard"] = self.ai_boundary_guard.isChecked()
        validate_config(self.config)
        self.pipeline.config = self.config

    def open_video_panorama(self, path=None, *, prompt=True):
        """Open the isolated video workspace without replacing either photo document."""
        if self._is_busy():
            return None
        if self.video_dialog is None:
            from .video_studio import VideoPanoramaDialog
            self._sync_config()
            self.video_dialog = VideoPanoramaDialog(self, ImageView)
            # Pair-only flags belong to the photo document, not to the dialog's private config.
            self.video_dialog.config["registration"].update(auto_lens_undistort=False, extreme_matching=False)
            self.video_dialog.finished.connect(self._video_dialog_finished)
        if self.work_mode.currentData() != "video":
            self._pick_mode("video")
        dialog = self.video_dialog
        if path is not None:
            dialog.set_video(path)
        dialog.show()
        dialog.raise_()
        if prompt and path is None and dialog.video_path is None:
            dialog.choose_video()
        return dialog

    def _video_dialog_finished(self):
        dialog, self.video_dialog = self.video_dialog, None
        dialog.deleteLater()
        if self.work_mode.currentData() == "video":
            self._pick_mode(self._photo_or_batch_workspace)
        if self._closing:
            self.close()

    def _choose_image(self, slot):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if path:
            self.set_input(slot, path)

    def _choose_sequence(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择 3–8 张全景照片（无需排序）", "", "图片 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if paths:
            self.set_sequence(paths)

    def set_sequence(self, paths):
        """Install one unordered capture set without mutating the previous session on error."""
        paths = [str(p) for p in paths]
        if not 3 <= len(paths) <= 8:
            self._on_error("多图全景需要 3–8 张照片；仅拼两张请使用「导入图片 A / B」。")
            return
        try:
            validate_sources(paths)
            first, last = sequence_preview(paths[0]), sequence_preview(paths[-1])
        except Exception as exc:
            self._on_error(str(exc))
            return
        self._task_error = False
        self._pick_mode("multi")
        self.image_a_path, self.image_b_path = paths[0], paths[-1]
        self.source_a_view.set_image(first)
        self.source_b_view.set_image(last)
        self._fill_sequence(paths)
        self._sequence_reordered()
        self.path_label.setText(f"已导入 {len(paths)} 张照片 · 无需排序 · 全局曝光补偿 / 避障切缝 / 多频段融合")
        self.status_label.setText("点击「生成全景」自动配对，可在结果页滑动比较。")
        if first is None or last is None:
            self.status_label.setText(self.status_label.text() + " 大图预览将在后台读取后显示。")
        self.tabs.setCurrentWidget(self.source_a_view)
        self._commit(reset=True)
        return True

    def _sequence_reordered(self,*args):
        self.result=None
        self._derived_cache.clear()
        self.quad_view.clear()
        self._show_defect_overlay()
        self.last_output=None
        for view in (self.traditional_view,self.poisson_view,self.initial_view,self.mask_view,self.final_view):
            view.set_image(None)
        self._set_busy(False)
        self.status_label.setText("图片顺序已变更，请重新配准。")

    def _set_advanced(self, expanded):
        # The expert form needs space for labels and editors side-by-side.
        # Keep it out of the beginner layout rather than clipping its right edge.
        if expanded:
            self._compact_sizes = self.editor_workspace.sizes()
            self.side_scroll.setMaximumWidth(520)
            self.side_scroll.setMinimumWidth(425)
        else:
            self.side_scroll.setMinimumWidth(305)
            self.side_scroll.setMaximumWidth(365)
            self.editor_workspace.setSizes(self._compact_sizes)
        self.advanced_panel.setVisible(expanded)
        self.advanced_toggle.setText("收起高级算法与人工修缝参数" if expanded else "展开高级算法与人工修缝参数")
        self.advanced_toggle.setIcon(ui.icon("down" if expanded else "next"))
        self.tabs.tabBar().setVisible(expanded)
        if not expanded:
            self.side_scroll.verticalScrollBar().setValue(0)

    def _web_error(self, message):
        self.footer_note.setText(message)
        self.footer_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.log.appendPlainText(message)

    def _open_demo_library(self):
        if self._is_busy():
            return
        if self.demo_dialog is None:
            self.demo_dialog = ui.DemoLibrary(self)
            self.demo_dialog.chosen.connect(self._try_demo)
        self.demo_dialog.open()

    def _open_settings(self):
        if self._is_busy():
            return
        if self.settings_dialog is not None and self.settings_dialog.isVisible():
            self.settings_dialog.raise_()
            return
        from .desktop_settings import SettingsDialog
        dialog = SettingsDialog(self)
        self.settings_dialog = dialog

        def done(_):
            self._refresh_preferences()
            self._set_busy(self._is_busy())
            self.settings_dialog = None
            dialog.deleteLater()
        dialog.finished.connect(done)
        dialog.open()

    def _refresh_preferences(self):
        from .engine_settings import snapshot
        try:
            self._prefs = snapshot()
        except (ValueError, OSError):
            self._prefs = {}
        self._update_quick_engine()

    def _update_quick_engine(self):
        configured, local = bool(self._prefs.get("configured")), bool(self._prefs.get("python_path"))
        self.ai_ready_label.setVisible(not (configured and local))
        self.quick_engine.setVisible(configured and local)
        cloud = configured and not (local and self.quick_engine.currentData() == "local")
        message = ("云端 · " + self._prefs["model"] if cloud else "本地 GPU · 已选择运行环境"
                   if local else "需配置云端 API 或本地 GPU")
        self.ai_ready_label.setText(self.ai_ready_label.fontMetrics().elidedText(message, Qt.ElideRight, 198))
        self.ai_ready_label.setToolTip(message)
        self.quick_seam.setText("GPT-2.6 修缝" if cloud and self._prefs["model"].startswith("gpt-image-2.6")
                                else "云端智能修缝" if cloud else "AI 局部精修")
        self.quick_border.setText("云端无损去黑边" if cloud else "无损去黑边")
        self.quick_seam.setToolTip(message + " · 仅修改接缝区域，保护区像素不变" if cloud or local else "请先配置 AI 引擎")
        self.quick_border.setToolTip(message + " · 保留有效画面，只补黑边" if cloud or local else "请先配置 AI 引擎")

    def _quick_retouch(self, operation):
        if self._is_busy() or self.result is None:
            return
        self._refresh_preferences()
        cloud = bool(self._prefs.get("configured")) and not (
            self._prefs.get("python_path") and self.quick_engine.currentData() == "local")
        if not cloud and not self._prefs.get("python_path"):
            self._open_settings()
            return
        source = self.result
        mask = self.mask_view.mask
        if operation == "seam" and (mask is None or not np.any(mask)):
            self._on_error("当前没有接缝区域；可在高级区绘制需要精修的区域。")
            return
        if operation == "border":
            support = source.valid_mask
            if support is None:
                support = cv2.bitwise_or(source.registration.mask_a, source.registration.mask_b)
            if support.all():
                self.task_hint.setText("整幅画面都有照片覆盖，无需补边。")
                return
        grant = (self._prefs["base_url"], self._prefs["model"]) if cloud else None
        if grant:
            scope = "接缝局部裁窗和蒙版" if operation == "seam" else "覆盖黑边的图像分块和蒙版"
            if QMessageBox.question(
                    self, "单次云端 AI 精修",
                    f"即将联网，将{scope}发送至 {grant[0]}。\n模型：{grant[1]}。服务商可能收费。"
                    "\n仅授权本次操作，是否继续？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                self.task_hint.setText("已取消，未发送图片。")
                return
        from .studio_widgets import retouch_final
        output = self.output_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self._sync_config()
        config = deepcopy(self.config)
        def complete(result):
            self.last_output = output
            self._on_result(result, edited_mask=mask)
        self._launch_task(lambda emit, stop: confirmed_call(grant, lambda: retouch_final(
            source, config, output, operation, mask, cloud, emit, stop)), complete)

    def _try_demo(self, demo_id="courtyard"):
        if self._is_busy():
            return
        from .builtin_demos import write_demo_pair
        try:
            if self._demo_dir is None:
                self._demo_dir = TemporaryDirectory(prefix="looma-demo-")
            if not self._install_pair(write_demo_pair(Path(self._demo_dir.name), demo_id)):
                return
            if demo_id == "brick":
                # A curated CPU job, never inherit an unrelated cloud/GPU or
                # lens selection from the previous document.
                cfg = load_config()
                cfg["clear_fusion"].update(enabled=True, mode="optimal_multiband")
                cfg["local_flow_align"] = True
                a, b = self.image_a_path, self.image_b_path
                out = self.output_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                def run(emit, stop):
                    result = StitchPipeline(cfg).run(a, b, progress=lambda m, p: emit((m, p)), cancelled=stop)
                    save_run(out, result, cfg)
                    return result
                def complete(result):
                    self.last_output = out
                    self._on_result(result)
                    self.comparison_toggle.setChecked(True)
                    self.task_hint.setText("砖缝已完成局部光流对齐，可拖动滑块比较。")
                self._launch_task(run, complete)
            else:
                self.auto_pro.click()
        except (OSError, ValueError, RuntimeError) as exc:
            self._on_error(f"无法打开内置示例：{exc}")

    def _pick_photos(self):
        if self._is_busy():
            return
        if self.work_mode.currentData() == "multi":
            self._choose_sequence()
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "选中两张有重叠的照片", "",
                                               "照片 (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp)")
        if paths:
            self._install_pair(paths)

    def _install_pair(self, paths):
        if len(paths) != 2:
            self._on_error("请一次选中两张照片；三张或更多可切换到「多图全景」。")
            return False
        # Decode both before replacing either half of a user's document.
        try:
            images = [read_image(p) for p in paths]
        except (OSError, RuntimeError, ValueError) as exc:
            self._on_error(f"未替换照片：{exc}")
            return False
        for slot, path, image in zip(("a", "b"), paths, images):
            self.set_input(slot, path, image=image)
        self.tabs.setCurrentWidget(self.source_a_view)
        return True

    def _drop_paths(self, mime):
        if self._is_busy() or not mime.hasUrls():
            return []
        urls = mime.urls()
        if not 1 <= len(urls) <= 8 or not all(url.isLocalFile() for url in urls):
            return []
        paths = [Path(url.toLocalFile()) for url in urls]
        photos = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
        allowed = {".mp4"} if len(paths) == 1 else photos
        return paths if all(p.suffix.lower() in allowed and p.is_file() for p in paths) else []

    def _dropped_pair(self, mime):
        # Legacy pair-only query; global drop routing also handles other modes.
        paths = self._drop_paths(mime)
        return paths if self.work_mode.currentData() == "pair" and len(paths) == 2 else []

    def dragEnterEvent(self, event):
        if self._drop_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = self._drop_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        if len(paths) == 1:
            accepted = self.open_video_panorama(paths[0], prompt=False) is not None
        elif len(paths) == 2:
            accepted = self._install_pair(paths)
        else:
            accepted = self.set_sequence(paths)
        if accepted:
            event.acceptProposedAction()
        else:
            event.ignore()

    def _show_film(self, page):
        self.quad_toggle.setChecked(False)
        self.tabs.setCurrentWidget(page or (self.final_view if self.result and self.result.has_processed_output
                                            else self.initial_view))
        self._sync_viewer()

    def _sync_viewer(self):
        current = self.tabs.currentWidget()
        idx = self.tabs.currentIndex()
        is_output = current in (self.initial_view, self.final_view)
        self.canvas_title.setText("全景成片" if is_output and self.result else
                                  self.tabs.tabText(idx) if idx >= 0 else "素材预览")
        if self.quad_toggle.isChecked():
            self.canvas_title.setText("四宫格对比")
        image = getattr(current, "_image", None)
        self.canvas_meta.setText(f"{image.shape[1]} × {image.shape[0]}   PX" if image is not None else "")
        ref = {"source": "原图", "feather": "羽化底图", "poisson": "泊松底图"}[self.comparison_baseline.currentData()]
        self.compare_hint.setText(f"左：{ref}   /   右：成品     ·     拖动分界线" if self.comparison_toggle.isChecked()
                                  else "滚轮缩放   ·   双击适应窗口")
        for b, view in zip(self.film_buttons, (self.source_a_view, self.source_b_view,
                                              self.final_view if self.result and self.result.has_processed_output
                                              else self.initial_view)):
            pm = view._image_item.pixmap() if view._image_item is not None else None
            key = pm.cacheKey() if pm is not None else 0
            if getattr(b, "_source_key", None) != key:
                b.setIcon(QIcon(pm.scaled(68, 44, Qt.KeepAspectRatio, Qt.SmoothTransformation)) if pm else QIcon())
                b._source_key = key
            b.setEnabled(view._image is not None)
            b.setChecked(current is view and not self.quad_toggle.isChecked())

    def _sync_workspace(self, busy):
        mode = self.work_mode.currentData()
        pair, multi = mode == "pair", mode == "multi"
        self.mode_buttons[mode].setChecked(True)
        for btn in (*self.mode_buttons.values(), self.demo_button, self.choose_pair_button, self.pick_button,
                    self.header_demo, self.side_demo, self.library_button, self.settings_button,
                    self.advanced_settings, self.ai_settings_link, self.welcome_settings):
            btn.setEnabled(not busy)
        self.cancel_button.setVisible(busy and (pair or multi))
        self.multi_start.setVisible(multi)
        self.multi_start.setEnabled(not busy and self.sequence_list.count() >= 3)
        self.multi_projection.setVisible(multi)
        self.straighten.setVisible(multi)
        names = [Path(p).name for p in (self.image_a_path, self.image_b_path) if p]
        count = self.sequence_list.count() if multi else len(names)
        material = (f"已选 {count} 张 · " if count else "") + ("   /   ".join(names) or "未选择照片")
        self.material_label.setText(self.material_label.fontMetrics().elidedText(material, Qt.ElideMiddle, 261))
        self.material_label.setToolTip(material)
        self.pick_button.setText("选择多张照片" if multi else "选择两张照片")
        self.choose_pair_button.setText("选择 3–8 张照片" if multi else "选择两张照片开始拼接")
        self.first_guide.setText("选 3–8 张有重叠的照片" if multi else "选两张有重叠的照片")
        self.welcome_hero.title.setText("多图全景 · 连成一幅长卷" if multi else "欢迎使用 Looma Studio · 织幕")
        self.welcome_hero.subtitle.setText("拖入 3–8 张有重叠的照片，无需排序，自动拼成长图" if multi else
                                           "拖入两张有重叠的照片，或从五组离线示例开始。")
        self.stage.setCurrentWidget(self.viewer_page if names or self.result is not None else self.welcome_page)
        self.auto_pro.setIcon(ui.icon("done" if self.auto_pro.isChecked() and not busy else "play", "#283e32"))
        self.auto_pro.setText("已拼好 · 切换为手动模式" if self.auto_pro.isChecked() and not busy
                              else "正在智能拼接…" if self.auto_pro.isChecked() else "一键智能拼接（推荐）")
        if not busy:
            if self.result is not None:
                sec = self.result.metrics.get("total_seconds", 0)
                self.task_hint.setText(f"已完成！耗时 {sec:.1f} 秒，可以保存成品。")
            elif not self._task_error:
                self.task_hint.setText("照片就绪，点击上方按钮开始。" if count >= 2 else
                                       "再选一张有重叠的照片。" if count else "先选照片，或直接试玩示例。")
                self.progress_bar.setValue(0)
        self._sync_viewer()

    def set_input(self, slot, path, *, image=None):
        try:
            if image is None:
                image = read_image(path)
            self._task_error = False
            self._pick_mode("pair")
            self.quad_toggle.setChecked(False)
            self.comparison_toggle.setChecked(False)
            self.auto_pro.setChecked(False)  # new inputs require a fresh, explicit run
            self.sequence_list.clear()
            if slot == "a":
                self.image_a_path = str(path)
                self.source_a_view.set_image(image)
            else:
                self.image_b_path = str(path)
                self.source_b_view.set_image(image)
            self.result = None
            self._derived_cache.clear()
            self.quad_view.clear()
            self._show_defect_overlay()
            for view in (self.traditional_view, self.poisson_view, self.initial_view, self.mask_view, self.final_view):
                view.set_image(None)
            self.last_output = None
            self.path_label.setText(f"A: {self.image_a_path or '未选择'}    B: {self.image_b_path or '未选择'}")
            self.tabs.setCurrentIndex(0 if slot == "a" else 1)
            self._set_busy(False)
            self._commit(reset=True)
        except Exception as exc:
            self._on_error(str(exc))

    def _is_busy(self):
        # Also busy after native execution until queued success/error callbacks are consumed.
        # A fast job can finish before the main event loop receives its result.
        return self.worker is not None

    def _set_busy(self, busy):
        multi = self._editor_mode == "multi"
        pair = self.work_mode.currentData() == "pair"
        pro = pair and self.auto_pro.isChecked()
        pro_geometry = self.result is not None and self.result.has_auto_pro_geometry
        manual_edit = not busy and self.result is not None and not pro_geometry
        self.auto_pro.setVisible(pair)
        self.auto_pro.setEnabled(not busy and pair and bool(self.image_a_path and self.image_b_path))
        self.work_mode.setEnabled(not busy)
        self.batch_page.controls_card.setEnabled(not busy)
        self.batch_page.cancel.setEnabled(busy and self.work_mode.currentData() == "batch")
        self.quad_toggle.setEnabled(not busy and self.result is not None)
        self.seam_preview.setEnabled(not busy and self.result is not None)
        self.outpaint_button.setEnabled(not busy and self.result is not None and self.outpaint_mode.currentData() != "off")
        self.undo_button.setEnabled(not busy and self.work_mode.currentData() != "batch" and self.history.can_undo)
        self.redo_button.setEnabled(not busy and self.work_mode.currentData() != "batch" and self.history.can_redo)
        self.sequence_group.setVisible(multi)
        self.fusion_mode.setVisible(not multi)
        self.hdr_color_harmony.setEnabled(not busy and not pro)
        self.geometry_group.setVisible(not multi)
        self.geometry_group.setEnabled(not busy and not pro)
        self.motion_aware.setEnabled(not busy)
        self.auto_lens_undistort.setEnabled(not busy and not multi)
        self.extreme_matching.setEnabled(not busy and not multi)
        self.clone_button.setEnabled(not busy and self.result is not None)
        self.run_button.setText("生成全景" if multi else "运行 Pro 智能拼接" if pro else "开始配准")
        self.run_button.setToolTip("自动配对并融合全部照片" if multi else
                                   "重新诊断这两张照片并交付成片" if pro else "读取两张图片，自动配准并生成融合底图")
        self.cross_check.setEnabled(not multi)
        self.refinement.setEnabled(not multi and not self.hdr_color_harmony.isChecked() and self.fusion_mode.currentData() == "feather")
        # RAFT-only workflows consume a pair of aligned source frames, not an N-frame ownership map.
        for engine in ("neural_alignment", "hybrid"):
            self.repair_engine.model().item(self.repair_engine.findData(engine)).setEnabled(not multi)
        if multi and self.repair_engine.currentData() in ("neural_alignment", "hybrid"):
            self.repair_engine.setCurrentIndex(self.repair_engine.findData("diffusion"))
        self.run_button.setEnabled(not busy)
        self.ai_button.setEnabled(manual_edit)
        self.ai_button.setToolTip("如需手动修缝，请关闭 Pro 开关并重新配准。" if pro_geometry else
                                  "使用当前接缝区域和修复设置生成结果")
        self.cancel_button.setEnabled(busy)
        self.save_button.setEnabled(not busy and self.result is not None)
        self.quick_export_button.setEnabled(not busy and self.result is not None)
        for b in (self.quick_seam, self.quick_border):
            b.setEnabled(not busy and self.result is not None)
        self.upright_mode.setEnabled(not busy)
        self.color_preset.setEnabled(not busy)
        self.external_export_button.setEnabled(not busy)
        self.job_button.setEnabled(manual_edit)
        self.settings_group.setEnabled(not busy)
        self.fusion_mode.setEnabled(not busy and not (pro or self.auto_router.isChecked() or self.hdr_color_harmony.isChecked()))
        self.defect_preview.setEnabled(not busy)
        self.warp_mode.setEnabled(not busy)
        self.outpaint_mode.setEnabled(not busy)
        self.comparison_toggle.setEnabled(not busy and self.result is not None)
        self.comparison_baseline.setEnabled(not busy and self.result is not None and self.comparison_toggle.isChecked())
        self.mask_group.setEnabled(manual_edit)
        self.mask_view.setEnabled(not busy and not pro_geometry)
        self.sequence_group.setEnabled(not busy)
        for action in self.file_actions:
            action.setEnabled(not busy)
        self._sync_workspace(busy)

    def _border_controls_changed(self):
        self.outpaint_button.setEnabled(not self._is_busy() and self.result is not None and self.outpaint_mode.currentData() != "off")

    def _start(self, use_ai):
        if self._is_busy():
            return
        if not use_ai and self.auto_pro.isChecked() and self.work_mode.currentData() == "pair":
            self._start_auto_pro()
            return
        if self._editor_mode == "multi" and self.sequence_list.count() < 3 and not use_ai:
            self._on_error("请先导入 3–8 张全景照片。")
            return
        if not self.image_a_path or not self.image_b_path:
            self._on_error("请先导入图片 A 和图片 B。")
            return
        if use_ai and self.result is None:
            self._on_error("请先完成自动配准。")
            return
        if use_ai and self.result.has_auto_pro_geometry:
            self._on_error("如需手动修缝，请关闭 Pro 开关并重新配准。")
            return
        try:
            self._sync_config()
            cloud_confirmed = False
            grant = None
            custom = self.mask_view.mask if use_ai else None
            automatic = self.auto_router.isChecked()
            if automatic and custom is not None and np.array_equal(custom, self.result.mask.binary_mask):
                custom = None  # Unedited preview: rescan, don't mistake a SKIP for a manual ROI.
            if use_ai and not automatic and (custom is None or not np.any(custom)):
                raise ValueError("接缝区域为空，请绘制或重新生成自动区域。")
            direct_cloud = not automatic and self.repair_engine.currentData() == "cloud"
            border_cloud = self.outpaint_mode.currentData() == "cloud_gpt26"
            required_cloud = (use_ai and direct_cloud) or border_cloud
            routed_cloud = (use_ai and automatic and self.router_policy.currentData() == "hybrid_auto"
                            and self.result.metrics.get("auto_router_hybrid_if_authorized",
                                                        self.result.metrics.get("auto_router_decision")) == "CLOUD_GPT26"
                            and (custom is None or bool(np.any(custom & self.result.auto_repair_mask))))
            if required_cloud or routed_cloud:
                available = cloud_available()
                if required_cloud and not available:
                    self.status_label.setText("云端未就绪：缺少项目服务商配置或 API Key。请配置本机凭据，或选择本地引擎。")
                    return
                if available:
                    from .engine_settings import snapshot
                    prefs = snapshot()
                    endpoint = prefs["base_url"], prefs["model"]
                    msg = "将局部裁窗和对应蒙版发送给项目图像服务，可能产生费用。是否继续？"
                    msg += f"\n接口：{endpoint[0]}\n模型：{endpoint[1]}"
                    if border_cloud:
                        msg += "\n去黑边将发送覆盖黑边的多个分块。"
                    if automatic and not required_cloud:
                        msg += "\n选择「否」将改用本地 SDXL，不发送图片。"
                    answer = QMessageBox.question(self, "单次云端修复", msg,
                                                  QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                    if answer != QMessageBox.Yes and required_cloud:
                        self.status_label.setText("已取消云端修复，未发送图片。")
                        return
                    cloud_confirmed = answer == QMessageBox.Yes
                    grant = endpoint if cloud_confirmed else None
            output = self.output_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self._set_busy(True)
            self.progress_bar.setValue(0)
            self.worker = PipelineWorker(
                self.pipeline, self.image_a_path, self.image_b_path, use_ai, custom,
                self.result if use_ai else None, output,
                [self.sequence_list.item(i).data(Qt.UserRole) for i in range(self.sequence_list.count())],
                cloud_confirmed=cloud_confirmed, provider_grant=grant,
            )
            self.worker.progress.connect(self._on_progress)
            def accept(result):
                self.last_output = output
                self._on_result(result)
            self.worker.succeeded.connect(accept)
            self.worker.failed.connect(self._on_error)
            self.worker.finished.connect(self._worker_finished)
            self.worker.start()
        except Exception as exc:
            self._on_error(str(exc))
            self._set_busy(False)

    def _worker_finished(self):
        # Qt posts this after the same worker's succeeded/failed event. Detach references
        # only here; callbacks may still need the result, its canvas or the queue ledger.
        done = self.sender()
        if done is not self.worker or done is None:
            return
        done.wait()
        self.worker = None
        done.succeeded.disconnect()
        done.failed.disconnect()
        done.setParent(None)
        self._set_busy(False)
        if self._closing:
            self.close()
        elif self.quad_toggle.isChecked():
            self._render_quad()
        elif self.defect_preview.isChecked() and self.result is not None and self.result.defect_overlay is None:
            if "heat" not in self._derived_cache and "heat_error" not in self._derived_cache:
                self._show_defect_overlay()

    def _cancel(self):
        if self._is_busy():
            self.worker.requestInterruption()
            self.status_label.setText("正在取消，将在当前加载或计算步骤结束后停止。")

    def _on_progress(self, message, value):
        self._task_error = False
        self.task_hint.setText("正在自动对齐并融合照片…" if self.auto_pro.isChecked() else message)
        self.status_label.setText(message)
        self.progress_bar.setValue(value)

    def _on_result(self, result, *, edited_mask=None):
        self._derived_cache.clear()
        self._task_error = False
        self.result = result
        multi = result.metrics.get("sequence_count", 2) > 2
        self.tabs.setTabEnabled(self.tabs.indexOf(self.poisson_view), result.poisson_image is not None)
        self.comparison_baseline.model().item(1).setEnabled(result.poisson_image is not None)
        reg = result.registration
        has_source = not multi and reg.canvas_a.shape == result.final_image.shape
        self.comparison_baseline.model().item(2).setEnabled(has_source)
        if not has_source and self.comparison_baseline.currentData() == "source":
            self.comparison_baseline.blockSignals(True)
            self.comparison_baseline.setCurrentIndex(0)
            self.comparison_baseline.blockSignals(False)
        self.tabs.setTabText(self.tabs.indexOf(self.traditional_view), "多图传统羽化" if multi else "羽化融合")
        pro_report = result.metrics.get("auto_pro")
        self.tabs.setTabText(self.tabs.indexOf(self.initial_view), "多图全景" if multi else
                             "Pro 智能成片" if pro_report and not result.has_processed_output else "融合底图")
        self.comparison_baseline.setItemText(0, "左 · 多图传统羽化" if multi else "左 · 传统羽化")
        # The registration debug preview is a representative tree edge, not necessarily
        # the first/last imported photos shown in A and B.
        if multi and result.source_images:
            self.source_a_view.set_source_photo(result.source_images[0])
            self.source_b_view.set_source_photo(result.source_images[-1])
        else:
            self.source_a_view.set_image(result.registration.image_a)
            self.source_b_view.set_image(result.registration.image_b)
        self.traditional_view.set_image(result.traditional_image)
        self.poisson_view.set_image(result.poisson_image)
        initial = result.repair_base_image if result.repair_base_image is not None else result.traditional_image
        self.initial_view.set_image(initial)
        self.mask_view.set_image(initial, result.mask.binary_mask if edited_mask is None else edited_mask, shared_pixmap=self.initial_view._image_item.pixmap())
        final_title = ("分身清理成片" if result.metrics.get("dynamic_clone") else
                       "去黑边成片" if result.metrics.get("outpainting") else "AI 结果")
        self.tabs.setTabText(self.tabs.indexOf(self.final_view), final_title)
        self.final_view.set_image(result.final_image if result.has_processed_output else None)
        self.tabs.setCurrentWidget(self.final_view if result.has_processed_output else self.initial_view)
        self.comparison_toggle.setEnabled(True)
        if (pro_report or multi and not result.has_processed_output) and not self.quad_toggle.isChecked():
            self.comparison_baseline.blockSignals(True)
            self.comparison_baseline.setCurrentIndex(2 if pro_report and has_source else 0)
            self.comparison_baseline.blockSignals(False)
            self.comparison_toggle.blockSignals(True)
            self.comparison_toggle.setChecked(True)
            self.comparison_toggle.blockSignals(False)
        self._refresh_comparison()
        self.status_label.setText(f"完成 · {result.metrics['total_seconds']:.2f} 秒 · {result.final_image.shape[1]}×{result.final_image.shape[0]}")
        if audit := result.metrics.get("outpainting"):
            self.status_label.setText(self.status_label.text() +
                                     f" · 去黑边 {audit['outpainted_area_pct']:.1f}%"
                                     f" · 核心区变化 {audit['core_valid_changed_pixels']} px")
        if multi:
            order = result.metrics.get("sequence_order", [])
            if order and all(type(i) is int for i in order) and sorted(order) == list(range(self.sequence_list.count())):
                center = result.metrics.get("sequence_center")
                names = [self.sequence_list.item(i).text() + ("（基准）" if i == center else "") for i in order]
                self.path_label.setText("全景从左至右：" + " → ".join(names))
            self.status_label.setText(self.status_label.text() + " · 已融合全景 · 可在接缝页微调局部蒙版")
        elif result.metrics.get("warp_mode_requested") == "layered_parallax":
            label = "双平面分层对齐" if result.metrics.get("warp_mode_applied") == "layered_parallax" else "双平面证据不足：已回退全局单应"
            self.status_label.setText(self.status_label.text() + " · " + label)
        elif result.metrics.get("warp_mode_requested") == "apap":
            mode = ("APAP 局部配准" if result.metrics.get("warp_mode_applied") == "apap"
                    else "APAP 已回退：使用全局单应性")
            self.status_label.setText(self.status_label.text() + " · " + mode)
        if result.metrics.get("hdr_color_harmony"):
            self.status_label.setText(self.status_label.text() + " · HDR 曝光融合与白平衡对齐")
        elif result.metrics.get("clear_fusion_method") == "optimal_multiband" and not result.metrics['use_ai']:
            self.status_label.setText(self.status_label.text() + " · 避障切缝 + 多频段融合")
        elif result.metrics.get('clear_fusion_enabled') and not result.metrics['use_ai']:
            selection=result.metrics.get('clear_selection')
            detail={'a':'优先保留原图 A 的纹理','b':'优先保留原图 B 的纹理'}.get(selection,'清晰度相近或已经对齐，保持原有融合')
            if result.metrics.get('clear_noise_guard_applied'):detail+=' · 已避开噪点较多的原图'
            self.status_label.setText(self.status_label.text()+' · '+detail)
        if result.metrics.get('repair_revision') and not result.metrics.get('model_id'):
            reason=result.metrics.get('repair_reason')
            detail={'accepted':'已修正局部错位，并保留清晰细节',
                    'already_aligned':'原图已对齐，保留底图',
                    'clear_source_already_selected':'底图已保留可靠纹理，无需重复修复',
                    'insufficient_alignment_gain':'未确认错位改善，已保留底图',
                    'empty_reliable_region':'没有可靠的局部修复区域，已保留底图'}.get(reason,'结构修复完成')
            self.status_label.setText(self.status_label.text()+' · '+detail)
        if result.metrics.get('diffusion_skipped'):
            self.status_label.setText(self.status_label.text()+' · 已保留当前底图，未运行生成修复')
        elif result.metrics.get('diffusion_executed'):
            self.status_label.setText(self.status_label.text()+' · 已运行生成修复，可切换底图比较')
        if result.metrics.get("repair_engine") == "cloud" and result.metrics.get("cloud_repair"):
            locked = result.metrics["cloud_repair"]["protected_changed_pixels"]
            self.status_label.setText(self.status_label.text() + f" · 云端重绘完成 · 保护区变化 {locked} px")
        elif result.metrics.get("auto_router_fallback") == "sdxl_unavailable_kept_base":
            self.status_label.setText(self.status_label.text() + " · 本地模型或 CUDA 不可用，已保留避障底图")
        elif result.metrics.get("repair_engine") == "sdxl_inpaint":
            locked = result.metrics["protected_changed_pixels"]
            self.status_label.setText(self.status_label.text() + f" · 本地 SDXL 1024px · 保护区变化 {locked} px")
        reports = [s["registration_divergence"] for s in result.metrics.get("sequence_stages", [])
                   if s.get("registration_divergence")]
        if result.metrics.get("registration_divergence"):
            reports.append(result.metrics["registration_divergence"])
        if reports:
            risks = [r for r in reports if r.get("warning")]
            large = [r for r in risks if r.get("median_divergence_px") is not None]
            if large:
                r = max(large, key=lambda report: report["median_divergence_px"])
                text = f"配准错配预警：两种估计偏移 {r['median_divergence_px']:.1f} px（阈值 {r.get('threshold_px', 3):g} px），请检查重复纹理与边缘。"
            elif risks:
                text = "配准风险：独立核验证据不足，不能确认两幅图像对齐；请人工检查。"
            else:
                text = "独立配准核验通过"
            self.status_label.setText(self.status_label.text() + " · " + text)
            if risks:
                self.log.appendPlainText(text)
        self.progress_bar.setValue(100)
        if "auto_router_decision" in result.metrics:
            self.status_label.setText(self.status_label.text() + f" · 智能路由：{result.metrics['auto_router_decision']}")
            support = result.metrics.get("auto_router_persistence", {})
            if "confirmed_fraction" in support:
                self.status_label.setText(self.status_label.text() + f" · 持续异常窗占比 {support['confirmed_fraction']:.0%}")
            guard = result.metrics.get("auto_router_guard", {})
            if guard and not guard["accepted"]:
                self.status_label.setText(self.status_label.text() + " · 二次质检已回退底图")
        self._show_defect_overlay()
        if pro_report:
            summary, detail = describe_auto_pro(pro_report)
            self.status_label.setText(self.status_label.text() + " · " + summary)
            self.log.appendPlainText(summary + "\n" + detail)
        elif result.metrics.get("source_auto_pro"):
            self.status_label.setText(self.status_label.text() + " · Pro 成片后期版本，原体检仅对应修改前的像素")
        if self.last_output and not self._restoring:
            self.log.appendPlainText(f"运行记录：{self.last_output.resolve()}")
        self._set_busy(self._is_busy())
        self._commit()
        self._render_quad()

    def _on_error(self, message):
        self._task_error = True
        if self._is_busy() and self.auto_pro.isChecked():
            self.auto_pro.setChecked(False)
        self.task_hint.setText(str(message)[:115])
        self.task_hint.setToolTip(str(message))
        if self.work_mode.currentData() == "batch":
            self.batch_page.summary.setText(str(message)[:100])
        self.status_label.setText("处理未完成，详情见运行记录")
        self.progress_bar.setValue(0)
        self.log.appendPlainText(message)

    def _reset_mask(self):
        if self.result:
            self._sync_config()
            if self.auto_router.isChecked() and self.result.auto_repair_mask is not None:
                self.mask_view.set_image(self.initial_view._image, self.result.auto_repair_mask,
                                         shared_pixmap=self.initial_view._image_item.pixmap())
                self._commit()
                return
            if self.result.seam_mask is not None:
                allowed = self.result.repair_region if self.result.repair_region is not None else self.result.registration.overlap_mask
                mask = repair_mask_from_line(self.result.seam_mask, allowed, self.config["mask"], "optimal_multiband")
            elif self.result.metrics.get("sequence_count",2)>2:
                mask = self.result.mask
            else:
                mask = generate_seam_mask(self.result.registration, self.config["mask"])
            self.mask_view.set_image(self.initial_view._image, mask.binary_mask,
                                     shared_pixmap=self.initial_view._image_item.pixmap())
            self._commit()

    def _set_brush_mode(self, erase):
        """Keep the editing mode visible while preserving the existing mask API."""
        self.mask_view.set_brush(self.brush_size.value(), erase)
        self.paint_button.setChecked(not erase)
        self.erase_button.setChecked(erase)
        self.status_label.setText("接缝编辑 · 橡皮擦除模式" if erase else "接缝编辑 · 画笔添加模式")

    def _save(self):
        if self.quad_toggle.isChecked() or self.tabs.currentWidget() is self.final_view:
            self._save_result()
        else:
            self._export_image(self.tabs.currentWidget()._image)

    def _save_result(self):
        if self.result is not None:
            self._export_finished(self.result.final_image)

    def _export_external(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择独立成片", "", "图片 (*.png *.jpg *.jpeg *.tif *.tiff *.webp)")
        if path:
            try:
                self._export_finished(read_image(path), source=Path(path))
            except Exception as exc:
                self._on_error(str(exc))

    def _export_finished(self, image, *, source=None):
        self._export_image(image, upright_mode=self.upright_mode.currentData(),
                           color_preset=self.color_preset.currentData(), source=source)

    def _export_image(self, image, *, upright_mode="off", color_preset="natural", source=None):
        if image is None:
            self._on_error("当前页没有可导出的图片。")
            return
        self._refresh_preferences()
        folder = Path(self._prefs.get("output_dir") or "")
        jpg = self._prefs.get("export_format") == "JPG"
        options = "JPEG (*.jpg);;PNG (*.png)" if jpg else "PNG (*.png);;JPEG (*.jpg)"
        path, kind = QFileDialog.getSaveFileName(self, "导出原始分辨率图片", str(folder / "looma-panorama"),
                                                 options + ";;" + _SPHERE_FILTER)
        if path:
            try:
                if not Path(path).suffix:
                    path += ".jpg" if kind in ("JPEG (*.jpg)", _SPHERE_FILTER) else ".png"
                if source is not None and Path(path).resolve() == source.resolve():
                    raise ValueError("请为导出副本选择另一个文件；不会改写独立成片原件。")
                if upright_mode != "off":
                    if kind == _SPHERE_FILTER:
                        raise ValueError("Photo Sphere 必须保留球面投影，请关闭平面建筑扶正。")
                    from .upright_geometry import auto_upright_perspective
                    image, report = auto_upright_perspective(image, mode=upright_mode)
                    if not report["applied"]:
                        self.log.appendPlainText("未改变几何：" + report["reason"])
                if color_preset != "natural":
                    from .pano_postprocess import apply_color_preset
                    image = apply_color_preset(image, color_preset)
                if kind == _SPHERE_FILTER:
                    # Only the explicit sphere export is an assertion of projection;
                    # a wide stitched canvas (even a 2:1 one) isn't necessarily 360°.
                    from .pano_postprocess import export_photo_sphere
                    export_photo_sphere(image, path)
                else:
                    write_image(path, image)
                self.task_hint.setText(f"已保存：{Path(path).name}")
                self.task_hint.setToolTip(str(path))
                self.log.appendPlainText(f"已导出：{path}")
            except Exception as exc:
                self._on_error(str(exc))

    def _open_run(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开本机或 GPU 返回的运行记录", "", "运行记录 (run.json)")
        if path:
            try:
                result, report = load_run(path)
                self.auto_pro.setChecked(False)
                self._pick_mode("multi" if result.metrics.get("sequence_count", 2) > 2 else "pair")
                self.history.clear()
                self.config = load_config(overrides=report["config"])
                self.pipeline = StitchPipeline(self.config)
                self.image_a_path = str(Path(path).parent / "input_a.png")
                self.image_b_path = str(Path(path).parent / "input_b.png")
                self.sequence_list.clear()
                for name, artifact in sorted(report["artifacts"].items()):
                    if name.startswith("sequence_"):
                        source_path = str(Path(path).parent / artifact["file"])
                        item = QListWidgetItem(artifact["file"])
                        item.setData(Qt.UserRole, source_path)
                        item.setToolTip(source_path)
                        self.sequence_list.addItem(item)
                self.sequence_group.setVisible(self.sequence_list.count() > 2)
                if self.sequence_list.count() > 2:
                    self.image_a_path = self.sequence_list.item(0).data(Qt.UserRole)
                    self.image_b_path = self.sequence_list.item(self.sequence_list.count() - 1).data(Qt.UserRole)
                self.last_output = Path(path).parent
                self._load_controls()
                self._on_result(result)
                if not result.metrics.get("sequence_order"):
                    self.path_label.setText(f"已打开：{path}")
                self._set_busy(False)
            except Exception as exc:
                self._on_error(str(exc))

    def _import_config(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入配置", "", "YAML (*.yaml *.yml)")
        if path:
            try:
                self.config = load_config(path)
                self.auto_pro.setChecked(False)
                self.pipeline.config = self.config
                self._load_controls()
                if self.result is not None:
                    self._sequence_reordered()
                    self.status_label.setText("已导入配置，请重新配准生成底图。")
            except Exception as exc:
                self._on_error(str(exc))

    def _export_config(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出配置", "looma-config.yaml", "YAML (*.yaml)")
        if path:
            try:
                self._sync_config()
                Path(path).write_text(yaml.safe_dump(self.config, allow_unicode=True, sort_keys=False), encoding="utf-8")
            except Exception as exc:
                self._on_error(str(exc))

    def _export_job(self):
        if self.result is None:
            return
        if self.result.has_auto_pro_geometry:
            self._on_error("Pro 成片不能用手动配置导出修缝任务；请关闭 Pro 开关并重新配准。")
            return
        if (self.outpaint_mode.currentData() == "cloud_gpt26" or
                (not self.auto_router.isChecked() and self.repair_engine.currentData() == "cloud")):
            self.status_label.setText("GPU 任务仅接受本地引擎，请切换至本地扩散后导出。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出 GPU 任务", "looma-job.zip", "ZIP (*.zip)")
        if not path:
            return
        try:
            self._sync_config()
            mask = self.mask_view.mask
            if mask is None or not np.any(mask):
                raise ValueError("请先选择需要修复的接缝区域。")
            config = deepcopy(self.config)
            if config["auto_router"]["enabled"]:
                config["auto_router"]["policy"] = "local_only"
                config["inpainting"]["engine"] = "sdxl_inpaint"
            config["inpainting"].update(device="cuda", allow_cpu=False)
            # A local Windows model path is not usable on a hosted Linux runtime.
            if Path(config["inpainting"]["model_id"]).exists():
                config["inpainting"]["model_id"] = load_config()["inpainting"]["model_id"]
                config["inpainting"]["revision"] = load_config()["inpainting"]["revision"]
            if config["inpainting"]["engine"] == "sdxl_inpaint":
                from .sdxl_inpainting import MODELS
                profile = config["inpainting"]["sdxl"]
                if Path(profile["model_id"]).exists():
                    profile["model_id"], profile["revision"] = MODELS["sdxl"]
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                for name, image in (("a.png", self.result.registration.image_a),
                                    ("b.png", self.result.registration.image_b), ("mask.png", mask)):
                    ok, encoded = cv2.imencode(".png", image)
                    if not ok:
                        raise ValueError("无法编码输入图片。")
                    archive.writestr(name, encoded.tobytes())
                prepared_folder=self.output_root / "gpu-tasks" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                save_run(prepared_folder,self.result,self.config)
                for artifact in prepared_folder.iterdir():
                    if artifact.is_file():
                        archive.write(artifact,"prepared/"+artifact.name)
                manifest = {"schema_version": 1, "description": "User selected image pair and seam mask; preserved prepared geometry.",
                            "cases": [{"id": "user_pair", "category": "user", "kind": "user_capture",
                                       "source_id": "user_pair", "image_a": "a.png", "image_b": "b.png", "mask": "mask.png",
                                       "prepared_run":"prepared/run.json"}]}
                archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
                archive.writestr("config.yaml", yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
            self.log.appendPlainText(f"已导出 GPU 任务：{path}。在免费 GPU 笔记本上传此文件运行，下载结果后打开 run.json。")
        except Exception as exc:
            self._on_error(str(exc))

    def closeEvent(self, event):
        if self.video_dialog is not None and self.video_dialog.worker is not None:
            self._closing = True
            self.video_dialog.close()
            event.ignore()
        elif self._is_busy():
            self._closing = True
            self._cancel()
            event.ignore()
        else:
            self.web_launcher.close()
            if self._demo_dir is not None:
                self._demo_dir.cleanup()
                self._demo_dir = None
            event.accept()


StitchWindow = MainWindow
LoomaStudio = MainWindow
XiyuanStudio = MainWindow  # legacy Python API


def main():
    if "--self-check" in sys.argv[1:]:
        from .studio_self_check import main as self_check_main
        return self_check_main([arg for arg in sys.argv[1:] if arg != "--self-check"])
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
