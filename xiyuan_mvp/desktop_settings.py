"""Three local configuration pages for the model-free desktop distribution."""
from __future__ import annotations

from concurrent.futures import Future
from threading import Thread

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QTabWidget, QVBoxLayout, QWidget)

from . import __version__, engine_settings as settings
from .desktop_theme import STYLE
from .desktop_workspace import label


def _text(text, name="muted"):
    widget = label(text, name)
    widget.setWordWrap(True)
    widget.setTextFormat(Qt.PlainText)
    return widget


def _row(*widgets):
    row = QHBoxLayout()
    row.setSpacing(8)
    for item in widgets:
        row.addWidget(item)
    return row


def _btn(title, callback, name="secondaryAction"):
    b = QPushButton(title)
    b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    b.setAutoDefault(False)
    b.clicked.connect(callback)
    return b


def _field(layout, title, widget, extra=None):
    heading = _text(title, "fieldCaption")
    heading.setBuddy(widget)
    layout.addWidget(heading)
    if extra is None:
        layout.addWidget(widget)
    else:
        row = _row(widget, extra)
        row.setStretch(0, 1)
        layout.addLayout(row)
    widget.setAccessibleName(title)


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("设置与 AI 引擎配置 · Looma Studio")
        self.setModal(True)
        self.resize(664, 584)
        self.setStyleSheet(STYLE + """
            QLabel#fieldCaption { color: #d9ddd2; font-weight: bold; font-size: 13px; }
            QLabel#settingsTitle { color: #f1efdf; font-size: 25px; font-weight: bold; }
            QFrame#engineStatus { background: #253532; border: 1px solid #41554b; border-radius: 5px; }
            QTabBar::tab { padding: 8px 16px; }
            QLineEdit, QComboBox { min-height: 23px; }
        """)
        self.initial = settings.snapshot()
        self.pending = None
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self._poll)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(8)
        layout.addWidget(_text("LOOMA   /   ENGINE ROOM", "goldCaps"))
        layout.addWidget(_text("设置与 AI 引擎配置", "settingsTitle"))
        layout.addWidget(_text("拼接本身无需配置。在这里连接可选的精修引擎，或调整成片导出。"))
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._cloud()
        self._gpu()
        self._general()
        self.tabs.currentChanged.connect(self._tab_changed)
        self.feedback = _text("设置仅保存在此电脑的当前用户账户。")
        self.feedback.setMinimumHeight(35)
        bottom = _row(self.feedback, _btn("取消", self.reject), _btn("保存设置", self._save, "goldButton"))
        bottom.setStretch(0, 1)
        layout.addLayout(bottom)

    def _page(self, title):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(6)
        self.tabs.addTab(w, title)
        return lay

    def _cloud(self):
        lay = self._page("01   云端 AI")
        box = QFrame(objectName="engineStatus")
        badge = QVBoxLayout(box)
        badge.setContentsMargins(12, 7, 12, 7)
        self.status = _text("", "fieldCaption")
        self._status()
        badge.addWidget(self.status)
        lay.addWidget(box)
        self.url = QLineEdit(self.initial["base_url"])
        self.url.setPlaceholderText("https://api.openai.com/v1 或兼容服务地址")
        _field(lay, "接口地址  /  Base URL", self.url)
        self.models = QComboBox()
        self.models.setEditable(True)
        self.models.addItems(["gpt-image-2.6-sunburst", "gpt-image-2.6-flare", "gpt-image-1"])
        self.models.setCurrentText(self.initial["model"])
        _field(lay, "模型名称  /  Model", self.models)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("输入自己的密钥；留空保留原密钥")
        self.reveal = _btn("显示", self._toggle_key)
        self.reveal.setCheckable(True)
        _field(lay, "API 密钥  /  API Key", self.key_edit, self.reveal)
        lay.addWidget(_text("只测试模型列表，不上传照片、不消耗生图额度。实际精修时才会询问外网与费用。"))
        lay.addStretch()
        self.test_button = _btn("测试配置连通性", self._test)
        self.clear_button = _btn("清空本地密钥", self._clear, "accentAction")
        row = _row(self.test_button, self.clear_button)
        row.addStretch()
        lay.addLayout(row)

    def _gpu(self):
        lay = self._page("02   本地 GPU")
        lay.addWidget(_text("本地离线 PyTorch  ·  建议 NVIDIA 8 GB 及以上", "fieldCaption"))
        lay.addWidget(_text("没有独立 N 卡也能用。几何、光流、HDR、360° 与视频拼接都可以纯 CPU 离线运行。"))
        self.python = QLineEdit(self.initial["python_path"])
        self.python.setPlaceholderText("选择装有 CUDA 版 PyTorch 和同版 Looma 的 python.exe")
        _field(lay, "运行环境  /  Python", self.python, _btn("选择文件…", self._python_picker))
        self.weights = QLineEdit(self.initial["model_dir"])
        self.weights.setPlaceholderText("含 model_index.json 的 SDXL 修复模型或本地 Hub 缓存")
        _field(lay, "离线模型目录", self.weights, _btn("选择目录…", lambda: self._directory(self.weights)))
        lay.addWidget(_text("首次安装：在匹配版本的源码根目录，激活 CUDA 环境，再运行复制的命令。便携包不含权重。"))
        self.gpu_note = _text("尚未检测本地环境。", "helpCard")
        lay.addWidget(self.gpu_note)
        lay.addStretch()
        self.probe_button = _btn("一键检测本地 GPU 环境", self._probe)
        row = _row(self.probe_button, _btn("复制安装命令", self._copy))
        row.addStretch()
        lay.addLayout(row)

    def _general(self):
        lay = self._page("03   常规与关于")
        self.output = QLineEdit(self.initial["output_dir"])
        self.output.setPlaceholderText("不指定则使用工作台默认位置")
        _field(lay, "默认成片输出目录", self.output, _btn("选择目录…", lambda: self._directory(self.output)))
        self.format = QComboBox()
        self.format.addItem("PNG  ·  无损", "PNG")
        self.format.addItem("JPG  ·  高画质", "JPG")
        self.format.setCurrentIndex(self.format.findData(self.initial["export_format"]))
        _field(lay, "默认图片格式", self.format)
        lay.addSpacing(12)
        lay.addWidget(_text(f"Looma Studio {__version__}", "panelHeading"))
        lay.addWidget(_text("工作台可以随身带走，密钥不会跟着走。换一台电脑时，用自己的账户重新配置即可。"))
        lay.addStretch()
        row = _row(_btn("打开本地配置目录", self._open))
        row.addStretch()
        lay.addLayout(row)

    def _status(self):
        self.status.setText("● 云端 AI 已就绪（已读取本机密钥）" if self.initial["configured"]
                            else "○ 未配置（可 100% 离线使用全部几何与光流功能）")

    def _toggle_key(self):
        visible = self.reveal.isChecked()
        self.key_edit.setEchoMode(QLineEdit.Normal if visible else QLineEdit.Password)
        self.reveal.setText("隐藏" if visible else "显示")

    def _directory(self, field):
        path = QFileDialog.getExistingDirectory(self, "选择本机目录", field.text())
        if path:
            field.setText(path)

    def _python_picker(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 PyTorch 的 Python", self.python.text(),
                                              "Python (python*.exe);;所有文件 (*)")
        if path:
            self.python.setText(path)

    def _copy(self):
        QApplication.clipboard().setText(settings.INSTALL)
        self.feedback.setText("已复制，在 GPU 环境的同版源码根目录运行。")

    def _open(self):
        try:
            settings.open_config_dir()
        except (ValueError, OSError):
            self.feedback.setText("无法打开用户配置目录，请检查系统权限。")

    def _clear(self):
        if QMessageBox.question(self, "清空本机密钥", "立即删除当前接口的已存密钥？离线功能不受影响。",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            self.initial.update(settings.clear_key(base_url=self.initial["base_url"]))
        except (OSError, ValueError):
            self.feedback.setText("未能清除凭据，请检查本机账户。")
            return
        self.key_edit.clear()
        self._status()
        self.feedback.setText("已清空本地密钥。")

    def _test(self):
        base, key = self.url.text(), self.key_edit.text()
        self._job(lambda: settings.test_connection(base, key), self.feedback)

    def _probe(self):
        python, directory = self.python.text(), self.weights.text()
        self._job(lambda: settings.probe_gpu(python, directory), self.gpu_note)

    def _tab_changed(self, index):
        if index == 1 and not getattr(self, "_detected", False):
            self._detected = True
            guess = settings.find_python()
            if not self.python.text() and guess:
                # Show the candidate without silently enrolling it on an unrelated save.
                self.python.setPlaceholderText("候选环境：" + guess)
                self.python.setToolTip(guess)
            def hardware():
                m = settings._nvidia_memory()
                return {"message": (f"检测到 NVIDIA 显存 {m/1024:.1f} GB。" if m else "未检测到 NVIDIA 显卡。")
                        + "点击检测按钮验证 PyTorch。"}
            if self.pending is None:
                self._job(hardware, self.gpu_note)

    def _job(self, work, label):
        if self.pending is not None:
            return
        future = Future()
        def run():
            try:
                future.set_result(work())
            except Exception:
                future.set_result({"message": "未能完成检测，请检查本机配置。"})
        self.pending = future, label
        label.setText("正在检测，请稍候…")
        self.test_button.setEnabled(False)
        self.probe_button.setEnabled(False)
        Thread(target=run, name="LoomaSettingsProbe", daemon=True).start()
        self.timer.start()

    def _poll(self):
        if self.pending and self.pending[0].done():
            future, label = self.pending
            self.pending = None
            result = future.result()
            label.setText(result["message"])
            if label is self.gpu_note and not self.python.text() and result.get("ok") and result.get("python_path"):
                self.python.setText(result["python_path"])
            self.timer.stop()
            self.test_button.setEnabled(True)
            self.probe_button.setEnabled(True)

    def _save(self):
        values = dict(base_url=self.url.text(), model=self.models.currentText(), python_path=self.python.text(),
                      model_dir=self.weights.text(), output_dir=self.output.text(), export_format=self.format.currentData())
        changed = {k: v for k, v in values.items() if v != self.initial[k]}
        key = self.key_edit.text()
        if key:
            # Never bind a newly typed key to another client's newer endpoint.
            changed["base_url"] = self.url.text()
        try:
            settings.save_settings(**changed, api_key=key,
                                   expected_base_url=self.initial["base_url"] if key or "base_url" in changed else None)
        except ValueError as exc:
            self.feedback.setText(str(exc))  # engine validation messages never contain field values
            return
        except OSError:
            self.feedback.setText("无法写入当前用户的设置。")
            return
        self.accept()

    def done(self, result):
        self.key_edit.clear()
        self.timer.stop()
        self.pending = None
        super().done(result)
