"""Visual primitives for the desktop darkroom. No capture data or stitch state lives here."""
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath,
                           QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import (QCheckBox, QComboBox, QProgressBar, QButtonGroup, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)


def label(text, name="muted"):
    item = QLabel(text)
    item.setObjectName(name)
    return item


def frame(name):
    item = QFrame()
    item.setObjectName(name)
    return item


def button(text, hint, callback, *, glyph=None, name=None):
    item = QPushButton(text)
    if name:
        item.setObjectName(name)
    if glyph:
        item.setIcon(icon(glyph, "#193126" if name in ("goldButton", "smartAutoPro") else "#bfcec8"))
        item.setIconSize(QSize(18, 18))
    item.setToolTip(hint)
    item.setCursor(Qt.PointingHandCursor)
    item.clicked.connect(callback)
    return item


def icon(shape, color="#dfe6e1"):
    """Resolution-independent line icons; don't depend on platform emoji fonts."""
    pix = QPixmap(72, 72)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(3, 3)
    p.setPen(QPen(QColor(color), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))

    def lines(points):
        p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
    if shape == "brand":
        for y, fill in ((15, "#6f9e89"), (11, "#99b8a6"), (7, "#e3b779")):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(fill))
            p.drawPolygon(QPolygonF([QPointF(1, y), QPointF(12, y-6), QPointF(23, y), QPointF(12, y+6)]))
    elif shape == "globe":
        p.drawEllipse(QRectF(3, 3, 18, 18))
        p.drawEllipse(QRectF(8.2, 3, 7.6, 18))
        p.drawLine(4, 12, 20, 12)
    elif shape in ("next", "down", "done"):
        lines({"next": [(9, 5), (16, 12), (9, 19)], "down": [(5, 9), (12, 16), (19, 9)],
               "done": [(4, 12), (10, 18), (20, 6)]}[shape])
    elif shape == "folder":
        lines([(3, 9), (3, 6), (9, 6), (11, 8), (19, 8), (19, 10)])
        lines([(3, 10), (21, 10), (18, 19), (4, 19), (3, 10)])
    elif shape == "settings":
        for x, y in ((7, 7), (17, 15)):
            p.drawLine(3, y, x-3, y)
            p.drawEllipse(QRectF(x-2.5, y-2.5, 5, 5))
            p.drawLine(x+3, y, 21, y)
    elif shape == "spark":
        lines([(10, 4), (12, 10), (18, 12), (12, 14), (10, 20), (8, 14), (2, 12), (8, 10), (10, 4)])
        p.drawLine(18, 3, 18, 8)
        p.drawLine(16, 5, 20, 5)
    elif shape == "play":
        p.setBrush(QColor(color))
        p.drawPolygon(QPolygonF([QPointF(7, 5), QPointF(19, 12), QPointF(7, 19)]))
    elif shape == "save":
        lines([(12, 3), (12, 15), (7, 10)])
        lines([(12, 15), (17, 10)])
        lines([(4, 15), (4, 20), (20, 20), (20, 15)])
    p.end()
    return QIcon(pix)


def card(number, title, english):
    widget = frame("stepCard")
    col = QVBoxLayout(widget)
    col.setContentsMargins(14, 11, 14, 11)
    col.setSpacing(7)
    line = QHBoxLayout()
    line.setSpacing(9)
    n = label(number, "stepNumber")
    n.setAlignment(Qt.AlignCenter)
    n.setFixedSize(28, 23)
    line.addWidget(n)
    line.addWidget(label(title, "stepTitle"))
    line.addStretch()
    line.addWidget(label(english, "smallCaps"))
    col.addLayout(line)
    return widget, col


def header(window, layout, file_menu):
    bar = frame("heroHeader")
    row = QHBoxLayout(bar)
    row.setContentsMargins(16, 10, 12, 10)
    row.setSpacing(9)
    mark = QLabel()
    mark.setPixmap(icon("brand").pixmap(34, 34))
    row.addWidget(mark)
    row.addWidget(label("Looma Studio", "wordMark"))
    row.addWidget(label("织幕", "brandCN"))
    row.addStretch(1)
    capsule = frame("segmented")
    nav = QHBoxLayout(capsule)
    nav.setContentsMargins(3, 3, 3, 3)
    nav.setSpacing(2)
    modes = QButtonGroup(bar)
    window.mode_buttons = {}
    for key, title in (("pair", "双图拼接"), ("multi", "多图全景"), ("video", "视频变全景"), ("batch", "批量处理")):
        b = button(title, "切换到" + title, lambda checked=False, k=key: window._pick_mode(k), name="modeTab")
        b.setCheckable(True)
        modes.addButton(b)
        nav.addWidget(b)
        window.mode_buttons[key] = b
    row.addWidget(capsule)
    row.addStretch(1)
    window.header_demo = button("示例库", "从五种拍摄难题中选择一组，立即离线拼接", window._open_demo_library, glyph="spark")
    window.header_web = button("网页工作台", "在默认浏览器中打开本机四页工作台", window.web_launcher.open, glyph="globe")
    window.settings_button = button("设置与 AI 配置", "配置云端 GPT、本地 GPU 与默认导出", window._open_settings,
                                    glyph="settings", name="settingsEntry")
    row.addWidget(window.header_demo)
    row.addWidget(window.header_web)
    row.addWidget(window.settings_button)
    more = QPushButton("更多")
    more.setMenu(file_menu)
    more.setAccessibleName("更多文件操作与关于")
    row.addWidget(more)
    layout.addWidget(bar)


class WelcomeHero(QFrame):
    """The actual bundled panorama, matted and captioned like a photographic print."""
    def __init__(self):
        super().__init__()
        self.photo = QPixmap(str(Path(__file__).with_name("web_demo") / "kloofendal.jpg"))
        self.setMinimumHeight(172)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        col = QVBoxLayout(self)
        col.setContentsMargins(28, 19, 28, 21)
        top = QHBoxLayout()
        top.addWidget(label("LOOMA     /     FIELD NOTES", "heroPlate"))
        top.addStretch()
        top.addWidget(label("PLATE  01     ·     KLOOFENDAL", "heroPlate"))
        col.addLayout(top)
        col.addStretch()
        col.addWidget(label("全 景 拼 接     /     PANORAMA", "heroKicker"))
        self.title = label("欢迎使用 Looma Studio · 织幕", "welcomeTitle")
        col.addWidget(self.title)
        self.subtitle = label("拖入两张有重叠的照片，或点下方按钮 3 秒体验无缝全景拼接", "welcomeSub")
        self.subtitle.setWordWrap(True)
        col.addWidget(self.subtitle)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.SmoothPixmapTransform | QPainter.Antialiasing)
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h+10), 9, 9)
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor("#202e2c"))
        if not self.photo.isNull():
            # Frame the buildings around the horizon; omit the equirectangular poles.
            sw = min(1200., float(self.photo.width()))
            sh = min(self.photo.height(), sw*h/max(w, 1))
            sw = min(sw, sh*w/max(h, 1))
            src = QRectF((self.photo.width()-sw)*.5, self.photo.height()*.46 - sh/2, sw, sh)
            p.drawPixmap(QRectF(self.rect()), self.photo, src)
        shade = QLinearGradient(0, 0, 0, h)
        for at, rgba in ((0, (11, 22, 23, 105)), (.38, (16, 26, 27, 15)),
                         (.72, (13, 24, 26, 192)), (1, (15, 26, 28, 248))):
            shade.setColorAt(at, QColor(*rgba))
        p.fillRect(self.rect(), shade)
        # Two viewfinders explain the required photo overlap at a glance.
        # Kept above the headline, sized in proportion to the print.
        if h > 220 and w > 500:
            fw, fh = w*.235, min(h*.35, 136.)
            x, y = w*.45, h*.30
            for i, tag in enumerate(("A", "B")):
                xx = x + i*fw*.62
                yy = y + i*8
                pen = QColor("#f4dfb7" if i == 0 else "#dfede0")
                pen.setAlpha(210)
                p.setPen(QPen(pen, 1.1))
                p.setBrush(Qt.NoBrush)
                p.drawRect(QRectF(xx, yy, fw, fh))
                p.fillRect(QRectF(xx, yy, 20, 17), QColor("#22312d"))
                p.setFont(QFont("Consolas", 8, QFont.Bold))
                p.drawText(QRectF(xx, yy, 20, 17), Qt.AlignCenter, tag)
        p.end()


def welcome(window):
    pane = frame("welcomePage")
    col = QVBoxLayout(pane)
    col.setContentsMargins(1, 1, 1, 1)
    col.setSpacing(0)
    window.welcome_hero = WelcomeHero()
    col.addWidget(window.welcome_hero, 4)
    body = QWidget()
    v = QVBoxLayout(body)
    v.setSpacing(13)
    v.setContentsMargins(25, 18, 25, 18)
    steps = QHBoxLayout()
    steps.setSpacing(7)
    for i, title, en in (("01", "选两张有重叠的照片", "SELECT"),
                         ("02", "点一键智能拼接", "STITCH"), ("03", "滑块对比并保存成品", "EXPORT")):
        tile = frame("guideStep")
        t = QVBoxLayout(tile)
        t.setContentsMargins(12, 9, 10, 9)
        t.setSpacing(4)
        t.addWidget(label(f"{i}    /    {en}", "goldCaps"))
        guide = label(title, "guideTitle")
        if i == "01":
            window.first_guide = guide
        t.addWidget(guide)
        steps.addWidget(tile, 1)
    v.addLayout(steps)
    zone = frame("dropZone")
    drop = QVBoxLayout(zone)
    drop.setContentsMargins(8, 13, 8, 12)
    caption = label("将照片拖到这里，或从下面开始", "dropTitle")
    caption.setAlignment(Qt.AlignCenter)
    drop.addWidget(caption)
    actions = QHBoxLayout()
    actions.addStretch()
    window.library_button = button("试用示例库", "离线体验五种场景，选好立即拼接", window._open_demo_library,
                                   glyph="spark", name="goldButton")
    window.demo_button = button("快拼经典庭院", "不选场景，直接拼好第一张全景", lambda: window._try_demo("courtyard"))
    window.choose_pair_button = button("选择两张照片开始拼接", "在同一个文件框中选中两张有重叠的照片",
                                       window._pick_photos, glyph="folder", name="largeButton")
    for b in (window.library_button, window.demo_button, window.choose_pair_button):
        actions.addWidget(b)
    actions.addStretch()
    drop.addLayout(actions)
    v.addWidget(zone)
    links = QHBoxLayout()
    links.addStretch()
    window.web_button = button("网页工作台 · 画笔 / 360°",
                               "在默认浏览器中打开本机工作台，照片无需上传到互联网", window.web_launcher.open,
                               glyph="globe", name="webLink")
    links.addWidget(window.web_button)
    window.welcome_settings = button("设置与 AI 引擎", "使用自己的云端账户或本地显卡", window._open_settings,
                                     glyph="settings", name="webLink")
    links.addWidget(window.welcome_settings)
    links.addStretch()
    v.addLayout(links)
    col.addWidget(body)
    return pane

def sidebar(window):
    """Three fixed-priority workflows; specialist controls follow in a closed drawer."""
    w = window
    panel = QWidget()
    col = QVBoxLayout(panel)
    col.setContentsMargins(0, 0, 4, 0)
    col.setSpacing(10)
    heading = QHBoxLayout()
    heading.addWidget(label("工作流程", "panelHeading"))
    heading.addStretch()
    w.workflow_hint = label("WORKFLOW    /    01", "workflowHint")
    heading.addWidget(w.workflow_hint)
    col.addLayout(heading)

    first, v = card("01", "导入素材", "IMPORT")
    row = QHBoxLayout()
    w.pick_button = button("选择两张照片", "一次选两张照片；可在更多菜单分别更换 A 或 B", w._pick_photos, glyph="folder")
    w.side_demo = button("示例库", "选择一组本地照片，立即开始拼接", w._open_demo_library, glyph="spark")
    row.addWidget(w.pick_button, 3)
    row.addWidget(w.side_demo, 2)
    v.addLayout(row)
    w.material_label = label("未选择照片", "materialLabel")
    w.material_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    v.addWidget(w.material_label)
    col.addWidget(first)

    second, v = card("02", "一键开始", "STITCH")
    w.auto_pro = button("一键智能拼接（推荐）", "自动对齐照片并消除拼缝，全程在本机计算",
                        w._toggle_auto_pro, glyph="play", name="smartAutoPro")
    w.auto_pro.setCheckable(True)
    w.auto_pro.setAccessibleName("一键 Pro 智能模式（自动诊断并启用所需引擎）")
    v.addWidget(w.auto_pro)
    w.multi_start = button("生成多图全景", "自动排序、对齐并拼成长图", lambda: w._start(False),
                           glyph="play", name="smartMulti")
    v.addWidget(w.multi_start)
    w.progress_bar = QProgressBar()
    w.progress_bar.setObjectName("taskProgress")
    w.progress_bar.setRange(0, 100)
    w.progress_bar.setTextVisible(False)
    w.progress_bar.setFixedHeight(4)
    v.addWidget(w.progress_bar)
    w.task_hint = label("先选照片，或直接试玩示例。", "taskHint")
    w.task_hint.setWordWrap(True)
    v.addWidget(w.task_hint)
    w.cancel_button = button("取消当前任务", "停止当前计算，保留输入", w._cancel, name="cancelAction")
    v.addWidget(w.cancel_button)
    col.addWidget(second)

    third, v = card("03", "对比与导出", "EXPORT")
    w.comparison_toggle = QCheckBox("左右滑块对比原图")
    w.comparison_toggle.setObjectName("featureCheck")
    w.comparison_toggle.setToolTip("拖动分界线：左看原图，右看拼接成品；高级区可切换对照图")
    v.addWidget(w.comparison_toggle)
    w.quick_export_button = button("保存拼接成品", "选择位置，按原始分辨率保存 PNG 或 JPEG",
                                   w._save_result, glyph="save", name="secondaryAction")
    w.quick_export_button.setIcon(icon("save", "#292018"))
    w.quick_export_button.setProperty("exportResult", True)
    v.addWidget(w.quick_export_button)
    ai = QHBoxLayout()
    ai.setSpacing(5)
    w.quick_seam = button("AI 局部精修", "仅修改当前成片的接缝区域", lambda: w._quick_retouch("seam"), glyph="spark")
    w.quick_border = button("无损去黑边", "仅填补原始相机未覆盖的边缘", lambda: w._quick_retouch("border"))
    ai.addWidget(w.quick_seam, 1)
    ai.addWidget(w.quick_border, 1)
    v.addLayout(ai)
    setup = QHBoxLayout()
    w.ai_ready_label = label("", "taskHint")
    w.ai_ready_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    setup.addWidget(w.ai_ready_label, 1)
    w.quick_engine = QComboBox()
    w.quick_engine.addItem("使用云端 AI", "cloud")
    w.quick_engine.addItem("使用本地 GPU", "local")
    w.quick_engine.setAccessibleName("本次精修使用的引擎")
    w.quick_engine.currentIndexChanged.connect(w._update_quick_engine)
    w.quick_engine.hide()
    setup.addWidget(w.quick_engine, 1)
    w.ai_settings_link = button("去配置", "打开 AI 引擎设置", w._open_settings, glyph="settings", name="configLink")
    setup.addWidget(w.ai_settings_link)
    v.addLayout(setup)
    col.addWidget(third)
    w.advanced_toggle = button("展开高级算法与人工修缝参数", "展开或收起手动配准、画笔、修缝和运行记录",
                               w._set_advanced, glyph="next", name="advancedToggle")
    w.advanced_toggle.setCheckable(True)
    col.addWidget(w.advanced_toggle)
    w.advanced_panel = frame("advancedPanel")
    controls = QVBoxLayout(w.advanced_panel)
    controls.setContentsMargins(2, 4, 2, 4)
    w.advanced_settings = button("设置与 AI 引擎配置", "云端接口、本地显卡与导出偏好", w._open_settings,
                                 glyph="settings", name="settingsEntry")
    controls.addWidget(w.advanced_settings)
    col.addWidget(w.advanced_panel)
    w.advanced_panel.hide()
    col.addStretch(1)
    return panel, controls


def viewer(window):
    w = window
    pane = frame("viewerFrame")
    col = QVBoxLayout(pane)
    col.setContentsMargins(1, 1, 1, 1)
    col.setSpacing(0)
    top = QHBoxLayout()
    top.setContentsMargins(17, 12, 17, 12)
    w.canvas_title = label("素材预览", "viewerTitle")
    top.addWidget(w.canvas_title)
    top.addStretch()
    w.canvas_meta = label("", "smallCaps")
    top.addWidget(w.canvas_meta)
    col.addLayout(top)
    col.addWidget(w.canvas_stack, 1)
    film = frame("footerBar")
    line = QHBoxLayout(film)
    line.setContentsMargins(12, 8, 12, 8)
    line.setSpacing(6)
    line.addWidget(label("底片带", "filmLabel"))
    w.film_buttons = []
    for title, target in (("原图 A", w.source_a_view), ("原图 B", w.source_b_view), ("拼接成品", None)):
        b = button(title, "查看" + title, lambda checked=False, page=target: w._show_film(page),
                   name="sourceChip")
        b.setCheckable(True)
        b.setIconSize(QSize(43, 30))
        line.addWidget(b)
        w.film_buttons.append(b)
    line.addStretch()
    w.compare_hint = label("", "muted")
    line.addWidget(w.compare_hint)
    col.addWidget(film)
    return pane


class DemoLibrary(QDialog):
    """Five real input previews; every card is one keyboard-accessible action."""
    chosen = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        from .builtin_demos import DEMOS, load_demo_pair
        from .gui import _to_qimage

        self.setWindowTitle("精选示例库 · Looma Studio")
        self.setWindowModality(Qt.WindowModal)
        self.setMinimumWidth(560)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 19, 22, 18)
        outer.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(label("FIELD LIBRARY    /    01—05", "goldCaps"))
        head.addStretch()
        head.addWidget(label("离线可用  ●", "libraryStatus"))
        outer.addLayout(head)
        outer.addWidget(label("精选五组 · 拼接示例库", "libraryTitle"))
        outer.addWidget(label("从一条砖缝，到一片山野。点选照片，立即开始拼接。", "muted"))
        outer.addSpacing(3)
        self.buttons = {}
        for index, demo in enumerate(DEMOS, 1):
            card = QPushButton()
            card.setObjectName("demoCard")
            card.setProperty("demoId", demo.id)
            card.setCursor(Qt.PointingHandCursor)
            card.setAccessibleName(demo.title + " · " + demo.tag)
            card.setToolTip(demo.description)
            row = QHBoxLayout(card)
            row.setContentsMargins(8, 6, 10, 6)
            row.setSpacing(11)
            _, sample = load_demo_pair(demo.id)
            thumb = QLabel()
            thumb.setFixedSize(80, 54)
            thumb.setAlignment(Qt.AlignCenter)
            pix = QPixmap.fromImage(_to_qimage(sample)).scaled(thumb.size(), Qt.KeepAspectRatioByExpanding,
                                                               Qt.SmoothTransformation)
            thumb.setPixmap(pix.copy((pix.width()-80)//2, (pix.height()-54)//2, 80, 54))
            row.addWidget(thumb)
            copy = QVBoxLayout()
            copy.setSpacing(2)
            title = QHBoxLayout()
            title.setSpacing(8)
            title.addWidget(label(f"{index:02d}", "goldCaps"))
            title.addWidget(label(demo.title, "guideTitle"))
            title.addStretch()
            copy.addLayout(title)
            subtitle = label(demo.description, "muted")
            subtitle.setWordWrap(True)
            copy.addWidget(subtitle)
            row.addLayout(copy, 1)
            row.addWidget(label(demo.tag, "sceneTag"), 0, Qt.AlignVCenter)
            card.setMinimumHeight(max(70, row.sizeHint().height()+2))
            # Labels decorate a single input target. Qt handles focus, Return,
            # Space and assistive technology on the native push button.
            for child in card.findChildren(QLabel):
                child.setAttribute(Qt.WA_TransparentForMouseEvents)
            card.clicked.connect(lambda checked=False, key=demo.id: self._choose(key))
            self.buttons[demo.id] = card
            outer.addWidget(card)
        outer.addWidget(label("随软件附带 · 无需账号、显卡或网络", "muted"))

    def _choose(self, key):
        self.accept()
        self.chosen.emit(key)
