"""Window-scoped Qt style for the Looma desktop darkroom (logical pixels)."""

STYLE = """
QWidget { color: #e7e9de; selection-background-color: #486c5b; selection-color: #f4f3e9; }
QMainWindow, QDialog, QWidget#appRoot { background: #141e20; }
QLabel { background: transparent; }
QLabel:disabled, QCheckBox:disabled { color: #889491; }
QToolTip { color: #f0efdf; background: #263536; border: 1px solid #576a63; padding: 5px; }

QFrame#heroHeader { background: #1c2829; border: 1px solid #344342; border-radius: 9px; }
QLabel#wordMark { font-family: Georgia; font-size: 25px; color: #f0efdf; }
QLabel#brandCN { font-size: 14px; font-weight: bold; color: #a6b8aa; }
QFrame#segmented { background: #131e20; border: 1px solid #3a4a48; border-radius: 7px; }
QPushButton#modeTab { background: transparent; border: 1px solid transparent; color: #acb9b7;
    border-radius: 4px; padding: 5px 13px; font-weight: 600; }
QPushButton#modeTab:hover { background: #293737; color: #f0efe5; }
QPushButton#modeTab:checked { background: #354c43; border-color: #50695b; color: #e1ecd9; }

QFrame#stepCard, QFrame#batchCard, QFrame#viewerFrame, QFrame#proofCard, QFrame#welcomePage {
    background: #1e2a2b; border: 1px solid #384744; border-radius: 9px; }
QFrame#footerBar { background: #1b2628; border: 1px solid #334240; border-radius: 7px; }
QLabel#stepNumber { color: #e5c897; background: #35403b; border: 1px solid #566253;
    border-radius: 5px; font: bold 12px Consolas; }
QLabel#stepTitle { color: #eeeee2; font-size: 17px; font-weight: bold; }
QLabel#smallCaps, QLabel#workflowHint, QLabel#versionBadge { color: #a0afa9; font: 11px Consolas; }
QLabel#filmLabel { color: #b2c0b8; font-size: 12px; }
QLabel#goldCaps { color: #e5bd85; font: bold 12px Consolas; }
QLabel#muted, QLabel#pathSummary, QLabel#materialLabel, QLabel#taskHint, QLabel#statusLabel {
    color: #b2c0bb; font-size: 12px; }
QLabel#viewerTitle, QLabel#canvasTitle, QLabel#panelHeading {
    color: #eeeee3; font-size: 18px; font-weight: bold; }
QLabel#sectionHeading, QLabel#proofBadge { color: #adbfad; font-size: 11px; font-weight: bold; }
QLabel#proofLabel { color: #e7e9de; font-weight: bold; }
QLabel#proofEmpty { color: #9daea9; background: #172324; padding: 12px; }
QLabel#helpCard { color: #afbfba; border: 1px solid #394a46; border-radius: 6px; padding: 7px; }

QFrame#guideStep { background: #253133; border: 1px solid #40504c; border-radius: 6px; }
QLabel#guideTitle { color: #eeede1; font-size: 14px; font-weight: 600; }
QFrame#dropZone { background: #192726; border: 1px dashed #657e6f; border-radius: 8px; }
QLabel#dropTitle { color: #d3ded3; font-size: 14px; }
QLabel#heroPlate { background: rgba(18, 30, 30, 192); color: #e5e8d9;
    border: 1px solid rgba(185, 198, 179, 92); border-radius: 3px; padding: 3px 7px; font: 11px Consolas; }
QLabel#heroKicker { color: #ebca93; font: bold 12px "Microsoft YaHei"; }
QLabel#welcomeTitle { color: #f7f3e6; font-size: 32px; font-weight: bold; }
QLabel#welcomeSub { color: #e1e6d9; font-size: 15px; }

QPushButton, QToolButton { background: #2a393a; color: #e2e6dc; border: 1px solid #4b5c56;
    border-radius: 5px; padding: 6px 10px; min-height: 17px; }
QPushButton:hover, QToolButton:hover { background: #344843; border-color: #829b88; color: #f3f1e5; }
QPushButton:pressed, QToolButton:pressed, QPushButton:checked { background: #364e45; border-color: #76917d; }
QPushButton:focus, QToolButton:focus, QPushButton#modeTab:focus, QPushButton#sourceChip:focus {
    border-color: #dec28b; }
QPushButton:disabled, QToolButton:disabled, QPushButton#secondaryAction:disabled, QPushButton#sourceChip:disabled {
    background: #263132; color: #8d9a95; border-color: #36423f; }
QPushButton#sourceChip { background: #192526; color: #aabcb3; border-color: #3a4a46;
    padding: 4px 10px; font-size: 12px; }
QPushButton#sourceChip:checked, QPushButton#sourceChip[current="true"] {
    color: #deeadc; background: #374d42; border-color: #60796a; }
QPushButton#sourceChip:hover { border-color: #899c8a; }
QPushButton#largeButton, QPushButton#goldButton { padding: 9px 17px; font-size: 14px; font-weight: bold; }
QPushButton#goldButton { background: #e3b779; color: #292018; border-color: #edc996; }
QPushButton#goldButton:hover { background: #f1c88b; }
QPushButton#goldButton:pressed { background: #c6a071; }
QPushButton#smartAutoPro, QPushButton#smartMulti, QPushButton#primaryAction { background: #9acbb0; border-color: #b0d5b9;
    color: #142a23; font-weight: bold; }
QPushButton#smartAutoPro, QPushButton#smartMulti { padding: 9px 8px; font-size: 15px; }
QPushButton#smartAutoPro:checked { background: #334b40; color: #d0e2cc; border-color: #58715e; }
QPushButton#smartAutoPro:hover, QPushButton#smartMulti:hover, QPushButton#primaryAction:hover { background: #b0dcbe; }
QPushButton#smartAutoPro:pressed, QPushButton#smartMulti:pressed, QPushButton#primaryAction:pressed { background: #82b397; }
QPushButton#smartAutoPro:checked:hover { background: #3d5547; border-color: #8ca78f; }
QPushButton#smartAutoPro:disabled, QPushButton#smartMulti:disabled, QPushButton#primaryAction:disabled {
    background: #3e594a; border-color: #516e5b; color: #c1d4c3; }
QPushButton#secondaryAction { background: #31433d; border-color: #536c59; color: #e0eadc; }
QPushButton#secondaryAction:hover { background: #3d5146; border-color: #93aa90; }
QPushButton#secondaryAction:pressed { background: #293e35; }
QPushButton#secondaryAction[exportResult="true"]:enabled { background: #e3b779; color: #292018;
    border-color: #edc996; padding: 8px 10px; font-size: 14px; font-weight: bold; }
QPushButton#secondaryAction[exportResult="true"]:enabled:hover { background: #f1c88b; }
QPushButton#secondaryAction[exportResult="true"]:enabled:pressed { background: #c6a071; }
QPushButton#accentAction, QPushButton#cancelAction { color: #ebc5aa; background: #3d342f; border-color: #665147; }
QPushButton#accentAction:hover, QPushButton#cancelAction:hover { background: #4e3f35; border-color: #ae8c70; }
QPushButton#accentAction:disabled, QPushButton#cancelAction:disabled, QPushButton#goldButton:disabled {
    background: #302e2a; color: #9e978a; border-color: #423f37; }
QPushButton#webLink { background: transparent; border: 1px solid #46574f;
    color: #d4dac5; padding: 7px 13px; }
QPushButton#webLink:hover { background: #2c3c36; border-color: #809981; }
QPushButton#advancedToggle { background: #192426; color: #b8c6bd; padding: 7px 9px;
    border: 1px solid #384842; text-align: left; }
QPushButton#advancedToggle:checked, QPushButton#advancedToggle:hover { background: #2c3c37; color: #e3eadb; }

QCheckBox { spacing: 8px; padding: 2px 0; }
QCheckBox::indicator { width: 14px; height: 14px; background: #192526;
    border: 1px solid #7c9286; border-radius: 3px; }
QCheckBox::indicator:hover { border-color: #c0cdb5; }
QCheckBox::indicator:checked { background: #d6dfcb; border-color: #a8c5ae;
    image: url(:/qt-project.org/styles/commonstyle/images/standardbutton-apply-16.png); }
QCheckBox::indicator:disabled { background: #253130; border-color: #495b51; }
QCheckBox:focus { color: #e7cc98; }
QGroupBox { color: #deeadc; background: #1d292b; border: 1px solid #3c4d48; border-radius: 7px;
    margin-top: 10px; padding: 12px 8px 7px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; background: #1d292b; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit, QTextEdit, QListView, QTableView, QTreeView {
    color: #e3e7da; background: #172223; border: 1px solid #46554f; border-radius: 4px;
    padding: 4px 6px; alternate-background-color: #1e2e2d; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QPlainTextEdit:focus {
    border-color: #b1ba94; }
QComboBox::drop-down { width: 22px; border: none; }
QComboBox QAbstractItemView, QMenu { background: #243133; border: 1px solid #4c6055;
    color: #eaecdf; padding: 4px; selection-background-color: #425b4d; selection-color: #f3f2e4; }
QMenu::item { padding: 5px 17px; border-radius: 4px; }
QMenu::item:selected, QListView::item:selected, QTreeView::item:selected {
    background: #3c5549; color: #edf1df; }
QMenu::separator { height: 1px; background: #405049; margin: 3px; }
QMenu::item:disabled { color: #889691; }
QHeaderView::section, QTableCornerButton::section { background: #2e3e3b; color: #e5e9da;
    padding: 6px; border: 0; border-right: 1px solid #414f47; }
QTableView { gridline-color: #35433e; }

QToolBar { background: #1c2829; border: 0; spacing: 3px; }
QTabWidget::pane { border: 1px solid #384943; background: #172122; border-radius: 5px; }
QTabBar::tab { background: #1b2728; color: #b0beba; border: 1px solid #384942;
    padding: 5px 8px; margin-right: 2px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
QTabBar::tab:hover { background: #2b3a35; }
QTabBar::tab:selected { color: #e7efdb; background: #344a40; border-color: #607a65; }
QGraphicsView { background: #121d1f; border: 0; }
QPlainTextEdit#runLog { background: #152122; color: #b4c4bb; padding: 6px; font: 11px Consolas; }
QProgressBar { background: #121f20; color: #dee6d6; border: 1px solid #394a43;
    border-radius: 4px; text-align: center; }
QProgressBar#taskProgress { min-height: 5px; max-height: 6px; border: 0; background: #33423d; }
QProgressBar::chunk { background: #94bda1; border-radius: 3px; }
QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: #43564c; }
QSlider::sub-page:horizontal { background: #9dbfa7; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; background: #dfdfc7; border: 1px solid #7b9681;
    border-radius: 6px; margin: -5px 0; }
QScrollArea { background: transparent; border: 0; }
QScrollArea > QWidget > QWidget { background: #141e20; }
QSplitter::handle { background: #182324; }
QScrollBar:vertical { background: transparent; width: 8px; padding: 1px; }
QScrollBar:horizontal { background: transparent; height: 8px; padding: 1px; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal { background: #495d53; border-radius: 3px; }
QScrollBar::handle:vertical { min-height: 27px; }
QScrollBar::handle:horizontal { min-width: 27px; }
QScrollBar::handle:hover { background: #6f8778; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QLabel#libraryTitle { font-size: 24px; font-weight: bold; color: #f4efdf; }
QLabel#libraryStatus, QLabel#sceneTag { color: #b2d6be; font-size: 12px; }
QLabel#sceneTag { background: #2f463c; border-radius: 4px; padding: 3px 6px; }
QPushButton#demoCard { background: #202f30; padding: 0; min-height: 68px; border: 1px solid #40534c; border-radius: 6px; }
QPushButton#demoCard:hover, QPushButton#demoCard:focus { background: #2c3c37; border-color: #dab77c; }
QPushButton#settingsEntry { background: #32433c; border-color: #72866c; color: #e5e8d4; }
QPushButton#settingsEntry:hover { background: #405548; }
QPushButton#configLink { border: none; background: transparent; padding: 2px; color: #d0c29c; }
QPushButton#configLink:hover, QPushButton#configLink:focus { background: #32423b; color: #eed3a1; }
"""
