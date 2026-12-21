"""全局界面样式（QSS）。"""

STYLESHEET = """
QWidget {
    background-color: #f3f5f8;
    color: #1f2937;
    font-family: "Microsoft YaHei UI", "Segoe UI", "Noto Sans CJK SC", sans-serif;
    font-size: 13px;
}
QLabel {
    background: transparent;
}

QFrame#headerBar {
    background-color: #14263d;
    border: none;
}
QFrame#headerBar QLabel {
    background: transparent;
}
QLabel#headerTitle {
    color: #ffffff;
    font-size: 18px;
    font-weight: 700;
}
QLabel#headerSubtitle {
    color: #9fb3c8;
    font-size: 11px;
}
QLabel#headerContext {
    color: #dbe7f3;
    font-size: 12px;
}

QFrame#card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
}
QLabel#cardTitle {
    font-size: 14px;
    font-weight: 700;
    color: #0f172a;
}
QLabel#mutedLabel {
    color: #64748b;
    font-size: 11px;
}
QLabel#errorLabel {
    color: #dc2626;
    font-size: 11px;
}

QLabel#videoCanvas {
    background-color: #0b1220;
    border-radius: 8px;
    border: 1px solid #1e293b;
    color: #94a3b8;
    font-size: 14px;
}

QLineEdit, QComboBox, QPlainTextEdit, QDoubleSpinBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 4px 6px;
    selection-background-color: #bfdbfe;
    selection-color: #0f172a;
}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus, QDoubleSpinBox:focus {
    border: 1px solid #2563eb;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    selection-background-color: #e0edff;
    selection-color: #0f172a;
}

QPushButton {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 5px 12px;
}
QPushButton:hover {
    background-color: #f1f5f9;
}
QPushButton:pressed {
    background-color: #e2e8f0;
}
QPushButton#primaryButton {
    background-color: #2563eb;
    border-color: #2563eb;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primaryButton:hover {
    background-color: #1d4ed8;
}
QPushButton#primaryButton:pressed {
    background-color: #1e40af;
}
QPushButton:disabled {
    color: #94a3b8;
    background-color: #f1f5f9;
}

QToolBar {
    background-color: #ffffff;
    border-bottom: 1px solid #e2e8f0;
    spacing: 6px;
    padding: 4px 8px;
}
QToolBar QToolButton {
    padding: 4px 10px;
    border-radius: 5px;
    background: transparent;
}
QToolBar QToolButton:hover {
    background-color: #e8eef7;
}

QMenuBar {
    background-color: #ffffff;
    border-bottom: 1px solid #e2e8f0;
}
QMenuBar::item:selected {
    background-color: #e8eef7;
}
QMenu {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    padding: 4px;
}
QMenu::item {
    padding: 5px 24px 5px 16px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #e0edff;
}

QStatusBar {
    background-color: #ffffff;
    border-top: 1px solid #e2e8f0;
    color: #475569;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #cbd5e1;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #60a5fa;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 12px;
    margin: -5px 0;
    border-radius: 6px;
    background: #2563eb;
}
QSlider::handle:horizontal:disabled {
    background: #94a3b8;
}

QScrollArea {
    border: none;
    background: transparent;
}
"""
