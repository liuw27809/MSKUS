"""项目参数面板：编辑并保存项目元数据（名称、组织类型、扫查模式、备注）。"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from storage.project_repository import Project

TISSUE_TYPES = ["未指定", "肌腱", "肌肉", "韧带", "关节", "其他"]
SCAN_MODES = ["未指定", "动态扫查", "固定观察", "混合"]


class ProjectPanel(QFrame):
    edited = Signal()
    save_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._project: Project | None = None
        self._loading = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(10)

        title = QLabel("项目与参数")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        form = QFormLayout()
        form.setLabelAlignment(form.labelAlignment())
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("例如：Demo Study")
        form.addRow("项目名称", self.name_edit)

        self.tissue_combo = QComboBox()
        self.tissue_combo.addItems(TISSUE_TYPES)
        form.addRow("组织类型", self.tissue_combo)

        self.scan_combo = QComboBox()
        self.scan_combo.addItems(SCAN_MODES)
        form.addRow("扫查模式", self.scan_combo)

        self.notes_edit = QPlainTextEdit()
        self.notes_edit.setPlaceholderText("例如：肌腱纵切面")
        self.notes_edit.setFixedHeight(72)
        form.addRow("视频备注", self.notes_edit)
        layout.addLayout(form)

        self.status_label = QLabel("未保存的项目")
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.save_button = QPushButton("保存项目")
        self.save_button.setObjectName("primaryButton")
        self.save_button.clicked.connect(self.save_requested.emit)
        layout.addWidget(self.save_button)
        layout.addStretch(1)

        self.name_edit.textChanged.connect(self._on_edited)
        self.tissue_combo.currentTextChanged.connect(self._on_edited)
        self.scan_combo.currentTextChanged.connect(self._on_edited)
        self.notes_edit.textChanged.connect(self._on_edited)

        self.set_project(None)

    def set_project(self, project: Project | None) -> None:
        self._project = project
        self._loading = True
        if project is None:
            self.name_edit.clear()
            self.tissue_combo.setCurrentIndex(0)
            self.scan_combo.setCurrentIndex(0)
            self.notes_edit.clear()
            self.setEnabled(False)
        else:
            self.setEnabled(True)
            self.name_edit.setText(project.name)
            self.tissue_combo.setCurrentText(
                project.tissue_type if project.tissue_type in TISSUE_TYPES else "未指定"
            )
            self.scan_combo.setCurrentText(
                project.scan_mode if project.scan_mode in SCAN_MODES else "未指定"
            )
            self.notes_edit.setPlainText(project.notes)
        self._loading = False

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def _on_edited(self, *_args) -> None:
        if self._loading or self._project is None:
            return
        self._project.name = self.name_edit.text().strip() or "未命名项目"
        self._project.tissue_type = self.tissue_combo.currentText()
        self._project.scan_mode = self.scan_combo.currentText()
        self._project.notes = self.notes_edit.toPlainText()
        self.edited.emit()
