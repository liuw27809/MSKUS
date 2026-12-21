"""ROI 参数面板：编辑归一化矩形坐标，实时校验并发出 roi_changed。"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from core.roi_manager import FULL_FRAME, RectROI


class RoiWidget(QFrame):
    roi_changed = Signal(object)  # 参数为 RectROI

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._loading = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(8)

        title = QLabel("ROI 区域")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        subtitle = QLabel("归一化矩形区域（0–1），虚线框实时叠加在视频预览上")
        subtitle.setObjectName("mutedLabel")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(8)

        self.x1_spin = self._make_spin()
        self.x2_spin = self._make_spin()
        self.y1_spin = self._make_spin()
        self.y2_spin = self._make_spin()

        grid.addWidget(QLabel("x"), 0, 0)
        grid.addWidget(self.x1_spin, 0, 1)
        grid.addWidget(QLabel("–"), 0, 2)
        grid.addWidget(self.x2_spin, 0, 3)
        grid.addWidget(QLabel("y"), 1, 0)
        grid.addWidget(self.y1_spin, 1, 1)
        grid.addWidget(QLabel("–"), 1, 2)
        grid.addWidget(self.y2_spin, 1, 3)
        layout.addLayout(grid)

        self.error_label = QLabel("")
        self.error_label.setObjectName("errorLabel")
        self.error_label.setWordWrap(True)
        self.error_label.hide()
        layout.addWidget(self.error_label)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.reset_button = QPushButton("重置为全帧")
        self.reset_button.clicked.connect(self._reset)
        footer.addWidget(self.reset_button)
        layout.addLayout(footer)

        self.set_roi(RectROI())

    def _make_spin(self) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        spin.setDecimals(3)
        spin.setSingleStep(0.01)
        spin.setKeyboardTracking(False)
        spin.valueChanged.connect(self._on_value_changed)
        return spin

    def set_roi(self, roi: RectROI) -> None:
        self._loading = True
        self.x1_spin.setValue(roi.x1)
        self.x2_spin.setValue(roi.x2)
        self.y1_spin.setValue(roi.y1)
        self.y2_spin.setValue(roi.y2)
        self._loading = False
        self.error_label.hide()

    def current_roi(self) -> RectROI:
        x1, x2 = self.x1_spin.value(), self.x2_spin.value()
        y1, y2 = self.y1_spin.value(), self.y2_spin.value()
        if x1 >= x2 or y1 >= y2:
            raise ValueError("ROI 需满足 x 最小 < x 最大，且 y 最小 < y 最大")
        return RectROI(x1, y1, x2, y2)

    def _reset(self) -> None:
        roi = RectROI(*FULL_FRAME)
        self.set_roi(roi)
        self.roi_changed.emit(roi)

    def _on_value_changed(self, _value: float) -> None:
        if self._loading:
            return
        try:
            roi = self.current_roi()
        except ValueError:
            self.error_label.setText("ROI 无效：需满足 x 最小 < x 最大，且 y 最小 < y 最大")
            self.error_label.show()
            return
        self.error_label.hide()
        self.roi_changed.emit(roi)
