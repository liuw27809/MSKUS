"""视频预览画布：显示 BGR 帧并叠加 ROI 虚线框。"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy

from core.roi_manager import RectROI

PLACEHOLDER_TEXT = "导入肌骨超声视频以开始\n支持 MP4 / AVI / MOV / MKV"


class VideoWidget(QLabel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("videoCanvas")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(520, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setWordWrap(True)
        self._pixmap: QPixmap | None = None
        self._roi: RectROI | None = None
        self.show_placeholder()

    def show_placeholder(self, text: str = PLACEHOLDER_TEXT) -> None:
        self._pixmap = None
        self.setPixmap(QPixmap())
        self.setText(text)

    def clear(self) -> None:
        self.show_placeholder()

    def show_frame(self, frame_bgr: np.ndarray | None) -> None:
        if frame_bgr is None:
            return
        if frame_bgr.ndim == 2:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(image)
        self.setText("")
        self._render()

    def set_roi(self, roi: RectROI | None) -> None:
        self._roi = roi
        self._render()

    def _render(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        target = self.contentsRect().size()
        if target.width() <= 0 or target.height() <= 0:
            return
        scaled = self._pixmap.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        if self._roi is not None:
            painter = QPainter(scaled)
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setPen(QPen(QColor("#34d399"), 2, Qt.DashLine))
            width, height = scaled.width(), scaled.height()
            x1 = self._roi.x1 * width
            y1 = self._roi.y1 * height
            x2 = self._roi.x2 * width
            y2 = self._roi.y2 * height
            painter.drawRect(QRectF(x1, y1, max(x2 - x1, 1.0), max(y2 - y1, 1.0)))
            painter.end()
        self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._render()
