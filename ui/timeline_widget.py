"""时间轴控件：显示帧号 / 时间戳，拖动时发出 frame_requested。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSlider, QVBoxLayout

from core.video_reader import VideoInfo


def format_timestamp(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    minutes = int(seconds // 60)
    return f"{minutes:02d}:{seconds - minutes * 60:05.2f}"


class TimelineWidget(QFrame):
    frame_requested = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._fps = 0.0
        self._frame_count = 0
        self._updating = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(6)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self.slider)

        footer = QHBoxLayout()
        self.frame_label = QLabel("帧 – / –")
        self.frame_label.setObjectName("mutedLabel")
        self.time_label = QLabel("00:00.00 / 00:00.00")
        self.time_label.setObjectName("mutedLabel")
        footer.addWidget(self.frame_label)
        footer.addStretch(1)
        footer.addWidget(self.time_label)
        layout.addLayout(footer)

    def set_video_info(self, info: VideoInfo | None) -> None:
        self._fps = info.fps if info is not None else 0.0
        self._frame_count = info.frame_count if info is not None else 0
        self._updating = True
        self.slider.setRange(0, max(self._frame_count - 1, 0))
        self.slider.setValue(0)
        self.slider.setEnabled(self._frame_count > 1)
        self._updating = False
        self._update_labels(0)

    def set_frame(self, index: int) -> None:
        self._updating = True
        self.slider.setValue(index)
        self._updating = False
        self._update_labels(index)

    def clear(self) -> None:
        self.set_video_info(None)

    def _on_slider_changed(self, value: int) -> None:
        if self._updating:
            return
        self._update_labels(value)
        self.frame_requested.emit(value)

    def _update_labels(self, index: int) -> None:
        if self._frame_count <= 0:
            self.frame_label.setText("帧 – / –")
            self.time_label.setText("00:00.00 / 00:00.00")
            return
        self.frame_label.setText(f"帧 {index} / {self._frame_count - 1}")
        current = index / self._fps if self._fps > 0 else 0.0
        total = self._frame_count / self._fps if self._fps > 0 else 0.0
        self.time_label.setText(f"{format_timestamp(current)} / {format_timestamp(total)}")
