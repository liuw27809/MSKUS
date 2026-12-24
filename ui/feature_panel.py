"""时序特征面板：选择分析区域、启动逐帧特征分析并展示进度与结果。"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from analysis.feature_extractor import (
    FEATURES,
    FEATURE_LABELS,
    MODE_FULL_FRAME,
    MODE_LABELS,
    MODE_ROI,
    FeatureResult,
    default_workers,
    max_workers_limit,
)


def _format_number(value: float) -> str:
    return f"{value:.4g}"


class FeaturePanel(QFrame):
    analyze_requested = Signal()
    export_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._busy = False
        self._available = False
        self._has_result = False
        self._value_labels: dict[str, tuple[QLabel, QLabel, QLabel]] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(8)

        title = QLabel("时序特征")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        subtitle = QLabel("各指标独立展示，不合并为综合质量评分")
        subtitle.setObjectName("mutedLabel")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        controls.addWidget(QLabel("分析区域"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(MODE_LABELS[MODE_FULL_FRAME], MODE_FULL_FRAME)
        self.mode_combo.addItem(MODE_LABELS[MODE_ROI], MODE_ROI)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(MODE_ROI))
        controls.addWidget(self.mode_combo, 1)
        self.analyze_button = QPushButton("开始分析")
        self.analyze_button.setObjectName("primaryButton")
        self.analyze_button.setEnabled(False)
        self.analyze_button.clicked.connect(self.analyze_requested.emit)
        controls.addWidget(self.analyze_button)
        layout.addLayout(controls)

        scope_row = QHBoxLayout()
        scope_row.setSpacing(6)
        scope_row.addWidget(QLabel("计算指标"))
        self.feature_combo = QComboBox()
        self.feature_combo.addItem("全部指标（8 项）", None)
        for spec in FEATURES:
            self.feature_combo.addItem(f"单指标：{spec.label}", spec.key)
            self.feature_combo.setItemData(
                self.feature_combo.count() - 1, spec.description, Qt.ToolTipRole
            )
        scope_row.addWidget(self.feature_combo, 1)
        layout.addLayout(scope_row)

        thread_row = QHBoxLayout()
        thread_row.setSpacing(6)
        thread_row.addWidget(QLabel("计算线程"))
        self.worker_spin = QSpinBox()
        self.worker_spin.setRange(1, max_workers_limit())
        self.worker_spin.setValue(default_workers())
        self.worker_spin.setToolTip(
            f"并行计算线程数（1–{max_workers_limit()}）；只影响速度，不影响计算结果"
        )
        thread_row.addWidget(self.worker_spin)
        thread_hint = QLabel(f"1–{max_workers_limit()}，仅影响速度，不改变结果")
        thread_hint.setObjectName("mutedLabel")
        thread_row.addWidget(thread_hint, 1)
        layout.addLayout(thread_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        layout.addWidget(self.progress_bar)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)
        for col, text in enumerate(("指标", "均值", "最小", "最大")):
            header = QLabel(text)
            header.setObjectName("mutedLabel")
            grid.addWidget(header, 0, col)
        for row, spec in enumerate(FEATURES, start=1):
            name = QLabel(spec.label)
            name.setToolTip(spec.description)
            grid.addWidget(name, row, 0)
            labels = []
            for col in (1, 2, 3):
                value_label = QLabel("–")
                value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                grid.addWidget(value_label, row, col)
                labels.append(value_label)
            self._value_labels[spec.key] = (labels[0], labels[1], labels[2])
        grid.setColumnStretch(0, 1)
        layout.addLayout(grid)

        self.status_label = QLabel("尚未分析：导入视频后点击“开始分析”。")
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setWordWrap(True)
        layout.addSpacing(2)
        layout.addWidget(self.status_label)

        self.error_label = QLabel("")
        self.error_label.setObjectName("errorLabel")
        self.error_label.setWordWrap(True)
        self.error_label.hide()
        layout.addWidget(self.error_label)

        self.export_button = QPushButton("导出结果…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_requested.emit)
        layout.addWidget(self.export_button)
        layout.addStretch(1)

    def current_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def set_mode(self, mode: str) -> None:
        index = self.mode_combo.findData(mode)
        if index >= 0:
            self.mode_combo.setCurrentIndex(index)

    def set_analysis_available(self, available: bool) -> None:
        self._available = bool(available)
        self.analyze_button.setEnabled(self._available and not self._busy)

    def workers(self) -> int:
        return int(self.worker_spin.value())

    def set_workers(self, count: int) -> None:
        self.worker_spin.setValue(max(1, min(int(count), max_workers_limit())))

    def selected_feature_keys(self) -> list[str] | None:
        """返回 None 表示全部指标，否则返回单指标 key 列表。"""
        key = self.feature_combo.currentData()
        return None if key is None else [str(key)]

    def set_feature_scope(self, key: str | None) -> None:
        index = self.feature_combo.findData(key)
        if index >= 0:
            self.feature_combo.setCurrentIndex(index)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.mode_combo.setEnabled(not self._busy)
        self.feature_combo.setEnabled(not self._busy)
        self.worker_spin.setEnabled(not self._busy)
        self.analyze_button.setEnabled(self._available and not self._busy)
        self.analyze_button.setText("分析中…" if self._busy else "开始分析")
        self.export_button.setEnabled(self._has_result and not self._busy)
        if self._busy:
            self._clear_values()
            self.error_label.hide()
            self.progress_bar.setRange(0, 0)
            self.status_label.setText("正在准备分析…")

    def set_progress(self, done: int, total: int) -> None:
        if total <= 0:
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(f"正在分析：已处理 {done} 帧")
            return
        if self.progress_bar.maximum() != total:
            self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(min(done, total))
        self.status_label.setText(f"正在分析：{done} / {total} 帧")

    def set_result(self, result: FeatureResult) -> None:
        self._clear_values()
        available = set(result.keys)
        for spec in FEATURES:
            if spec.key not in available:
                continue
            mean, minimum, maximum = result.stats(spec.key)
            mean_label, min_label, max_label = self._value_labels[spec.key]
            mean_label.setText(_format_number(mean))
            min_label.setText(_format_number(minimum))
            max_label.setText(_format_number(maximum))
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.error_label.hide()
        self._has_result = True
        self.export_button.setEnabled(True)
        mode_label = MODE_LABELS.get(result.mode, result.mode)
        if len(result.keys) == 1:
            scope_label = f"单指标：{FEATURE_LABELS.get(result.keys[0], result.keys[0])}"
        elif len(result.keys) == len(FEATURES):
            scope_label = "全部指标"
        else:
            scope_label = f"指标 {len(result.keys)} 项"
        cache_note = " · 来自缓存" if result.from_cache else ""
        self.status_label.setText(
            f"分析完成：{result.n_frames} 帧 · {mode_label} · {scope_label} · "
            f"耗时 {result.elapsed_s:.3f} s{cache_note}"
        )

    def set_error(self, message: str) -> None:
        self._has_result = False
        self.export_button.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText("分析失败")
        self.error_label.setText(message)
        self.error_label.show()

    def clear_result(self) -> None:
        self._has_result = False
        self.export_button.setEnabled(False)
        self._clear_values()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.error_label.hide()
        self.status_label.setText("尚未分析：导入视频后点击“开始分析”。")

    def _clear_values(self) -> None:
        for labels in self._value_labels.values():
            for label in labels:
                label.setText("–")
