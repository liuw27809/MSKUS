"""时序曲线组件：基于 PyQtGraph 展示所选指标的逐帧曲线，并标出极值/突变/低清晰度片段。"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QVBoxLayout

import pyqtgraph as pg

from analysis.feature_extractor import FEATURE_KEYS, FEATURE_LABELS, FEATURES, FeatureResult
from analysis.temporal_analyzer import TemporalAnalysis

pg.setConfigOptions(antialias=True)


class CurveWidget(QFrame):
    """曲线点击后发出 frame_requested(frame_index)。"""

    frame_requested = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._result: FeatureResult | None = None
        self._temporal: TemporalAnalysis | None = None
        self._x_axis: np.ndarray | None = None
        self._frame = 0
        self._marker: pg.InfiniteLine | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("时序曲线")
        title.setObjectName("cardTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.metric_combo = QComboBox()
        for spec in FEATURES:
            self.metric_combo.addItem(spec.label, spec.key)
        self.metric_combo.currentIndexChanged.connect(self._redraw)
        header.addWidget(self.metric_combo)
        layout.addLayout(header)

        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(170)
        self.plot.setBackground("#ffffff")
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.setLabel("bottom", "时间 (s)")
        self.plot.setLabel("left", "指标值")
        for axis_name in ("bottom", "left"):
            axis = self.plot.getAxis(axis_name)
            axis.setPen(pg.mkPen("#475569"))
            axis.setTextPen(pg.mkPen("#475569"))
        self.plot.scene().sigMouseClicked.connect(self._on_mouse_clicked)
        layout.addWidget(self.plot, 1)

        self.info_label = QLabel("分析完成后在此显示所选指标的时序曲线。")
        self.info_label.setObjectName("mutedLabel")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

    # ------------------------------------------------------------------ 数据接口
    def set_result(self, result: FeatureResult, temporal: TemporalAnalysis | None = None) -> None:
        self._result = result
        self._temporal = temporal
        self._populate_metrics(result.keys)
        self._redraw()

    def _populate_metrics(self, keys) -> None:
        previous = self.metric_combo.currentData()
        self.metric_combo.blockSignals(True)
        self.metric_combo.clear()
        for key in keys:
            self.metric_combo.addItem(FEATURE_LABELS.get(key, key), key)
        index = self.metric_combo.findData(previous)
        self.metric_combo.setCurrentIndex(index if index >= 0 else 0)
        self.metric_combo.blockSignals(False)

    def clear(self) -> None:
        self._result = None
        self._temporal = None
        self._x_axis = None
        self._marker = None
        self.plot.clear()
        self._populate_metrics(list(FEATURE_KEYS))
        self.info_label.setText("分析完成后在此显示所选指标的时序曲线。")

    def current_key(self) -> str:
        return str(self.metric_combo.currentData())

    def set_metric(self, key: str) -> None:
        index = self.metric_combo.findData(key)
        if index >= 0:
            self.metric_combo.setCurrentIndex(index)

    def set_frame(self, index: int) -> None:
        self._frame = int(index)
        if self._result is None or self._x_axis is None or self._marker is None:
            return
        clamped = min(max(self._frame, 0), len(self._x_axis) - 1)
        self._marker.setValue(float(self._x_axis[clamped]))
        self._marker.setVisible(True)

    def select_frame_at_x(self, x_value: float) -> int | None:
        """把视图中的 x 坐标映射到最近帧并发出 frame_requested，返回选中的帧号。"""
        if self._x_axis is None or self._x_axis.size == 0:
            return None
        index = int(np.argmin(np.abs(self._x_axis - float(x_value))))
        self.frame_requested.emit(index)
        return index

    # ------------------------------------------------------------------ 绘制
    def _redraw(self, *_args) -> None:
        self.plot.clear()
        self._marker = None
        self._x_axis = None
        result = self._result
        if result is None:
            return

        key = self.current_key()
        series = result.series(key)
        x_axis = result.timestamps if result.fps > 0 else np.arange(result.n_frames, dtype=float)
        self._x_axis = x_axis
        self.plot.setLabel("bottom", "时间 (s)" if result.fps > 0 else "帧号")

        point_symbol = "o" if result.n_frames <= 200 else None
        curve = self.plot.plot(
            x_axis,
            series,
            pen=pg.mkPen("#2563eb", width=2),
            symbol=point_symbol,
            symbolSize=5,
            symbolBrush="#2563eb",
        )
        curve.setClipToView(False)

        temporal = self._temporal
        if temporal is not None:
            if key == temporal.low_sharpness_feature:
                self._draw_low_segments(x_axis, temporal)
            self._draw_jumps(x_axis, series, temporal, key)
            self._draw_extremes(x_axis, temporal, key)

        self._marker = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("#ef4444", width=1.5, style=Qt.DashLine),
        )
        self._marker.setZValue(10)
        self.plot.addItem(self._marker)
        self._marker.setVisible(False)
        self.set_frame(self._frame)
        self.plot.enableAutoRange()
        self._update_info(key, temporal)

    def _draw_low_segments(self, x_axis: np.ndarray, temporal: TemporalAnalysis) -> None:
        for segment in temporal.low_sharpness_segments:
            left = float(x_axis[segment.start_frame])
            right = float(x_axis[segment.end_frame])
            if right == left:
                pad = float(x_axis[1] - x_axis[0]) / 2.0 if len(x_axis) > 1 else 0.5
                left, right = left - pad, right + pad
            region = pg.LinearRegionItem(
                values=(left, right),
                movable=False,
                brush=pg.mkBrush(220, 38, 38, 35),
                pen=pg.mkPen(None),
            )
            region.setZValue(-10)
            self.plot.addItem(region)

    def _draw_jumps(
        self,
        x_axis: np.ndarray,
        series: np.ndarray,
        temporal: TemporalAnalysis,
        key: str,
    ) -> None:
        jumps = temporal.jumps.get(key, [])
        if not jumps:
            return
        frames = [jump.frame for jump in jumps]
        scatter = pg.ScatterPlotItem(
            x=x_axis[frames],
            y=series[frames],
            symbol="o",
            size=9,
            brush=pg.mkBrush("#f59e0b"),
            pen=pg.mkPen("#b45309"),
        )
        scatter.setZValue(5)
        self.plot.addItem(scatter)

    def _draw_extremes(self, x_axis: np.ndarray, temporal: TemporalAnalysis, key: str) -> None:
        extreme_info = temporal.extremes.get(key)
        if not extreme_info:
            return
        minimum = extreme_info["min"]
        maximum = extreme_info["max"]
        markers = [
            (minimum["frame"], minimum["value"], "t", "#dc2626"),
            (maximum["frame"], maximum["value"], "t1", "#16a34a"),
        ]
        for frame, value, symbol, color in markers:
            scatter = pg.ScatterPlotItem(
                x=[float(x_axis[frame])],
                y=[float(value)],
                symbol=symbol,
                size=11,
                brush=pg.mkBrush(color),
                pen=pg.mkPen(color),
            )
            scatter.setZValue(6)
            self.plot.addItem(scatter)

    def _update_info(self, key: str, temporal: TemporalAnalysis | None) -> None:
        if self._result is None:
            self.info_label.setText("")
            return
        if temporal is None:
            self.info_label.setText("")
            return
        extreme_info = temporal.extremes[key]
        minimum = extreme_info["min"]
        maximum = extreme_info["max"]
        jump_count = len(temporal.jumps.get(key, []))
        segment_count = len(temporal.low_sharpness_segments)
        if temporal.low_sharpness_feature:
            low_label = FEATURE_LABELS.get(
                temporal.low_sharpness_feature, temporal.low_sharpness_feature
            )
            low_text = f"低清晰度候选 {segment_count} 段（指标 {low_label}）"
        else:
            low_text = "低清晰度候选：未计算锐度指标"
        self.info_label.setText(
            f"极值：最小 {minimum['value']:.4g}（帧{minimum['frame']}） · "
            f"最大 {maximum['value']:.4g}（帧{maximum['frame']}）\n"
            f"突变点 {jump_count} 个 · {low_text}"
        )

    # ------------------------------------------------------------------ 交互
    def _on_mouse_clicked(self, event) -> None:
        if self._result is None or self._x_axis is None:
            return
        if event.button() != Qt.LeftButton:
            return
        view_pos = self.plot.vb.mapSceneToView(event.scenePos())
        self.select_frame_at_x(view_pos.x())
