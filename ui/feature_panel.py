"""时序特征面板：展示 8 项特征的清单与分析状态。"""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from analysis.feature_extractor import FEATURES


class FeaturePanel(QFrame):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("card")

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

        for spec in FEATURES:
            row = QLabel(f"<b>{spec.label}</b><br><span style='color:#64748b'>{spec.description}</span>")
            row.setWordWrap(True)
            layout.addWidget(row)

        self.status_label = QLabel("尚未分析：导入视频后，逐帧特征计算与时间曲线将在后续阶段接入。")
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setWordWrap(True)
        layout.addSpacing(4)
        layout.addWidget(self.status_label)
        layout.addStretch(1)
