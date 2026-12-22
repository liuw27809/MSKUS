"""逐帧时序特征提取：8 项指标 × 全帧 / ROI 两种模式。

输出形状为 (T, 8) 的逐帧特征矩阵与逐帧时间戳，供后续时序分析与导出使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable, NamedTuple

import cv2
import numpy as np

from algorithms.contrast import local_contrast, speckle_cv
from algorithms.motion import frame_difference, optical_flow_mean
from algorithms.sharpness import brenner, laplacian_variance, tenengrad
from algorithms.texture import edge_density
from app.config import ALGORITHM_VERSION
from core.roi_manager import RectROI
from core.video_reader import VideoReader


class FeatureSpec(NamedTuple):
    key: str
    label: str
    description: str


FEATURES: list[FeatureSpec] = [
    FeatureSpec("laplacian_var", "Laplacian Variance", "高频细节和边缘变化"),
    FeatureSpec("tenengrad", "Tenengrad", "梯度强度"),
    FeatureSpec("brenner", "Brenner", "高频变化"),
    FeatureSpec("local_contrast", "Local Contrast", "局部对比度"),
    FeatureSpec("speckle_cv", "Speckle CV", "散斑强度相对变化"),
    FeatureSpec("edge_density", "Edge Density", "边缘分布"),
    FeatureSpec("optical_flow_mean", "Optical Flow Mean", "图像表观运动"),
    FeatureSpec("frame_difference", "Frame Difference", "相邻帧变化"),
]

FEATURE_KEYS = [spec.key for spec in FEATURES]
FEATURE_LABELS = {spec.key: spec.label for spec in FEATURES}

MODE_FULL_FRAME = "full_frame"
MODE_ROI = "roi"
MODE_LABELS = {
    MODE_FULL_FRAME: "全帧",
    MODE_ROI: "ROI 区域",
}


@dataclass
class FeatureResult:
    """一次批量特征分析的结果。"""

    values: np.ndarray  # (T, 8)，列顺序与 FEATURE_KEYS 一致
    timestamps: np.ndarray  # (T,)，单位秒
    keys: list[str] = field(default_factory=lambda: list(FEATURE_KEYS))
    mode: str = MODE_ROI
    roi: list[float] | None = None
    fps: float = 0.0
    frame_count: int = 0
    algorithm_version: str = ALGORITHM_VERSION
    elapsed_s: float = 0.0
    from_cache: bool = False

    @property
    def n_frames(self) -> int:
        return int(self.values.shape[0])

    def series(self, key: str) -> np.ndarray:
        return self.values[:, self.keys.index(key)]

    def stats(self, key: str) -> tuple[float, float, float]:
        """返回该指标的 (均值, 最小值, 最大值)。"""
        series = self.series(key)
        if series.size == 0:
            return 0.0, 0.0, 0.0
        return float(np.mean(series)), float(np.min(series)), float(np.max(series))

    def meta_dict(self) -> dict:
        return {
            "keys": list(self.keys),
            "mode": self.mode,
            "roi": list(self.roi) if self.roi is not None else None,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "algorithm_version": self.algorithm_version,
        }

    @classmethod
    def from_meta(cls, meta: dict, values: np.ndarray, timestamps: np.ndarray) -> "FeatureResult":
        return cls(
            values=values,
            timestamps=timestamps,
            keys=list(meta["keys"]),
            mode=str(meta["mode"]),
            roi=list(meta["roi"]) if meta.get("roi") is not None else None,
            fps=float(meta.get("fps", 0.0)),
            frame_count=int(meta.get("frame_count", values.shape[0])),
            algorithm_version=str(meta.get("algorithm_version", ALGORITHM_VERSION)),
        )


def compute_frame_features(
    gray: np.ndarray, prev_gray: np.ndarray | None
) -> dict[str, float]:
    """计算单帧的 8 项特征；prev_gray 为 None（首帧）时运动类特征为 0。"""
    values = {
        "laplacian_var": laplacian_variance(gray),
        "tenengrad": tenengrad(gray),
        "brenner": brenner(gray),
        "local_contrast": local_contrast(gray),
        "speckle_cv": speckle_cv(gray),
        "edge_density": edge_density(gray),
        "optical_flow_mean": 0.0,
        "frame_difference": 0.0,
    }
    if prev_gray is not None:
        values["optical_flow_mean"] = optical_flow_mean(prev_gray, gray)
        values["frame_difference"] = frame_difference(prev_gray, gray)
    return values


def extract_features(
    video_path: str | Path,
    mode: str = MODE_ROI,
    roi: RectROI | list[float] | dict | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> FeatureResult:
    """批量提取视频逐帧特征。

    mode=MODE_FULL_FRAME 时使用整帧；mode=MODE_ROI 时使用给定 ROI（缺省为默认 ROI）。
    progress_callback(done, total) 在每帧计算完成后调用。
    """
    if mode not in MODE_LABELS:
        raise ValueError(f"未知分析模式：{mode}")

    roi_rect: RectROI | None = None
    if mode == MODE_ROI:
        roi_rect = RectROI.from_dict(roi) if roi is not None else RectROI()

    started = perf_counter()
    rows: list[list[float]] = []
    timestamps: list[float] = []

    with VideoReader(video_path) as reader:
        info = reader.info
        if info is None:
            raise OSError(f"无法读取视频信息：{video_path}")
        fps = info.fps
        declared_total = info.frame_count if info.frame_count > 0 else 0
        prev_gray: np.ndarray | None = None

        for index, frame in enumerate(reader.iter_frames()):
            if frame.ndim == 2:
                gray = frame
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if roi_rect is not None:
                gray = roi_rect.crop(gray)

            if prev_gray is not None and prev_gray.shape != gray.shape:
                raise ValueError("相邻帧尺寸不一致")
            feature_map = compute_frame_features(gray, prev_gray)
            rows.append([float(feature_map[key]) for key in FEATURE_KEYS])
            timestamps.append(index / fps if fps > 0 else 0.0)
            prev_gray = gray

            done = index + 1
            # 解码帧数可能少于容器声明的帧数；进度上界至少不小于已完成帧数
            total = max(declared_total, done)
            if progress_callback is not None:
                progress_callback(done, total)

    if not rows:
        raise ValueError(f"视频不包含可读取的帧：{video_path}")

    elapsed = perf_counter() - started
    values = np.asarray(rows, dtype=np.float64).reshape(len(rows), len(FEATURE_KEYS))
    return FeatureResult(
        values=values,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        keys=list(FEATURE_KEYS),
        mode=mode,
        roi=roi_rect.to_list() if roi_rect is not None else None,
        fps=fps,
        frame_count=len(rows),
        algorithm_version=ALGORITHM_VERSION,
        elapsed_s=elapsed,
    )
