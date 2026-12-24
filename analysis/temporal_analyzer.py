"""时序结果分析：极值、突变点与候选低清晰度片段检测。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from analysis.feature_extractor import (
    FEATURE_LABELS,
    SHARPNESS_FEATURE_KEYS,
    FeatureResult,
)


@dataclass
class ExtremePoint:
    frame: int
    timestamp: float
    value: float
    kind: str  # "min" | "max"


@dataclass
class JumpPoint:
    frame: int
    timestamp: float
    value: float
    delta: float  # 相对前一帧的有符号变化
    abs_delta: float
    direction: str  # "up" | "down"


@dataclass
class LowSharpnessSegment:
    start_frame: int
    end_frame: int  # 闭区间
    start_time: float
    end_time: float
    min_value: float
    mean_value: float


@dataclass
class TemporalAnalysis:
    extremes: dict[str, dict] = field(default_factory=dict)
    jumps: dict[str, list[JumpPoint]] = field(default_factory=dict)
    low_sharpness_feature: str = ""
    low_sharpness_threshold: float = 0.0
    low_sharpness_segments: list[LowSharpnessSegment] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "extremes": self.extremes,
            "jumps": {key: [asdict(jump) for jump in items] for key, items in self.jumps.items()},
            "low_sharpness_feature": self.low_sharpness_feature,
            "low_sharpness_threshold": self.low_sharpness_threshold,
            "low_sharpness_segments": [asdict(seg) for seg in self.low_sharpness_segments],
        }


def find_extremes(values: np.ndarray, timestamps: np.ndarray) -> tuple[ExtremePoint, ExtremePoint]:
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if values.size == 0:
        raise ValueError("特征序列为空，无法检测极值")
    min_idx = int(np.argmin(values))
    max_idx = int(np.argmax(values))
    minimum = ExtremePoint(min_idx, float(timestamps[min_idx]), float(values[min_idx]), "min")
    maximum = ExtremePoint(max_idx, float(timestamps[max_idx]), float(values[max_idx]), "max")
    return minimum, maximum


def detect_jumps(
    values: np.ndarray,
    timestamps: np.ndarray,
    threshold: float | None = None,
    factor: float = 3.0,
) -> tuple[list[JumpPoint], float]:
    """基于相邻帧差分检测突变点。

    阈值缺省使用稳健判定：threshold = median(|diff|) + factor * 1.4826 * MAD(|diff|)。
    当 MAD 为 0 时：若所有差分幅值相同（匀速变化）视为无突变；若多数差分为 0
    （孤立尖峰/阶跃）则以最大差分幅值的一半为阈值。|diff| 超过阈值的帧记为突变帧。
    返回 (突变点列表, 实际阈值)。
    """
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if values.size < 2:
        return [], 0.0
    diffs = np.diff(values)
    abs_diffs = np.abs(diffs)
    if threshold is None:
        median = float(np.median(abs_diffs))
        mad = float(np.median(np.abs(abs_diffs - median)))
        robust = median + factor * 1.4826 * mad
        if robust > 0.0:
            threshold = robust
        elif median > 0.0:
            # 所有差分幅值相同：匀速变化，不判为突变
            return [], float(median)
        else:
            max_diff = float(np.max(abs_diffs))
            threshold = 0.5 * max_diff if max_diff > 0.0 else 0.0
    jumps: list[JumpPoint] = []
    if threshold <= 0.0:
        return jumps, float(threshold)
    for i, diff in enumerate(diffs):
        if abs_diffs[i] > threshold:
            frame = i + 1
            jumps.append(
                JumpPoint(
                    frame=frame,
                    timestamp=float(timestamps[frame]),
                    value=float(values[frame]),
                    delta=float(diff),
                    abs_delta=float(abs_diffs[i]),
                    direction="up" if diff > 0 else "down",
                )
            )
    return jumps, float(threshold)


def detect_low_sharpness_segments(
    values: np.ndarray,
    timestamps: np.ndarray,
    threshold: float | None = None,
    min_length: int = 1,
) -> tuple[list[LowSharpnessSegment], float]:
    """检测低于清晰度阈值的连续帧片段（候选低清晰度片段）。

    阈值缺省为 mean - std；连续低于阈值的帧合并为闭区间片段。
    返回 (片段列表, 实际阈值)。
    """
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if values.size == 0:
        return [], 0.0
    if threshold is None:
        threshold = float(np.mean(values) - np.std(values))
    below = values < threshold
    segments: list[LowSharpnessSegment] = []
    start: int | None = None
    for index, flag in enumerate(below):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= min_length:
                segments.append(_make_segment(values, timestamps, start, index - 1))
            start = None
    if start is not None and len(values) - start >= min_length:
        segments.append(_make_segment(values, timestamps, start, len(values) - 1))
    return segments, float(threshold)


def _make_segment(
    values: np.ndarray, timestamps: np.ndarray, start: int, end: int
) -> LowSharpnessSegment:
    chunk = values[start : end + 1]
    return LowSharpnessSegment(
        start_frame=int(start),
        end_frame=int(end),
        start_time=float(timestamps[start]),
        end_time=float(timestamps[end]),
        min_value=float(np.min(chunk)),
        mean_value=float(np.mean(chunk)),
    )


def analyze_temporal(
    result: FeatureResult,
    sharpness_feature: str | None = None,
    jump_factor: float = 3.0,
    low_threshold: float | None = None,
    min_segment_length: int = 1,
) -> TemporalAnalysis:
    """对一次特征结果逐指标检测极值与突变点，并对清晰度指标检测低清晰度候选片段。

    sharpness_feature 缺省时：优先用结果中的 laplacian_var，其次 tenengrad、brenner；
    若结果中不包含任何锐度指标，则跳过低清晰度片段检测。
    """
    if sharpness_feature is not None:
        if sharpness_feature not in result.keys:
            raise ValueError(f"结果中不包含指标：{sharpness_feature}")
        target_feature: str | None = sharpness_feature
    else:
        target_feature = next(
            (key for key in SHARPNESS_FEATURE_KEYS if key in result.keys), None
        )
    analysis = TemporalAnalysis(low_sharpness_feature=target_feature or "")

    for key in result.keys:
        series = result.series(key)
        minimum, maximum = find_extremes(series, result.timestamps)
        analysis.extremes[key] = {"min": asdict(minimum), "max": asdict(maximum)}
        jumps, _ = detect_jumps(series, result.timestamps, factor=jump_factor)
        analysis.jumps[key] = jumps

    if target_feature is not None:
        segments, threshold = detect_low_sharpness_segments(
            result.series(target_feature),
            result.timestamps,
            threshold=low_threshold,
            min_length=min_segment_length,
        )
        analysis.low_sharpness_segments = segments
        analysis.low_sharpness_threshold = threshold
    return analysis


def summarize_temporal(analysis: TemporalAnalysis) -> str:
    """生成可直接展示的低清晰度摘要文字。"""
    if not analysis.low_sharpness_feature:
        return "低清晰度候选片段：0 段（本次未计算锐度指标）"
    label = FEATURE_LABELS.get(analysis.low_sharpness_feature, analysis.low_sharpness_feature)
    count = len(analysis.low_sharpness_segments)
    if count == 0:
        return f"低清晰度候选片段：0 段（指标 {label}，阈值 {analysis.low_sharpness_threshold:.4g}）"
    parts = [
        f"帧{seg.start_frame}" if seg.start_frame == seg.end_frame else f"帧{seg.start_frame}–{seg.end_frame}"
        for seg in analysis.low_sharpness_segments
    ]
    return (
        f"低清晰度候选片段：{count} 段（指标 {label}，阈值 "
        f"{analysis.low_sharpness_threshold:.4g}）：{'、'.join(parts)}"
    )
