"""结果导出：CSV / NPY / JSON / PNG。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from analysis.feature_extractor import FEATURE_LABELS, FeatureResult
from analysis.temporal_analyzer import TemporalAnalysis

PNG_BACKGROUND = "white"


def export_csv(result: FeatureResult, path: str | Path) -> Path:
    """逐帧特征表：frame, timestamp_s, 8 项特征列。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["frame", "timestamp_s", *result.keys])
        for index in range(result.n_frames):
            writer.writerow(
                [
                    index,
                    f"{float(result.timestamps[index]):.6f}",
                    *(f"{float(value):.8g}" for value in result.values[index]),
                ]
            )
    return target


def export_npy(result: FeatureResult, path: str | Path) -> Path:
    """导出 (T, 8) 逐帧特征矩阵（列顺序与 keys 一致）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.asarray(result.values, dtype=np.float64))
    return target


def export_json(
    result: FeatureResult,
    path: str | Path,
    temporal: TemporalAnalysis | None = None,
    extra: dict | None = None,
) -> Path:
    """导出结构化结果：元数据、时间戳、逐帧特征、统计量与可选的时序分析。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stats = {}
    for key in result.keys:
        mean, minimum, maximum = result.stats(key)
        stats[key] = {"mean": mean, "min": minimum, "max": maximum}
    payload = {
        "meta": result.meta_dict(),
        "timestamps": result.timestamps.tolist(),
        "values": result.values.tolist(),
        "stats": stats,
        "temporal": temporal.to_dict() if temporal is not None else None,
    }
    if extra:
        payload["extra"] = extra
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def export_plot_png(
    result: FeatureResult,
    path: str | Path,
    temporal: TemporalAnalysis | None = None,
) -> Path:
    """导出 8 项指标独立子图的时序曲线 PNG（4×2 网格，不合并为综合评分）。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    x_axis = result.timestamps if result.fps > 0 else np.arange(result.n_frames, dtype=float)
    x_label = "Time (s)" if result.fps > 0 else "Frame"

    keys = list(result.keys)
    count = len(keys)
    cols = 1 if count == 1 else 2
    rows = max(1, int(np.ceil(count / cols)))
    figsize = (8, 4) if count == 1 else (12, max(4.5, 1.6 * rows + 1.0))
    figure = Figure(figsize=figsize, dpi=140, facecolor=PNG_BACKGROUND)
    canvas = FigureCanvasAgg(figure)
    axes_grid = figure.subplots(rows, cols, sharex=True, squeeze=False)
    flat_axes = list(axes_grid.flat)
    mode = result.mode
    figure.suptitle(
        f"{result.n_frames} frames | {result.fps:.2f} FPS | mode: {mode}",
        fontsize=11,
    )

    for axis, key in zip(flat_axes, keys):
        series = result.series(key)
        label = FEATURE_LABELS.get(key, key)
        axis.plot(x_axis, series, color="#2563eb", linewidth=1.5, marker="o", markersize=2.5)
        axis.set_title(label, fontsize=9, loc="left")
        axis.grid(True, alpha=0.3)
        axis.tick_params(labelsize=7)

        if temporal is not None:
            if key == temporal.low_sharpness_feature:
                for segment in temporal.low_sharpness_segments:
                    left = x_axis[segment.start_frame]
                    right = x_axis[segment.end_frame]
                    if right == left:
                        pad = (x_axis[1] - x_axis[0]) / 2.0 if len(x_axis) > 1 else 0.5
                        left, right = left - pad, right + pad
                    axis.axvspan(left, right, color="#dc2626", alpha=0.15)
            jumps = temporal.jumps.get(key, [])
            if jumps:
                jump_frames = [jump.frame for jump in jumps]
                axis.scatter(
                    x_axis[jump_frames],
                    series[jump_frames],
                    color="#f59e0b",
                    s=18,
                    zorder=3,
                )
            extreme_info = temporal.extremes.get(key)
            if extreme_info:
                minimum = extreme_info["min"]
                maximum = extreme_info["max"]
                axis.scatter(
                    [minimum["timestamp"] if result.fps > 0 else minimum["frame"]],
                    [minimum["value"]],
                    color="#dc2626",
                    marker="v",
                    s=26,
                    zorder=4,
                )
                axis.scatter(
                    [maximum["timestamp"] if result.fps > 0 else maximum["frame"]],
                    [maximum["value"]],
                    color="#16a34a",
                    marker="^",
                    s=26,
                    zorder=4,
                )

    for axis in flat_axes[count:]:
        axis.set_visible(False)
    for axis in axes_grid[-1, :]:
        if axis.get_visible():
            axis.set_xlabel(x_label, fontsize=8)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    canvas.draw()
    figure.savefig(target, format="png", facecolor=PNG_BACKGROUND)
    return target


def export_all(
    result: FeatureResult,
    directory: str | Path,
    stem: str,
    temporal: TemporalAnalysis | None = None,
    extra: dict | None = None,
) -> dict[str, Path]:
    """一次导出 CSV / NPY / JSON / PNG 四种格式，返回 {格式: 路径}。"""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": export_csv(result, out_dir / f"{stem}.csv"),
        "npy": export_npy(result, out_dir / f"{stem}.npy"),
        "json": export_json(result, out_dir / f"{stem}.json", temporal=temporal, extra=extra),
        "png": export_plot_png(result, out_dir / f"{stem}.png", temporal=temporal),
    }
    return paths
