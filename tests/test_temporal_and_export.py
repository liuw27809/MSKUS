import csv
import json

import numpy as np
import pytest

from analysis.feature_extractor import FEATURE_KEYS, MODE_ROI, FeatureResult
from analysis.result_exporter import export_all, export_json, export_npy, export_plot_png
from analysis.temporal_analyzer import (
    analyze_temporal,
    detect_jumps,
    detect_low_sharpness_segments,
    find_extremes,
    summarize_temporal,
)


def _make_result(laplacian, fps=10.0, roi=(0.05, 0.05, 0.95, 0.95)):
    values = np.zeros((len(laplacian), len(FEATURE_KEYS)), dtype=np.float64)
    values[:, FEATURE_KEYS.index("laplacian_var")] = np.asarray(laplacian, dtype=np.float64)
    values[:, FEATURE_KEYS.index("brenner")] = np.arange(len(laplacian), dtype=np.float64)
    timestamps = np.arange(len(laplacian), dtype=np.float64) / fps
    return FeatureResult(
        values=values,
        timestamps=timestamps,
        keys=list(FEATURE_KEYS),
        mode=MODE_ROI,
        roi=list(roi),
        fps=fps,
        frame_count=len(laplacian),
    )


def test_extremes_and_jumps_detection():
    values = np.array([10, 10, 10, 9, 8, 10, 10, 10, 50, 10], dtype=np.float64)
    times = np.arange(values.size) / 10.0

    minimum, maximum = find_extremes(values, times)
    assert minimum.kind == "min" and minimum.frame == 4 and minimum.value == 8
    assert maximum.kind == "max" and maximum.frame == 8 and maximum.value == 50
    assert minimum.timestamp == pytest.approx(0.4)
    assert maximum.timestamp == pytest.approx(0.8)

    jumps, threshold = detect_jumps(values, times)
    assert threshold > 0
    assert [jump.frame for jump in jumps] == [8, 9]
    assert [jump.direction for jump in jumps] == ["up", "down"]
    assert jumps[0].delta == pytest.approx(40.0)
    assert jumps[1].delta == pytest.approx(-40.0)

    # 恒定序列与匀速变化不产生突变点
    constant = np.full(10, 7.0)
    assert detect_jumps(constant, times)[0] == []
    ramp = np.arange(10, dtype=np.float64)
    assert detect_jumps(ramp, times)[0] == []
    # 显式阈值生效
    assert len(detect_jumps(values, times, threshold=1.5)[0]) >= 2


def test_low_sharpness_segments_detection():
    values = np.array([10, 10, 2, 2, 10, 10], dtype=np.float64)
    times = np.arange(values.size) / 10.0
    segments, threshold = detect_low_sharpness_segments(values, times)
    expected_threshold = float(np.mean(values) - np.std(values))
    assert threshold == pytest.approx(expected_threshold)
    assert len(segments) == 1
    seg = segments[0]
    assert (seg.start_frame, seg.end_frame) == (2, 3)
    assert seg.start_time == pytest.approx(0.2) and seg.end_time == pytest.approx(0.3)
    assert seg.min_value == pytest.approx(2.0)
    assert seg.mean_value == pytest.approx(2.0)

    # 单帧低值在 min_length=2 时被过滤
    single = np.array([10, 10, 1, 10, 10], dtype=np.float64)
    assert detect_low_sharpness_segments(single, np.arange(5) / 10.0, threshold=5.0)[0]
    assert (
        detect_low_sharpness_segments(single, np.arange(5) / 10.0, threshold=5.0, min_length=2)[0]
        == []
    )
    # 常量序列阈值等于均值，无片段
    const_segments, const_threshold = detect_low_sharpness_segments(
        np.full(5, 3.0), np.arange(5) / 10.0
    )
    assert const_segments == [] and const_threshold == pytest.approx(3.0)


def test_analyze_temporal_result_object():
    result = _make_result([10, 10, 2, 2, 10, 10], fps=20.0)
    analysis = analyze_temporal(result)
    assert set(analysis.extremes) == set(FEATURE_KEYS)
    assert set(analysis.jumps) == set(FEATURE_KEYS)
    assert analysis.low_sharpness_feature == "laplacian_var"
    assert len(analysis.low_sharpness_segments) == 1
    assert analysis.low_sharpness_segments[0].start_frame == 2
    # brenner 是匀速递增序列，无突变点
    assert analysis.jumps["brenner"] == []
    summary = summarize_temporal(analysis)
    assert "低清晰度候选片段：1 段" in summary and "帧2–3" in summary
    payload = analysis.to_dict()
    assert payload["extremes"]["laplacian_var"]["max"]["frame"] == 0
    assert len(payload["jumps"]["laplacian_var"]) == 2
    assert payload["low_sharpness_segments"][0]["end_frame"] == 3
    with pytest.raises(ValueError):
        analyze_temporal(result, sharpness_feature="unknown")


def test_single_feature_result_temporal_and_export(tmp_path):
    from analysis.feature_extractor import SHARPNESS_FEATURE_KEYS

    full = _make_result([10, 10, 2, 2, 10, 10])

    # 仅锐度单指标：自动把该指标用于低清晰度片段检测
    sharp = FeatureResult(
        values=full.values[:, [0]],
        timestamps=full.timestamps,
        keys=["laplacian_var"],
        mode=MODE_ROI,
        roi=full.roi,
        fps=full.fps,
        frame_count=full.n_frames,
    )
    analysis = analyze_temporal(sharp)
    assert analysis.low_sharpness_feature == "laplacian_var"
    assert len(analysis.low_sharpness_segments) == 1
    assert set(analysis.extremes) == {"laplacian_var"}
    paths = export_all(sharp, tmp_path / "single", "sharp", temporal=analysis)
    assert np.load(paths["npy"]).shape == (6, 1)
    assert paths["png"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert SHARPNESS_FEATURE_KEYS[0] == "laplacian_var"

    # 非锐度单指标：不进行低清晰度片段检测
    edge = FeatureResult(
        values=full.values[:, [5]],
        timestamps=full.timestamps,
        keys=["edge_density"],
        mode=MODE_ROI,
        roi=full.roi,
        fps=full.fps,
        frame_count=full.n_frames,
    )
    edge_analysis = analyze_temporal(edge)
    assert edge_analysis.low_sharpness_feature == ""
    assert edge_analysis.low_sharpness_segments == []
    assert "未计算锐度指标" in summarize_temporal(edge_analysis)
    edge_paths = export_all(edge, tmp_path / "edge", "edge", temporal=edge_analysis)
    assert edge_paths["png"].is_file() and edge_paths["csv"].is_file()


def test_export_all_formats(tmp_path):
    result = _make_result([10, 10, 2, 2, 10, 10])
    analysis = analyze_temporal(result)
    out_dir = tmp_path / "out"
    paths = export_all(
        result,
        out_dir,
        "demo",
        temporal=analysis,
        extra={"project": {"name": "Demo"}},
    )
    assert set(paths) == {"csv", "npy", "json", "png"}
    for path in paths.values():
        assert path.is_file() and path.stat().st_size > 0

    with paths["csv"].open(encoding="utf-8", newline="") as fp:
        rows = list(csv.reader(fp))
    assert rows[0] == ["frame", "timestamp_s", *FEATURE_KEYS]
    assert len(rows) == 1 + result.n_frames
    assert rows[1][0] == "0" and float(rows[1][2]) == pytest.approx(10.0)

    matrix = np.load(paths["npy"])
    assert matrix.shape == (result.n_frames, len(FEATURE_KEYS))
    assert np.allclose(matrix, result.values)

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["meta"]["mode"] == MODE_ROI
    assert payload["meta"]["roi"] == pytest.approx(result.roi)
    assert payload["extra"]["project"]["name"] == "Demo"
    assert payload["temporal"]["low_sharpness_feature"] == "laplacian_var"
    assert payload["stats"]["laplacian_var"]["min"] == pytest.approx(2.0)
    assert np.asarray(payload["values"]).shape == (result.n_frames, len(FEATURE_KEYS))

    assert paths["png"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # 单独调用导出函数也正常
    assert export_json(result, tmp_path / "solo.json").is_file()
    assert export_npy(result, tmp_path / "solo.npy").is_file()
    assert export_plot_png(result, tmp_path / "solo.png").is_file()
