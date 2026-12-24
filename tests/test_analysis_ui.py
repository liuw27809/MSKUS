import time

import pytest

from app.config import AppConfig
from app.main_window import MainWindow
from analysis.feature_extractor import (
    FEATURE_KEYS,
    MODE_FULL_FRAME,
    MODE_ROI,
    default_workers,
    max_workers_limit,
)
from storage.cache_manager import CacheManager
from storage.project_repository import ProjectRepository


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def _wait_for_analysis(win, qapp, timeout=5.0):
    deadline = time.monotonic() + timeout
    while win._analysis_running:
        qapp.processEvents()
        if time.monotonic() > deadline:
            raise AssertionError("等待分析任务超时")
        time.sleep(0.01)
    qapp.processEvents()


def test_analysis_panel_background_run_and_cache(qapp, sample_video, tmp_path):
    cache = CacheManager(tmp_path / "cache")
    win = MainWindow(
        repository=ProjectRepository(tmp_path / "projects"),
        config=AppConfig(),
        cache_manager=cache,
    )
    win.show()
    assert not win.feature_panel.analyze_button.isEnabled()
    assert win.feature_panel.current_mode() == MODE_ROI

    assert win.load_video(str(sample_video))
    assert win.feature_panel.analyze_button.isEnabled()
    assert win.feature_panel.workers() == default_workers()
    assert win.feature_panel.worker_spin.maximum() == max_workers_limit()
    win.feature_panel.set_workers(2)
    assert win.feature_panel.workers() == 2

    # 第一次分析：后台线程计算，展示进度、耗时与 8 项指标
    win.feature_panel.analyze_button.click()
    assert win._analysis_running
    assert not win.feature_panel.analyze_button.isEnabled()
    assert not win.feature_panel.worker_spin.isEnabled()
    assert not win.new_action.isEnabled()
    assert "2 线程" in win.statusBar().currentMessage()
    _wait_for_analysis(win, qapp)
    assert win.config.analysis_workers == 2
    assert win.feature_panel.worker_spin.isEnabled()
    status = win.feature_panel.status_label.text()
    assert status.startswith("分析完成：12 帧")
    assert "耗时" in status and "来自缓存" not in status
    assert win.feature_panel.progress_bar.value() == 100
    for key in FEATURE_KEYS:
        assert win.feature_panel._value_labels[key][0].text() != "–"
    assert win.feature_panel.analyze_button.isEnabled()
    assert win.new_action.isEnabled()
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1

    # 曲线与视频双向联动 + 时序分析标注
    curve = win.curve_widget
    assert curve._result is win.current_result
    assert curve._x_axis is not None and len(curve._x_axis) == 12
    assert "极值" in curve.info_label.text()
    assert "突变点" in curve.info_label.text()
    assert "低清晰度候选" in curve.info_label.text()
    win.timeline.slider.setValue(4)
    assert win._current_frame == 4
    assert curve._marker is not None
    assert curve._marker.value() == pytest.approx(win.current_result.timestamps[4])
    selected = curve.select_frame_at_x(win.current_result.timestamps[7])
    assert selected == 7
    assert win._current_frame == 7
    assert win.timeline.slider.value() == 7
    curve.set_metric("edge_density")
    assert curve.current_key() == "edge_density"
    assert curve._marker is not None
    assert win.feature_panel.export_button.isEnabled()

    # 导出四种格式
    export_dir = tmp_path / "export"
    assert win._export_results(export_dir)
    for suffix in (".csv", ".npy", ".json", ".png"):
        target = export_dir / f"sample{suffix}"
        assert target.is_file() and target.stat().st_size > 0

    # 相同参数再次分析：命中缓存
    win.feature_panel.analyze_button.click()
    _wait_for_analysis(win, qapp)
    assert "来自缓存" in win.feature_panel.status_label.text()
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1

    # 切换全帧模式：重新计算并生成新的缓存文件
    win.feature_panel.set_mode(MODE_FULL_FRAME)
    win.feature_panel.analyze_button.click()
    _wait_for_analysis(win, qapp)
    status = win.feature_panel.status_label.text()
    assert "全帧" in status and "来自缓存" not in status
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2

    # 单指标分析：只计算所选指标并单独展示曲线
    win.feature_panel.set_feature_scope("laplacian_var")
    assert win.feature_panel.selected_feature_keys() == ["laplacian_var"]
    assert "单指标" in win.feature_panel.feature_combo.currentText()
    win.feature_panel.analyze_button.click()
    _wait_for_analysis(win, qapp)
    assert win.current_result.keys == ["laplacian_var"]
    assert win.current_result.values.shape == (12, 1)
    assert "单指标：Laplacian Variance" in win.feature_panel.status_label.text()
    for key in FEATURE_KEYS:
        text = win.feature_panel._value_labels[key][0].text()
        if key == "laplacian_var":
            assert text != "–"
        else:
            assert text == "–"
    assert win.curve_widget.metric_combo.count() == 1
    assert win.curve_widget.current_key() == "laplacian_var"
    assert "低清晰度候选" in win.curve_widget.info_label.text()
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 3
    single_export = tmp_path / "export_single"
    assert win._export_results(single_export)
    assert (single_export / "sample.png").is_file()
    assert (single_export / "sample.csv").read_text(encoding="utf-8").splitlines()[0].split(",") == [
        "frame",
        "timestamp_s",
        "laplacian_var",
    ]

    # 修改 ROI 后清空旧结果与曲线，需重新分析
    win.roi_widget.x1_spin.setValue(0.15)
    assert win.feature_panel.status_label.text().startswith("尚未分析")
    assert win.current_result is None and win.temporal_result is None
    assert win.curve_widget._result is None
    assert not win.feature_panel.export_button.isEnabled()
    assert all(
        labels[0].text() == "–" for labels in win.feature_panel._value_labels.values()
    )
    win.dirty = False  # 跳过关闭时的未保存确认框
    win.close()


def test_analysis_error_is_reported(qapp, sample_video, tmp_path):
    win = MainWindow(
        repository=ProjectRepository(tmp_path / "projects"),
        config=AppConfig(),
        cache_manager=CacheManager(tmp_path / "cache"),
    )
    win.show()
    assert win.load_video(str(sample_video))
    # 模拟项目绑定的视频文件已不存在
    win.project.video_path = str(tmp_path / "missing.avi")
    win._start_analysis()
    assert not win._analysis_running
    assert win.feature_panel.error_label.isVisible()
    assert "视频文件不存在" in win.feature_panel.error_label.text()
    win.close()
