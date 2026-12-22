import time

import pytest

from app.config import AppConfig
from app.main_window import MainWindow
from analysis.feature_extractor import FEATURE_KEYS, MODE_FULL_FRAME, MODE_ROI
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

    # 第一次分析：后台线程计算，展示进度、耗时与 8 项指标
    win.feature_panel.analyze_button.click()
    assert win._analysis_running
    assert not win.feature_panel.analyze_button.isEnabled()
    assert not win.new_action.isEnabled()
    _wait_for_analysis(win, qapp)
    status = win.feature_panel.status_label.text()
    assert status.startswith("分析完成：12 帧")
    assert "耗时" in status and "来自缓存" not in status
    assert win.feature_panel.progress_bar.value() == 100
    for key in FEATURE_KEYS:
        assert win.feature_panel._value_labels[key][0].text() != "–"
    assert win.feature_panel.analyze_button.isEnabled()
    assert win.new_action.isEnabled()
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1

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

    # 修改 ROI 后清空旧结果，需重新分析
    win.roi_widget.x1_spin.setValue(0.15)
    assert win.feature_panel.status_label.text().startswith("尚未分析")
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
