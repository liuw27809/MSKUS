import pytest
from PySide6.QtWidgets import QApplication

from app.config import AppConfig
from app.main_window import MainWindow
from core.roi_manager import RectROI
from storage.project_repository import ProjectRepository


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_main_window_import_seek_roi_and_save(qapp, sample_video, tmp_path, monkeypatch):
    monkeypatch.setenv("MSK_WORKSTATION_HOME", str(tmp_path / "home"))
    repo = ProjectRepository(tmp_path / "projects")
    win = MainWindow(repository=repo, config=AppConfig())
    win.show()

    assert win.project is None
    assert not win.save_action.isEnabled()
    assert not win.roi_widget.isEnabled()

    assert win.load_video(str(sample_video))
    assert win.project is not None
    assert win.project.name == "sample"
    assert win.project.video_path == str(sample_video)
    assert win.save_action.isEnabled()
    assert win.timeline.slider.maximum() == 11
    assert win.timeline.slider.isEnabled()
    assert win.video_widget.pixmap() is not None
    assert not win.video_widget.pixmap().isNull()
    assert "160×120" in win.video_info_label.text()

    # 拖动时间轴 → 预览跳到对应帧
    win.timeline.slider.setValue(5)
    assert win._current_frame == 5
    assert "5 / 11" in win.timeline.frame_label.text()

    # 修改 ROI：模型更新并标记未保存
    win.roi_widget.x1_spin.setValue(0.2)
    assert win.project.rect_roi().x1 == pytest.approx(0.2)
    assert win.dirty

    # 非法 ROI 不发出修改
    win.roi_widget.x2_spin.setValue(0.1)
    assert win.roi_widget.error_label.isVisible()
    assert win.project.rect_roi().x1 == pytest.approx(0.2)
    win.roi_widget.x2_spin.setValue(0.92)
    assert win.roi_widget.error_label.isHidden()

    # 保存并重新读取
    assert win._save_project()
    assert not win.dirty
    assert win.project_file is not None and win.project_file.is_file()
    loaded = repo.load(win.project_file)
    assert loaded.rect_roi() == RectROI(0.2, 0.05, 0.92, 0.95)
    assert loaded.video_info["width"] == 160
    assert loaded.video_info["frame_count"] == 12

    # 新建项目清空工作区
    win._new_project()
    assert win.project is not None and win.project.video_path == ""
    assert not win.provider.is_open
    assert win.timeline.slider.maximum() == 0
    win.close()
