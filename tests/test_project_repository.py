import json

import pytest

from app.config import ALGORITHM_VERSION, AppConfig
from core.roi_manager import RectROI
from storage.project_repository import Project, ProjectRepository


def test_project_roundtrip(tmp_path):
    repo = ProjectRepository(tmp_path / "projects")
    project = repo.new_project("Demo Study", "C:/data/scan_001.mp4")
    project.video_info = {"width": 640, "height": 480, "fps": 30.0, "frame_count": 600}
    project.tissue_type = "肌腱"
    project.scan_mode = "动态扫查"
    project.notes = "肌腱纵切面"
    project.set_roi(RectROI(0.08, 0.05, 0.92, 0.95))

    saved_path = repo.save(project)
    assert saved_path.is_file()
    assert project.updated_at >= project.created_at

    loaded = repo.load(saved_path)
    assert loaded.name == "Demo Study"
    assert loaded.video_path == "C:/data/scan_001.mp4"
    assert loaded.video_info["frame_count"] == 600
    assert loaded.tissue_type == "肌腱"
    assert loaded.scan_mode == "动态扫查"
    assert loaded.notes == "肌腱纵切面"
    assert loaded.rect_roi() == RectROI(0.08, 0.05, 0.92, 0.95)
    assert loaded.algorithm_version == ALGORITHM_VERSION
    assert loaded.id == project.id


def test_repository_list_and_load_by_id(tmp_path):
    repo = ProjectRepository(tmp_path / "projects")
    first = repo.new_project("A")
    second = repo.new_project("B")
    repo.save(first)
    repo.save(second)

    listed = repo.list_projects()
    assert {p.id for p in listed} == {first.id, second.id}
    assert repo.load(second.id).name == "B"

    (repo.base_dir / "broken.json").write_text("{not json", encoding="utf-8")
    assert len(repo.list_projects()) == 2

    with pytest.raises(FileNotFoundError):
        repo.load("does_not_exist")


def test_project_from_dict_ignores_unknown_fields_and_fixes_roi(tmp_path):
    data = {
        "id": "proj_fixed",
        "name": "X",
        "roi": [0.9, 0.8, 0.1, 0.2],
        "future_field": 123,
    }
    project = Project.from_dict(data)
    assert project.name == "X"
    assert project.rect_roi() == RectROI(0.1, 0.2, 0.9, 0.8)


def test_app_config_recent_and_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("MSK_WORKSTATION_HOME", str(tmp_path / "home"))
    cfg = AppConfig()
    cfg.add_recent("a.json")
    cfg.add_recent("b.json")
    cfg.add_recent("a.json")
    assert cfg.recent_projects == ["a.json", "b.json"]
    cfg.last_import_dir = str(tmp_path)

    path = cfg.save()
    assert path.is_file()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["recent_projects"] == ["a.json", "b.json"]

    loaded = AppConfig.load()
    assert loaded.recent_projects == ["a.json", "b.json"]
    assert loaded.last_import_dir == str(tmp_path)

    path.write_text("broken", encoding="utf-8")
    assert AppConfig.load().recent_projects == []
