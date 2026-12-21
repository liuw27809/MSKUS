"""分析项目的本地持久化（V0.1 使用 JSON 文件，每个项目一个文件）。"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

from app.config import ALGORITHM_VERSION, projects_dir
from core.roi_manager import DEFAULT_ROI, RectROI


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_project_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"proj_{stamp}_{uuid.uuid4().hex[:6]}"


@dataclass
class Project:
    id: str = field(default_factory=new_project_id)
    name: str = "未命名项目"
    video_path: str = ""
    video_info: dict = field(default_factory=dict)
    tissue_type: str = "未指定"
    scan_mode: str = "未指定"
    roi: list[float] = field(default_factory=lambda: list(DEFAULT_ROI))
    notes: str = ""
    algorithm_version: str = ALGORITHM_VERSION
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)

    def rect_roi(self) -> RectROI:
        return RectROI.from_dict(self.roi)

    def set_roi(self, roi: RectROI) -> None:
        self.roi = roi.to_list()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Project":
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        project = cls(**filtered)
        # 保证反序列化后的 ROI 合法
        project.roi = project.rect_roi().to_list()
        return project


class ProjectRepository:
    """项目仓库：save / load / list。"""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else projects_dir()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def new_project(self, name: str = "未命名项目", video_path: str = "") -> Project:
        return Project(name=name or "未命名项目", video_path=str(video_path) if video_path else "")

    def path_for(self, project: Project) -> Path:
        return self.base_dir / f"{project.id}.json"

    def save(self, project: Project) -> Path:
        project.updated_at = _now_iso()
        target = self.path_for(project)
        target.write_text(
            json.dumps(project.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    def load(self, project_file: str | Path) -> Project:
        path = Path(project_file)
        if not path.is_file():
            candidate = self.base_dir / f"{project_file}.json"
            if candidate.is_file():
                path = candidate
            else:
                raise FileNotFoundError(f"项目文件不存在：{project_file}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"项目文件格式错误：{path}")
        return Project.from_dict(data)

    def list_projects(self) -> list[Project]:
        projects: list[Project] = []
        for path in self.base_dir.glob("*.json"):
            try:
                projects.append(self.load(path))
            except (OSError, ValueError, TypeError):
                continue
        projects.sort(key=lambda p: p.updated_at, reverse=True)
        return projects
