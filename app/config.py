"""应用配置：版本信息、数据目录与本地用户偏好。"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

APP_NAME = "MSK Ultrasound Workstation"
ORG_NAME = "MSK Lab"
APP_VERSION = "0.4.0"

# 特征计算管线版本：以后特征定义或参数变化时递增，保证分析记录可追溯
ALGORITHM_VERSION = "0.3.0"

# 第一阶段优先支持的视频容器
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def app_data_dir() -> Path:
    """应用数据根目录，可用环境变量 MSK_WORKSTATION_HOME 覆盖（便于测试与便携使用）。"""
    override = os.environ.get("MSK_WORKSTATION_HOME")
    root = Path(override) if override else Path.home() / ".msk_ultrasound_workstation"
    root.mkdir(parents=True, exist_ok=True)
    return root


def projects_dir() -> Path:
    path = app_data_dir() / "projects"
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_path() -> Path:
    return app_data_dir() / "config.json"


@dataclass
class AppConfig:
    recent_projects: list[str] = field(default_factory=list)
    last_import_dir: str = ""
    last_export_dir: str = ""
    analysis_workers: int = 0  # 0 表示使用默认值
    max_recent: int = 8

    def add_recent(self, project_file: str) -> None:
        path = str(Path(project_file))
        if path in self.recent_projects:
            self.recent_projects.remove(path)
        self.recent_projects.insert(0, path)
        del self.recent_projects[self.max_recent:]

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        target = path or config_path()
        if not target.is_file():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        cfg = cls()
        recent = raw.get("recent_projects", [])
        if isinstance(recent, list):
            cfg.recent_projects = [str(p) for p in recent if isinstance(p, str)][: cfg.max_recent]
        cfg.last_import_dir = str(raw.get("last_import_dir", ""))
        cfg.last_export_dir = str(raw.get("last_export_dir", ""))
        try:
            cfg.analysis_workers = max(0, int(raw.get("analysis_workers", 0)))
        except (TypeError, ValueError):
            cfg.analysis_workers = 0
        return cfg

    def save(self, path: Path | None = None) -> Path:
        target = path or config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return target
