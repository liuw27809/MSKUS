"""主窗口：组织视频工作区、项目面板、ROI 面板与特征面板。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from analysis.feature_extractor import FEATURE_LABELS, MODE_LABELS, MODE_ROI, FeatureResult
from analysis.result_exporter import export_all
from analysis.temporal_analyzer import TemporalAnalysis, analyze_temporal
from app.config import APP_NAME, APP_VERSION, AppConfig
from core.frame_provider import FrameProvider
from core.roi_manager import RectROI
from core.task_manager import FeatureAnalysisWorker
from core.video_reader import VideoInfo
from storage.cache_manager import CacheManager
from storage.project_repository import Project, ProjectRepository
from ui.curve_widget import CurveWidget
from ui.feature_panel import FeaturePanel
from ui.project_panel import ProjectPanel
from ui.roi_widget import RoiWidget
from ui.timeline_widget import TimelineWidget, format_timestamp
from ui.video_widget import VideoWidget

VIDEO_DIALOG_FILTER = "视频文件 (*.mp4 *.avi *.mov *.mkv *.m4v);;所有文件 (*)"


class MainWindow(QMainWindow):
    def __init__(
        self,
        repository: ProjectRepository | None = None,
        config: AppConfig | None = None,
        cache_manager: CacheManager | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.repo = repository or ProjectRepository()
        self.config = config or AppConfig.load()
        self.cache_manager = cache_manager or CacheManager()
        self.provider = FrameProvider()
        self.project: Project | None = None
        self.project_file: Path | None = None
        self.dirty = False
        self._current_frame = 0
        self._analysis_worker: FeatureAnalysisWorker | None = None
        self._analysis_running = False
        self._analysis_token = 0
        self.current_result: FeatureResult | None = None
        self.temporal_result: TemporalAnalysis | None = None

        self.setWindowTitle(APP_NAME)
        self.resize(1360, 860)
        self.setMinimumSize(1080, 680)

        self._build_ui()
        if self.config.analysis_workers > 0:
            self.feature_panel.set_workers(self.config.analysis_workers)
        self._build_actions()
        self._apply_project(None)
        self._update_header()
        self._update_actions()
        self.statusBar().showMessage("就绪：新建项目或导入视频开始分析")

    # ------------------------------------------------------------------ UI 构建
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(12, 12, 12, 12)
        body_layout.setSpacing(0)
        root.addWidget(body, 1)

        self.project_panel = ProjectPanel()
        self.project_panel.setMinimumWidth(270)
        self.project_panel.edited.connect(self._on_project_edited)
        self.project_panel.save_requested.connect(lambda: self._save_project())

        video_area = QWidget()
        video_layout = QVBoxLayout(video_area)
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.setSpacing(8)

        self.video_widget = VideoWidget()
        video_layout.addWidget(self.video_widget, 1)

        self.video_info_label = QLabel("分辨率 –  ·  帧率 –  ·  帧数 –  ·  时长 –")
        self.video_info_label.setObjectName("mutedLabel")
        video_layout.addWidget(self.video_info_label)

        self.timeline = TimelineWidget()
        self.timeline.frame_requested.connect(self._show_frame)
        video_layout.addWidget(self.timeline)

        self.curve_widget = CurveWidget()
        self.curve_widget.frame_requested.connect(self._show_frame)
        video_layout.addWidget(self.curve_widget)

        right_panel = QWidget()
        right_panel.setMinimumWidth(300)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        self.roi_widget = RoiWidget()
        self.roi_widget.roi_changed.connect(self._on_roi_changed)
        right_layout.addWidget(self.roi_widget)

        self.feature_panel = FeaturePanel()
        self.feature_panel.analyze_requested.connect(self._start_analysis)
        self.feature_panel.export_requested.connect(self._on_export_requested)
        right_layout.addWidget(self.feature_panel, 1)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(8)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.project_panel)
        splitter.addWidget(video_area)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([290, 720, 320])
        body_layout.addWidget(splitter)

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("headerBar")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(18, 10, 18, 10)
        layout.setSpacing(16)

        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel(APP_NAME)
        title.setObjectName("headerTitle")
        subtitle = QLabel("肌骨超声视频时序分析工作站")
        subtitle.setObjectName("headerSubtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        layout.addLayout(titles)
        layout.addStretch(1)

        self.header_context = QLabel("")
        self.header_context.setObjectName("headerContext")
        layout.addWidget(self.header_context, 0, Qt.AlignVCenter)
        return header

    def _build_actions(self) -> None:
        self.new_action = QAction("新建项目", self)
        self.new_action.setShortcut(QKeySequence.New)
        self.new_action.triggered.connect(lambda: self._new_project())

        self.import_action = QAction("导入视频…", self)
        self.import_action.setShortcut(QKeySequence.Open)
        self.import_action.triggered.connect(lambda: self._import_video())

        self.save_action = QAction("保存项目", self)
        self.save_action.setShortcut(QKeySequence.Save)
        self.save_action.triggered.connect(lambda: self._save_project())

        exit_action = QAction("退出", self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.triggered.connect(self.close)

        about_action = QAction("关于", self)
        about_action.triggered.connect(lambda: self._show_about())

        file_menu = self.menuBar().addMenu("文件")
        file_menu.addAction(self.new_action)
        file_menu.addAction(self.import_action)
        file_menu.addAction(self.save_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

        help_menu = self.menuBar().addMenu("帮助")
        help_menu.addAction(about_action)

        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextOnly)
        toolbar.addAction(self.new_action)
        toolbar.addAction(self.import_action)
        toolbar.addAction(self.save_action)
        self.addToolBar(toolbar)

    # ------------------------------------------------------------------ 项目与视频
    def _new_project(self) -> None:
        if not self._confirm_discard():
            return
        self.provider.close()
        self.project = self.repo.new_project()
        self.project_file = None
        self._current_frame = 0
        self._analysis_token += 1
        self.video_widget.show_placeholder()
        self.video_widget.set_roi(self.project.rect_roi())
        self.timeline.clear()
        self._clear_analysis_result()
        self.video_info_label.setText("分辨率 –  ·  帧率 –  ·  帧数 –  ·  时长 –")
        self._apply_project(self.project)
        self.project_panel.set_status("新项目尚未保存")
        self.dirty = False
        self._update_header()
        self._update_actions()
        self.statusBar().showMessage("已新建项目：请在左侧填写项目信息并导入视频")

    def _import_video(self) -> None:
        start_dir = self.config.last_import_dir or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "导入视频", start_dir, VIDEO_DIALOG_FILTER)
        if path:
            self.load_video(path)

    def load_video(self, path: str) -> bool:
        """导入视频并绑定到当前项目（没有项目时自动创建）。"""
        try:
            info = self.provider.open(path)
        except (OSError, FileNotFoundError, ValueError) as exc:
            QMessageBox.critical(self, "导入失败", f"无法导入视频：\n{exc}")
            return False

        self.config.last_import_dir = str(Path(path).parent)

        if self.project is None:
            self.project = self.repo.new_project(name=Path(path).stem)
        elif not self.project.video_path and self.project.name in ("", "未命名项目"):
            self.project.name = Path(path).stem

        self.project.video_path = str(Path(path))
        self.project.video_info = info.to_dict()
        self._current_frame = 0
        self._analysis_token += 1
        self._clear_analysis_result()

        self._apply_project(self.project)
        self.timeline.set_video_info(info)
        self._show_frame(0)
        self.video_info_label.setText(self._format_video_info(info))
        self._save_project(
            message=f"已导入视频：{Path(path).name}（{info.width}×{info.height}，"
            f"{info.fps:.1f} FPS，{info.frame_count} 帧）"
        )
        return True

    def _apply_project(self, project: Project | None) -> None:
        """把项目状态同步到各面板；project 为 None 表示清空工作区。"""
        self.project_panel.set_project(project)
        self.roi_widget.setEnabled(project is not None)
        if project is None:
            self.provider.close()
            self.video_widget.show_placeholder()
            self.video_widget.set_roi(None)
            self.timeline.clear()
            self._clear_analysis_result()
            self.video_info_label.setText("分辨率 –  ·  帧率 –  ·  帧数 –  ·  时长 –")
        else:
            self.roi_widget.set_roi(project.rect_roi())
            self.video_widget.set_roi(project.rect_roi())
        self._update_header()
        self._update_actions()

    def _on_project_edited(self) -> None:
        if self.project is None:
            return
        self._mark_dirty()

    def _on_roi_changed(self, roi: RectROI) -> None:
        if self.project is None:
            return
        self.project.set_roi(roi)
        self.video_widget.set_roi(roi)
        # ROI 变化后旧分析结果不再对应当前参数
        self._analysis_token += 1
        self._clear_analysis_result()
        self._mark_dirty()

    def _mark_dirty(self) -> None:
        self.dirty = True
        self.project_panel.set_status("有未保存的修改")
        self._update_header()
        self._update_actions()

    def _save_project(self, message: str | None = None) -> bool:
        if self.project is None:
            return False
        try:
            self.project_file = self.repo.save(self.project)
        except OSError as exc:
            QMessageBox.critical(self, "保存失败", f"无法保存项目：\n{exc}")
            return False

        self.config.add_recent(str(self.project_file))
        try:
            self.config.save()
        except OSError:
            pass

        self.dirty = False
        self.project_panel.set_status(f"已保存 · {datetime.now().strftime('%H:%M:%S')}")
        self._update_header()
        self._update_actions()
        self.statusBar().showMessage(message or f"项目已保存：{self.project_file}", 8000)
        return True

    # ------------------------------------------------------------------ 视频显示
    def _show_frame(self, index: int) -> None:
        if not self.provider.is_open:
            return
        frame = self.provider.frame(int(index))
        if frame is None:
            self.statusBar().showMessage(f"无法读取第 {index} 帧", 5000)
            return
        self._current_frame = int(index)
        self.video_widget.show_frame(frame)
        self.timeline.set_frame(self._current_frame)
        if self.current_result is not None:
            self.curve_widget.set_frame(self._current_frame)

    @staticmethod
    def _format_video_info(info: VideoInfo) -> str:
        fps_text = f"{info.fps:.1f} FPS" if info.fps > 0 else "帧率未知"
        return (
            f"分辨率 {info.width}×{info.height}  ·  帧率 {fps_text}  ·  "
            f"帧数 {info.frame_count}  ·  时长 {format_timestamp(info.duration_s)}"
        )

    # ------------------------------------------------------------------ 状态同步
    def _update_header(self) -> None:
        if self.project is None:
            self.header_context.setText("项目：未打开项目   ·   视频：未导入视频   ·   帧率：–")
            self.setWindowTitle(APP_NAME)
            return

        proj_name = self.project.name or "未命名项目"
        video_name = Path(self.project.video_path).name if self.project.video_path else "未导入视频"
        info = self.provider.info if self.provider.is_open else None
        fps_text = f"{info.fps:.1f} FPS" if info is not None and info.fps > 0 else "–"
        dirty_mark = "   ·   未保存" if self.dirty else ""
        self.header_context.setText(
            f"项目：{proj_name}   ·   视频：{video_name}   ·   帧率：{fps_text}{dirty_mark}"
        )
        self.setWindowTitle(f"{proj_name} — {APP_NAME}")

    def _update_actions(self) -> None:
        self.save_action.setEnabled(self.project is not None)
        self.new_action.setEnabled(not self._analysis_running)
        self.import_action.setEnabled(not self._analysis_running)
        self.roi_widget.setEnabled(self.project is not None and not self._analysis_running)
        can_analyze = (
            self.project is not None
            and self.provider.is_open
            and bool(self.project.video_path)
            and not self._analysis_running
        )
        self.feature_panel.set_analysis_available(can_analyze)

    # ------------------------------------------------------------------ 特征分析
    def _start_analysis(self) -> None:
        if self._analysis_running or self.project is None:
            return
        video_path = self.project.video_path
        if not video_path or not Path(video_path).is_file():
            self.feature_panel.set_error(f"视频文件不存在：{video_path or '未导入视频'}")
            return
        if not self.provider.is_open:
            self.feature_panel.set_error("视频尚未成功打开，无法分析")
            return

        mode = self.feature_panel.current_mode()
        roi = self.project.rect_roi().to_list() if mode == MODE_ROI else None
        workers = self.feature_panel.workers()
        feature_keys = self.feature_panel.selected_feature_keys()
        self._analysis_token += 1
        token = self._analysis_token
        worker = FeatureAnalysisWorker(
            video_path,
            mode=mode,
            roi=roi,
            cache_manager=self.cache_manager,
            max_workers=workers,
            feature_keys=feature_keys,
            parent=self,
        )
        worker.progress.connect(self._on_analysis_progress)
        worker.succeeded.connect(lambda result, t=token: self._on_analysis_succeeded(t, result))
        worker.failed.connect(lambda message, t=token: self._on_analysis_failed(t, message))
        worker.finished.connect(self._on_analysis_worker_finished)
        self._analysis_worker = worker
        self._analysis_running = True
        self.feature_panel.set_busy(True)
        self._update_actions()
        if self.config.analysis_workers != workers:
            self.config.analysis_workers = workers
            try:
                self.config.save()
            except OSError:
                pass
        scope_text = (
            "全部指标"
            if feature_keys is None
            else f"单指标 {FEATURE_LABELS.get(feature_keys[0], feature_keys[0])}"
        )
        self.statusBar().showMessage(
            f"正在分析逐帧特征（{MODE_LABELS.get(mode, mode)} · {scope_text} · {workers} 线程）…"
        )
        worker.start()

    def _on_analysis_progress(self, done: int, total: int) -> None:
        if not self._analysis_running:
            return
        self.feature_panel.set_progress(done, total)

    def _clear_analysis_result(self) -> None:
        self.current_result = None
        self.temporal_result = None
        self.feature_panel.clear_result()
        self.curve_widget.clear()

    def _on_analysis_succeeded(self, token: int, result: FeatureResult) -> None:
        if token != self._analysis_token:
            return
        self._analysis_running = False
        self._analysis_worker = None
        self.current_result = result
        self.temporal_result = analyze_temporal(result)
        self.feature_panel.set_busy(False)
        self.feature_panel.set_result(result)
        self.curve_widget.set_result(result, self.temporal_result)
        self.curve_widget.set_frame(self._current_frame)
        self._update_actions()
        cache_note = "（来自缓存）" if result.from_cache else ""
        self.statusBar().showMessage(
            f"分析完成：{result.n_frames} 帧，耗时 {result.elapsed_s:.3f} s{cache_note}", 10000
        )

    def _on_analysis_failed(self, token: int, message: str) -> None:
        if token != self._analysis_token:
            return
        self._analysis_running = False
        self._analysis_worker = None
        self.feature_panel.set_busy(False)
        self.feature_panel.set_error(message)
        self._update_actions()
        self.statusBar().showMessage(f"分析失败：{message}", 10000)
        QMessageBox.warning(self, "分析失败", f"逐帧特征分析失败：\n{message}")

    def _on_analysis_worker_finished(self) -> None:
        worker = self.sender()
        if worker is self._analysis_worker:
            self._analysis_worker = None
        if worker is not None:
            worker.deleteLater()

    # ------------------------------------------------------------------ 结果导出
    @staticmethod
    def _export_stem(name: str) -> str:
        cleaned = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in name).strip(" .")
        cleaned = cleaned.replace(" ", "_")
        return cleaned or "analysis"

    def _on_export_requested(self) -> None:
        if self.current_result is None:
            return
        if self.config.last_export_dir:
            start_dir = self.config.last_export_dir
        elif self.project is not None and self.project.video_path:
            start_dir = str(Path(self.project.video_path).parent)
        else:
            start_dir = str(Path.home())
        directory = QFileDialog.getExistingDirectory(self, "导出分析结果", start_dir)
        if not directory:
            return
        self.config.last_export_dir = directory
        try:
            self.config.save()
        except OSError:
            pass
        self._export_results(directory)

    def _export_results(self, directory: str | Path) -> bool:
        """把当前分析结果导出为 CSV / NPY / JSON / PNG 到指定目录。"""
        if self.current_result is None:
            return False
        base_name = self.project.name if self.project is not None else ""
        if not base_name and self.project is not None and self.project.video_path:
            base_name = Path(self.project.video_path).stem
        stem = self._export_stem(base_name or "analysis")
        extra = {
            "project": {
                "id": self.project.id if self.project is not None else None,
                "name": self.project.name if self.project is not None else None,
                "tissue_type": self.project.tissue_type if self.project is not None else None,
                "scan_mode": self.project.scan_mode if self.project is not None else None,
                "notes": self.project.notes if self.project is not None else None,
                "roi": self.project.roi if self.project is not None else None,
                "video_path": self.project.video_path if self.project is not None else None,
            }
        }
        try:
            paths = export_all(
                self.current_result,
                directory,
                stem,
                temporal=self.temporal_result,
                extra=extra,
            )
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", f"无法导出分析结果：\n{exc}")
            return False
        self.statusBar().showMessage(
            f"已导出 {len(paths)} 个文件到：{directory}", 10000
        )
        return True

    # ------------------------------------------------------------------ 关闭与关于
    def _confirm_discard(self) -> bool:
        if not self.dirty or self.project is None:
            return True
        answer = QMessageBox.question(
            self,
            "未保存的修改",
            f"项目“{self.project.name or '未命名项目'}”有未保存的修改，是否先保存？",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if answer == QMessageBox.Save:
            return self._save_project()
        return answer != QMessageBox.Cancel

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            f"关于 {APP_NAME}",
            f"{APP_NAME}\n版本 {APP_VERSION}\n\n肌骨超声视频时序分析工作站（第一阶段）\n"
            "Python + PySide6 + OpenCV + PyQtGraph + SQLite",
        )

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if not self._confirm_discard():
            event.ignore()
            return
        if self._analysis_worker is not None and self._analysis_worker.isRunning():
            self._analysis_worker.wait()
        self.provider.close()
        event.accept()
