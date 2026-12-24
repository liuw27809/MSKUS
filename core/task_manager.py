"""后台任务管理：把耗时操作放到 QThread，通过信号回传进度与结果。"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

from analysis.feature_extractor import MODE_ROI, FeatureResult, extract_features
from storage.cache_manager import CacheManager


class FunctionWorker(QThread):
    """在后台线程执行一个无参可调用对象。"""

    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Any], parent=None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:  # noqa: BLE001 - 错误信息需回传界面
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.succeeded.emit(result)


class FeatureAnalysisWorker(QThread):
    """后台执行逐帧特征提取，优先读取缓存；进度以 (已完成帧数, 总帧数) 回传。"""

    progress = Signal(int, int)
    succeeded = Signal(object)  # FeatureResult
    failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        mode: str = MODE_ROI,
        roi: list[float] | None = None,
        cache_manager: CacheManager | None = None,
        max_workers: int | None = None,
        feature_keys: list[str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._video_path = str(video_path)
        self._mode = mode
        self._roi = list(roi) if roi is not None else None
        self._cache = cache_manager
        self._max_workers = max_workers
        self._feature_keys = list(feature_keys) if feature_keys is not None else None

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.emit(done, total)

    def run(self) -> None:
        started = perf_counter()
        try:
            cache_key: str | None = None
            if self._cache is not None:
                try:
                    cache_key = self._cache.make_key(
                        self._video_path,
                        self._mode,
                        self._roi,
                        feature_keys=self._feature_keys,
                    )
                except (OSError, ValueError):
                    cache_key = None
                if cache_key is not None:
                    cached = self._cache.load(cache_key)
                    if cached is not None:
                        cached.elapsed_s = perf_counter() - started
                        self.progress.emit(cached.n_frames, cached.n_frames)
                        self.succeeded.emit(cached)
                        return

            result: FeatureResult = extract_features(
                self._video_path,
                mode=self._mode,
                roi=self._roi,
                progress_callback=self._on_progress,
                max_workers=self._max_workers,
                feature_keys=self._feature_keys,
            )
            result.elapsed_s = perf_counter() - started
            if self._cache is not None and cache_key is not None:
                try:
                    self._cache.save(cache_key, result)
                except OSError:
                    pass  # 缓存写入失败不影响分析结果
            self.succeeded.emit(result)
        except Exception as exc:  # noqa: BLE001 - 错误信息需回传界面
            self.failed.emit(f"{type(exc).__name__}: {exc}")
