"""帧提供器：封装 VideoReader 并带小型 LRU 缓存，减少时间轴拖动时的重复解码。"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from core.video_reader import VideoInfo, VideoReader


class FrameProvider:
    def __init__(self, cache_size: int = 32) -> None:
        self._cache_size = max(cache_size, 1)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._reader: VideoReader | None = None

    @property
    def info(self) -> VideoInfo | None:
        return self._reader.info if self._reader is not None else None

    @property
    def is_open(self) -> bool:
        return self._reader is not None and self._reader.is_open

    def open(self, path: str | Path) -> VideoInfo:
        reader = VideoReader(path)
        info = reader.open()
        self.close()
        self._reader = reader
        self._cache.clear()
        return info

    def frame(self, index: int) -> np.ndarray | None:
        if self._reader is None:
            raise RuntimeError("视频尚未打开")
        info = self._reader.info
        if index < 0 or (info is not None and info.frame_count > 0 and index >= info.frame_count):
            return None
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached
        frame = self._reader.read_frame(index)
        if frame is None:
            return None
        self._cache[index] = frame
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return frame

    def close(self) -> None:
        if self._reader is not None:
            self._reader.release()
        self._reader = None
        self._cache.clear()

    def __enter__(self) -> "FrameProvider":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
