"""视频文件读取：元数据查询与按帧定位读取。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import VIDEO_SUFFIXES


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    fourcc: str = ""
    source_type: str = "video"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "VideoInfo | None":
        if not data:
            return None
        try:
            return cls(
                path=str(data["path"]),
                width=int(data["width"]),
                height=int(data["height"]),
                fps=float(data["fps"]),
                frame_count=int(data["frame_count"]),
                duration_s=float(data["duration_s"]),
                fourcc=str(data.get("fourcc", "")),
                source_type=str(data.get("source_type", "video")),
            )
        except (KeyError, TypeError, ValueError):
            return None


def _decode_fourcc(value: int) -> str:
    if not value:
        return ""
    chars = [chr((value >> 8 * i) & 0xFF) for i in range(4)]
    return "".join(c for c in chars if c.strip("\x00 "))


class VideoReader:
    """基于 OpenCV 的顺序视频读取器，支持按帧号 seek。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._cap: cv2.VideoCapture | None = None
        self._info: VideoInfo | None = None

    @property
    def info(self) -> VideoInfo | None:
        return self._info

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> VideoInfo:
        if not self.path.is_file():
            raise FileNotFoundError(f"视频文件不存在：{self.path}")
        if self.path.suffix.lower() not in VIDEO_SUFFIXES:
            supported = "、".join(VIDEO_SUFFIXES)
            raise ValueError(f"不支持的视频格式 {self.path.suffix}，当前支持：{supported}")

        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise OSError(f"无法打开视频文件：{self.path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            cap.release()
            raise OSError(f"无法读取视频尺寸：{self.path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0

        self.release()
        self._cap = cap
        self._info = VideoInfo(
            path=str(self.path),
            width=width,
            height=height,
            fps=fps,
            frame_count=max(frame_count, 0),
            duration_s=duration,
            fourcc=_decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC) or 0)),
        )
        return self._info

    def read_frame(self, index: int) -> np.ndarray | None:
        """读取指定帧号（从 0 开始）的 BGR 图像；越界或解码失败返回 None。"""
        if self._cap is None or self._info is None:
            raise RuntimeError("视频尚未打开")
        if index < 0:
            return None
        if self._info.frame_count > 0 and index >= self._info.frame_count:
            return None
        if not self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def iter_frames(self):
        """从第 0 帧开始顺序解码全部帧，产出 BGR 图像。"""
        if self._cap is None or self._info is None:
            raise RuntimeError("视频尚未打开")
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            yield frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self._info = None

    def __enter__(self) -> "VideoReader":
        self.open()
        return self

    def __exit__(self, *_exc) -> None:
        self.release()
