"""矩形 ROI 定义与归一化坐标换算。

ROI 坐标均为相对视频帧宽高的归一化值（0~1），与视频分辨率无关，
便于在项目文件中保存并在不同帧 / 不同分辨率之间复用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

FULL_FRAME = (0.0, 0.0, 1.0, 1.0)
# 默认裁掉画面四周 5%，避免设备黑边影响特征
DEFAULT_ROI = (0.05, 0.05, 0.95, 0.95)


@dataclass(frozen=True)
class RectROI:
    """归一化矩形区域，坐标为 (x_min, y_min, x_max, y_max)。"""

    x1: float = DEFAULT_ROI[0]
    y1: float = DEFAULT_ROI[1]
    x2: float = DEFAULT_ROI[2]
    y2: float = DEFAULT_ROI[3]

    def __post_init__(self) -> None:
        x1, x2 = sorted((float(self.x1), float(self.x2)))
        y1, y2 = sorted((float(self.y1), float(self.y2)))
        x1 = min(max(x1, 0.0), 1.0)
        x2 = min(max(x2, 0.0), 1.0)
        y1 = min(max(y1, 0.0), 1.0)
        y2 = min(max(y2, 0.0), 1.0)
        if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
            raise ValueError("ROI 面积必须大于 0")
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "x2", x2)
        object.__setattr__(self, "y2", y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def slice_bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        """返回像素切片边界 (px1, py1, px2, py2)，可用于 image[py1:py2, px1:px2]。"""
        if width <= 0 or height <= 0:
            raise ValueError("图像尺寸必须为正数")
        px1 = min(max(int(round(self.x1 * width)), 0), width - 1)
        py1 = min(max(int(round(self.y1 * height)), 0), height - 1)
        px2 = min(max(int(round(self.x2 * width)), px1 + 1), width)
        py2 = min(max(int(round(self.y2 * height)), py1 + 1), height)
        return px1, py1, px2, py2

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """返回 OpenCV 风格的 (x, y, w, h)。"""
        px1, py1, px2, py2 = self.slice_bounds(width, height)
        return px1, py1, px2 - px1, py2 - py1

    def crop(self, image: np.ndarray) -> np.ndarray:
        """裁剪图像（支持灰度图或彩色图）。"""
        if image.ndim < 2:
            raise ValueError("输入图像至少应为二维数组")
        height, width = image.shape[:2]
        px1, py1, px2, py2 = self.slice_bounds(width, height)
        return image[py1:py2, px1:px2]

    def to_dict(self) -> dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @classmethod
    def from_dict(cls, value: Any) -> "RectROI":
        """支持 dict 或 [x1, y1, x2, y2] 列表。"""
        if isinstance(value, RectROI):
            return value
        if isinstance(value, dict):
            try:
                return cls(value["x1"], value["y1"], value["x2"], value["y2"])
            except KeyError as exc:
                raise ValueError(f"ROI 缺少字段：{exc}") from exc
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return cls(*value)
        raise ValueError("无法解析 ROI：应为 {x1,y1,x2,y2} 或 [x1,y1,x2,y2]")
