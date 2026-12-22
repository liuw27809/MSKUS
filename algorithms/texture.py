"""纹理与边缘特征：Edge Density。"""

from __future__ import annotations

import cv2
import numpy as np


def edge_density(gray: np.ndarray, low_threshold: int = 50, high_threshold: int = 150) -> float:
    """Canny 边缘密度：边缘像素数占图像总像素数的比例（0~1）。"""
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError("边缘密度仅支持单通道灰度图")
    if image.size == 0:
        return 0.0
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    edges = cv2.Canny(image, low_threshold, high_threshold)
    return float(np.count_nonzero(edges) / edges.size)
