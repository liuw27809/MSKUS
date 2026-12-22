"""对比度特征：Local Contrast、Speckle CV。"""

from __future__ import annotations

import numpy as np


def _as_float_gray(gray: np.ndarray) -> np.ndarray:
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError("对比度特征仅支持单通道灰度图")
    return image.astype(np.float64, copy=False)


def local_contrast(gray: np.ndarray, block_size: int = 8) -> float:
    """局部对比度：按 block_size×block_size 分块，取各块灰度标准差的均值。

    图像尺寸不足一个完整块时退化为整图标准差。
    """
    if block_size < 1:
        raise ValueError("block_size 必须为正整数")
    image = _as_float_gray(gray)
    if image.size == 0:
        return 0.0
    rows = image.shape[0] // block_size
    cols = image.shape[1] // block_size
    if rows < 1 or cols < 1:
        return float(np.std(image))
    blocks = image[: rows * block_size, : cols * block_size].reshape(
        rows, block_size, cols, block_size
    )
    return float(np.mean(np.std(blocks, axis=(1, 3))))


def speckle_cv(gray: np.ndarray) -> float:
    """Speckle 强度相对变化：区域灰度标准差 / 均值（变异系数 CV）。"""
    image = _as_float_gray(gray)
    if image.size == 0:
        return 0.0
    mean = float(np.mean(image))
    if mean == 0.0:
        return 0.0
    return float(np.std(image) / mean)
