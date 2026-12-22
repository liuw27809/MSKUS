"""清晰度特征：Laplacian Variance、Tenengrad、Brenner。

所有函数接收单通道灰度图（uint8 或浮点均可），内部转为 float64 计算，
返回 Python float；常量图返回 0.0。
"""

from __future__ import annotations

import cv2
import numpy as np


def _as_float_gray(gray: np.ndarray) -> np.ndarray:
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError("清晰度特征仅支持单通道灰度图")
    return image.astype(np.float64, copy=False)


def laplacian_variance(gray: np.ndarray) -> float:
    """Laplacian 算子（ksize=3）响应的方差，衡量高频细节与边缘变化。"""
    image = _as_float_gray(gray)
    if image.size == 0:
        return 0.0
    return float(cv2.Laplacian(image, cv2.CV_64F, ksize=3).var())


def tenengrad(gray: np.ndarray) -> float:
    """Sobel 梯度幅值平方的均值：mean(Gx^2 + Gy^2)。"""
    image = _as_float_gray(gray)
    if image.size == 0:
        return 0.0
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def brenner(gray: np.ndarray) -> float:
    """Brenner 梯度：mean((I(x+2, y) - I(x, y))^2)，宽度不足 3 像素时返回 0。"""
    image = _as_float_gray(gray)
    if image.ndim != 2 or image.shape[1] < 3:
        return 0.0
    diff = image[:, 2:] - image[:, :-2]
    return float(np.mean(diff * diff))
