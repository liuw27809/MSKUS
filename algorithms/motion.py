"""运动特征：Optical Flow Mean、Frame Difference（均基于相邻两帧）。"""

from __future__ import annotations

import cv2
import numpy as np


def _as_uint8_gray(gray: np.ndarray, name: str) -> np.ndarray:
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError(f"{name} 仅支持单通道灰度图")
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def frame_difference(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """相邻帧变化：两帧灰度绝对差的均值。"""
    prev = np.asarray(prev_gray, dtype=np.float64)
    curr = np.asarray(curr_gray, dtype=np.float64)
    if prev.shape != curr.shape:
        raise ValueError("相邻帧尺寸不一致")
    if prev.size == 0:
        return 0.0
    return float(np.mean(np.abs(curr - prev)))


def optical_flow_mean(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Farneback 稠密光流幅值的均值，表示图像表观运动强度（像素/帧）。"""
    prev = _as_uint8_gray(prev_gray, "OpticalFlow")
    curr = _as_uint8_gray(curr_gray, "OpticalFlow")
    if prev.shape != curr.shape:
        raise ValueError("相邻帧尺寸不一致")
    if min(prev.shape) < 8:
        # Farneback 在极小窗口上不稳定，直接返回 0
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(
        prev,
        curr,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    magnitude = cv2.cartToPolar(flow[..., 0], flow[..., 1])[0]
    return float(np.mean(magnitude))
