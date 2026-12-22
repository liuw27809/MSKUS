import json

import cv2
import numpy as np
import pytest

from algorithms.contrast import local_contrast, speckle_cv
from algorithms.motion import frame_difference, optical_flow_mean
from algorithms.sharpness import brenner, laplacian_variance, tenengrad
from algorithms.texture import edge_density
from analysis.feature_extractor import (
    FEATURE_KEYS,
    FEATURES,
    MODE_FULL_FRAME,
    MODE_ROI,
    extract_features,
)
from app.config import ALGORITHM_VERSION
from core.roi_manager import RectROI
from storage.cache_manager import CacheManager, video_fingerprint


def _checkerboard(size=64, cell=8):
    yy, xx = np.mgrid[0:size, 0:size]
    return (((xx // cell) + (yy // cell)) % 2 * 255).astype(np.uint8)


def test_feature_catalog():
    assert len(FEATURES) == 8
    assert len(set(FEATURE_KEYS)) == 8
    assert FEATURE_KEYS == [
        "laplacian_var",
        "tenengrad",
        "brenner",
        "local_contrast",
        "speckle_cv",
        "edge_density",
        "optical_flow_mean",
        "frame_difference",
    ]
    assert all(spec.label and spec.description for spec in FEATURES)


def test_sharpness_features_distinguish_sharp_and_flat_images():
    flat = np.full((64, 64), 128, dtype=np.uint8)
    assert laplacian_variance(flat) == 0.0
    assert tenengrad(flat) == 0.0
    assert brenner(flat) == 0.0

    sharp = _checkerboard()
    blurred = cv2.GaussianBlur(sharp, (0, 0), sigmaX=2.0)
    assert laplacian_variance(sharp) > laplacian_variance(blurred) > 0
    assert tenengrad(sharp) > tenengrad(blurred) > 0
    assert brenner(sharp) > brenner(blurred) > 0


def test_sharpness_edge_cases():
    # 宽度不足 3 的图 Brenner 返回 0
    narrow = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    assert brenner(narrow) == 0.0
    with pytest.raises(ValueError):
        laplacian_variance(np.zeros((4, 4, 3), dtype=np.uint8))


def test_contrast_features():
    flat = np.zeros((32, 32), dtype=np.uint8)
    assert local_contrast(flat) == 0.0
    assert speckle_cv(flat) == 0.0  # 均值为 0 时避免除零

    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert local_contrast(image) == pytest.approx(float(np.std(image)))
    assert speckle_cv(image) == pytest.approx(float(np.std(image) / np.mean(image)))

    # 16×16 由 4 个相同 8×8 块组成，局部对比度应等于单块标准差
    tiled = np.tile(image, (2, 2))
    assert local_contrast(tiled) == pytest.approx(float(np.std(image)))
    # 过小图像退化为整图标准差
    tiny = np.array([[0, 10], [20, 30]], dtype=np.uint8)
    assert local_contrast(tiny) == pytest.approx(float(np.std(tiny)))


def test_edge_density():
    flat = np.zeros((64, 64), dtype=np.uint8)
    assert edge_density(flat) == 0.0
    edges = np.zeros((64, 64), dtype=np.uint8)
    cv2.rectangle(edges, (10, 10), (50, 50), 255, 2)
    density = edge_density(edges)
    assert 0.0 < density < 1.0


def test_motion_features():
    const = np.zeros((64, 64), dtype=np.uint8)
    assert optical_flow_mean(const, const) == 0.0
    assert frame_difference(const, const) == 0.0

    brighter = np.full((64, 64), 5, dtype=np.uint8)
    assert frame_difference(const, brighter) == pytest.approx(5.0)

    pattern = _checkerboard(size=64, cell=4)
    shifted = np.roll(pattern, shift=3, axis=1)
    flow = optical_flow_mean(pattern, shifted)
    assert flow > 0.5
    assert frame_difference(pattern, shifted) > 0.0
    with pytest.raises(ValueError):
        frame_difference(np.zeros((8, 8)), np.zeros((9, 9)))


def test_extract_features_full_and_roi(sample_video):
    progress = []
    full = extract_features(
        sample_video,
        mode=MODE_FULL_FRAME,
        progress_callback=lambda done, total: progress.append((done, total)),
    )
    assert full.values.shape == (12, len(FEATURE_KEYS))
    assert full.timestamps.shape == (12,)
    assert np.all(np.isfinite(full.values))
    assert full.mode == MODE_FULL_FRAME and full.roi is None
    assert full.frame_count == 12
    assert full.algorithm_version == ALGORITHM_VERSION
    assert full.elapsed_s >= 0.0
    assert np.allclose(full.timestamps, np.arange(12) / 10.0)
    # 首帧没有前一帧，运动类特征为 0
    assert full.series("optical_flow_mean")[0] == 0.0
    assert full.series("frame_difference")[0] == 0.0
    assert progress[-1] == (12, 12)
    mean, minimum, maximum = full.stats("laplacian_var")
    assert minimum <= mean <= maximum

    roi = RectROI(0.0, 0.0, 0.5, 0.5)
    part = extract_features(sample_video, mode=MODE_ROI, roi=roi)
    assert part.values.shape == full.values.shape
    assert part.mode == MODE_ROI
    assert part.roi == pytest.approx(roi.to_list())
    assert part.series("laplacian_var")[0] != pytest.approx(full.series("laplacian_var")[0])
    with pytest.raises(ValueError):
        extract_features(sample_video, mode="unknown")
    with pytest.raises(FileNotFoundError):
        extract_features(sample_video.parent / "missing.mp4", mode=MODE_FULL_FRAME)


def test_feature_cache_roundtrip_and_invalidation(sample_video, tmp_path):
    cache = CacheManager(tmp_path / "cache")
    result = extract_features(sample_video, mode=MODE_ROI, roi=RectROI(0.1, 0.1, 0.9, 0.9))
    key = cache.make_key(sample_video, MODE_ROI, result.roi)
    assert cache.load(key) is None

    saved = cache.save(key, result)
    assert saved.is_file()
    loaded = cache.load(key)
    assert loaded is not None
    assert loaded.from_cache is True
    assert loaded.mode == result.mode
    assert loaded.roi == pytest.approx(result.roi)
    assert loaded.keys == result.keys
    assert loaded.algorithm_version == result.algorithm_version
    assert np.allclose(loaded.values, result.values)
    assert np.allclose(loaded.timestamps, result.timestamps)
    assert loaded.meta_dict()["frame_count"] == result.n_frames

    # 换模式 / ROI / 算法版本都会得到不同缓存键
    assert cache.make_key(sample_video, MODE_FULL_FRAME, None) != key
    assert cache.make_key(sample_video, MODE_ROI, [0.0, 0.0, 0.5, 0.5]) != key
    assert cache.make_key(sample_video, MODE_ROI, result.roi, algorithm_version="9.9.9") != key
    assert video_fingerprint(sample_video) == video_fingerprint(sample_video)

    # 损坏缓存视为未命中
    saved.write_bytes(b"corrupted")
    assert cache.load(key) is None
