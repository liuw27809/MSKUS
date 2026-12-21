import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest


def write_test_video(path, frame_count=12, fps=10.0, width=160, height=120):
    """生成包含可区分帧内容的 MJPG AVI 测试视频。"""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "当前 OpenCV 无法创建测试视频"
    for i in range(frame_count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (i * 15 % 256, 40 + i * 10 % 200, 200 - i * 8 % 160)
        cv2.putText(frame, str(i), (10, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def sample_video(tmp_path):
    path = tmp_path / "sample.avi"
    write_test_video(path)
    return path
