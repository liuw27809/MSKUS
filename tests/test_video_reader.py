import numpy as np
import pytest

from core.frame_provider import FrameProvider
from core.video_reader import VideoInfo, VideoReader


def test_video_reader_metadata(sample_video):
    with VideoReader(sample_video) as reader:
        info = reader.info
        assert info is not None
        assert info.width == 160
        assert info.height == 120
        assert info.fps == pytest.approx(10.0)
        assert info.frame_count == 12
        assert info.duration_s == pytest.approx(1.2)
        assert info.path == str(sample_video)


def test_video_reader_frames(sample_video):
    with VideoReader(sample_video) as reader:
        first = reader.read_frame(0)
        last = reader.read_frame(11)
        assert first is not None and last is not None
        assert first.shape == (120, 160, 3)
        assert first.dtype == np.uint8
        assert not np.array_equal(first, last)
        assert reader.read_frame(-1) is None
        assert reader.read_frame(12) is None


def test_video_reader_rejects_invalid_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoReader(tmp_path / "missing.mp4").open()

    bad_suffix = tmp_path / "notes.txt"
    bad_suffix.write_text("not a video", encoding="utf-8")
    with pytest.raises(ValueError):
        VideoReader(bad_suffix).open()

    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"not a real video")
    with pytest.raises(OSError):
        VideoReader(fake).open()


def test_video_info_roundtrip():
    info = VideoInfo("a.mp4", 640, 480, 25.0, 250, 10.0, "avc1")
    assert VideoInfo.from_dict(info.to_dict()) == info
    assert VideoInfo.from_dict({}) is None
    assert VideoInfo.from_dict({"width": 1}) is None


def test_frame_provider_cache_and_bounds(sample_video):
    provider = FrameProvider(cache_size=2)
    info = provider.open(sample_video)
    assert provider.is_open
    frame0 = provider.frame(0)
    assert frame0 is not None
    assert provider.frame(0) is frame0  # 命中缓存
    assert provider.frame(5) is not None
    assert provider.frame(11) is not None
    assert provider.frame(-1) is None
    assert provider.frame(info.frame_count) is None
    provider.close()
    assert not provider.is_open
    with pytest.raises(RuntimeError):
        provider.frame(0)
