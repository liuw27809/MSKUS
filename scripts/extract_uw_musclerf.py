"""从 UW-MuscleRF 的 zea 格式 HDF5 中提取 B-mode 视频（MP4）与元数据。

原始 HDF5 文件保持不变；输出到 data/UW-muscleRF/extracted/。
用法：
    python scripts/extract_uw_musclerf.py [--input 目录] [--output 目录]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import hdf5plugin  # noqa: F401  必须导入，注册 Blosc 等 HDF5 滤镜
import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "UW-muscleRF" / "waterloo-muscle" / "data"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "UW-muscleRF" / "extracted"

DYNAMIC_RANGE_DB = (-60.0, 0.0)  # 与数据集 pipeline.yaml 一致
VIDEO_SIZE = (380, 800)  # (width, height)，偶数尺寸便于编码


def _decode(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _read_annotation(f: h5py.File, name: str) -> str:
    for path in (f"metadata/annotations/{name}", f"annotations/{name}"):
        if path in f:
            return _decode(f[path][()])
    return ""


def _find_image_dataset(f: h5py.File) -> h5py.Dataset:
    for path in (
        "tracks/track_0/data/image/values",
        "data/image/values",
        "data/image",
    ):
        if path in f and isinstance(f[path], h5py.Dataset):
            return f[path]
    raise KeyError("未找到 B-mode 图像数据集（data/image 或 tracks/track_0/data/image/values）")


def _estimate_fps(f: h5py.File) -> float:
    for path in ("tracks/track_0/scan/time_to_next_transmit", "scan/time_to_next_transmit"):
        if path in f:
            t = np.asarray(f[path][()], dtype=np.float64)
            frame_times = t.reshape(t.shape[0], -1).sum(axis=1)
            frame_times = frame_times[frame_times > 0]
            if frame_times.size:
                return float(1.0 / frame_times.mean())
    return 0.0


def _to_uint8(images_db: np.ndarray) -> np.ndarray:
    low, high = DYNAMIC_RANGE_DB
    clipped = np.clip(images_db, low, high)
    gray = (clipped - low) / (high - low)
    return np.round(gray * 255.0).astype(np.uint8)


def extract_case(path: Path, output_dir: Path) -> dict:
    case = path.stem
    case_dir = output_dir / case
    case_dir.mkdir(parents=True, exist_ok=True)
    video_path = case_dir / f"{case}.mp4"

    with h5py.File(path, "r") as f:
        images = np.asarray(_find_image_dataset(f)[()], dtype=np.float32)
        fps = _estimate_fps(f)
        meta = {
            "case": case,
            "source_file": str(path),
            "anatomy": _read_annotation(f, "anatomy"),
            "view": _read_annotation(f, "view"),
            "label": _read_annotation(f, "label"),
            "subject_id": _decode(f["metadata/subject/id"][()])
            if "metadata/subject/id" in f
            else "",
            "n_frames": int(images.shape[0]),
            "frame_shape": [int(images.shape[1]), int(images.shape[2])],
            "fps": round(fps, 3),
            "duration_s": round(images.shape[0] / fps, 4) if fps > 0 else None,
            "dynamic_range_db": list(DYNAMIC_RANGE_DB),
            "video_size_wh": list(VIDEO_SIZE),
            "video_file": str(video_path),
        }
        for key, h5_path in (
            ("sound_speed_m_s", "tracks/track_0/scan/sound_speed"),
            ("center_frequency_hz", "tracks/track_0/scan/center_frequency"),
        ):
            if h5_path in f:
                meta[key] = round(float(f[h5_path][()]), 3)

    fps = fps if fps > 0 else 25.0
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        VIDEO_SIZE,
        isColor=False,
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频文件：{video_path}")

    try:
        for frame in _to_uint8(images):
            frame = cv2.resize(frame, VIDEO_SIZE, interpolation=cv2.INTER_AREA)
            writer.write(frame)
    finally:
        writer.release()

    (case_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="提取 UW-MuscleRF B-mode 视频")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    files = sorted(args.input.glob("*.hdf5"))
    if not files:
        print(f"未在 {args.input} 找到 .hdf5 文件")
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in files:
        meta = extract_case(path, args.output)
        rows.append(meta)
        print(
            f"[OK] {meta['case']}: {meta['n_frames']} 帧, {meta['fps']} FPS, "
            f"-> {meta['video_file']}"
        )

    index_path = args.output / "index.csv"
    fields = [
        "case",
        "anatomy",
        "view",
        "label",
        "subject_id",
        "n_frames",
        "fps",
        "duration_s",
        "frame_shape",
        "video_file",
        "source_file",
    ]
    with index_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"完成：{len(rows)} 个视频，索引 {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
