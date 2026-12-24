"""特征缓存：按视频指纹、分析模式、ROI 与算法版本缓存逐帧特征结果。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from analysis.feature_extractor import FEATURE_KEYS, MODE_ROI, FeatureResult, resolve_feature_keys
from app.config import ALGORITHM_VERSION, app_data_dir

_FINGERPRINT_CHUNK = 1024 * 1024  # 首尾各取 1 MB 计算内容指纹


def video_fingerprint(path: str | Path) -> str:
    """基于文件大小与首尾内容生成的快速指纹，避免每次全量哈希大视频。"""
    target = Path(path)
    size = target.stat().st_size
    digest = hashlib.sha256()
    digest.update(str(size).encode("ascii"))
    with target.open("rb") as fp:
        digest.update(fp.read(_FINGERPRINT_CHUNK))
        if size > _FINGERPRINT_CHUNK:
            fp.seek(max(size - _FINGERPRINT_CHUNK, 0))
            digest.update(fp.read(_FINGERPRINT_CHUNK))
    return digest.hexdigest()


class CacheManager:
    """把特征结果缓存为压缩 npz（含 meta JSON），失效时自动视为未命中。"""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else app_data_dir() / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def make_key(
        self,
        video_path: str | Path,
        mode: str,
        roi: list[float] | None = None,
        algorithm_version: str = ALGORITHM_VERSION,
        feature_keys: list[str] | None = None,
    ) -> str:
        payload = {
            "video": video_fingerprint(video_path),
            "mode": mode,
            "roi": [round(float(v), 6) for v in roi] if (mode == MODE_ROI and roi is not None) else None,
            "algorithm_version": algorithm_version,
            "features": resolve_feature_keys(feature_keys),
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npz"

    def save(self, key: str, result: FeatureResult) -> Path:
        target = self.path_for(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.stem + ".tmp.npz")
        meta = np.array(
            json.dumps(result.meta_dict(), ensure_ascii=False), dtype=np.str_
        )
        np.savez_compressed(
            tmp,
            values=np.asarray(result.values, dtype=np.float64),
            timestamps=np.asarray(result.timestamps, dtype=np.float64),
            meta=meta,
        )
        os.replace(tmp, target)
        return target

    def load(self, key: str) -> FeatureResult | None:
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                values = np.asarray(data["values"], dtype=np.float64)
                timestamps = np.asarray(data["timestamps"], dtype=np.float64)
                meta = json.loads(str(data["meta"].item()))
            keys = list(meta.get("keys", []))
            if not keys or len(set(keys)) != len(keys):
                return None
            if any(key not in FEATURE_KEYS for key in keys):
                return None
            if values.ndim != 2 or values.shape[1] != len(keys):
                return None
            if values.shape[0] != timestamps.shape[0]:
                return None
            result = FeatureResult.from_meta(meta, values, timestamps)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None
        result.from_cache = True
        result.elapsed_s = 0.0
        return result
