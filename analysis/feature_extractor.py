"""特征清单与逐帧特征提取入口。

V0.1 仅登记 8 项特征的键、名称与含义；V0.3 在此实现（或接入 algorithms/ 下的）
逐帧计算，输出形状为 (T, 8) 的特征矩阵及时间戳。
"""

from __future__ import annotations

from typing import NamedTuple


class FeatureSpec(NamedTuple):
    key: str
    label: str
    description: str


FEATURES: list[FeatureSpec] = [
    FeatureSpec("laplacian_var", "Laplacian Variance", "高频细节和边缘变化"),
    FeatureSpec("tenengrad", "Tenengrad", "梯度强度"),
    FeatureSpec("brenner", "Brenner", "高频变化"),
    FeatureSpec("local_contrast", "Local Contrast", "局部对比度"),
    FeatureSpec("speckle_cv", "Speckle CV", "散斑强度相对变化"),
    FeatureSpec("edge_density", "Edge Density", "边缘分布"),
    FeatureSpec("optical_flow_mean", "Optical Flow Mean", "图像表观运动"),
    FeatureSpec("frame_difference", "Frame Difference", "相邻帧变化"),
]

FEATURE_KEYS = [spec.key for spec in FEATURES]
