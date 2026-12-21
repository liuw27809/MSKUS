from analysis.feature_extractor import FEATURE_KEYS, FEATURES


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
