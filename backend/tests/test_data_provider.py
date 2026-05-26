"""Unit tests for the synthetic data provider."""

from mlops.config import SYNTHETIC_FEATURE_NAMES
from mlops.data_provider import load_features


def test_load_features_returns_expected_shape() -> None:
    X, y, names, source = load_features()
    assert len(X) > 100, "Synthetic dataset should have at least 100 samples"
    assert len(X) == len(y)
    assert set(names).issubset(set(X.columns))
    assert source in {"real", "synthetic"}


def test_synthetic_feature_names_match_config() -> None:
    X, _, names, source = load_features()
    if source == "synthetic":
        assert names == SYNTHETIC_FEATURE_NAMES
        assert list(X.columns) == SYNTHETIC_FEATURE_NAMES


def test_target_is_binary() -> None:
    _, y, _, _ = load_features()
    assert set(y.unique()).issubset({0, 1})
