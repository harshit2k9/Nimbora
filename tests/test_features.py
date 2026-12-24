"""Tests for the leakage-safe feature pipeline."""
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from nimbora.features.build_features import (
    FEATURE_COLUMNS, FEATURE_GROUPS, build_station_features,
)
from nimbora.features.targets import target_columns
from nimbora.utils.config import load_config


def _synthetic_panel(n: int = 240, gaps: bool = True, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2025, 1, 1)
    ts = [start + timedelta(hours=i) for i in range(n)]
    aqi = 100 + 40 * np.sin(np.arange(n) / 12) + rng.normal(0, 5, n)
    if gaps:
        idx = rng.choice(n, size=n // 10, replace=False)
        aqi[idx] = np.nan
    df = pl.DataFrame({
        "station_id": ["site_test"] * n,
        "ts": ts,
        "aqi": aqi.astype(np.float32),
        "pm25": (aqi * 0.6).astype(np.float32),
        "pm10": (aqi * 1.1).astype(np.float32),
        "no2": (30 + rng.normal(0, 5, n)).astype(np.float32),
        "so2": (10 + rng.normal(0, 2, n)).astype(np.float32),
        "co": (1 + rng.normal(0, 0.2, n)).astype(np.float32),
        "o3": (40 + rng.normal(0, 8, n)).astype(np.float32),
        "nh3": (20 + rng.normal(0, 5, n)).astype(np.float32),
        "at": (20 + rng.normal(0, 3, n)).astype(np.float32),
        "rh": (60 + rng.normal(0, 10, n)).astype(np.float32),
        "ws": (2 + rng.normal(0, 0.5, n)).astype(np.float32),
        "wd": (rng.uniform(0, 360, n)).astype(np.float32),
        "rf": (rng.uniform(0, 2, n)).astype(np.float32),
        "bp": (750 + rng.normal(0, 5, n)).astype(np.float32),
        "latitude": [28.6] * n,
        "longitude": [77.2] * n,
    })
    return df


def test_feature_columns_complete_and_unique():
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 62
    assert sum(len(v) for v in FEATURE_GROUPS.values()) == 62


def test_feature_matrix_schema_and_targets():
    cfg = load_config()
    df = _synthetic_panel()
    f = build_station_features(df, cfg)
    assert all(c in f.columns for c in FEATURE_COLUMNS)
    for h in cfg["features"]["horizons"]:
        assert f"y_aqi_h{h}" in f.columns and f"y_pm25_h{h}" in f.columns
    assert f.height == df.height
    # last 24 rows cannot have a 24h target
    assert f["y_aqi_h24"].tail(24).null_count() == 24
    # first row has no lag
    assert f["aqi_lag_1"][0] is None


def test_lag_values_match_previous_observations():
    cfg = load_config()
    df = _synthetic_panel(gaps=False)
    f = build_station_features(df, cfg)
    aqi = df["aqi"].to_numpy()
    i = 50
    assert f["aqi_lag_1"][i] == pytest.approx(aqi[i - 1], abs=1e-3)
    assert f["aqi_lag_3"][i] == pytest.approx(aqi[i - 3], abs=1e-3)
    assert f["aqi_lag_24"][i] == pytest.approx(aqi[i - 24], abs=1e-3)
    assert f["aqi_diff_3"][i] == pytest.approx(aqi[i] - aqi[i - 3], abs=1e-2)
    assert f["aqi_roll_mean_6"][i] == pytest.approx(aqi[i - 5:i + 1].mean(), abs=1e-2)
    assert f["y_aqi_h6"][i] == pytest.approx(aqi[i + 6], abs=1e-3)


def test_forward_fill_is_causal_and_limited():
    cfg = load_config()
    df = _synthetic_panel(n=60, gaps=False)
    aqi = df["aqi"].to_numpy().copy()
    aqi[30:40] = np.nan  # 10-hour gap
    df = df.with_columns(pl.Series("aqi", aqi.astype(np.float32)))
    f = build_station_features(df, cfg)
    # immediate gap hours are forward-filled (up to 6h)
    assert f["aqi_lag_1"][31] == pytest.approx(aqi[29], abs=1e-3)
    # after the 6h limit the fill stops
    assert f["aqi_lag_1"][38] is None or not np.isfinite(f["aqi_lag_1"][38] or np.nan)
    # data age grows through the gap
    assert f["aqi_age_h"][36] == pytest.approx(7.0, abs=1e-3)


def test_target_columns_helper():
    assert target_columns([1, 6], "aqi") == ["y_aqi_h1", "y_aqi_h6"]
    assert target_columns([1, 6], "pm25") == ["y_pm25_h1", "y_pm25_h6"]
