"""Leakage tests: future observations must never change features at the origin."""
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from nimbora.features.build_features import FEATURE_COLUMNS, build_station_features
from nimbora.models.train import _split_windows
from nimbora.utils.config import load_config


def _panel(n=300):
    start = datetime(2025, 1, 1)
    ts = [start + timedelta(hours=i) for i in range(n)]
    rng = np.random.default_rng(1)
    aqi = (80 + 30 * np.sin(np.arange(n) / 24) + rng.normal(0, 4, n)).astype(np.float32)
    return pl.DataFrame({
        "station_id": ["s"] * n, "ts": ts, "aqi": aqi,
        "pm25": (aqi * 0.6).astype(np.float32), "pm10": (aqi * 1.1).astype(np.float32),
        "no2": np.full(n, 30, dtype=np.float32), "so2": np.full(n, 10, dtype=np.float32),
        "co": np.full(n, 1, dtype=np.float32), "o3": np.full(n, 40, dtype=np.float32),
        "nh3": np.full(n, 20, dtype=np.float32), "at": np.full(n, 20, dtype=np.float32),
        "rh": np.full(n, 60, dtype=np.float32), "ws": np.full(n, 2, dtype=np.float32),
        "wd": np.full(n, 180, dtype=np.float32), "rf": np.zeros(n, dtype=np.float32),
        "bp": np.full(n, 750, dtype=np.float32),
        "latitude": [28.0] * n, "longitude": [77.0] * n,
    })


def test_future_corruption_does_not_change_past_features():
    cfg = load_config()
    df = _panel()
    cut = 150
    corrupted = df.with_columns(
        pl.when(pl.int_range(0, pl.len()) > cut).then(pl.lit(500.0)).otherwise(pl.col("aqi")).alias("aqi"),
        pl.when(pl.int_range(0, pl.len()) > cut).then(pl.lit(0.0)).otherwise(pl.col("pm25")).alias("pm25"),
    )
    f1 = build_station_features(df, cfg)
    f2 = build_station_features(corrupted, cfg)
    a = f1.select(["ts"] + FEATURE_COLUMNS).head(cut + 1)
    b = f2.select(["ts"] + FEATURE_COLUMNS).head(cut + 1)
    assert a.equals(b)


def test_targets_use_raw_future_values_not_imputed():
    cfg = load_config()
    df = _panel()
    df = df.with_columns(pl.when(pl.int_range(0, pl.len()) == 20).then(None).otherwise(pl.col("aqi")).alias("aqi"))
    f = build_station_features(df, cfg)
    # origin 19, horizon 1 -> target at t=20 is missing -> target must be null, not filled
    assert f["y_aqi_h1"][19] is None


def test_split_embargo_prevents_target_overlap():
    cfg = load_config()
    for h in cfg["features"]["horizons"]:
        w = _split_windows(cfg, h)
        train_end = w["train"][1]
        val_start = w["val"][0]
        test_start = w["test"][0]
        # latest training target time (train_end + h) must not enter validation
        assert train_end + timedelta(hours=h) < val_start
        assert w["val"][1] + timedelta(hours=h) < test_start
