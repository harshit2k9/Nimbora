"""Tests for anomaly feature construction and saved anomaly artefacts."""
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from nimbora.models.anomaly import ANOMALY_FEATURES, anomaly_features_station
from nimbora.utils.config import load_config, resolve


def _panel(n=120):
    start = datetime(2025, 6, 1)
    ts = [start + timedelta(hours=i) for i in range(n)]
    aqi = np.full(n, 120.0, dtype=np.float32)
    aqi[60] = 480.0  # single contaminated hour
    aqi[61] = np.nan
    return pl.DataFrame({
        "station_id": ["s"] * n, "ts": ts, "aqi": aqi,
        "pm25": (aqi * 0.6).astype(np.float32), "pm10": (aqi * 1.0).astype(np.float32),
    })


def test_anomaly_features_are_causal():
    df = _panel()
    f = anomaly_features_station(df)
    assert all(c in f.columns for c in ANOMALY_FEATURES)
    # change at hour 60 only affects hour 60 and later
    assert f["aqi_diff_1"][0] is None
    assert abs(float(f["aqi_diff_1"][60]) - 360.0) < 1e-3
    # the gap hour is forward-filled (limit 3) with the anomalous value
    assert float(f["aqi_val"][61]) == 480.0
    # corrupting future rows must not change earlier features
    corrupt = df.with_columns(
        pl.when(pl.int_range(0, pl.len()) > 80).then(pl.lit(50.0)).otherwise(pl.col("aqi")).alias("aqi")
    )
    f2 = anomaly_features_station(corrupt)
    assert f.select(ANOMALY_FEATURES).head(81).equals(f2.select(ANOMALY_FEATURES).head(81))


def test_saved_anomaly_outputs_if_present():
    cfg = load_config()
    p = resolve(cfg["data"]["processed_dir"]) / "anomaly_scores.parquet"
    if not p.exists():
        return
    df = pl.scan_parquet(p).head(20000).collect()
    assert set(["station_id", "ts", "score", "flag", "severity"]).issubset(df.columns)
    assert df["score"].is_not_nan().any()
    assert set(df["severity"].unique().to_list()).issubset({"normal", "low", "moderate", "high"})
