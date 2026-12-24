"""Tests for saved-model prediction and the forecast interface."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nimbora.models.train import Climatology
from nimbora.utils.config import load_config, resolve
from nimbora.utils.aqi import aqi_category


def _models_exist() -> bool:
    p = resolve(load_config()["paths"]["models_dir"]) / "forecasting" / "aqi" / "exp_temporal" / "metadata.json"
    return p.exists()


@pytest.mark.skipif(not _models_exist(), reason="Trained models are not present (run the training pipeline).")
def test_forecast_for_station_returns_trajectory():
    from nimbora.models.predict import NimboraForecaster, latest_feature_row
    cfg = load_config()
    stations = pl.read_csv(resolve(cfg["data"]["raw_dir"]) / "stations.csv")
    sid = stations["Station ID"][0]
    row, origin = latest_feature_row(cfg, sid)
    fc = NimboraForecaster(cfg, target="aqi")
    traj = fc.forecast_trajectory(row)
    assert traj.height == len(cfg["features"]["horizons"])
    assert traj["predicted"].is_finite().all()
    assert set(traj["horizon_h"].to_list()) == set(cfg["features"]["horizons"])
    for r in traj.to_dicts():
        assert r["lower"] <= r["predicted"] + 1e-3
        assert r["upper"] >= r["predicted"] - 1e-3
        assert r["category"] == aqi_category(r["predicted"])
        assert 0 <= r["predicted"] <= 600


@pytest.mark.skipif(not _models_exist(), reason="Trained models are not present.")
def test_prediction_handles_missing_features_in_row():
    from nimbora.models.predict import NimboraForecaster
    cfg = load_config()
    fc = NimboraForecaster(cfg, target="aqi")
    row = {c: None for c in fc.features}
    row["ts"] = "2026-11-30 12:00:00"
    traj = fc.forecast_trajectory(row)
    assert traj["predicted"].is_finite().all()


def test_climatology_fit_and_predict():
    from datetime import datetime, timedelta
    stations = pl.DataFrame({"Station ID": ["s1", "s2"], "State": ["X", "Y"]})
    t_jan = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(24)]
    t_jul = [datetime(2024, 7, 1) + timedelta(hours=i) for i in range(24)]
    train = pl.DataFrame({
        "station_id": ["s1"] * 24 + ["s1"] * 24 + ["s2"] * 24 + ["s2"] * 24,
        "ts": t_jan + t_jul + t_jan + t_jul,
        "aqi_obs": [100.0] * 24 + [100.0] * 24 + [200.0] * 24 + [200.0] * 24,
    }).with_columns(pl.col("ts").cast(pl.Datetime("us")))
    clim = Climatology(stations).fit(train, horizon=1)
    pred = clim.predict(train.head(1), horizon=1)
    assert pred.shape == (1,)
    assert 50 <= float(pred[0]) <= 300
