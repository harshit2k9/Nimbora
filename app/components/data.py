"""Cached data access for the Nimbora Streamlit application."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import polars as pl
import streamlit as st

from nimbora.models.predict import NimboraForecaster, latest_feature_row
from nimbora.utils.config import load_config, resolve

CFG = load_config()
PROCESSED = resolve(CFG["data"]["processed_dir"])
INTERIM = resolve(CFG["data"]["interim_dir"])
RAW = resolve(CFG["data"]["raw_dir"])
METRICS = resolve(CFG["paths"]["metrics_dir"])
DQ_DIR = resolve(CFG["paths"]["data_quality_dir"])


def _to_pandas(df: pl.DataFrame, ts_cols=("ts", "latest_ts", "start", "end")) -> pd.DataFrame:
    pdf = df.to_pandas()
    for c in ts_cols:
        if c in pdf.columns:
            pdf[c] = pd.to_datetime(pdf[c])
    return pdf


@st.cache_data(show_spinner=False)
def stations() -> pd.DataFrame:
    return _to_pandas(pl.read_csv(RAW / "stations.csv"))


@st.cache_data(show_spinner=False)
def latest_state() -> pd.DataFrame:
    return _to_pandas(pl.read_parquet(PROCESSED / "app_latest_state.parquet"))


@st.cache_data(show_spinner=False)
def station_panel(station_id: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    files = sorted(INTERIM.glob("hourly_panel*.parquet"))
    if not files:
        return pd.DataFrame()
    lf = pl.scan_parquet([str(f) for f in files]).filter(pl.col("station_id") == station_id)
    if start:
        lf = lf.filter(pl.col("ts") >= datetime.fromisoformat(start))
    if end:
        lf = lf.filter(pl.col("ts") <= datetime.fromisoformat(end))
    return _to_pandas(lf.collect())


@st.cache_data(show_spinner=False)
def anomaly_events() -> pd.DataFrame:
    p = PROCESSED / "app_anomaly_events.parquet"
    if not p.exists():
        return pd.DataFrame()
    return _to_pandas(pl.read_parquet(p))


@st.cache_data(show_spinner=False)
def episodes() -> pd.DataFrame:
    p = PROCESSED / "pollution_episodes.parquet"
    if not p.exists():
        return pd.DataFrame()
    return _to_pandas(pl.read_parquet(p))


@st.cache_data(show_spinner=False)
def high_pollution_windows(station_id: str | None = None) -> pd.DataFrame:
    pq = PROCESSED / "app_high_pollution_windows.parquet"
    p = PROCESSED / "app_high_pollution_windows.csv"
    if pq.exists():
        lf = pl.scan_parquet(pq)
    elif p.exists():
        lf = pl.scan_csv(p)
    else:
        return pd.DataFrame()
    if station_id:
        lf = lf.filter(pl.col("station_id") == station_id)
    return lf.collect().to_pandas()


@st.cache_data(show_spinner=False)
def metrics_csv(name: str) -> pd.DataFrame:
    p = METRICS / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def metrics_json(name: str) -> dict:
    p = METRICS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def data_quality() -> dict:
    p = DQ_DIR / "data_quality_report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def per_station(horizon: int) -> pd.DataFrame:
    p = PROCESSED / "eval" / f"per_station_h{horizon}.parquet"
    return _to_pandas(pl.read_parquet(p)) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def test_predictions(horizon: int) -> pd.DataFrame:
    p = PROCESSED / "eval" / f"test_predictions_h{horizon}.parquet"
    return _to_pandas(pl.read_parquet(p)) if p.exists() else pd.DataFrame()


@st.cache_resource(show_spinner=False)
def forecaster(target: str = "aqi") -> NimboraForecaster:
    return NimboraForecaster(CFG, target=target)


@st.cache_data(show_spinner=False)
def feature_row(station_id: str, origin: str | None = None) -> tuple[dict, str]:
    row, ts = latest_feature_row(CFG, station_id, origin)
    clean = {}
    for k, v in row.items():
        if isinstance(v, datetime):
            clean[k] = v.isoformat()
        elif hasattr(v, "item"):
            clean[k] = v.item()
        else:
            clean[k] = v
    return clean, ts


def model_available(target: str = "aqi") -> bool:
    p = resolve(CFG["paths"]["models_dir"]) / "forecasting" / target / "exp_temporal" / "metadata.json"
    return p.exists()


def dataset_snapshot_time() -> pd.Timestamp:
    """Latest available AQI observation in the app state (used as the dataset clock)."""
    try:
        return pd.Timestamp(latest_state()["latest_ts"].max())
    except Exception:  # noqa: BLE001
        return pd.Timestamp.now()


def freshness_of(ts: pd.Timestamp, ref: pd.Timestamp | None = None) -> str:
    ref = ref or dataset_snapshot_time()
    hours = (ref - pd.Timestamp(ts)).total_seconds() / 3600.0
    if hours <= CFG["freshness"]["current_hours"]:
        return "current"
    if hours <= CFG["freshness"]["delayed_hours"]:
        return "delayed"
    return "stale"
