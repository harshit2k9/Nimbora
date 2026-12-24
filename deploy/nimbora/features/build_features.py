"""Leakage-safe feature engineering for Nimbora.

Every feature for an origin timestamp t is computed only from observations at
or before t (causal forward-fill, lags, rolling windows, calendar, static
coordinates). Targets are the *raw observed* values at t + h (never imputed).
All lag/rolling computations are done separately per station; no feature crosses
a station boundary.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl

from nimbora.features.targets import all_target_columns, target_columns
from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.features")

FFILL_LIMIT = 6
POL_FFILL_LIMIT = 3

FEATURE_GROUPS: dict[str, list[str]] = {
    "aqi": [
        "aqi_lag_1", "aqi_lag_2", "aqi_lag_3", "aqi_lag_6", "aqi_lag_12", "aqi_lag_24",
        "aqi_diff_1", "aqi_diff_3", "aqi_diff_6", "aqi_diff_24",
        "aqi_roll_mean_6", "aqi_roll_mean_12", "aqi_roll_mean_24", "aqi_roll_mean_72",
        "aqi_roll_std_24", "aqi_roll_min_24", "aqi_roll_max_24",
        "aqi_age_h", "aqi_obs_frac_24", "aqi_obs_frac_72",
    ],
    "pollutants": [
        "pm25_cur", "pm25_lag_1", "pm25_lag_3", "pm25_lag_24",
        "pm25_roll_mean_24", "pm25_roll_mean_72", "pm25_obs_frac_24",
        "pm10_cur", "pm10_lag_1", "pm10_lag_24", "pm10_roll_mean_24",
        "pm25_pm10_ratio",
        "no2_cur", "no2_lag_1", "no2_roll_mean_24",
        "o3_cur", "o3_roll_mean_24", "so2_cur", "co_cur", "nh3_cur",
    ],
    "weather": [
        "at_cur", "rh_cur", "ws_cur", "wd_sin", "wd_cos", "rf_cur",
        "at_roll_mean_24", "rh_roll_mean_24", "ws_roll_mean_24", "rf_roll_sum_6",
        "weather_missing_frac_24",
    ],
    "calendar": [
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        "doy_sin", "doy_cos", "is_weekend",
    ],
    "static": ["latitude", "longitude"],
}
FEATURE_COLUMNS: list[str] = [c for g in FEATURE_GROUPS.values() for c in g]

HUMAN_READABLE = {
    "aqi_lag_1": "AQI 1 hour before origin",
    "aqi_lag_2": "AQI 2 hours before origin",
    "aqi_lag_3": "AQI 3 hours before origin",
    "aqi_lag_6": "AQI 6 hours before origin",
    "aqi_lag_12": "AQI 12 hours before origin",
    "aqi_lag_24": "AQI 24 hours before origin",
    "aqi_diff_1": "AQI change over the last hour",
    "aqi_diff_3": "AQI change over the last 3 hours",
    "aqi_diff_6": "AQI change over the last 6 hours",
    "aqi_diff_24": "AQI change over the last 24 hours",
    "aqi_roll_mean_6": "Mean AQI over the last 6 hours",
    "aqi_roll_mean_12": "Mean AQI over the last 12 hours",
    "aqi_roll_mean_24": "Mean AQI over the last 24 hours",
    "aqi_roll_mean_72": "Mean AQI over the last 72 hours",
    "aqi_roll_std_24": "AQI variability over the last 24 hours",
    "aqi_roll_min_24": "Lowest AQI over the last 24 hours",
    "aqi_roll_max_24": "Highest AQI over the last 24 hours",
    "aqi_age_h": "Hours since the last observed AQI",
    "aqi_obs_frac_24": "Fraction of observed AQI hours in the last 24 hours",
    "aqi_obs_frac_72": "Fraction of observed AQI hours in the last 72 hours",
    "pm25_cur": "Latest PM2.5 (ug/m3)",
    "pm25_lag_1": "PM2.5 1 hour before origin",
    "pm25_lag_3": "PM2.5 3 hours before origin",
    "pm25_lag_24": "PM2.5 24 hours before origin",
    "pm25_roll_mean_24": "Mean PM2.5 over the last 24 hours",
    "pm25_roll_mean_72": "Mean PM2.5 over the last 72 hours",
    "pm25_obs_frac_24": "Fraction of observed PM2.5 hours in the last 24 hours",
    "pm10_cur": "Latest PM10 (ug/m3)",
    "pm10_lag_1": "PM10 1 hour before origin",
    "pm10_lag_24": "PM10 24 hours before origin",
    "pm10_roll_mean_24": "Mean PM10 over the last 24 hours",
    "pm25_pm10_ratio": "PM2.5 to PM10 ratio",
    "no2_cur": "Latest NO2 (ug/m3)",
    "no2_lag_1": "NO2 1 hour before origin",
    "no2_roll_mean_24": "Mean NO2 over the last 24 hours",
    "o3_cur": "Latest ozone (ug/m3)",
    "o3_roll_mean_24": "Mean ozone over the last 24 hours",
    "so2_cur": "Latest SO2 (ug/m3)",
    "co_cur": "Latest CO (mg/m3)",
    "nh3_cur": "Latest NH3 (ug/m3)",
    "at_cur": "Air temperature (C)",
    "rh_cur": "Relative humidity (%)",
    "ws_cur": "Wind speed (m/s)",
    "wd_sin": "Wind direction (sine component)",
    "wd_cos": "Wind direction (cosine component)",
    "rf_cur": "Rainfall in the last hour (mm)",
    "at_roll_mean_24": "Mean temperature over the last 24 hours",
    "rh_roll_mean_24": "Mean humidity over the last 24 hours",
    "ws_roll_mean_24": "Mean wind speed over the last 24 hours",
    "rf_roll_sum_6": "Rainfall over the last 6 hours (mm)",
    "weather_missing_frac_24": "Fraction of hours with missing weather inputs (24 h)",
    "hour_sin": "Hour of day (sine)",
    "hour_cos": "Hour of day (cosine)",
    "dow_sin": "Day of week (sine)",
    "dow_cos": "Day of week (cosine)",
    "month_sin": "Month of year (sine)",
    "month_cos": "Month of year (cosine)",
    "doy_sin": "Day of year (sine)",
    "doy_cos": "Day of year (cosine)",
    "is_weekend": "Weekend indicator",
    "latitude": "Station latitude",
    "longitude": "Station longitude",
}


def _roll(col_name: str, expr: pl.Expr, window: int, min_frac: float = 0.5, func: str = "mean") -> pl.Expr:
    m = max(1, int(round(window * min_frac)))
    if func == "mean":
        return expr.rolling_mean(window_size=window, min_samples=m).alias(col_name)
    if func == "std":
        return expr.rolling_std(window_size=window, min_samples=m).alias(col_name)
    if func == "min":
        return expr.rolling_min(window_size=window, min_samples=m).alias(col_name)
    if func == "max":
        return expr.rolling_max(window_size=window, min_samples=m).alias(col_name)
    if func == "sum":
        return expr.rolling_sum(window_size=window, min_samples=m).alias(col_name)
    raise ValueError(func)


def build_station_features(
    df: pl.DataFrame,
    cfg: dict | None = None,
    aqi_for_targets: pl.Series | None = None,
) -> pl.DataFrame:
    """Build features and targets for ONE station's sorted hourly panel.

    Parameters
    ----------
    df : hourly panel for a single station sorted by ``ts`` (needs columns
        station_id, ts, aqi, pm25, pm10, no2, o3, so2, co, nh3, at, rh, ws, wd,
        rf, latitude, longitude).
    aqi_for_targets : optional unmasked AQI series used for target creation when
        the input ``aqi`` column has been artificially masked (robustness test).
    """
    cfg = cfg or load_config()
    horizons = cfg["features"]["horizons"]
    df = df.sort("ts")
    # treat NaN as missing (null) so causal fills and model handling behave consistently
    num_cols = [c for c in df.columns if df.schema[c].is_float()]
    if num_cols:
        df = df.with_columns([pl.col(c).fill_nan(None) for c in num_cols])

    aqi_raw = pl.col("aqi").cast(pl.Float64)
    aqi_ff = aqi_raw.forward_fill(limit=FFILL_LIMIT)
    idx = pl.int_range(0, pl.len(), dtype=pl.Int32)
    exprs: list[pl.Expr] = []

    # ---------------- AQI temporal features ---------------------------------------
    exprs.append(aqi_ff.alias("_aqi_ff"))
    for k in (1, 2, 3, 6, 12, 24):
        exprs.append(aqi_ff.shift(k).alias(f"aqi_lag_{k}"))
    for k in (1, 3, 6, 24):
        exprs.append((aqi_ff - aqi_ff.shift(k)).alias(f"aqi_diff_{k}"))
    for w in (6, 12, 24, 72):
        exprs.append(_roll(f"aqi_roll_mean_{w}", aqi_ff, w, 0.5, "mean"))
    exprs.append(_roll("aqi_roll_std_24", aqi_ff, 24, 0.5, "std"))
    exprs.append(_roll("aqi_roll_min_24", aqi_ff, 24, 0.5, "min"))
    exprs.append(_roll("aqi_roll_max_24", aqi_ff, 24, 0.5, "max"))
    obs_flag = aqi_raw.is_not_null().cast(pl.Float64)
    exprs.append(_roll("aqi_obs_frac_24", obs_flag, 24, 0.5, "mean"))
    exprs.append(_roll("aqi_obs_frac_72", obs_flag, 72, 0.5, "mean"))

    # ---------------- pollutant features ------------------------------------------
    def ff(col: str, limit: int = POL_FFILL_LIMIT) -> pl.Expr:
        return pl.col(col).cast(pl.Float64).forward_fill(limit=limit)

    pm25 = ff("pm25")
    pm10 = ff("pm10")
    exprs += [
        pm25.alias("pm25_cur"),
        pm25.shift(1).alias("pm25_lag_1"),
        pm25.shift(3).alias("pm25_lag_3"),
        pm25.shift(24).alias("pm25_lag_24"),
        _roll("pm25_roll_mean_24", pm25, 24, 0.5, "mean"),
        _roll("pm25_roll_mean_72", pm25, 72, 0.5, "mean"),
        _roll("pm25_obs_frac_24", pl.col("pm25").is_not_null().cast(pl.Float64), 24, 0.5, "mean"),
        pm10.alias("pm10_cur"),
        pm10.shift(1).alias("pm10_lag_1"),
        pm10.shift(24).alias("pm10_lag_24"),
        _roll("pm10_roll_mean_24", pm10, 24, 0.5, "mean"),
        pl.when(pm10 > 0).then(pm25 / pm10).otherwise(None).clip(0, 3).alias("pm25_pm10_ratio"),
    ]
    no2 = ff("no2")
    o3 = ff("o3")
    exprs += [
        no2.alias("no2_cur"),
        no2.shift(1).alias("no2_lag_1"),
        _roll("no2_roll_mean_24", no2, 24, 0.5, "mean"),
        o3.alias("o3_cur"),
        _roll("o3_roll_mean_24", o3, 24, 0.5, "mean"),
        ff("so2").alias("so2_cur"),
        ff("co").alias("co_cur"),
        ff("nh3").alias("nh3_cur"),
    ]

    # ---------------- weather features ---------------------------------------------
    at = ff("at")
    rh = ff("rh")
    ws = ff("ws")
    wd = ff("wd")
    rf = ff("rf")
    rad = wd * (np.pi / 180.0)
    missing_frac = (
        (pl.col("at").is_null().cast(pl.Float64) + pl.col("rh").is_null().cast(pl.Float64)
         + pl.col("ws").is_null().cast(pl.Float64) + pl.col("wd").is_null().cast(pl.Float64)
         + pl.col("rf").is_null().cast(pl.Float64)) / 5.0
    )
    exprs += [
        at.alias("at_cur"),
        rh.alias("rh_cur"),
        ws.alias("ws_cur"),
        rad.sin().alias("wd_sin"),
        rad.cos().alias("wd_cos"),
        rf.alias("rf_cur"),
        _roll("at_roll_mean_24", at, 24, 0.5, "mean"),
        _roll("rh_roll_mean_24", rh, 24, 0.5, "mean"),
        _roll("ws_roll_mean_24", ws, 24, 0.5, "mean"),
        _roll("rf_roll_sum_6", rf, 6, 0.5, "sum"),
        _roll("weather_missing_frac_24", missing_frac, 24, 0.5, "mean"),
    ]

    # ---------------- calendar + static ---------------------------------------------
    ts = pl.col("ts")
    hour = ts.dt.hour().cast(pl.Float64)
    dow = ts.dt.weekday().cast(pl.Float64) - 1.0   # Monday=0
    doy = ts.dt.ordinal_day().cast(pl.Float64)
    month = ts.dt.month().cast(pl.Float64)
    exprs += [
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * dow / 7).sin().alias("dow_sin"),
        (2 * np.pi * dow / 7).cos().alias("dow_cos"),
        (2 * np.pi * (month - 1) / 12).sin().alias("month_sin"),
        (2 * np.pi * (month - 1) / 12).cos().alias("month_cos"),
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        (dow >= 5).cast(pl.Float64).alias("is_weekend"),
    ]
    exprs += [pl.col("latitude").cast(pl.Float64).alias("latitude"),
              pl.col("longitude").cast(pl.Float64).alias("longitude")]

    out = df.select([pl.col("station_id"), pl.col("ts"), aqi_raw.alias("aqi_obs"),
                     pl.col("pm25").cast(pl.Float64).alias("pm25_obs"), *exprs])

    # derived: data age since last observed AQI (causal) and persistence value
    out = out.with_columns(
        pl.when(pl.col("aqi_obs").is_not_null()).then(idx).otherwise(None).forward_fill().alias("_last_obs_idx"),
        pl.col("aqi_obs").forward_fill().alias("aqi_last_obs"),
    ).with_columns(
        pl.when(pl.col("_last_obs_idx").is_null()).then(None)
        .otherwise(idx - pl.col("_last_obs_idx")).cast(pl.Float64).alias("aqi_age_h")
    ).drop("_last_obs_idx")

    # ---------------- seasonal-naive helper (past observed AQI at t+h-24) ---------
    out = out.with_columns(
        [pl.col("aqi_obs").shift(24 - h).cast(pl.Float32).alias(f"aqi_sn_h{h}") for h in horizons]
    )

    # ---------------- targets (observed, future) -----------------------------------
    if aqi_for_targets is None:
        t_exprs = [pl.col("aqi_obs").shift(-h).alias(f"y_aqi_h{h}") for h in horizons]
        out = out.with_columns([pl.col("pm25_obs").shift(-h).alias(f"y_pm25_h{h}") for h in horizons])
    else:
        out = out.with_columns(pl.Series("aqi_tgt", aqi_for_targets.to_list()))
        t_exprs = [pl.col("aqi_tgt").shift(-h).alias(f"y_aqi_h{h}") for h in horizons]
        t_exprs += [pl.col("pm25_obs").shift(-h).alias(f"y_pm25_h{h}") for h in horizons]
        out = out.with_columns(t_exprs).drop("aqi_tgt")
    out = out.with_columns(t_exprs) if aqi_for_targets is None else out

    # cast features to float32 to keep the national matrix compact
    feat_cast = [pl.col(c).cast(pl.Float32) for c in FEATURE_COLUMNS]
    tgt_cast = [pl.col(c).cast(pl.Float32) for c in all_target_columns(horizons)]
    out = out.with_columns(
        [pl.col(c).cast(pl.Float32) for c in ["aqi_obs", "pm25_obs", "aqi_last_obs"]]
        + feat_cast + tgt_cast
    )
    keep = (["station_id", "ts", "aqi_obs", "pm25_obs", "aqi_last_obs"] + FEATURE_COLUMNS
            + all_target_columns(horizons) + [f"aqi_sn_h{h}" for h in horizons])
    out = out.select(keep)
    return out


def build_feature_matrix(cfg: dict | None = None, station_chunk: int = 8) -> str:
    """Build and persist the leakage-safe feature matrix for all selected stations."""
    cfg = cfg or load_config()
    panel_path = resolve(cfg["data"]["interim_dir"]) / "hourly_panel.parquet"
    out_path = resolve(cfg["data"]["processed_dir"]) / "features.parquet"
    parts_dir = out_path.parent / "_feat_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    stations = pl.read_csv(resolve(cfg["data"]["raw_dir"]) / "stations.csv")
    ids = stations["Station ID"].to_list()
    failed = []
    parts = []
    for ci, s in enumerate(range(0, len(ids), station_chunk)):
        chunk = ids[s:s + station_chunk]
        for sid in chunk:
            df = pl.scan_parquet(panel_path).filter(pl.col("station_id") == sid).collect()
            if df.height == 0:
                failed.append(sid)
                continue
            try:
                f = build_station_features(df, cfg)
            except Exception as exc:  # noqa: BLE001
                log.error("Feature build failed for %s: %s", sid, exc)
                failed.append(sid)
                continue
            pf = parts_dir / f"{sid}.parquet"
            f.write_parquet(pf)
            parts.append(pl.scan_parquet(pf))
        log.info("Feature chunk %d/%d done", ci + 1, (len(ids) + station_chunk - 1) // station_chunk)
    lf = pl.concat(parts)
    lf.sink_parquet(str(out_path))
    shutil.rmtree(parts_dir, ignore_errors=True)
    n = pl.scan_parquet(out_path).select(pl.len()).collect().item()
    log.info("Feature matrix written: %s rows, %d features -> %s (failed: %s)", n, len(FEATURE_COLUMNS), out_path, failed or "none")
    return str(out_path)


def load_features(cfg: dict | None = None, columns: Iterable[str] | None = None,
                  station_ids: Iterable[str] | None = None,
                  start: str | None = None, end: str | None = None) -> pl.DataFrame:
    """Read the feature matrix with optional column/station/time filters."""
    cfg = cfg or load_config()
    path = resolve(cfg["data"]["processed_dir"]) / "features.parquet"
    filters = []
    if station_ids is not None:
        filters.append(("station_id", "in", list(station_ids)))
    lf = pl.scan_parquet(path)
    if columns is not None:
        cols = list(dict.fromkeys(list(columns)))
        lf = lf.select(cols)
    if filters:
        lf = lf.filter(pl.any_horizontal([pl.col("station_id").is_in(list(station_ids))]))
    if start:
        lf = lf.filter(pl.col("ts") >= pl.lit(start).str.to_datetime())
    if end:
        lf = lf.filter(pl.col("ts") <= pl.lit(end).str.to_datetime())
    return lf.collect()


if __name__ == "__main__":
    build_feature_matrix()
