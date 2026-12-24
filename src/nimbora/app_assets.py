"""Build small, app-friendly artefacts from the large processed data.

Creates:
* data/processed/app_latest_state.parquet  - latest observed AQI/pollutants per station
* data/processed/app_anomaly_events.parquet - flagged / moderate / high anomaly rows
* data/processed/app_high_pollution_windows.csv - recurring Poor+ hours by station, month, hour
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from nimbora.utils.aqi import aqi_category_array, CATEGORY_NAMES
from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.app_assets")


def build_app_assets(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    raw = resolve(cfg["data"]["raw_dir"])
    interim = resolve(cfg["data"]["interim_dir"])
    processed = resolve(cfg["data"]["processed_dir"])
    stations = pl.read_csv(raw / "stations.csv")
    meta_cols = stations.select(
        pl.col("Station ID").alias("station_id"), pl.col("Station Name").alias("station_name"),
        "State", "City", "latitude", "longitude", "covall",
    )
    panel_path = interim / "hourly_panel.parquet"
    lf = pl.scan_parquet(panel_path)

    latest_ts = lf.select(pl.col("ts").max()).collect().item()
    log.info("Panel latest timestamp: %s", latest_ts)
    window_start = latest_ts - timedelta(days=30)

    # ---- latest observed state per station ---------------------------------------
    obs = lf.filter(pl.col("aqi").is_not_null()).group_by("station_id").agg(
        pl.col("ts").max().alias("latest_ts"),
        pl.col("aqi").last().alias("latest_aqi"),
    )
    recent = lf.filter(pl.col("ts") >= window_start)
    stats = recent.group_by("station_id").agg(
        pl.col("aqi").drop_nulls().mean().round(2).alias("mean_aqi_30d"),
        pl.col("aqi").is_not_null().mean().round(4).alias("coverage_30d"),
        pl.col("pm25").drop_nulls().mean().round(2).alias("mean_pm25_30d"),
        pl.col("aqi").drop_nulls().max().alias("max_aqi_30d"),
        pl.col("aqi").drop_nulls().min().alias("min_aqi_30d"),
    )
    latest_poll = (
        lf.filter(pl.col("ts") >= window_start)
        .group_by("station_id").agg(
            pl.col("pm25").drop_nulls().last().alias("pm25"),
            pl.col("pm10").drop_nulls().last().alias("pm10"),
            pl.col("no2").drop_nulls().last().alias("no2"),
            pl.col("so2").drop_nulls().last().alias("so2"),
            pl.col("co").drop_nulls().last().alias("co"),
            pl.col("o3").drop_nulls().last().alias("o3"),
            pl.col("nh3").drop_nulls().last().alias("nh3"),
            pl.col("at").drop_nulls().last().alias("temperature_c"),
            pl.col("rh").drop_nulls().last().alias("humidity_pct"),
            pl.col("ws").drop_nulls().last().alias("wind_speed_ms"),
            pl.col("wd").drop_nulls().last().alias("wind_direction_deg"),
            pl.col("rf").drop_nulls().last().alias("rainfall_mm"),
        )
    )
    state = (
        obs.join(stats, on="station_id", how="left")
        .join(latest_poll, on="station_id", how="left")
        .join(meta_cols.lazy(), on="station_id", how="left")
        .with_columns(pl.col("latest_aqi").cast(pl.Float32))
        .collect()
    )
    state = state.with_columns(
        pl.col("latest_aqi").map_batches(lambda s: pl.Series(aqi_category_array(s.to_numpy())), return_dtype=pl.Utf8).alias("category")
    )
    state.write_parquet(processed / "app_latest_state.parquet")
    log.info("Latest state written: %d stations; latest aqi ts=%s", state.height, state["latest_ts"].max())

    # ---- anomaly events app table -------------------------------------------------
    apath = processed / "anomaly_scores.parquet"
    if apath.exists():
        an = (
            pl.scan_parquet(apath).filter(pl.col("severity") != "normal")
            .join(meta_cols.lazy(), on="station_id", how="left")
            .collect()
        )
        ep_path = processed / "pollution_episodes.parquet"
        flags = np.zeros(an.height, dtype=bool)
        if ep_path.exists() and an.height:
            eps = pl.read_parquet(ep_path).select("station_id", "start", "end")
            sid_np = an["station_id"].to_numpy()
            ts_np = an["ts"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
            # mark rows inside sustained episodes using per-station sorted intervals
            for sid, grp in eps.group_by("station_id"):
                key = sid[0] if isinstance(sid, tuple) else sid
                m = sid_np == key
                if not m.any():
                    continue
                starts = grp["start"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
                ends = grp["end"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
                order = np.argsort(starts)
                starts = starts[order]
                ends = np.maximum.accumulate(ends[order])
                idx = np.searchsorted(starts, ts_np[m], side="right") - 1
                flags[m] = (idx >= 0) & (ts_np[m] <= ends[np.clip(idx, 0, len(ends) - 1)])
        an = an.with_columns(pl.Series("in_sustained_episode", flags))
        an = an.with_columns(
            pl.when(pl.col("in_sustained_episode")).then(pl.lit("Sustained pollution episode")).otherwise(pl.lit("Isolated unusual reading")).alias("event_label"),
            pl.col("aqi_filled").map_batches(lambda s: pl.Series(aqi_category_array(s.to_numpy())), return_dtype=pl.Utf8).alias("aqi_category"),
        )
        an.write_parquet(processed / "app_anomaly_events.parquet")
        log.info("Anomaly events app table: %d rows", an.height)

    # ---- recurring high-pollution time windows ------------------------------------
    hp = (
        lf.filter(pl.col("aqi").is_not_null())
        .with_columns(pl.col("ts").dt.month().alias("month"), pl.col("ts").dt.hour().alias("hour"),
                      (pl.col("aqi") >= cfg["anomaly"]["episode_aqi_threshold"]).alias("is_poor_plus"),
                      pl.col("ts").dt.year().alias("year"))
        .group_by("station_id", "year", "month", "hour")
        .agg(pl.len().alias("n_obs"), pl.col("aqi").mean().round(1).alias("mean_aqi"),
             pl.col("is_poor_plus").mean().round(3).alias("poor_plus_share"))
        .join(meta_cols.lazy(), on="station_id", how="left")
        .collect()
    )
    hp.write_csv(processed / "app_high_pollution_windows.csv")
    log.info("High-pollution window summary written: %d rows", hp.height)


if __name__ == "__main__":
    build_app_assets()
