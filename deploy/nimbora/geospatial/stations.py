"""Station directory, geospatial helpers and nearest-station discovery."""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from nimbora.utils.config import load_config, resolve


def load_stations(cfg: dict | None = None) -> pl.DataFrame:
    cfg = cfg or load_config()
    return pl.read_csv(resolve(cfg["data"]["raw_dir"]) / "stations.csv")


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres (vectorised)."""
    r = 6371.0
    p1 = np.radians(lat1); p2 = np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def nearest_stations(stations: pl.DataFrame, lat: float, lon: float, k: int = 5) -> pl.DataFrame:
    """Return the k nearest stations with coordinates to a point. Accepts a Polars or pandas frame."""
    if not isinstance(stations, pl.DataFrame):
        stations = pl.from_pandas(stations)
    s = stations.filter(pl.col("latitude").is_not_null() & pl.col("longitude").is_not_null())
    d = haversine_km(lat, lon, s.get_column("latitude").to_numpy(), s.get_column("longitude").to_numpy())
    out = s.with_columns(pl.Series("distance_km", np.round(d, 2)))
    return out.sort("distance_km").head(k)


def station_metadata_checks(stations: pl.DataFrame) -> list[dict]:
    """Basic metadata quality checks (missing coordinates, duplicates, bounds)."""
    issues = []
    missing = stations.filter(pl.col("latitude").is_null() | pl.col("longitude").is_null())
    if missing.height:
        issues.append({"check": "missing_coordinates", "count": missing.height,
                       "detail": missing["Station Name"].to_list()[:10]})
    has = stations.filter(pl.col("latitude").is_not_null())
    dup = has.group_by("latitude", "longitude").len().filter(pl.col("len") > 1)
    if dup.height:
        issues.append({"check": "duplicate_coordinates", "count": dup.height})
    outside = has.filter(~(pl.col("latitude").is_between(6, 38) & pl.col("longitude").is_between(68, 98)))
    if outside.height:
        issues.append({"check": "outside_india_bounds", "count": outside.height})
    return issues


def freshness_label(hours_since: float | None, cfg: dict | None = None) -> str:
    """Classify data freshness using the configured rule."""
    cfg = cfg or load_config()
    if hours_since is None or not math.isfinite(hours_since):
        return "unavailable"
    if hours_since <= cfg["freshness"]["current_hours"]:
        return "current"
    if hours_since <= cfg["freshness"]["delayed_hours"]:
        return "delayed"
    return "stale"
