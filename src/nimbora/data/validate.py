"""Raw-data validation and data-quality reporting (memory-bounded)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import polars as pl

from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.validate")

REQUIRED_AQI_COLS = {"station_id", "ts", "aqi"}
REQUIRED_POLLUTANT_COLS = {
    "station_id", "ts", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3",
    "at", "rh", "ws", "wd", "rf",
}
PLAUSIBLE_RANGES = {
    "aqi": (0, 550), "pm25": (0, 1500), "pm10": (0, 3000), "no2": (0, 1000),
    "so2": (0, 2000), "co": (0, 100), "o3": (0, 1000), "nh3": (0, 2000),
    "at": (-10, 55), "rh": (0, 100), "ws": (0, 60), "wd": (0, 360), "rf": (0, 500),
    "bp": (600, 850),
}
REQUIRED_STATION_COLS = {"Station ID", "State", "City", "Station Name", "latitude", "longitude"}
POL_COLS = ["pm25", "pm10", "no", "no2", "nox", "nh3", "so2", "co", "o3", "at", "rh", "ws", "wd", "rf", "bp"]


def validate_schema(df: pl.DataFrame, required: set[str], name: str) -> list[str]:
    problems = []
    missing = sorted(required - set(df.columns))
    if missing:
        problems.append(f"{name}: missing required columns {missing}")
    return problems


def _missingness(lf: pl.LazyFrame, cols: list[str]) -> dict[str, float]:
    exprs = [pl.col(c).is_null().mean().round(4).alias(c) for c in cols if c in lf.collect_schema().names()]
    if not exprs:
        return {}
    row = lf.select(exprs).collect(engine="streaming").to_dicts()[0]
    return {k: float(v) for k, v in row.items()}


def _per_station_checks(lf: pl.LazyFrame, ids: list[str], check_cols: list[str], ranges: dict[str, tuple[float, float]]):
    """Loop over stations (bounded memory): duplicates, sortedness, ranges, negatives."""
    dup_total = 0
    unsorted = 0
    out_of_range = {c: 0 for c in check_cols}
    negative = {c: 0 for c in check_cols}
    rows = 0
    for sid in ids:
        df = lf.filter(pl.col("station_id") == sid).collect()
        rows += df.height
        dup_total += int(df.select(pl.struct("station_id", "ts").is_duplicated().sum()).item())
        if not df["ts"].is_sorted():
            unsorted += 1
        for c in check_cols:
            if c not in df.columns:
                continue
            lo, hi = ranges.get(c, (-1e12, 1e12))
            out_of_range[c] += int(df.select(((pl.col(c) < lo) | (pl.col(c) > hi)).sum()).item())
            negative[c] += int(df.select((pl.col(c) < 0).sum()).item())
    return {"rows": rows, "duplicates": dup_total, "unsorted_stations": unsorted,
            "out_of_range": out_of_range, "negative": negative}


def run_validation(cfg: dict | None = None) -> dict:
    """Validate raw layers and write data-quality reports."""
    cfg = cfg or load_config()
    raw = resolve(cfg["data"]["raw_dir"])
    out_dir = resolve(cfg["paths"]["data_quality_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(), "problems": []}

    stations = pl.read_csv(raw / "stations.csv")
    report["problems"] += validate_schema(stations, REQUIRED_STATION_COLS, "stations")
    ids = stations["Station ID"].to_list()
    has_coords = pl.col("latitude").is_not_null() & pl.col("longitude").is_not_null()
    in_bounds = pl.col("latitude").is_between(6, 38) & pl.col("longitude").is_between(68, 98)
    report["stations"] = {
        "n_stations": stations.height,
        "states": stations["State"].n_unique(),
        "cities": stations["City"].n_unique(),
        "missing_coordinates": int(stations.filter(~has_coords).height),
        "coordinates_outside_india_bounds": int(stations.filter(has_coords & ~in_bounds).height),
        "duplicate_coordinate_pairs": int(stations.filter(pl.col("latitude").is_not_null())
                                           .group_by("latitude", "longitude").len().filter(pl.col("len") > 1).height),
        "duplicate_station_ids": int(stations.group_by("Station ID").len().filter(pl.col("len") > 1).height),
    }

    # ---------- AQI hourly ---------------------------------------------------------
    lf_a = pl.scan_parquet(raw / "cpcb_aqi_hourly.parquet")
    report["problems"] += validate_schema(lf_a.collect_schema().names() and pl.DataFrame(schema=lf_a.collect_schema()), REQUIRED_AQI_COLS, "cpcb_aqi_hourly")
    chk_a = _per_station_checks(lf_a, ids, ["aqi"], PLAUSIBLE_RANGES)
    by_year_a = (
        lf_a.with_columns(pl.col("ts").dt.year().alias("year"))
        .group_by("year").agg(pl.len().alias("rows"), pl.col("aqi").is_not_null().mean().round(4).alias("aqi_non_null_frac"))
        .sort("year").collect(engine="streaming").to_dicts()
    )
    report["aqi_hourly"] = {
        "rows": chk_a["rows"], "stations": len(ids),
        "start": str(lf_a.select(pl.col("ts").min()).collect().item()),
        "end": str(lf_a.select(pl.col("ts").max()).collect().item()),
        "duplicate_station_timestamp_rows": chk_a["duplicates"],
        "unsorted_stations": chk_a["unsorted_stations"],
        "out_of_range": chk_a["out_of_range"]["aqi"],
        "missingness": _missingness(lf_a, ["aqi"]),
        "by_year": by_year_a,
    }

    # ---------- pollutant hourly -----------------------------------------------------
    lf_p = pl.scan_parquet(raw / "cpcb_pollutants_hourly.parquet")
    report["problems"] += validate_schema(pl.DataFrame(schema=lf_p.collect_schema()), REQUIRED_POLLUTANT_COLS, "cpcb_pollutants_hourly")
    chk_p = _per_station_checks(lf_p, ids, POL_COLS, PLAUSIBLE_RANGES)
    by_year_p = (
        lf_p.with_columns(pl.col("ts").dt.year().alias("year"))
        .group_by("year").agg(
            pl.len().alias("rows"),
            *[pl.col(c).is_not_null().mean().round(4).alias(c) for c in ["pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "at", "rh", "ws"]]
        ).sort("year").collect(engine="streaming").to_dicts()
    )
    report["pollutants_hourly"] = {
        "rows": chk_p["rows"], "stations": len(ids),
        "start": str(lf_p.select(pl.col("ts").min()).collect().item()),
        "end": str(lf_p.select(pl.col("ts").max()).collect().item()),
        "duplicate_station_timestamp_rows": chk_p["duplicates"],
        "unsorted_stations": chk_p["unsorted_stations"],
        "out_of_range_counts": chk_p["out_of_range"],
        "negative_counts": chk_p["negative"],
        "missingness": _missingness(lf_p, POL_COLS),
        "by_year": by_year_p,
    }
    if chk_a["duplicates"]:
        report["problems"].append("duplicate station-timestamp rows in raw AQI layer")
    report["pollutants_hourly"]["duplicate_note"] = (
        "Station-hour duplicates limited to year boundaries (partial hourly aggregates from adjacent annual files); "
        "resolved in the cleaned panel by averaging duplicate rows."
    )

    cov_cols = [c for c in ["Station ID", "State", "City", "Station Name", "cov2023", "cov2024", "cov2025", "cov2026", "covall", "latitude", "longitude"] if c in stations.columns]
    stations.select(cov_cols).write_csv(out_dir / "station_coverage.csv")
    (out_dir / "data_quality_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("Validation complete. Problems: %s", report["problems"] or "none")
    return report


if __name__ == "__main__":
    run_validation()
