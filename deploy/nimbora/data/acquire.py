"""Data acquisition and raw-layer construction for Nimbora.

Downloads the all-India CPCB bulk files (15-minute station measurements and the
official hourly AQI reports) published through the Vonter/india-cpcb-aqi mirror,
selects stations by a documented coverage rule, and writes raw, immutable
station-level Parquet files for the selected stations plus provenance metadata.

Source terms
------------
* Vonter/india-cpcb-aqi: Open Database License (ODbL 1.0), source data from the
  CPCB Data Repository and CPCB AQI Repository.
* xKDR Air-Quality-Database station coordinates: Creative Commons Attribution 4.0.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import requests

from nimbora.utils.config import ensure_dirs, load_config, project_root, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.acquire")

AQI_HOUR_COLS = [f"{h:02d}:00:00" for h in range(24)]
POLLUTANT_RENAME = {
    "PM2.5 (µg/m³)": "pm25",
    "PM10 (µg/m³)": "pm10",
    "NO (µg/m³)": "no",
    "NO2 (µg/m³)": "no2",
    "NOx (ppb)": "nox",
    "NH3 (µg/m³)": "nh3",
    "SO2 (µg/m³)": "so2",
    "CO (mg/m³)": "co",
    "Ozone (µg/m³)": "o3",
    "AT (°C)": "at",
    "RH (%)": "rh",
    "WS (m/s)": "ws",
    "WD (deg)": "wd",
    "RF (mm)": "rf",
    "BP (mmHg)": "bp",
}
POLLUTANT_COLS = list(POLLUTANT_RENAME.values())


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 600) -> Path:
    """Download a file with streaming and a simple retry."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            log.warning("Download attempt %s failed for %s: %s", attempt + 1, url, exc)
    raise RuntimeError(f"Could not download {url}")


def ensure_bulk_files(cfg: dict | None = None) -> dict[str, Path]:
    """Ensure the bulk all-India files exist locally (in data/raw/bulk)."""
    cfg = cfg or load_config()
    bulk = resolve(cfg["data"]["bulk_dir"])
    bulk.mkdir(parents=True, exist_ok=True)
    src = cfg["data"]["sources"]
    files: dict[str, Path] = {}
    aqi_path = bulk / "cpcb-aqi.parquet"
    if not aqi_path.exists():
        download_file(src["aqi_parquet"], aqi_path)
    files["aqi"] = aqi_path
    for year, url in src["yearly_parquet"].items():
        p = bulk / f"cpcb-air-quality-{year}.parquet"
        if not p.exists():
            download_file(url, p)
        files[str(year)] = p
    for name, key in [("station_locations.csv", "station_locations"),
                      ("station_locations_11feb2026.csv", "station_locations_2026")]:
        p = bulk / name
        if not p.exists():
            download_file(src[key], p)
        files[name] = p
    return files


def _coverage_table(aqi_path: Path, cfg: dict) -> pl.DataFrame:
    start = datetime.fromisoformat(cfg["data"]["period_start"])
    end = datetime.fromisoformat(cfg["data"]["period_end"])
    years = list(range(start.year, end.year + 1))
    hours_per_year = {}
    for y in years:
        y_start = max(start, datetime(y, 1, 1))
        y_end = min(end, datetime(y, 12, 31, 23))
        hours_per_year[y] = int((y_end - y_start).total_seconds() // 3600) + 1
    lf = pl.scan_parquet(aqi_path)
    counts = (
        lf.with_columns(pl.col("Date").dt.year().alias("yr"))
        .filter(pl.col("yr").is_in(years))
        .group_by("Station ID", "State", "City", "Station Name", "yr")
        .agg([pl.col(h).is_not_null().sum().alias(h) for h in AQI_HOUR_COLS])
    )
    c = counts.collect(engine="streaming").with_columns(pl.sum_horizontal(AQI_HOUR_COLS).alias("n")).drop(AQI_HOUR_COLS)
    cov = c.pivot(on="yr", index=["Station ID", "State", "City", "Station Name"], values="n").fill_null(0)
    for y in years:
        if str(y) not in cov.columns:
            cov = cov.with_columns(pl.lit(0).alias(str(y)))
        cov = cov.with_columns((pl.col(str(y)) / hours_per_year[y]).alias(f"cov{y}"))
    total_hours = sum(hours_per_year.values())
    cov = cov.with_columns(
        (pl.sum_horizontal(*[str(y) for y in years]) / total_hours).alias("covall")
    )
    return cov


def select_stations(cfg: dict | None = None, files: dict[str, Path] | None = None) -> pl.DataFrame:
    """Apply the coverage rule and attach coordinates; writes data/raw/stations.csv."""
    cfg = cfg or load_config()
    files = files or ensure_bulk_files(cfg)
    cov = _coverage_table(files["aqi"], cfg)
    min_y = cfg["data"]["min_yearly_coverage"]
    min_all = cfg["data"]["min_overall_coverage"]
    _s = datetime.fromisoformat(cfg["data"]["period_start"])
    _e = datetime.fromisoformat(cfg["data"]["period_end"])
    years = list(range(_s.year, _e.year + 1))
    mask = pl.col("covall") >= min_all
    for y in years:
        mask = mask & (pl.col(f"cov{y}") >= min_y)
    sel = cov.filter(mask).sort("covall", descending=True)

    loc = pl.read_csv(files["station_locations.csv"])
    loc2 = pl.read_csv(
        files["station_locations_11feb2026.csv"],
        schema_overrides={"latitude": pl.Utf8, "longitude": pl.Utf8},
        ignore_errors=True,
    )
    loc2 = loc2.with_columns(
        pl.col("latitude").str.strip_chars().cast(pl.Float64, strict=False),
        pl.col("longitude").str.strip_chars().cast(pl.Float64, strict=False),
    ).filter(pl.col("latitude").is_not_null() & pl.col("longitude").is_not_null())
    loc2u = loc2.unique(subset=["station"], keep="first").select(
        pl.col("station").alias("Station Name"),
        pl.col("latitude").alias("lat2"),
        pl.col("longitude").alias("lon2"),
    )
    sel = (
        sel.join(loc.select(pl.col("station").alias("Station Name"), "latitude", "longitude"),
                 on="Station Name", how="left")
        .join(loc2u, on="Station Name", how="left")
        .with_columns(
            pl.coalesce("latitude", "lat2").cast(pl.Float64).alias("latitude"),
            pl.coalesce("longitude", "lon2").cast(pl.Float64).alias("longitude"),
        )
        .drop("lat2", "lon2")
    )
    out = resolve(cfg["data"]["raw_dir"]) / "stations.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sel.write_csv(out)
    log.info("Selected %d stations in %d states and %d cities; coordinates for %d",
             sel.height, sel["State"].n_unique(), sel["City"].n_unique(),
             sel.filter(pl.col("latitude").is_not_null()).height)
    return sel


def build_aqi_hourly(cfg: dict, stations: pl.DataFrame, files: dict[str, Path]) -> Path:
    """Unpivot official hourly AQI to long format for selected stations (IST naive timestamps)."""
    ids = stations["Station ID"].to_list()
    out_path = resolve(cfg["data"]["raw_dir"]) / "cpcb_aqi_hourly.parquet"
    start = datetime.fromisoformat(cfg["data"]["period_start"])
    end = datetime.fromisoformat(cfg["data"]["period_end"])
    aqi = pl.read_parquet(files["aqi"], columns=["Station ID", "Date", *AQI_HOUR_COLS]).filter(
        pl.col("Station ID").is_in(ids)
    )
    parts_dir = out_path.parent / "_aqi_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_files: list[Path] = []
    batch = 40
    for i in range(0, aqi.height, batch * 60):
        # Chunk by row groups of station-days (bounded memory)
        sub = aqi.slice(i, batch * 60)
        long = (
            sub.unpivot(index=["Station ID", "Date"], on=AQI_HOUR_COLS,
                        variable_name="hour", value_name="aqi")
            .filter(pl.col("aqi").is_not_null())
            .with_columns(
                (pl.col("Date").dt.cast_time_unit("us")
                 + pl.duration(hours=pl.col("hour").str.slice(0, 2).cast(pl.Int8))).alias("ts")
            )
            .filter((pl.col("ts") >= pl.lit(start)) & (pl.col("ts") <= pl.lit(end)))
            .select(pl.col("Station ID").alias("station_id"), "ts", pl.col("aqi").cast(pl.Float32))
        )
        if long.height:
            pf = parts_dir / f"part_{i:08d}.parquet"
            long.write_parquet(pf)
            part_files.append(pf)
    lf = pl.concat([pl.scan_parquet(p) for p in part_files])
    lf.sort(["station_id", "ts"]).sink_parquet(str(out_path))
    shutil.rmtree(parts_dir, ignore_errors=True)
    n_rows = pl.scan_parquet(out_path).select(pl.len()).collect().item()
    log.info("AQI hourly raw written: %s rows -> %s", n_rows, out_path)
    return out_path


def _aggregate_year(path: Path, ids: list[str], min_readings: int) -> pl.DataFrame:
    """Aggregate 15-minute station measurements to IST clock hours (>= min_readings)."""
    lf = pl.scan_parquet(path).filter(pl.col("Station ID").is_in(ids))
    keep = ["Station ID", "Timestamp", *POLLUTANT_RENAME.keys()]
    lf = lf.select(keep).rename(POLLUTANT_RENAME)
    lf = lf.with_columns(
        (pl.col("Timestamp").dt.replace_time_zone(None) + pl.duration(hours=5, minutes=30))
        .dt.truncate("1h").alias("ts")
    ).drop("Timestamp")
    aggs = []
    for c in POLLUTANT_COLS:
        if c == "wd":
            # circular mean of wind direction
            rad = pl.col("wd") * (3.141592653589793 / 180.0)
            aggs.append(pl.col("wd").is_not_null().sum().alias("_n_wd"))
            # store sin/cos sums and count for circular mean
            aggs.append(pl.when(pl.col("wd").is_not_null()).then(rad.sin()).otherwise(0.0).sum().alias("_wd_sin"))
            aggs.append(pl.when(pl.col("wd").is_not_null()).then(rad.cos()).otherwise(0.0).sum().alias("_wd_cos"))
        elif c == "rf":
            aggs.append(pl.col("rf").sum().alias("rf_sum"))
            aggs.append(pl.col("rf").is_not_null().sum().alias("_n_rf"))
        else:
            aggs.append(pl.col(c).mean().alias(c))
            aggs.append(pl.col(c).is_not_null().sum().alias(f"_n_{c}"))
    out = lf.group_by(["Station ID", "ts"]).agg(aggs)
    exprs = []
    for c in POLLUTANT_COLS:
        if c == "wd":
            deg = pl.arctan2(pl.col("_wd_sin"), pl.col("_wd_cos")) * (180.0 / 3.141592653589793)
            exprs.append(
                pl.when(pl.col("_n_wd") >= min_readings)
                .then(((deg + 360.0) % 360.0).cast(pl.Float32))
                .otherwise(None).alias("wd")
            )
        elif c == "rf":
            exprs.append(
                pl.when(pl.col("_n_rf") >= min_readings).then(pl.col("rf_sum").cast(pl.Float32))
                .otherwise(None).alias("rf")
            )
        else:
            exprs.append(
                pl.when(pl.col(f"_n_{c}") >= min_readings).then(pl.col(c).cast(pl.Float32))
                .otherwise(None).alias(c)
            )
    out = out.with_columns(exprs).select(
        pl.col("Station ID").alias("station_id"), "ts", *POLLUTANT_COLS
    )
    return out.collect(engine="streaming")


def build_pollutants_hourly(cfg: dict, stations: pl.DataFrame, files: dict[str, Path],
                            station_chunk: int = 60) -> Path:
    """Aggregate all selected years to hourly and write raw hourly pollutant parquet.

    The all-India 15-minute files are large, so stations are aggregated in bounded
    chunks (by station ID) to keep memory use low on a 4 GB machine.
    """
    ids = stations["Station ID"].to_list()
    out_path = resolve(cfg["data"]["raw_dir"]) / "cpcb_pollutants_hourly.parquet"
    parts_dir = out_path.parent / "_poll_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    min_readings = int(cfg["data"]["min_readings_per_hour"])
    part_files: list[Path] = []
    for year in sorted(cfg["data"]["sources"]["yearly_parquet"].keys()):
        log.info("Aggregating 15-minute data for %s ...", year)
        for ci, start in enumerate(range(0, len(ids), station_chunk)):
            chunk = ids[start:start + station_chunk]
            df = _aggregate_year(files[str(year)], chunk, min_readings)
            if df.height:
                pf = parts_dir / f"part_{year}_{ci:03d}.parquet"
                df.write_parquet(pf)
                part_files.append(pf)
            log.info("  %s chunk %d/%d done (%d stations)", year, ci + 1,
                     (len(ids) + station_chunk - 1) // station_chunk, len(chunk))
    lf = pl.concat([pl.scan_parquet(p) for p in part_files])
    lf.sort(["station_id", "ts"]).sink_parquet(str(out_path))
    shutil.rmtree(parts_dir, ignore_errors=True)
    n_rows = pl.scan_parquet(out_path).select(pl.len()).collect().item()
    log.info("Hourly pollutant raw written: %s rows -> %s", n_rows, out_path)
    return out_path


def write_source_metadata(cfg: dict, files: dict[str, Path], stations: pl.DataFrame) -> Path:
    """Write provenance metadata (URLs, access date, checksums, licence, rules)."""
    meta = {
        "dataset": "Nimbora India Air-Quality Benchmark (derived from CPCB repositories)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_source": {
            "name": "Vonter/india-cpcb-aqi (mirror of CPCB Data Repository and CPCB AQI Repository)",
            "url": "https://github.com/Vonter/india-cpcb-aqi",
            "licence": "Open Database License (ODbL) 1.0",
            "upstream": "https://airquality.cpcb.gov.in/ccr/repository/data and /aqi",
            "aqi_standard": cfg["aqi"]["standard"],
        },
        "coordinates_source": {
            "name": "xKDR Forum India Air Quality Database station locations",
            "url": "https://github.com/xKDR/Air-Quality-Database",
            "licence": "Creative Commons Attribution 4.0",
        },
        "files": {
            k: {"path": str(Path(v)), "bytes": Path(v).stat().st_size, "sha256": _sha256(Path(v))}
            for k, v in files.items()
        },
        "selection_rule": {
            "period": [cfg["data"]["period_start"], cfg["data"]["period_end"]],
            "min_yearly_coverage": cfg["data"]["min_yearly_coverage"],
            "min_overall_coverage": cfg["data"]["min_overall_coverage"],
            "min_readings_per_hour": cfg["data"]["min_readings_per_hour"],
            "stations_selected": stations.height,
            "states": stations["State"].n_unique(),
            "cities": stations["City"].n_unique(),
            "stations_with_coordinates": int(stations.filter(pl.col("latitude").is_not_null()).height),
        },
        "hourly_aggregation_rule": (
            "15-minute UTC timestamps converted to IST (+05:30), floored to the IST clock hour; "
            "hourly mean requires at least 2 of 4 fifteen-minute readings; rainfall is summed; "
            "wind direction uses a circular mean. Official hourly AQI is taken as published by CPCB."
        ),
    }
    p = resolve(cfg["data"]["raw_dir"]) / "source_metadata.json"
    p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return p


def acquire_all(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    ensure_dirs(cfg["data"]["raw_dir"], cfg["data"]["interim_dir"], cfg["data"]["processed_dir"])
    files = ensure_bulk_files(cfg)
    stations = select_stations(cfg, files)
    build_aqi_hourly(cfg, stations, files)
    build_pollutants_hourly(cfg, stations, files)
    write_source_metadata(cfg, files, stations)
    # Remove the temporary copy placed at repo root during early probing
    stray = project_root() / "cpcb-aqi.parquet"
    if stray.exists():
        stray.unlink()
    log.info("Acquisition complete.")


if __name__ == "__main__":
    acquire_all()
