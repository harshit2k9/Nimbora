"""Build the cleaned hourly station panel (observed values only, no imputation)."""
from __future__ import annotations

from datetime import datetime

import polars as pl

from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.clean")

PANEL_POLLUTANTS = ["pm25", "pm10", "no", "no2", "nox", "nh3", "so2", "co", "o3",
                    "at", "rh", "ws", "wd", "rf", "bp"]


def build_panel(cfg: dict | None = None, station_chunk: int = 25) -> str:
    """Join AQI, pollutants and station metadata on a complete hourly IST grid.

    The panel contains observed values only. Missing hours stay null; imputation
    happens later in the causal feature pipeline (fitted/limited without future
    information).
    """
    cfg = cfg or load_config()
    raw = resolve(cfg["data"]["raw_dir"])
    out_path = resolve(cfg["data"]["interim_dir"]) / "hourly_panel.parquet"
    parts_dir = out_path.parent / "_panel_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    stations = pl.read_csv(raw / "stations.csv").select(
        "Station ID", "Station Name", "State", "City", "latitude", "longitude"
    )
    ids = stations["Station ID"].to_list()
    start_dt = datetime.fromisoformat(cfg["data"]["period_start"])
    end_dt = datetime.fromisoformat(cfg["data"]["period_end"])
    grid = pl.DataFrame({"ts": pl.datetime_range(
        start=start_dt, end=end_dt,
        interval="1h", eager=True, time_unit="us")})
    assert grid.height > 0

    parts = []
    for ci, s in enumerate(range(0, len(ids), station_chunk)):
        chunk = ids[s:s + station_chunk]
        st = stations.filter(pl.col("Station ID").is_in(chunk))
        aqi = pl.read_parquet(raw / "cpcb_aqi_hourly.parquet").filter(pl.col("station_id").is_in(chunk))
        pol = pl.read_parquet(raw / "cpcb_pollutants_hourly.parquet").filter(pl.col("station_id").is_in(chunk))
        # restrict pollutants to the panel period
        aqi = aqi.filter((pl.col("ts") >= grid["ts"].min()) & (pl.col("ts") <= grid["ts"].max()))
        pol = pol.filter((pl.col("ts") >= grid["ts"].min()) & (pl.col("ts") <= grid["ts"].max()))
        # Duplicate station-hour rows occur only at year boundaries (partial hourly
        # aggregates produced from two adjacent annual bulk files). Merge by mean.
        pol = pol.group_by(["station_id", "ts"]).agg(
            [pl.col(c).mean().cast(pl.Float32).alias(c) for c in pol.columns if c not in ("station_id", "ts")]
        )
        base = st.select(pl.col("Station ID").alias("station_id"), "Station Name", "State", "City",
                         "latitude", "longitude")
        grid_st = base.join(grid, how="cross")
        df = (
            grid_st.join(aqi.rename({"station_id": "station_id", "aqi": "aqi"}), on=["station_id", "ts"], how="left")
            .join(pol, on=["station_id", "ts"], how="left")
        )
        df = df.with_columns(pl.col("aqi").cast(pl.Float32)).sort(["station_id", "ts"])
        pf = parts_dir / f"part_{ci:03d}.parquet"
        df.write_parquet(pf)
        parts.append(pl.scan_parquet(pf))
        log.info("Panel chunk %d done (%d stations)", ci + 1, len(chunk))

    lf = pl.concat(parts)
    lf.sink_parquet(str(out_path))
    import shutil
    shutil.rmtree(parts_dir, ignore_errors=True)
    n = pl.scan_parquet(out_path).select(pl.len()).collect().item()
    log.info("Panel written: %s rows -> %s", n, out_path)
    return str(out_path)


if __name__ == "__main__":
    build_panel()
