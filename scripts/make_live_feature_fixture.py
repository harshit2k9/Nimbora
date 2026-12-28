"""Build a deterministic fixture that checks the Worker live feature builder against
the Python Nimbora feature engineering (build_station_features).

Synthetic hourly panel -> Python features at an origin hour -> JSON fixture
with the same hourly data in Open-Meteo API shape and the expected 62 features.
Run: python scripts/make_live_feature_fixture.py
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nimbora.features.build_features import FEATURE_COLUMNS, build_station_features  # noqa: E402
from nimbora.utils.aqi import compute_aqi  # noqa: E402
from nimbora.utils.config import load_config  # noqa: E402


def rolling_mean(vals, window, min_periods):
    out = []
    for i in range(len(vals)):
        seg = [v for v in vals[max(0, i - window + 1): i + 1] if v is not None and not (isinstance(v, float) and math.isnan(v))]
        out.append(sum(seg) / len(seg) if len(seg) >= min_periods else None)
    return out


def main() -> None:
    n = 140
    start = datetime(2026, 12, 20, 0, 0, 0)
    times = [start + timedelta(hours=i) for i in range(n)]
    lat, lon = 28.6139, 77.2090

    pm25, pm10, no2, so2, co, o3, nh3 = [], [], [], [], [], [], []
    at, rh, ws, wd, rf = [], [], [], [], []
    for i in range(n):
        h = times[i].hour
        pm25.append(round(55 + 20 * math.sin(2 * math.pi * (h - 6) / 24) + 0.5 * i, 2))
        pm10.append(round(105 + 30 * math.sin(2 * math.pi * (h - 5) / 24) + 0.3 * i, 2))
        no2.append(round(30 + 8 * math.sin(2 * math.pi * h / 24), 2))
        so2.append(round(12 + 2 * math.sin(i / 7), 2))
        co.append(round(0.6 + 0.15 * math.sin(2 * math.pi * h / 24), 3))
        o3.append(round(45 + 20 * math.sin(2 * math.pi * (h - 13) / 24), 2))
        nh3.append(round(20 + 4 * math.cos(i / 5), 2))
        at.append(round(18 + 8 * math.sin(2 * math.pi * (h - 14) / 24), 2))
        rh.append(round(65 + 10 * math.sin(i / 9), 1))
        ws.append(round(2.0 + 1.0 * math.sin(i / 6), 2))
        wd.append(round((180 + 40 * math.sin(i / 8)) % 360, 1))
        rf.append(round(max(0.0, 1.5 * math.sin(i / 11) - 0.5), 2))

    # Introduce realistic missing values (gaps within forward-fill limits) away from the origin.
    def blank(arr, idxs):
        for j in idxs:
            arr[j] = None

    blank(pm25, [95, 96, 97, 115])
    blank(pm10, [110])
    blank(no2, [91, 92])
    blank(at, [104])
    blank(rf, [106, 107, 108, 109])
    blank(wd, [120])

    # The live worker derives AQI from pollutants with CPCB 24h/8h averaging.
    p25m = rolling_mean(pm25, 24, 6)
    p10m = rolling_mean(pm10, 24, 6)
    no2m = rolling_mean(no2, 24, 6)
    so2m = rolling_mean(so2, 24, 6)
    conm = rolling_mean(co, 8, 3)
    o3m = rolling_mean(o3, 8, 3)
    nh3m = rolling_mean(nh3, 24, 6)
    aqi_vals = []
    for i in range(n):
        conc = {"pm25": p25m[i], "pm10": p10m[i], "no2": no2m[i], "so2": so2m[i], "co": conm[i], "o3": o3m[i], "nh3": nh3m[i]}
        val, _ = compute_aqi(conc)
        aqi_vals.append(val)

    panel = pl.DataFrame({
        "station_id": ["site_5469"] * n, "ts": times, "aqi": aqi_vals,
        "pm25": pm25, "pm10": pm10, "no2": no2, "so2": so2, "co": co, "o3": o3, "nh3": nh3,
        "at": at, "rh": rh, "ws": ws, "wd": wd, "rf": rf,
        "latitude": [lat] * n, "longitude": [lon] * n,
    })
    features = build_station_features(panel, load_config())
    origin_idx = 131
    origin_ts = times[origin_idx]
    row = features.filter(pl.col("ts") == origin_ts).row(0, named=True)

    expected = {}
    for c in FEATURE_COLUMNS:
        v = row[c]
        expected[c] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(np.float32(v))

    # Open-Meteo API shaped hourly objects from the SAME synthetic data.
    def iso(t): return t.strftime("%Y-%m-%dT%H:%M")
    air_hourly = {
        "time": [iso(t) for t in times],
        "pm2_5": pm25, "pm10": pm10, "nitrogen_dioxide": no2, "sulphur_dioxide": so2,
        "carbon_monoxide": [None if v is None else round(v * 1000, 2) for v in co],
        "ozone": o3, "ammonia": nh3,
    }
    weather_hourly = {
        "time": [iso(t) for t in times],
        "temperature_2m": at, "relative_humidity_2m": rh,
        "wind_speed_10m": [None if v is None else round(v * 3.6, 3) for v in ws],
        "wind_direction_10m": wd, "precipitation": rf,
    }
    fixture = {
        "originTime": iso(origin_ts),
        "originIndex": origin_idx,
        "latitude": lat, "longitude": lon,
        "airHourly": air_hourly, "weatherHourly": weather_hourly,
        "expectedFeatures": expected,
    }
    out = ROOT / "tests" / "node" / "fixtures" / "live_feature_fixture.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, separators=(",", ":")))
    missing = [c for c, v in expected.items() if v is None]
    print(f"Wrote {out.relative_to(ROOT)}: origin {iso(origin_ts)}, 62 features, missing expected: {missing}")


if __name__ == "__main__":
    main()
