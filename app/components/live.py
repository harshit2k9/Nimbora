"""Live air-quality data for the public app.

Uses the free Open-Meteo air-quality API (no API key, no account). The API
returns CAMS modelled pollutant concentrations at any latitude/longitude.
Concentrations are converted to the CPCB National AQI with the sub-index
formulas in ``nimbora.utils.aqi`` using CPCB averaging windows (24 h for
PM2.5, PM10, NO2, SO2, NH3; 8 h for CO and O3).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import requests
import streamlit as st

from nimbora.utils.aqi import CATEGORY_BREAKPOINTS, CATEGORY_COLORS, aqi_category, compute_aqi

LIVE_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
POLLUTANTS = ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "ozone", "ammonia"]
POLLUTANT_LABELS = {
    "pm25": "PM2.5", "pm10": "PM10", "no2": "NO₂", "so2": "SO₂", "co": "CO", "o3": "O₃", "nh3": "NH₃",
}
SOURCE_NOTE = (
    "Live values are modelled at the station's coordinates by the CAMS atmospheric model "
    "(Open-Meteo, free, no key) and converted with CPCB AQI formulas. They can differ from "
    "the official CPCB station monitor."
)

# Major cities shown on the live national map (name, latitude, longitude).
MAJOR_CITIES = [
    ("Delhi", 28.6139, 77.2090), ("Mumbai", 19.0760, 72.8777), ("Kolkata", 22.5726, 88.3639),
    ("Chennai", 13.0827, 80.2707), ("Bengaluru", 12.9716, 77.5946), ("Hyderabad", 17.3850, 78.4867),
    ("Ahmedabad", 23.0225, 72.5714), ("Pune", 18.5204, 73.8567), ("Jaipur", 26.9124, 75.7873),
    ("Lucknow", 26.8467, 80.9462), ("Kanpur", 26.4499, 80.3319), ("Patna", 25.5941, 85.1376),
    ("Varanasi", 25.3176, 82.9739), ("Agra", 27.1767, 78.0081), ("Gurugram", 28.4595, 77.0266),
    ("Noida", 28.5355, 77.3910), ("Chandigarh", 30.7333, 76.7794), ("Bhopal", 23.2599, 77.4126),
    ("Indore", 22.7196, 75.8577), ("Nagpur", 21.1458, 79.0882), ("Surat", 21.1702, 72.8311),
    ("Kochi", 9.9312, 76.2673), ("Visakhapatnam", 17.6868, 83.2185), ("Bhubaneswar", 20.2961, 85.8245),
    ("Guwahati", 26.1445, 91.7362), ("Dehradun", 30.3165, 78.0322), ("Ranchi", 23.3441, 85.3096),
    ("Raipur", 21.2514, 81.6296), ("Amritsar", 31.6340, 74.8723), ("Ludhiana", 30.9010, 75.8573),
]


def _key_to_api(name: str) -> str:
    return {"pm25": "pm2_5", "pm10": "pm10", "no2": "nitrogen_dioxide", "so2": "sulphur_dioxide",
            "co": "carbon_monoxide", "o3": "ozone", "nh3": "ammonia"}[name]


def _cpcb_aqi_row(row: dict) -> tuple[float | None, str | None]:
    """CPCB AQI from one row of (already averaged) concentrations."""
    conc = {
        "pm25": row.get("pm25"), "pm10": row.get("pm10"), "no2": row.get("no2"),
        "so2": row.get("so2"), "co": row.get("co"), "o3": row.get("o3"), "nh3": row.get("nh3"),
    }
    return compute_aqi(conc)


def _hourly_dataframe(raw: dict) -> pd.DataFrame:
    """Convert an Open-Meteo hourly response into CPCB AQI series."""
    h = raw.get("hourly") or {}
    if not h.get("time"):
        return pd.DataFrame()
    df = pd.DataFrame({"ts": pd.to_datetime(h["time"])})
    mapping = {"pm2_5": "pm25", "pm10": "pm10", "nitrogen_dioxide": "no2", "sulphur_dioxide": "so2",
               "carbon_monoxide": "co", "ozone": "o3", "ammonia": "nh3"}
    for api_key, short in mapping.items():
        vals = pd.to_numeric(pd.Series(h.get(api_key, [np.nan] * len(df))), errors="coerce")
        if short == "co":
            vals = vals / 1000.0  # Open-Meteo returns CO in ug/m3; CPCB table uses mg/m3
        df[short] = vals
    # CPCB averaging windows: 24 h for PM/NO2/SO2/NH3, 8 h for CO and O3.
    av = pd.DataFrame(index=df.index, columns=["pm25", "pm10", "no2", "so2", "nh3", "co", "o3"], dtype=float)
    for c in ["pm25", "pm10", "no2", "so2", "nh3"]:
        av[c] = df[c].rolling(24, min_periods=6).mean()
    for c in ["co", "o3"]:
        av[c] = df[c].rolling(8, min_periods=3).mean()
    aqis, pols = [], []
    for _, r in av.iterrows():
        a, p = _cpcb_aqi_row(r.to_dict())
        aqis.append(a if a is not None else np.nan)
        pols.append(p)
    df["aqi"] = aqis
    df["prominent"] = pols
    df["category"] = df["aqi"].apply(lambda v: aqi_category(v) if pd.notna(v) else "Unavailable")
    return df


@st.cache_data(ttl=900, show_spinner=False)
def station_air_quality(latitude: float, longitude: float) -> dict | None:
    """Fetch live + 24 h hourly outlook for one point. Returns None on failure."""
    try:
        params = {
            "latitude": round(float(latitude), 4), "longitude": round(float(longitude), 4),
            "current": ",".join(POLLUTANTS), "hourly": ",".join(POLLUTANTS),
            "past_days": 1, "forecast_days": 2, "timezone": "Asia/Kolkata",
        }
        r = requests.get(LIVE_URL, params=params, timeout=15)
        r.raise_for_status()
        raw = r.json()
        if isinstance(raw, list):
            raw = raw[0]
        hourly = _hourly_dataframe(raw)
        if hourly.empty:
            return None
        cur = raw.get("current") or {}
        cur_time = pd.Timestamp(cur.get("time") or hourly["ts"].iloc[-1])
        valid = hourly.dropna(subset=["aqi"])
        if valid.empty:
            return None
        # Latest hourly row at or before the current API time.
        past = valid[valid["ts"] <= cur_time]
        now_row = past.iloc[-1] if len(past) else valid.iloc[0]
        history = valid[valid["ts"] <= cur_time].tail(25).copy()
        forecast = valid[valid["ts"] > cur_time].head(24).copy()
        now_poll = {}
        for api_key, short in [("pm2_5", "pm25"), ("pm10", "pm10"), ("nitrogen_dioxide", "no2"),
                               ("sulphur_dioxide", "so2"), ("carbon_monoxide", "co"), ("ozone", "o3"),
                               ("ammonia", "nh3")]:
            v = cur.get(api_key)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                v = now_row.get(short)
            now_poll[short] = None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
        return {
            "updated": cur_time,
            "aqi": float(now_row["aqi"]),
            "category": str(now_row["category"]),
            "prominent": now_row.get("prominent"),
            "now": now_poll,
            "hourly": hourly,
            "history": history,
            "forecast": forecast,
        }
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=900, show_spinner=False)
def major_cities_live() -> pd.DataFrame:
    """Live AQI for major Indian cities (one batched API call). Empty on failure."""
    try:
        lats = ",".join(str(c[1]) for c in MAJOR_CITIES)
        lons = ",".join(str(c[2]) for c in MAJOR_CITIES)
        params = {"latitude": lats, "longitude": lons, "current": ",".join(POLLUTANTS), "timezone": "Asia/Kolkata"}
        r = requests.get(LIVE_URL, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict):
            data = [data]
        rows = []
        for city, lat, lon in MAJOR_CITIES:
            idx = len(rows)
            if idx >= len(data):
                continue
            cur = data[idx].get("current") or {}
            conc = {}
            for short, api_key in [("pm25", "pm2_5"), ("pm10", "pm10"), ("no2", "nitrogen_dioxide"),
                                   ("so2", "sulphur_dioxide"), ("co", "carbon_monoxide"),
                                   ("o3", "ozone"), ("nh3", "ammonia")]:
                v = cur.get(api_key)
                if v is None:
                    conc[short] = None
                else:
                    conc[short] = float(v) / (1000.0 if short == "co" else 1.0)
            aqi, prom = compute_aqi(conc)
            rows.append({
                "City": city, "latitude": lat, "longitude": lon,
                "aqi": float(aqi) if aqi is not None else np.nan, "prominent": prom,
                "pm25": conc.get("pm25"), "pm10": conc.get("pm10"),
                "updated": cur.get("time"),
            })
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df["category"] = df["aqi"].apply(lambda v: aqi_category(v) if pd.notna(v) else "Unavailable")
        return df
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def best_window(forecast: pd.DataFrame, duration_h: int = 2) -> dict | None:
    """Cleanest and worst back-to-back window in the forecast hours."""
    f = forecast.dropna(subset=["aqi"]).reset_index(drop=True)
    if f.empty:
        return None
    rows = []
    for i in range(0, len(f) - duration_h + 1):
        win = f.iloc[i:i + duration_h]
        rows.append({"start": win["ts"].iloc[0], "end": win["ts"].iloc[-1] + pd.Timedelta(hours=1),
                     "aqi": float(win["aqi"].mean()), "category": aqi_category(float(win["aqi"].mean()))})
    if not rows:
        return None
    w = pd.DataFrame(rows)
    best = w.loc[w["aqi"].idxmin()]
    worst = w.loc[w["aqi"].idxmax()]
    return {"best": best.to_dict(), "worst": worst.to_dict(), "table": w}


def live_chart_frame(live: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """History and forecast frames with consistent columns for the chart."""
    hist = live["history"][["ts", "aqi"]].rename(columns={"aqi": "value"}).dropna()
    fc = live["forecast"][["ts", "aqi"]].rename(columns={"aqi": "value"}).dropna()
    return hist, fc


def category_color(cat: str) -> str:
    return CATEGORY_COLORS.get(cat, "#9e9e9e")


__all__ = [
    "MAJOR_CITIES", "POLLUTANT_LABELS", "SOURCE_NOTE", "station_air_quality", "major_cities_live",
    "best_window", "live_chart_frame", "category_color", "CATEGORY_BREAKPOINTS", "datetime",
]
