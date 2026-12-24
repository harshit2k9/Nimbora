"""Nimbora - Station Explorer page."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
# Standalone deploy bundle keeps the nimbora package at the project root.
if str(APP_DIR.parent) not in sys.path:
    sys.path.append(str(APP_DIR.parent))

from components import data as D  # noqa: E402
from components.charts import fig_line, fig_station_map  # noqa: E402
from components.metrics import badge  # noqa: E402
from components.ui import get_selected_station, location_button, render_topbar, set_selected_station, show_geo_caption  # noqa: E402
from nimbora.geospatial.stations import nearest_stations  # noqa: E402
from nimbora.utils.aqi import aqi_category  # noqa: E402

st.set_page_config(page_title="Station Explorer | Nimbora", layout="wide", initial_sidebar_state="collapsed")
topbar_slot = st.empty()
st.title("🗺️ Station Explorer")
st.caption("Search, inspect and compare monitoring stations. Station-level data does not describe street-level exposure.")

stations_df = D.stations()
selected_row = get_selected_station(stations_df)
before_geo = selected_row
selected_row = location_button(stations_df, "stations", selected_row)
geo_changed = str(selected_row["Station ID"]) != str(before_geo["Station ID"])
geo_caption_slot = st.empty()
state_df = D.latest_state()
snapshot = D.dataset_snapshot_time()

search = st.text_input("Search station by name, city or state", "")
flt = stations_df.copy()
if search:
    s = search.lower()
    flt = flt[flt["Station Name"].str.lower().str.contains(s) | flt["City"].str.lower().str.contains(s) |
              flt["State"].str.lower().str.contains(s)]

left, right = st.columns([1, 1.7])
with left:
    st.markdown(f"**Stations ({len(flt)})**")
    st.dataframe(flt[["Station Name", "City", "State", "covall"]].rename(columns={"covall": "AQI coverage"}),
                 hide_index=True, height=320, width="stretch")
with right:
    st.plotly_chart(fig_station_map(state_df, label_col="station_name", height=320), width="stretch")

st.divider()
options = sorted(stations_df["Station Name"].tolist())
sel_name = str(selected_row["Station Name"])
station_key = "explorer_station"
if geo_changed or st.session_state.get(station_key) not in options:
    st.session_state[station_key] = sel_name if sel_name in options else options[0]
station_name = st.selectbox("Select a station", options, key=station_key)
if station_name != sel_name:
    selected_row = set_selected_station(stations_df, station_name=station_name)
with geo_caption_slot:
    show_geo_caption(selected_row)
render_topbar("stations", container=topbar_slot)
st_row = stations_df[stations_df["Station Name"] == station_name].iloc[0]
sid = st_row["Station ID"]
st_latest = state_df[state_df["station_id"] == sid]

d1, d2, d3, d4, d5 = st.columns(5)
d1.metric("Station ID", sid)
operator = station_name.split(" - ")[-1] if " - " in station_name else "CPCB network"
d2.metric("Operator / source (from name)", operator, help="Operator code is parsed from the CPCB station name; all data come from the CPCB repositories.")
d3.metric("Coordinates", f"{st_row['latitude']:.4f}, {st_row['longitude']:.4f}" if pd.notna(st_row["latitude"]) else "Unavailable")
if not st_latest.empty:
    r = st_latest.iloc[0]
    d4.metric("Latest observed AQI", f"{r['latest_aqi']:.0f}", help=f"Observed {r['latest_ts']} IST. Source: CPCB hourly AQI repository.")
    d5.metric("Freshness (dataset clock)", D.freshness_of(r["latest_ts"]).capitalize(),
              help=f"Latest reading: {r['latest_ts']} IST; dataset clock: {snapshot} IST")
else:
    d4.metric("Latest observed AQI", "No data")
    d5.metric("Freshness", "Unavailable")

st.markdown(f"{st_row['City']}, {st_row['State']} &nbsp; | &nbsp; AQI coverage Jan 2023 - Nov 2026: **{st_row['covall']:.0%}** "
            f"&nbsp; | &nbsp; Latest reading category: {badge(aqi_category(st_latest.iloc[0]['latest_aqi']) if not st_latest.empty else 'Unavailable')}",
            unsafe_allow_html=True)

# ---- historical exploration -------------------------------------------------------
st.subheader("Historical trend")
f1, f2, f3, f4 = st.columns(4)
min_date = pd.Timestamp("2023-01-01").date()
max_date = snapshot.date()
default_start = max(min_date, (snapshot - pd.Timedelta(days=90)).date())
start_date = f1.date_input("Start date", value=default_start, min_value=min_date, max_value=max_date)
end_date = f2.date_input("End date", value=max_date, min_value=min_date, max_value=max_date)
agg = f3.selectbox("Aggregation", ["Hourly", "Daily", "Weekly", "Monthly"], index=1)
pollutant = f4.selectbox("Variable", ["aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3"])
labels = {"aqi": "AQI (CPCB)", "pm25": "PM2.5 (ug/m3)", "pm10": "PM10 (ug/m3)", "no2": "NO2 (ug/m3)",
          "so2": "SO2 (ug/m3)", "co": "CO (mg/m3)", "o3": "O3 (ug/m3)", "nh3": "NH3 (ug/m3)"}

panel = D.station_panel(sid, start=f"{start_date} 00:00:00", end=f"{end_date} 23:59:59")
if panel.empty:
    st.warning("No observations exist for this station in the requested date range.")
else:
    s = panel.set_index("ts")[pollutant]
    freq = {"Hourly": "1h", "Daily": "1D", "Weekly": "1W", "Monthly": "1MS"}[agg]
    series = s.resample(freq).mean().dropna().reset_index()
    st.plotly_chart(fig_line(series, "ts", pollutant, f"{station_name} - {labels[pollutant]} ({agg.lower()} mean)",
                             yaxis=labels[pollutant]), width="stretch")
    if agg == "Hourly":
        st.caption("Observed hourly values only. Missing hours are gaps, not interpolated values.")
    obs = panel[pollutant].notna()
    total_h = len(panel)
    gaps = (~obs).astype(int)
    longest = max((len(g) for g in "".join(map(str, gaps.values)).split("0")), default=0)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Hours in range", f"{total_h:,}")
    g2.metric("Observed fraction", f"{obs.mean():.1%}")
    g3.metric("Longest gap (hours)", f"{longest:,}")
    g4.metric("Range mean", f"{panel[pollutant].mean():.1f}" if obs.any() else "n/a")
    daily = panel.set_index("ts")["aqi"].resample("1D").agg(["min", "max", "mean", "median", "std", "count"])
    daily.columns = ["Min", "Max", "Mean", "Median", "Std (variability)", "Observed hours"]
    daily = daily.dropna(subset=["Mean"]).round(1)
    with st.expander("Daily summary table (min, max, mean, median, variability)"):
        st.dataframe(daily.tail(31).iloc[::-1], width="stretch")

# ---- multi-station comparison -------------------------------------------------------
st.divider()
st.subheader("Compare stations")
defaults = [station_name]
for cand in ["Anand Vihar, Delhi - DPCC", "Pusa, Delhi - DPCC", "Worli, Mumbai - MPCB"]:
    if cand in stations_df["Station Name"].tolist() and cand != station_name and len(defaults) < 3:
        defaults.append(cand)
selected = st.multiselect("Select 2-4 stations to compare", stations_df["Station Name"].tolist(), default=defaults, max_selections=4)
if selected:
    ids = stations_df[stations_df["Station Name"].isin(selected)]["Station ID"].tolist()
    comp_rows = []
    comp_series = []
    for _, r in stations_df[stations_df["Station Name"].isin(selected)].iterrows():
        lat = state_df[state_df["station_id"] == r["Station ID"]]
        panel_i = D.station_panel(r["Station ID"], start=(snapshot - pd.Timedelta(days=30)).isoformat())
        latest = lat.iloc[0] if not lat.empty else None
        comp_rows.append({
            "Station": r["Station Name"], "City": r["City"], "State": r["State"],
            "Latest AQI": round(float(latest["latest_aqi"]), 1) if latest is not None and pd.notna(latest["latest_aqi"]) else None,
            "Category": latest["category"] if latest is not None else "n/a",
            "PM2.5 (ug/m3)": round(float(latest["pm25"]), 1) if latest is not None and pd.notna(latest.get("pm25")) else None,
            "PM10 (ug/m3)": round(float(latest["pm10"]), 1) if latest is not None and pd.notna(latest.get("pm10")) else None,
            "Freshness": D.freshness_of(latest["latest_ts"]) if latest is not None else "unavailable",
            "Coverage 30d": f"{latest['coverage_30d']:.0%}" if latest is not None and pd.notna(latest.get("coverage_30d")) else "n/a",
        })
        if not panel_i.empty:
            ss = panel_i.set_index("ts")["aqi"].resample("1D").mean().rename(r["Station Name"])
            comp_series.append(ss)
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")
    if comp_series:
        comp_df = pd.concat(comp_series, axis=1).reset_index()
        import plotly.express as px
        fig = px.line(comp_df, x="ts", y=[c for c in comp_df.columns if c != "ts"], title="Daily mean observed AQI - last 30 days of dataset",
                      labels={"value": "AQI (observed daily mean)", "variable": "Station", "ts": "Date"})
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    st.caption("Comparison shows observed values only. Freshness and coverage are shown so that stations with gaps are not over-interpreted.")
    st.plotly_chart(fig_station_map(state_df[state_df["station_id"].isin(ids)], label_col="station_name", height=380), width="stretch")

# ---- nearest station discovery --------------------------------------------------------
st.divider()
st.subheader("Nearest monitoring stations")
mode = st.radio("Find nearest stations to", ["A chosen point (latitude, longitude)", "The selected station"], horizontal=True)
if mode.startswith("A chosen") or pd.isna(st_row["latitude"]):
    lat_in, lon_in = st.columns(2)
    qlat = lat_in.number_input("Latitude", value=28.6139, min_value=6.0, max_value=38.0, format="%.4f")
    qlon = lon_in.number_input("Longitude", value=77.2090, min_value=68.0, max_value=98.0, format="%.4f")
else:
    qlat, qlon = float(st_row["latitude"]), float(st_row["longitude"])
near = nearest_stations(stations_df, qlat, qlon, k=5).to_pandas()
near = near[["Station Name", "City", "State", "latitude", "longitude", "distance_km"]]
if D.model_available("aqi"):
    try:
        fc = D.forecaster("aqi")
        f24 = []
        for _, r in near.iterrows():
            try:
                row, _ = D.feature_row(r["Station ID"])
                t = fc.forecast_trajectory(row).to_pandas()
                f24.append(round(float(t[t["horizon_h"] == 24]["predicted"].iloc[0]), 1))
            except Exception:  # noqa: BLE001
                f24.append(np.nan)
        near["Forecast +24 h AQI"] = f24
    except Exception:  # noqa: BLE001
        pass
st.dataframe(near, hide_index=True, width="stretch")
st.warning("The nearest monitoring station is not necessarily representative of the air you breathe at the chosen point. "
           "Monitoring stations are sparse and station-level data cannot establish street-level exposure.")
