"""Nimbora - Historical Analysis page."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
# Standalone deploy bundle keeps the nimbora package at the project root.
if str(APP_DIR.parent) not in sys.path:
    sys.path.append(str(APP_DIR.parent))

from components import data as D  # noqa: E402
from components.charts import add_category_lines  # noqa: E402
from components.ui import get_selected_station, location_button, render_topbar, set_selected_station, show_geo_caption  # noqa: E402

st.set_page_config(page_title="Historical Analysis | Nimbora", layout="wide", initial_sidebar_state="collapsed")
topbar_slot = st.empty()
st.title("📊 Historical Analysis")
st.caption("Observed time series, patterns and high-pollution episodes. All values are measurements, not predictions.")

stations_df = D.stations()
selected_row = get_selected_station(stations_df)
before_geo = selected_row
selected_row = location_button(stations_df, "history", selected_row)
geo_changed = str(selected_row["Station ID"]) != str(before_geo["Station ID"])
snapshot = D.dataset_snapshot_time()
min_date, max_date = pd.Timestamp("2023-01-01").date(), snapshot.date()

c1, c2, c3, c4, c5 = st.columns([2.2, 1, 1, 1, 1])
options = sorted(stations_df["Station Name"].tolist())
sel_name = str(selected_row["Station Name"])
station_key = "history_station"
if geo_changed or st.session_state.get(station_key) not in options:
    st.session_state[station_key] = sel_name if sel_name in options else options[0]
station_name = c1.selectbox("Station", options, key=station_key)
if station_name != sel_name:
    selected_row = set_selected_station(stations_df, station_name=station_name)
show_geo_caption(selected_row)
render_topbar("history", container=topbar_slot)
start_date = c2.date_input("Start", value=max(min_date, (snapshot - pd.Timedelta(days=365)).date()), min_value=min_date, max_value=max_date)
end_date = c3.date_input("End", value=max_date, min_value=min_date, max_value=max_date)
agg = c4.selectbox("Trend aggregation", ["Daily", "Weekly", "Monthly", "Hourly"], index=0)
pollutant = c5.selectbox("Pollutant", ["aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3"])
labels = {"aqi": "AQI (CPCB)", "pm25": "PM2.5 (ug/m3)", "pm10": "PM10 (ug/m3)", "no2": "NO2 (ug/m3)",
          "so2": "SO2 (ug/m3)", "co": "CO (mg/m3)", "o3": "O3 (ug/m3)", "nh3": "NH3 (ug/m3)"}

st_row = stations_df[stations_df["Station Name"] == station_name].iloc[0]
sid = st_row["Station ID"]
panel = D.station_panel(sid, start=f"{start_date} 00:00:00", end=f"{end_date} 23:59:59")
if panel.empty:
    st.warning("No observations in the selected range.")
    st.stop()

# ---- trend chart ----------------------------------------------------------------
st.subheader(f"Trend - {labels[pollutant]}")
freq = {"Hourly": "1h", "Daily": "1D", "Weekly": "1W", "Monthly": "1MS"}[agg]
series = panel.set_index("ts")[pollutant].resample(freq).mean().dropna().reset_index()
fig = px.line(series, x="ts", y=pollutant, labels={"ts": "Time (IST)", pollutant: labels[pollutant]})
fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
if pollutant == "aqi":
    add_category_lines(fig)
st.plotly_chart(fig, width="stretch")
st.caption(f"{agg} mean of observed hourly values. Gaps mean missing observations; no interpolation is applied across long gaps.")

t1, t2 = st.columns([1.4, 1])
with t1:
    st.subheader("Pollutant comparison (daily mean)")
    pol_cols = ["pm25", "pm10", "no2", "o3", "so2", "co", "nh3"]
    daily_pol = panel.set_index("ts")[pol_cols].resample("1D").mean().reset_index()
    sel_pol = st.multiselect("Pollutants to plot", pol_cols, default=["pm25", "pm10", "no2", "o3"])
    if sel_pol:
        melted = daily_pol.melt(id_vars="ts", value_vars=sel_pol, var_name="pollutant", value_name="concentration")
        figp = px.line(melted, x="ts", y="concentration", color="pollutant", labels={"ts": "Date", "concentration": "Concentration (source units)"})
        figp.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(figp, width="stretch")
        st.caption("Units differ by pollutant (PM/NO2/O3/SO2/NH3 in ug/m3, CO in mg/m3). Compare time patterns, not absolute heights, across units.")
with t2:
    st.subheader("Distribution")
    vals = panel[pollutant].dropna()
    if len(vals):
        hist = go.Figure(go.Histogram(x=vals, nbinsx=40, marker_color="#2a6f97"))
        hist.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10), xaxis_title=labels[pollutant], yaxis_title="Observed hours")
        st.plotly_chart(hist, width="stretch")
        st.caption(f"n = {len(vals):,} hours | mean {vals.mean():.1f} | median {vals.median():.1f} | p95 {vals.quantile(0.95):.1f} | max {vals.max():.1f}")

# ---- patterns ---------------------------------------------------------------------
st.divider()
p1, p2 = st.columns(2)
with p1:
    st.subheader("Hour-of-day pattern (AQI)")
    hourly = panel.dropna(subset=["aqi"]).groupby(panel["ts"].dt.hour)["aqi"].agg(["mean", "median", "count"]).reset_index()
    fh = px.bar(hourly, x="ts", y="mean", labels={"ts": "Hour of day (IST)", "mean": "Mean observed AQI"},
                title="Mean AQI by hour of day", color="mean", color_continuous_scale="OrRd")
    fh.update_layout(height=330, coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fh, width="stretch")
with p2:
    st.subheader("Day-of-week pattern (AQI)")
    dow = panel.dropna(subset=["aqi"]).groupby(panel["ts"].dt.dayofweek)["aqi"].agg(["mean", "median"]).reset_index()
    dow["day"] = dow["ts"].map({0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"})
    fd = px.bar(dow, x="day", y="mean", title="Mean observed AQI by weekday", labels={"mean": "Mean observed AQI", "day": ""},
                color="mean", color_continuous_scale="OrRd")
    fd.update_layout(height=330, coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fd, width="stretch")

st.subheader("Monthly summary")
monthly = panel.dropna(subset=["aqi"]).assign(year=panel["ts"].dt.year, month=panel["ts"].dt.month).groupby(["year", "month"]).agg(
    hours=("aqi", "size"), mean=("aqi", "mean"), median=("aqi", "median"), maximum=("aqi", "max"),
    poor_plus_share=("aqi", lambda s: float((s >= 201).mean()))).round(2).reset_index()
monthly["month_name"] = monthly["month"].map({i: m for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)})
st.dataframe(monthly[["year", "month_name", "hours", "mean", "median", "maximum", "poor_plus_share"]],
             hide_index=True, width="stretch")
st.caption("Monthly statistics use observed hours only; months with sparse coverage should be read with care.")

# ---- correlations -------------------------------------------------------------------
st.divider()
st.subheader("Pollutant correlation matrix (daily means)")
corr_cols = ["aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3"]
daily_all = panel.set_index("ts")[corr_cols].resample("1D").mean()
corr = daily_all.corr(min_periods=10)
if corr.notna().any().any():
    fc = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                   title="Pearson correlation of daily means (association only, not causation)")
    fc.update_layout(height=480, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fc, width="stretch")
    st.caption("Correlation describes co-movement. It does not show that one pollutant causes another.")

# ---- episodes & recurring windows ------------------------------------------------------
st.divider()
st.subheader("High-pollution episodes")
eps = D.episodes()
if not eps.empty:
    st_eps = eps[(eps["station_id"] == sid) & (eps["start"] <= pd.Timestamp(f"{end_date} 23:59:59")) & (eps["end"] >= pd.Timestamp(f"{start_date} 00:00:00"))]
    if len(st_eps):
        disp = st_eps[["start", "end", "duration_h", "peak_aqi", "mean_aqi"]].sort_values("start", ascending=False).copy()
        disp["start"] = pd.to_datetime(disp["start"]).dt.strftime("%Y-%m-%d %H:%M")
        disp["end"] = pd.to_datetime(disp["end"]).dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(disp.head(50), hide_index=True, width="stretch")
        st.caption(f"Sustained episode rule: at least 6 consecutive hours at AQI >= 201 (CPCB 'Poor' or worse). {len(st_eps)} episodes at this station in the selected range.")
    else:
        st.info("No sustained episode (>= 6 h at AQI >= 201) at this station in the selected range.")

st.subheader("Recurring high-pollution time windows (station)")
hp = D.high_pollution_windows(sid)
if not hp.empty:
    agg_hp = hp.groupby(["month", "hour"]).agg(poor_plus_share=("poor_plus_share", "mean"), mean_aqi=("mean_aqi", "mean"),
                                               n_obs=("n_obs", "sum")).round(3).reset_index()
    top_w = agg_hp.sort_values(["poor_plus_share", "mean_aqi"], ascending=False).head(12)
    top_w["month_name"] = top_w["month"].map({i: m for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)})
    top_w["window"] = top_w["month_name"] + " " + top_w["hour"].astype(str) + ":00-59"
    st.dataframe(top_w[["window", "poor_plus_share", "mean_aqi", "n_obs"]], hide_index=True, width="stretch")
    pivot = agg_hp.pivot(index="month", columns="hour", values="poor_plus_share")
    heat = px.imshow(pivot, color_continuous_scale="OrRd", aspect="auto", labels={"x": "Hour of day (IST)", "y": "Month", "color": "Share of hours at Poor+"},
                     title="Share of observed hours with AQI >= 201 by month and hour (2023-2026)")
    heat.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(heat, width="stretch")
    st.caption("Computed only where historical coverage exists; sparse cells should not be over-interpreted.")

# ---- download -------------------------------------------------------------------------
st.divider()
st.markdown("**Download filtered historical data**")
dl = panel[["station_id", "ts", "aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "at", "rh", "ws", "wd", "rf"]].copy()
dl.insert(1, "Station Name", st_row["Station Name"])
dl.insert(2, "State", st_row["State"])
dl.insert(3, "City", st_row["City"])
dl["ts"] = dl["ts"].dt.strftime("%Y-%m-%d %H:%M")
st.download_button("⬇️ Download station history CSV", dl.to_csv(index=False).encode("utf-8"),
                   file_name=f"nimbora_history_{sid}.csv", mime="text/csv")
st.caption(f"{len(dl):,} hourly rows. Column names documented in docs/data_dictionary.md. Values are observed CPCB measurements; empty cells are missing.")
