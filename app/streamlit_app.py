"""Nimbora - Overview (landing page)."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
# Standalone deploy bundle keeps the nimbora package at the project root.
if str(APP_DIR.parent) not in sys.path:
    sys.path.append(str(APP_DIR.parent))

from components import data as D  # noqa: E402
from components.charts import fig_forecast, fig_station_map  # noqa: E402
from components.metrics import badge, category_advice, disclaimer  # noqa: E402
from nimbora.utils.aqi import aqi_category  # noqa: E402

st.set_page_config(page_title="Nimbora | Air Quality Intelligence", page_icon="🌤️", layout="wide")

st.sidebar.title("Nimbora")
st.sidebar.caption("Intelligent Atmospheric Forecasting")
st.sidebar.markdown("**Global controls**")

stations_df = D.stations()
state_df = D.latest_state()
snapshot = D.dataset_snapshot_time()

cities = sorted(stations_df["City"].dropna().unique().tolist())
default_city_idx = cities.index("Delhi") if "Delhi" in cities else 0
city = st.sidebar.selectbox("City filter", ["All cities"] + cities, index=0, key="global_city")
city_stations = stations_df if city == "All cities" else stations_df[stations_df["City"] == city]
station_names = sorted(city_stations["Station Name"].tolist())
st.sidebar.selectbox("Focus station", station_names, key="global_station")
st.sidebar.selectbox("Forecast horizon (hours)", [1, 3, 6, 12, 24], index=2, key="global_horizon")
st.sidebar.caption(f"Dataset snapshot clock: {snapshot:%d %b %Y %H:%M} IST (offline dataset, no live API).")
st.sidebar.caption("Scope: India, CPCB monitoring stations. Station-level data does not describe street-level exposure.")

# ---------------------------------------------------------------------------------
st.title("🌤️ Nimbora - India Air Quality Intelligence")
st.caption("Forecasts from trained models on CPCB observations (Jan 2023 - Nov 2026). "
           "Observed values and model predictions are always labelled separately.")

if not D.model_available("aqi"):
    st.error("Forecast models are not available. Run `python -m nimbora.cli all` to build them. "
             "Observed-data pages still work.")
else:
    st.success(f"AQI forecast models loaded (temporal experiment, trained on 2023-2024, validated on 2025). "
               f"Latest AQI observations in dataset: {snapshot:%d %b %Y %H:%M} IST.", icon="✅")

stale_share = (state_df["latest_ts"] < snapshot - pd.Timedelta(hours=D.CFG["freshness"]["delayed_hours"])).mean()
if stale_share > 0.2:
    st.warning(f"{stale_share:.0%} of stations have stale latest readings relative to the newest observation in the dataset.")

st.subheader("National overview")
c1, c2, c3, c4, c5 = st.columns(5)
mean_aqi = state_df["latest_aqi"].mean()
state_means = state_df.groupby("State")["latest_aqi"].mean()
poor_share = (state_df["latest_aqi"] >= 201).mean()
c1.metric("Monitoring stations", f"{state_df['station_id'].nunique()}")
c2.metric("States / UTs", f"{state_df['State'].nunique()}")
c3.metric("Cities", f"{state_df['City'].nunique()}")
c4.metric("Mean latest AQI (station mean)", f"{mean_aqi:.0f}", help="Simple mean of each station's latest observed AQI. Not population-weighted.")
c5.metric("Stations at Poor or worse", f"{poor_share:.0%}", help="Share of stations whose latest observed AQI is 201 or higher (CPCB scale).")
st.caption(f"Latest observation across stations: {state_df['latest_ts'].min():%d %b %Y %H:%M} to {state_df['latest_ts'].max():%d %b %Y %H:%M} IST. "
           f"City-level view (mean of station latest AQI) for **{city}**: {state_df[state_df['City']==city]['latest_aqi'].mean():.0f}" if city != "All cities" else
           "Aggregation method: simple mean of station-level latest observed AQI. City-level summary is a mean of stations, not a population exposure estimate.")

# ---- map + latest conditions ------------------------------------------------------
left, right = st.columns([1.55, 1])
with left:
    st.markdown("**Station map - latest observed AQI**")
    show = state_df if city == "All cities" else state_df[state_df["City"] == city]
    st.plotly_chart(fig_station_map(show), width="stretch")
    st.caption("Marker colour and label icon show the CPCB AQI category of the latest observed value. "
               "Grey markers have no coordinates available (15 stations).")
with right:
    st.markdown("**Latest readings (selected stations)**")
    top = show.sort_values("latest_aqi", ascending=False).head(12)[
        ["station_name", "City", "State", "latest_aqi", "category", "latest_ts"]
    ].copy()
    top["latest_ts"] = pd.to_datetime(top["latest_ts"]).dt.strftime("%d %b %H:%M")
    st.dataframe(top, hide_index=True, height=300, width="stretch")
    st.markdown("**Lowest latest AQI**")
    low = show.dropna(subset=["latest_aqi"]).sort_values("latest_aqi").head(5)[["station_name", "City", "latest_aqi", "category"]]
    st.dataframe(low, hide_index=True, width="stretch")

# ---- forecast summary for the focus station ---------------------------------------
st.divider()
focus_name = st.session_state.get("global_station")
focus_row = stations_df[stations_df["Station Name"] == focus_name]
if focus_row.empty:
    st.stop()
focus_id = focus_row.iloc[0]["Station ID"]
focus_state = state_df[state_df["station_id"] == focus_id]

st.subheader(f"Short-term outlook - {focus_name}")
if focus_state.empty:
    st.warning("No latest observation available for this station.")
elif not D.model_available("aqi"):
    st.info("Forecast unavailable: model files are missing.")
else:
    try:
        row, origin_ts = D.feature_row(focus_id)
        fc = D.forecaster("aqi")
        traj = fc.forecast_trajectory(row).to_pandas()
        traj["ts"] = pd.to_datetime(traj["ts"])
        latest = focus_state.iloc[0]
        f1, f2, f3, f4 = st.columns([1, 1, 1, 2.2])
        f1.metric("Latest observed AQI", f"{latest['latest_aqi']:.0f}", help=f"Observed at {latest['latest_ts']}")
        st.caption(f"Observed: {latest['latest_aqi']:.0f} ({latest['category']}) at {pd.Timestamp(latest['latest_ts']):%d %b %Y %H:%M} IST")
        h = int(st.session_state.get("global_horizon", 6))
        th = traj[traj["horizon_h"] == h].iloc[0]
        trend = "rising" if th["predicted"] > latest["latest_aqi"] + 5 else ("falling" if th["predicted"] < latest["latest_aqi"] - 5 else "stable")
        f2.metric(f"Forecast +{h} h", f"{th['predicted']:.0f}", delta=f"{th['predicted'] - latest['latest_aqi']:+.0f} vs latest")
        f3.metric("Predicted category", f"{th['category']}", help="CPCB National AQI category for the predicted value.")
        f4.markdown(f"**Trend direction:** {trend}<br>**90% interval:** {th['lower']:.0f} to {th['upper']:.0f}<br>"
                    f"**Input data timestamp:** {origin_ts}", unsafe_allow_html=True)
        origin_idx = focus_state["latest_ts"].iloc[0]
        hist = D.station_panel(focus_id, start=(pd.Timestamp(origin_ts) - pd.Timedelta(hours=72)).isoformat())
        hist_plot = hist[["ts", "aqi"]].rename(columns={"aqi": "value"}).dropna()
        st.plotly_chart(fig_forecast(hist_plot, traj, title=f"{focus_name}: last 72 h observed + next 24 h forecast"),
                        width="stretch")
        st.caption(f"Forecast generation: {datetime.now():%d %b %Y %H:%M} (dataset-based/offline run); model: XGBoost (temporal experiment). "
                   f"Prediction boundary at the dashed line. Interval = 90% conformalized quantile regression band.")
        disclaimer(category_advice(th["category"]) + " This is a model forecast, not a health guarantee or diagnosis.")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Forecast not available for this station/time: {exc}")

# ---- spike summary ----------------------------------------------------------------
st.divider()
st.subheader("Pollution spike intelligence - recent activity")
ev = D.anomaly_events()
if ev.empty:
    st.info("Anomaly outputs are not available yet. Run the anomaly stage of the pipeline.")
else:
    ev_ts = pd.to_datetime(ev["ts"])
    recent_cut = snapshot - pd.Timedelta(days=7)
    rec = ev[ev_ts >= recent_cut]
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Anomalous readings (all stored, 2023-2026)", f"{len(ev):,}")
    e2.metric("Anomalous readings (last 7 days of dataset)", f"{len(rec):,}")
    e3.metric("Moderate + high severity (last 7 days)", f"{(rec['severity'].isin(['moderate','high'])).sum():,}")
    eps = D.episodes()
    e4.metric("Sustained pollution episodes (>=6 h at Poor+)", f"{len(eps):,}" if not eps.empty else "0")
    tab = rec.sort_values("score", ascending=False).head(12)[
        ["ts", "station_name", "City", "State", "aqi_filled", "aqi_category", "aqi_diff_3", "score", "severity", "event_label"]
    ].copy()
    if len(tab):
        tab["ts"] = pd.to_datetime(tab["ts"]).dt.strftime("%d %b %Y %H:%M")
        tab["score"] = tab["score"].round(3)
        st.dataframe(tab, hide_index=True, width="stretch")
    st.caption("An anomaly score measures how unusual a reading is compared with learned historical behaviour. "
               "It is a statistical signal, not proof of a pollution incident or of a specific emission source.")

# ---- data quality -------------------------------------------------------------------
st.divider()
st.subheader("Data freshness and coverage")
dq = D.data_quality()
if dq:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("AQI rows (raw hourly)", f"{dq['aqi_hourly']['rows']:,}")
    q2.metric("Duplicate AQI station-hours", f"{dq['aqi_hourly']['duplicate_station_timestamp_rows']:,}")
    q3.metric("Stations missing coordinates", f"{dq['stations']['missing_coordinates']}")
    q4.metric("Out-of-range AQI values", f"{dq['aqi_hourly']['out_of_range']}")
st.caption("Freshness rule: current <= 3 h, delayed <= 12 h, stale > 12 h relative to the dataset clock. "
           "This app runs on an offline dataset snapshot (latest AQI 30 Nov 2026, CPCB).")
