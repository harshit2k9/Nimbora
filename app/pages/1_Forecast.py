"""Nimbora - Forecast page."""
from __future__ import annotations

import sys
from datetime import datetime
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
from components.charts import fig_forecast  # noqa: E402
from components.metrics import badge, category_advice, disclaimer  # noqa: E402
from components.ui import get_selected_station, location_button, render_topbar, set_selected_station, show_geo_caption  # noqa: E402
from nimbora.models.predict import xgb_feature_importance  # noqa: E402
from nimbora.utils.aqi import aqi_category  # noqa: E402

st.set_page_config(page_title="Forecast | Nimbora", layout="wide", initial_sidebar_state="collapsed")
topbar_slot = st.empty()
st.title("🔮 Forecast")
st.caption("Station-level forecasts from saved models. Predicted values are clearly separated from observed measurements.")

stations_df = D.stations()
selected_row = get_selected_station(stations_df)
before_geo = selected_row
selected_row = location_button(stations_df, "forecast", selected_row)
geo_changed = str(selected_row["Station ID"]) != str(before_geo["Station ID"])
ALL = "All stations"
state_opts = [ALL] + sorted(stations_df["State"].unique())
if "forecast_state_filter" not in st.session_state or st.session_state["forecast_state_filter"] not in state_opts:
    st.session_state["forecast_state_filter"] = ALL
if geo_changed:
    geo_state = str(selected_row["State"])
    st.session_state["forecast_state_filter"] = geo_state if geo_state in state_opts else ALL

c1, c2, c3, c4 = st.columns([2, 1, 1, 1.4])
state_filter = c1.selectbox("Filter by state", state_opts, key="forecast_state_filter")
cand = stations_df if state_filter == ALL else stations_df[stations_df["State"] == state_filter]
options = sorted(cand["Station Name"].tolist())
sel_name = str(selected_row["Station Name"])
station_key = "forecast_station"
if geo_changed or st.session_state.get(station_key) not in options:
    st.session_state[station_key] = sel_name if sel_name in options else options[0]
station_name = c2.selectbox("Station", options, key=station_key)
if station_name != sel_name:
    selected_row = set_selected_station(stations_df, station_name=station_name)
show_geo_caption(selected_row)
render_topbar("forecast", container=topbar_slot)
target = c3.selectbox("Target variable", ["AQI", "PM2.5 (ug/m3)"])
target_key = "aqi" if target == "AQI" else "pm25"
horizon = c4.selectbox("Forecast horizon (hours)", [1, 3, 6, 12, 24], index=2)

station_row = stations_df[stations_df["Station Name"] == station_name].iloc[0]
station_id = station_row["Station ID"]

if not D.model_available(target_key):
    st.error(f"No trained model is available for target '{target}'. Forecasts are withheld. "
             f"Run the training/PM2.5 pipeline to generate the model files.")
    st.stop()

# origin selection: latest valid origin, or choose a specific past hour
panel_tail = D.station_panel(station_id, start=(D.dataset_snapshot_time() - pd.Timedelta(days=7)).isoformat())
valid_origins = panel_tail.dropna(subset=["aqi"])["ts"].sort_values()
origin_mode = st.radio("Origin (input data timestamp)", ["Latest available observation", "Choose a timestamp"], horizontal=True)
origin_ts = None
if origin_mode == "Choose a timestamp" and len(valid_origins):
    origin_ts = st.select_slider("Origin timestamp (IST)", options=valid_origins.tolist(),
                                 value=valid_origins.iloc[-1]).strftime("%Y-%m-%d %H:%M:%S")

refresh = st.button("🔄 Refresh forecast from latest valid data (dataset-based/offline)")
if refresh:
    D.feature_row.clear()
    D.station_panel.clear()
    st.rerun()

try:
    with st.spinner("Building forecast from the latest valid inputs ..."):
        row, origin_ts_eff = D.feature_row(station_id, origin_ts)
        fc = D.forecaster(target_key)
        traj = fc.forecast_trajectory(row).to_pandas()
    traj["ts"] = pd.to_datetime(traj["ts"])
except Exception as exc:  # noqa: BLE001
    st.error(f"Forecast unavailable for {station_name}: {exc}")
    st.stop()

# history around origin (observed only)
origin_dt = pd.Timestamp(origin_ts_eff)
hist = D.station_panel(station_id, start=(origin_dt - pd.Timedelta(hours=96)).isoformat(), end=origin_ts_eff)
value_col = "aqi" if target_key == "aqi" else "pm25"
hist_plot = hist[["ts", value_col]].rename(columns={value_col: "value"}).dropna()

freshness = D.freshness_of(origin_dt)
latest_obs = hist.dropna(subset=[value_col]).iloc[-1] if hist[value_col].notna().any() else None
th = traj[traj["horizon_h"] == horizon].iloc[0]

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Latest observed {target}", f"{latest_obs[value_col]:.1f}" if latest_obs is not None else "No data",
          help=f"Observed at {latest_obs['ts'] if latest_obs is not None else 'n/a'}")
m2.metric(f"Predicted {target} (+{horizon} h)", f"{th['predicted']:.1f}")
m3.metric("90% error range", f"{th['lower']:.0f} - {th['upper']:.0f}",
          help="Prediction plus/minus the 90th percentile of absolute errors on the 2025 validation year.")
cat = aqi_category(th["predicted"]) if target_key == "aqi" else "n/a"
m4.metric("Predicted AQI category" if target_key == "aqi" else "Error band",
          cat if target_key == "aqi" else "90% validation errors")

st.markdown(f"**Input data timestamp:** {origin_ts_eff} IST &nbsp; | &nbsp; **Freshness:** {badge(freshness)} "
            f"&nbsp; | &nbsp; **Model:** XGBoost (temporal experiment, v1.0) &nbsp; | &nbsp; "
            f"**Model target:** {target} &nbsp; | &nbsp; **Data view:** observed (solid) vs predicted (dashed)",
            unsafe_allow_html=True)
if freshness != "current":
    st.warning(f"Input data freshness is '{freshness}' ({freshness} relative to the dataset clock). "
               "The forecast reflects the last valid observation; treat it with caution.")
if latest_obs is None:
    st.error("No recent observed history at this origin. The model still produced a forecast from older inputs; check the input data timestamp.")

st.plotly_chart(
    fig_forecast(hist_plot, traj, title=f"{station_name} - observed history and predicted trajectory",
                 yaxis_title=target, add_lines=(target_key == "aqi")),
    width="stretch",
)
st.caption("Trajectory points are model predictions at horizons 1, 3, 6, 12 and 24 h; lines between points are guide lines only. "
           f"Forecast generated {datetime.now():%d %b %Y %H:%M} (dataset-based/offline run) from inputs up to {origin_ts_eff}.")

# forecast table + export
st.markdown("**Forecast table**")
tt = traj.copy()
tt["ts"] = tt["ts"].dt.strftime("%Y-%m-%d %H:%M")
tt["predicted"] = tt["predicted"].round(1)
tt["lower"] = tt["lower"].round(1)
tt["upper"] = tt["upper"].round(1)
st.dataframe(tt, hide_index=True, width="stretch")
csv = traj.drop(columns=["target"]).copy()
csv.insert(0, "station_id", station_id)
csv.insert(1, "station_name", station_name)
csv.insert(2, "target", target_key)
csv.insert(3, "origin_ts", origin_ts_eff)
csv.insert(4, "model", "xgboost_temporal_v1.0")
csv.insert(5, "generated_utc", datetime.utcnow().isoformat())
st.download_button("⬇️ Download forecast CSV", data=csv.to_csv(index=False).encode("utf-8"),
                   file_name=f"nimbora_forecast_{station_id}_{target_key}.csv", mime="text/csv")

# pollutant context at origin
st.divider()
st.markdown("**Pollutant and weather context at the origin (observed)**")
ctx_cols = ["pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "at", "rh", "ws", "wd", "rf"]
labels = {"pm25": "PM2.5 (ug/m3)", "pm10": "PM10 (ug/m3)", "no2": "NO2 (ug/m3)", "so2": "SO2 (ug/m3)",
          "co": "CO (mg/m3)", "o3": "O3 (ug/m3)", "nh3": "NH3 (ug/m3)", "at": "Temperature (C)",
          "rh": "Humidity (%)", "ws": "Wind speed (m/s)", "wd": "Wind direction (deg)", "rf": "Rainfall (mm)"}
latest_row = hist.iloc[-1]
ctx = pd.DataFrame({"Variable": [labels[c] for c in ctx_cols],
                    "Value": [None if pd.isna(latest_row[c]) else round(float(latest_row[c]), 2) for c in ctx_cols]})
st.dataframe(ctx, hide_index=True, width="stretch")
st.caption("Missing weather or pollutant values are shown as empty cells. Weather context is shown for information and is not a causal attribution.")

# feature importance (built into XGBoost; no external explanation library)
if target_key == "aqi":
    st.divider()
    st.subheader("What the model relies on (XGBoost feature importance)")
    try:
        imp = xgb_feature_importance(fc, horizon).to_pandas().head(12)
        imp["gain share %"] = (imp["share"] * 100).round(1)
        st.bar_chart(imp.set_index("label")["gain share %"], horizontal=True, color="#0f766e")
        st.caption(f"Built-in XGBoost gain importance for the +{horizon} h model. It shows which inputs the "
                   "model uses most overall; it does not show physical causation.")
    except Exception as exc:  # noqa: BLE001
        st.info(f"Feature importance is unavailable for this model: {exc}")
else:
    st.info("PM2.5 forecasts use the same features and a 90% error band from 2025 validation errors.")

if target_key == "aqi":
    disclaimer(category_advice(cat) + " Forecasts are model estimates with an error band. They are not a health diagnosis or a guarantee. "
               "AQI standard: CPCB National AQI (India).")
