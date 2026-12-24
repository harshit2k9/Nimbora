"""Nimbora - Safer-Time Planner page."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
from components.metrics import badge  # noqa: E402
from components.ui import get_selected_station, location_button, render_topbar, set_selected_station, show_geo_caption  # noqa: E402
from nimbora.utils.aqi import aqi_category  # noqa: E402

st.set_page_config(page_title="Safer-Time Planner | Nimbora", layout="wide", initial_sidebar_state="collapsed")
topbar_slot = st.empty()
st.title("🕒 Safer-Time Planner")
st.caption("Rank upcoming time windows by predicted AQI for a chosen station. This is a relative comparison among forecast "
           "windows, not a safety guarantee and not medical advice.")

stations_df = D.stations()
selected_row = get_selected_station(stations_df)
if not D.model_available("aqi"):
    render_topbar("planner", container=topbar_slot)
    st.error("No AQI forecast model is available. The planner withholds recommendations when forecasts are unavailable.")
    st.stop()

before_geo = selected_row
selected_row = location_button(stations_df, "planner", selected_row)
geo_changed = str(selected_row["Station ID"]) != str(before_geo["Station ID"])
c1, c2, c3 = st.columns(3)
options = sorted(stations_df["Station Name"].tolist())
sel_name = str(selected_row["Station Name"])
station_key = "planner_station"
if geo_changed or st.session_state.get(station_key) not in options:
    st.session_state[station_key] = sel_name if sel_name in options else options[0]
station_name = c1.selectbox("Station", options, key=station_key)
if station_name != sel_name:
    selected_row = set_selected_station(stations_df, station_name=station_name)
show_geo_caption(selected_row)
render_topbar("planner", container=topbar_slot)
window_h = c2.selectbox("Activity window duration", [1, 2, 3], index=1, format_func=lambda x: f"{x} hour(s)")
max_width = c3.slider("Maximum acceptable 90% interval width (AQI points)", 40, 300, int(D.CFG["safer_time"]["max_aqi_uncertainty_width"]), 10,
                      help="If the best window's predicted interval is wider than this, no recommendation is shown.")

sid = stations_df[stations_df["Station Name"] == station_name].iloc[0]["Station ID"]
try:
    row, origin_ts = D.feature_row(sid)
    fc = D.forecaster("aqi")
    traj = fc.forecast_trajectory(row).to_pandas()
except Exception as exc:  # noqa: BLE001
    st.error(f"Forecast unavailable for this station: {exc}")
    st.stop()

traj["ts"] = pd.to_datetime(traj["ts"])
origin_dt = pd.Timestamp(origin_ts)
hours = np.arange(0, 25)
h_known = np.concatenate([[0], traj["horizon_h"].to_numpy()])
pred_h = np.concatenate([[float(row.get("aqi_last_obs") or np.nan)], traj["predicted"].to_numpy()])
lo_h = np.concatenate([[np.nan], traj["lower"].to_numpy()])
hi_h = np.concatenate([[np.nan], traj["upper"].to_numpy()])
hourly = pd.DataFrame({
    "ts": [origin_dt + pd.Timedelta(hours=int(h)) for h in hours],
    "hour_ahead": hours,
    "pred": np.interp(hours, h_known, pred_h),
    "lo": np.interp(hours, h_known, np.nan_to_num(lo_h, nan=lo_h[1] if np.isfinite(lo_h).any() else pred_h[0])),
    "hi": np.interp(hours, h_known, np.nan_to_num(hi_h, nan=hi_h[1] if np.isfinite(hi_h).any() else pred_h[0])),
})
hourly.loc[hourly["hour_ahead"] == 0, ["lo", "hi"]] = np.nan

# ---- gate checks ---------------------------------------------------------------------
freshness = D.freshness_of(origin_dt)
stale_hours = (D.dataset_snapshot_time() - origin_dt).total_seconds() / 3600.0
coverage = float(np.isfinite(traj["predicted"]).sum()) / len(D.CFG["features"]["horizons"])
reasons = []
if stale_hours > D.CFG["safer_time"]["max_input_staleness_hours"]:
    reasons.append(f"input data is stale ({stale_hours:.1f} h older than the dataset clock; limit {D.CFG['safer_time']['max_input_staleness_hours']} h)")
if coverage < D.CFG["safer_time"]["min_horizon_coverage"]:
    reasons.append(f"forecast coverage is insufficient ({coverage:.0%})")
if not np.isfinite(hourly["lo"].iloc[1:]).all():
    reasons.append("prediction intervals are unavailable")

# ---- rank windows ----------------------------------------------------------------------
rows = []
for start_h in range(1, 24 - window_h + 2):
    win = hourly[(hourly["hour_ahead"] >= start_h) & (hourly["hour_ahead"] < start_h + window_h)]
    if len(win) < window_h:
        continue
    rows.append({
        "start": win["ts"].iloc[0], "end": win["ts"].iloc[-1] + pd.Timedelta(hours=1),
        "start_in_h": start_h,
        "predicted_aqi": float(win["pred"].mean()),
        "lower": float(win["lo"].mean()), "upper": float(win["hi"].mean()),
        "interval_width": float((win["hi"] - win["lo"]).mean()),
        "category": aqi_category(float(win["pred"].mean())),
    })
wins = pd.DataFrame(rows).sort_values("predicted_aqi").reset_index(drop=True)
best = wins.iloc[0]
if best["interval_width"] > max_width:
    reasons.append(f"uncertainty is too high for the best window (90% interval width {best['interval_width']:.0f} > limit {max_width})")

# ---- inputs card -----------------------------------------------------------------------
i1, i2, i3, i4 = st.columns(4)
i1.metric("Forecast origin (input data)", origin_dt.strftime("%d %b %Y %H:%M"))
i2.metric("Input freshness", freshness.capitalize())
i3.metric("Forecast coverage", f"{coverage:.0%} of horizons")
i4.metric("Planning window", f"next 24 h from origin")

if reasons:
    st.error("No recommendation is made for this station/time. Reason(s): " + "; ".join(reasons) + ".")
    st.info("The planner does not recommend a window when inputs are stale, forecast coverage is insufficient, or uncertainty is excessive.")
else:
    st.success(f"Recommended relative-low window: **{best['start']:%d %b %H:%M} - {best['end']:%H:%M} IST** "
               f"with predicted mean AQI **{best['predicted_aqi']:.0f}** ({best['category']}), "
               f"90% interval {best['lower']:.0f}-{best['upper']:.0f}.")
    day_mean = float(hourly["pred"].iloc[1:].mean())
    day_peak = float(hourly["pred"].iloc[1:].max())
    peak_ts = hourly.loc[hourly["pred"].iloc[1:].idxmax(), "ts"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Best window predicted AQI", f"{best['predicted_aqi']:.0f}", delta=f"{best['predicted_aqi'] - day_mean:+.0f} vs 24 h mean")
    k2.metric("Predicted 24 h mean", f"{day_mean:.0f}")
    k3.metric("Predicted 24 h peak", f"{day_peak:.0f} at {peak_ts:%H:%M}")
    st.caption(f"Comparing {len(wins)} possible {window_h}-hour windows. Windows are ranked only by the forecast trajectory "
               "from the latest valid origin; the day's peak and mean are computed over the next 24 hours.")

# ---- chart -----------------------------------------------------------------------------
hist = D.station_panel(sid, start=(origin_dt - pd.Timedelta(hours=48)).isoformat(), end=origin_ts)
fig = go.Figure()
if len(hist):
    fig.add_trace(go.Scatter(x=hist["ts"], y=hist["aqi"], mode="lines", name="Observed AQI (measured)", line=dict(color="#1f3b57")))
h = hourly.iloc[1:]
fig.add_trace(go.Scatter(x=h["ts"], y=h["hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=h["ts"], y=h["lo"], fill="tonexty", line=dict(width=0), name="90% prediction interval", fillcolor="rgba(42,111,151,0.18)", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=h["ts"], y=h["pred"], mode="lines+markers", name="Forecast (hourly, interpolated between horizons)",
                         line=dict(color="#e07a1f", dash="dash")))
if not reasons:
    fig.add_vrect(x0=best["start"], x1=best["end"], fillcolor="#2e8b57", opacity=0.20, line_width=0,
                  annotation_text="recommended window", annotation_position="top left")
fig.update_layout(height=430, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="Time (IST)", yaxis_title="AQI (CPCB scale, 0-500)",
                  legend=dict(orientation="h", y=-0.2))
add_category_lines(fig)
st.plotly_chart(fig, width="stretch")
st.caption("Forecast points are model predictions at 1, 3, 6, 12 and 24 hours ahead; intermediate hours are linear interpolations "
           "shown for ranking windows only. The shaded band is the 90% error range from 2025 validation errors.")

# ---- table -----------------------------------------------------------------------------
st.subheader("Ranked forecast windows")
tbl = wins.copy()
tbl.insert(0, "rank", range(1, len(tbl) + 1))
tbl["start"] = tbl["start"].dt.strftime("%d %b %H:%M")
tbl["end"] = tbl["end"].dt.strftime("%d %b %H:%M")
tbl["predicted_aqi"] = tbl["predicted_aqi"].round(1)
tbl["lower"] = tbl["lower"].round(1)
tbl["upper"] = tbl["upper"].round(1)
tbl["interval_width"] = tbl["interval_width"].round(1)
st.dataframe(tbl[["rank", "start", "end", "predicted_aqi", "lower", "upper", "interval_width", "category"]].head(12),
             hide_index=True, width="stretch")
st.download_button("⬇️ Download window ranking CSV", tbl.to_csv(index=False).encode("utf-8"),
                   file_name=f"nimbora_safer_time_{sid}.csv", mime="text/csv")

st.warning("**Relative comparison only.** These windows are ranked against other forecast windows for the same station and day. "
           "A lower predicted AQI is not a guarantee of safety. Follow local official health advisories, especially if you are "
           "sensitive to air pollution. Nimbora is not a medical device and gives no medical advice.")
