"""Nimbora - Spike Intelligence page."""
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
from components.charts import aqi_color, fig_station_map  # noqa: E402
from components.ui import get_selected_station, location_button, render_topbar, set_selected_station, show_geo_caption  # noqa: E402

st.set_page_config(page_title="Spike Intelligence | Nimbora", layout="wide", initial_sidebar_state="collapsed")
topbar_slot = st.empty()
st.title("📈 Spike Intelligence")
st.caption("Unusual pollution readings detected by Gaussian anomaly detection on causal pollution features. "
           "An anomaly is a statistical signal, not proof of an incident or of a specific emission source.")

stations_df = D.stations()
selected_row = get_selected_station(stations_df)
before_geo = selected_row
selected_row = location_button(stations_df, "spikes", selected_row)
geo_changed = str(selected_row["Station ID"]) != str(before_geo["Station ID"])
geo_caption_slot = st.empty()
ev = D.anomaly_events()
if ev.empty:
    with geo_caption_slot:
        show_geo_caption(selected_row)
    render_topbar("spikes", container=topbar_slot)
    st.warning("Anomaly outputs are not available. Run `python -m nimbora.cli anomaly` first.")
    st.stop()

ev["ts"] = pd.to_datetime(ev["ts"])
snapshot = D.dataset_snapshot_time()
min_d, max_d = ev["ts"].min().date(), ev["ts"].max().date()
sel_state, sel_city, sel_name = str(selected_row["State"]), str(selected_row["City"]), str(selected_row["Station Name"])
state_opts = ["All"] + sorted(ev["State"].dropna().unique().tolist())
if geo_changed:
    st.session_state["spike_state"] = sel_state if sel_state in state_opts else "All"
if st.session_state.get("spike_state") not in state_opts:
    st.session_state["spike_state"] = sel_state if sel_state in state_opts else "All"
with st.expander("Filters", expanded=True):
    f1, f2, f3, f4, f5 = st.columns([1.2, 1.2, 1.3, 1.2, 1.3])
    state = f1.selectbox("State", state_opts, key="spike_state")
    ev_s = ev if state == "All" else ev[ev["State"] == state]
    city_opts = ["All"] + sorted(ev_s["City"].dropna().unique().tolist())
    if geo_changed:
        st.session_state["spike_city"] = sel_city if sel_city in city_opts else "All"
    if st.session_state.get("spike_city") not in city_opts:
        st.session_state["spike_city"] = sel_city if sel_city in city_opts else "All"
    city = f2.selectbox("City", city_opts, key="spike_city")
    ev_c = ev_s if city == "All" else ev_s[ev_s["City"] == city]
    station_opts = ["All"] + sorted(ev_c["station_name"].dropna().unique().tolist())
    if geo_changed:
        st.session_state["spike_station"] = sel_name if sel_name in station_opts else "All"
    if st.session_state.get("spike_station") not in station_opts:
        st.session_state["spike_station"] = sel_name if sel_name in station_opts else "All"
    station = f3.selectbox("Station", station_opts, key="spike_station")
    sev = f4.multiselect("Severity", ["low", "moderate", "high"], default=["low", "moderate", "high"])
    dates = f5.date_input("Date range", value=(max(min_d, max_d - pd.Timedelta(days=90)) if isinstance(max_d - min_d, pd.Timedelta) else min_d, max_d),
                          min_value=min_d, max_value=max_d)

if station != "All" and station != sel_name:
    selected_row = set_selected_station(stations_df, station_name=station)
with geo_caption_slot:
    show_geo_caption(selected_row)
render_topbar("spikes", container=topbar_slot)
flt = ev_c
if station != "All":
    flt = flt[flt["station_name"] == station]
if len(sev):
    flt = flt[flt["severity"].isin(sev)]
if isinstance(dates, tuple) and len(dates) == 2:
    flt = flt[(flt["ts"] >= pd.Timestamp(dates[0])) & (flt["ts"] <= pd.Timestamp(dates[1]) + pd.Timedelta(hours=23, minutes=59))]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Flagged / notable readings", f"{len(flt):,}")
k2.metric("Stations affected", f"{flt['station_id'].nunique():,}")
k3.metric("High severity", f"{(flt['severity'] == 'high').sum():,}")
k4.metric("Inside sustained episodes", f"{flt['in_sustained_episode'].mean():.0%}" if len(flt) else "n/a",
          help="Sustained episode = at least 6 consecutive hours at AQI >= 201 (Poor or worse).")
k5.metric("Isolated unusual readings", f"{(~flt['in_sustained_episode']).sum():,}")

st.info("Event labels: **Sustained pollution episode** = reading falls inside a run of at least 6 consecutive hours at "
        "AQI >= 201 (Poor or worse). **Isolated unusual reading** = statistical anomaly outside such a run. "
        "Isolated anomalies can come from sensor faults, a single bad record or genuine short spikes.", icon="ℹ️")

# ---- map + timeline ---------------------------------------------------------------------
left, right = st.columns([1.45, 1])
with left:
    map_df = flt.groupby(["station_id", "station_name", "City", "State", "latitude", "longitude"], as_index=False).agg(
        events=("score", "size"), max_score=("score", "max"), mean_aqi=("aqi_filled", "mean"))
    st.markdown("**Stations with anomalous readings in the filtered period**")
    if len(map_df):
        fig = px.scatter_map(map_df.dropna(subset=["latitude", "longitude"]), lat="latitude", lon="longitude",
                             size="events", color="max_score", hover_name="station_name",
                             hover_data={"City": True, "State": True, "events": True, "max_score": ":.3f", "mean_aqi": ":.0f"},
                             color_continuous_scale="OrRd", zoom=3.3, height=430, center={"lat": 22.5, "lon": 79.5},
                             map_style="carto-positron")
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
with right:
    st.markdown("**Anomaly timeline (events per day)**")
    if len(flt):
        daily = flt.groupby([flt["ts"].dt.floor("D"), "severity"]).size().unstack(fill_value=0)
        daily = daily.reindex(columns=["low", "moderate", "high"], fill_value=0)
        fig2 = go.Figure()
        for c, col in [("low", "#8a6d00"), ("moderate", "#c45000"), ("high", "#b3261e")]:
            if c in daily.columns:
                fig2.add_trace(go.Bar(x=daily.index, y=daily[c], name=c, marker_color=col))
        fig2.update_layout(barmode="stack", height=430, margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title="Date (IST)", yaxis_title="Anomalous readings", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig2, width="stretch")

# ---- event table + inspect -----------------------------------------------------------------
st.divider()
st.subheader("Event table")
display_cols = ["ts", "station_name", "City", "State", "aqi_filled", "aqi_category", "aqi_diff_3", "score", "severity", "event_label"]
out = flt.sort_values("score", ascending=False)[display_cols].copy()
out["ts"] = out["ts"].dt.strftime("%Y-%m-%d %H:%M")
out["score"] = out["score"].round(4)
out["aqi_diff_3"] = out["aqi_diff_3"].round(1)
st.dataframe(out.head(400), hide_index=True, width="stretch")
st.caption(f"Showing top 400 of {len(flt):,} filtered anomalous readings. Download the full table below.")
csv_df = flt.sort_values("ts")[["station_id", "station_name", "City", "State"] + display_cols].copy()
csv_df["ts"] = csv_df["ts"].dt.strftime("%Y-%m-%d %H:%M")
st.download_button("⬇️ Download anomaly events CSV", csv_df.to_csv(index=False).encode("utf-8"),
                   file_name="nimbora_anomaly_events.csv", mime="text/csv")

st.divider()
st.subheader("Inspect an event against the station baseline")
if len(flt):
    top_events = flt.sort_values("score", ascending=False).head(50).reset_index(drop=True)
    idx = st.selectbox("Pick an event (ranked by anomaly score)", range(len(top_events)),
                       format_func=lambda i: f"{top_events.loc[i, 'ts']:%d %b %Y %H:%M} | {top_events.loc[i, 'station_name']} | AQI {top_events.loc[i, 'aqi_filled']:.0f} | score {top_events.loc[i, 'score']:.3f} | {top_events.loc[i, 'severity']}")
    e = top_events.loc[idx]
    e_ts = e["ts"]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Anomaly score", f"{e['score']:.3f}", help="Higher score = more unusual compared with the 2023-2024 baseline.")
    b2.metric("AQI at event", f"{e['aqi_filled']:.0f} ({e['aqi_category']})")
    b3.metric("3-hour AQI change", f"{e['aqi_diff_3']:+.0f}")
    b4.metric("Event label", e["event_label"])

    base_panel = D.station_panel(e["station_id"], start="2023-01-01 00:00:00", end="2024-12-31 23:59:59")
    base_vals = base_panel["aqi"].dropna()
    if len(base_vals):
        pct = float((base_vals <= e["aqi_filled"]).mean() * 100)
        st.markdown(f"Baseline period (2023-2024, n={len(base_vals):,} observed hours) for this station: "
                    f"mean **{base_vals.mean():.0f}**, median **{base_vals.median():.0f}**, 95th percentile **{base_vals.quantile(0.95):.0f}**. "
                    f"The event reading is at the **{pct:.1f}th percentile** of the baseline.")
    ctx = D.station_panel(e["station_id"], start=(e_ts - pd.Timedelta(hours=24)).isoformat(), end=(e_ts + pd.Timedelta(hours=24)).isoformat())
    if len(ctx):
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=ctx["ts"], y=ctx["aqi"], mode="lines+markers", name="Observed AQI",
                                  line=dict(color="#1f3b57"), marker=dict(size=4, color=[aqi_color(v) for v in ctx["aqi"]])))
        fig3.add_vline(x=e_ts, line_dash="dash", line_color="#b3261e", annotation_text="event", annotation_position="top")
        fig3.update_layout(height=340, title=f"{e['station_name']} - observed AQI around the event (+/- 24 h)",
                           margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Time (IST)", yaxis_title="Observed AQI")
        st.plotly_chart(fig3, width="stretch")
    st.caption("Why this matters: the anomaly score combines level, rate of change and recent variability. Review the surrounding "
               "measurements before calling it a pollution event; the data quality checks flag implausible values separately.")

# ---- historical counts ----------------------------------------------------------------------
st.divider()
st.subheader("Anomaly counts by station and year")
counts = ev.assign(year=ev["ts"].dt.year).groupby(["station_name", "State", "year"]).size().unstack(fill_value=0)
st.dataframe(counts.sort_values(counts.columns[-1], ascending=False).head(25), width="stretch")
st.caption("Anomaly model: Gaussian (normal-distribution) anomaly detection, fitted on 2023-2024 only with 2% flag rate, "
           "causal features (AQI level, 1 h and 3 h change, 24 h mean and variability, PM2.5/PM10 ratio, hour, month, data gap) "
           "normalised per station. Alerts are suppressed when input AQI is older than 3 hours.")
