"""Nimbora - public Plan My Day page (live hourly outlook)."""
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
from components import live as L  # noqa: E402
from components.charts import add_category_lines  # noqa: E402
from components.metrics import category_advice  # noqa: E402
from components.ui import PUBLIC_CSS, category_pill_style, location_picker  # noqa: E402
from nimbora.utils.aqi import aqi_category  # noqa: E402

st.set_page_config(page_title="Plan My Day | Nimbora", page_icon="🗓️", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(PUBLIC_CSS, unsafe_allow_html=True)

top1, top2 = st.columns([4.2, 1.3])
with top1:
    st.markdown("<p class='nb-brand'>🗓️ Plan <span>my day</span></p>"
                "<p class='nb-tag'>Pick a cleaner time for outdoor activity in the next 24 hours</p>",
                unsafe_allow_html=True)
with top2:
    st.write("")
    st.page_link("streamlit_app.py", label="Home", icon="🏠")

stations_df = D.stations()
station_row = location_picker(stations_df)
station_name = str(station_row["Station Name"])
city, state = str(station_row["City"]), str(station_row["State"])
lat, lon = station_row.get("latitude"), station_row.get("longitude")

a1, a2, a3 = st.columns([1.2, 1.2, 2.2])
duration = a1.selectbox("Outdoor activity duration", [1, 2, 3, 4], index=1,
                        format_func=lambda x: f"{x} hour" + ("s" if x > 1 else ""))
start_from = a2.selectbox("Start searching from", ["Now", "After 6 hours", "After 12 hours"], index=0)
buffer = {"Now": 0, "After 6 hours": 6, "After 12 hours": 12}[start_from]
if st.button("Refresh live forecast"):
    L.station_air_quality.clear()
    st.rerun()

if pd.isna(lat) or pd.isna(lon):
    st.warning("This monitoring area has no coordinates for a live forecast. Pick another area.")
    st.stop()
with st.spinner("Loading live hourly forecast ..."):
    live = L.station_air_quality(float(lat), float(lon))
if live is None:
    st.error("Live data is not reachable right now. Try again in a few minutes.")
    st.stop()

now_aqi, now_cat = live["aqi"], live["category"]
fc = live["forecast"].copy()
# The chart shows the full next 24 h; ranking can start later.
full_fc = fc.head(24)
fc = fc[fc["ts"] >= live["updated"] + pd.Timedelta(hours=buffer)].copy()
fc = fc.head(24) if len(fc) else fc

if len(fc) < max(1, duration):
    st.warning("Not enough forecast hours left for this start time. Choose another option.")
    st.stop()

rows = []
f = fc.dropna(subset=["aqi"]).reset_index(drop=True)
for i in range(0, len(f) - duration + 1):
    win = f.iloc[i:i + duration]
    m = float(win["aqi"].mean())
    rows.append({"start": win["ts"].iloc[0], "end": win["ts"].iloc[-1] + pd.Timedelta(hours=1),
                 "aqi": m, "category": aqi_category(m),
                 "peak": float(win["aqi"].max()), "duration_h": duration})
wins = pd.DataFrame(rows).sort_values("aqi").reset_index(drop=True)
if wins.empty:
    st.warning("No forecast window is available. Pick a shorter duration.")
    st.stop()
best = wins.iloc[0]
worst = wins.sort_values("aqi", ascending=False).iloc[0]

# ---- recommendation card ---------------------------------------------------------------
bg, fg = category_pill_style(best["category"])
st.markdown(f"""
<div class="nb-hero">
  <div class="nb-live"><span class="nb-live-dot"></span> Best time for {duration} hour{'s' if duration > 1 else ''} outdoors</div>
  <div class="nb-hero-main">
    <div>
      <div class="nb-aqi" style="font-size:3.4rem">{best['start']:%H:%M}–{best['end']:%H:%M}</div>
      <div class="nb-aqi-label">{best['start']:%A, %d %b} · IST</div>
    </div>
    <div>
      <span class="nb-cat" style="background:{bg};color:{fg}">{best['category']} · mean AQI {best['aqi']:.0f}</span>
      <div class="nb-place">{station_name} · {city}, {state}</div>
      <div class="nb-advice">{category_advice(best['category'])}</div>
    </div>
  </div>
  <div class="nb-sub">Live hourly forecast: CAMS via Open-Meteo · updated {live['updated']:%d %b %Y, %H:%M IST}</div>
</div>
""", unsafe_allow_html=True)
st.caption("This compares forecast hours for one monitoring area. It is general information, not medical advice. "
           "Follow local health advisories, especially if you have a heart or lung condition.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("AQI right now", f"{now_aqi:.0f}", help=f"{now_cat} at the selected monitoring area.")
k2.metric(f"Best {duration} h window", f"{best['aqi']:.0f}", delta=f"{best['start']:%H:%M}–{best['end']:%H:%M} IST",
          delta_color="off")
k3.metric("Highest forecast window", f"{worst['aqi']:.0f}",
          delta=f"{worst['start']:%H:%M}–{worst['end']:%H:%M} IST", delta_color="off")
k4.metric("Now vs best window", f"{now_aqi - best['aqi']:+.0f}", delta="AQI points lower", delta_color="off",
          help="Positive means the recommended window is cleaner than right now.")

# ---- chart -----------------------------------------------------------------------------
hist = live["history"][["ts", "aqi"]].rename(columns={"aqi": "value"}).dropna()
fig = go.Figure()
if len(hist):
    fig.add_trace(go.Scatter(x=hist["ts"], y=hist["value"], mode="lines", name="Last 24 h (live)",
                             line=dict(color="#0f172a", width=2)))
full_fc = full_fc.dropna(subset=["aqi"])
fig.add_trace(go.Scatter(x=full_fc["ts"], y=full_fc["aqi"], mode="lines+markers", name="Next 24 h forecast",
                         line=dict(color="#0f766e", width=2.4, dash="dash")))
fig.add_vrect(x0=best["start"], x1=best["end"], fillcolor="#16a34a", opacity=0.22, line_width=0,
              annotation_text="recommended", annotation_position="top left")
fig.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="Time (IST)",
                  yaxis_title="AQI (CPCB scale, 0-500)", legend=dict(orientation="h", y=-0.22))
add_category_lines(fig)
st.plotly_chart(fig, width="stretch")

# ---- ranking table ---------------------------------------------------------------------
st.subheader(f"All {len(wins)} possible {duration}-hour windows")
tbl = wins.copy()
tbl.insert(0, "rank", range(1, len(tbl) + 1))
tbl["start"] = tbl["start"].dt.strftime("%a %d %b, %H:%M")
tbl["end"] = tbl["end"].dt.strftime("%H:%M")
tbl["mean AQI"] = tbl["aqi"].round(0).astype(int)
tbl["peak AQI"] = tbl["peak"].round(0).astype(int)
st.dataframe(tbl[["rank", "start", "end", "mean AQI", "peak AQI", "category"]].head(12),
             hide_index=True, width="stretch")
st.caption("Windows are ranked by the mean forecast AQI over the window. Lower is cleaner. "
           "Forecast values come from the CAMS atmospheric model and can differ from local conditions.")
