"""Nimbora - public home: live air quality and outlook for India."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
# Standalone deploy bundle keeps the nimbora package at the project root.
if str(APP_DIR.parent) not in sys.path:
    sys.path.append(str(APP_DIR.parent))

from components import data as D  # noqa: E402
from components import live as L  # noqa: E402
from components.charts import fig_live_aqi, fig_station_map  # noqa: E402
from components.metrics import category_advice  # noqa: E402
from components.ui import PUBLIC_CSS, category_pill_style, location_picker  # noqa: E402
from nimbora.utils.aqi import CATEGORY_BREAKPOINTS, CATEGORY_COLORS, CATEGORY_NAMES  # noqa: E402

st.set_page_config(page_title="Nimbora | Live India Air Quality", page_icon="🌤️", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(PUBLIC_CSS, unsafe_allow_html=True)

# ---- header -------------------------------------------------------------------------
h1, h2 = st.columns([4.2, 1.3])
with h1:
    st.markdown("<p class='nb-brand'>🌤️ Nimb<span>ora</span></p>"
                "<p class='nb-tag'>Live air quality and 24-hour outlook for India</p>", unsafe_allow_html=True)
with h2:
    st.write("")
    st.page_link("pages/0_Plan_My_Day.py", label="Plan my day", icon="🗓️")

stations_df = D.stations()
station_row = location_picker(stations_df)
station_name = str(station_row["Station Name"])
city, state = str(station_row["City"]), str(station_row["State"])
lat, lon = station_row.get("latitude"), station_row.get("longitude")

# ---- live data ----------------------------------------------------------------------
live = None
if pd.notna(lat) and pd.notna(lon):
    with st.spinner("Loading live air quality ..."):
        live = L.station_air_quality(float(lat), float(lon))

if live is not None:
    aqi = live["aqi"]
    cat = live["category"]
    bg, fg = category_pill_style(cat)
    updated = live["updated"].strftime("%d %b %Y, %H:%M IST")
    st.markdown(f"""
<div class="nb-hero">
  <div class="nb-live"><span class="nb-live-dot"></span> Live air quality &nbsp;·&nbsp; updated {updated}</div>
  <div class="nb-hero-main">
    <div>
      <div class="nb-aqi">{aqi:.0f}</div>
      <div class="nb-aqi-label">CPCB AQI</div>
    </div>
    <div>
      <span class="nb-cat" style="background:{bg};color:{fg}">{cat}</span>
      <div class="nb-place">{station_name} · {city}, {state}</div>
      <div class="nb-advice">{category_advice(cat)}</div>
    </div>
  </div>
  <div class="nb-sub">Modelled live data at the station location · CAMS atmospheric model via Open-Meteo</div>
</div>
""", unsafe_allow_html=True)

    # pollutant cards
    labels = [("pm25", "PM2.5", "µg/m³"), ("pm10", "PM10", "µg/m³"), ("no2", "NO₂", "µg/m³"),
              ("o3", "O₃", "µg/m³"), ("co", "CO", "mg/m³"), ("so2", "SO₂", "µg/m³")]
    cols = st.columns(len(labels))
    for col, (key, label, unit) in zip(cols, labels):
        v = live["now"].get(key)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            txt = "–"
        elif key == "co":
            txt = f"{v / 1000.0:.2f} {unit}"
        else:
            txt = f"{v:.1f} {unit}"
        col.metric(label, txt)
    st.caption(f"Key pollutant concentrations at the monitoring area. Prominent pollutant for the index: "
               f"**{L.POLLUTANT_LABELS.get(live.get('prominent') or '', live.get('prominent') or 'n/a')}**.")

    # ---- 24 h outlook ---------------------------------------------------------------
    st.subheader("Next 24 hours")
    fc = live["forecast"]
    bw = L.best_window(fc, 2)
    if len(fc):
        mean_fc = float(fc["aqi"].mean())
        peak_idx = fc["aqi"].idxmax()
        peak_val = float(fc.loc[peak_idx, "aqi"])
        peak_ts = pd.Timestamp(fc.loc[peak_idx, "ts"])
        diff = mean_fc - aqi
        trend = "rising" if diff > 10 else ("falling" if diff < -10 else "steady")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("24-hour average", f"{mean_fc:.0f}", help="Mean of the hourly forecast AQI for the next 24 hours.")
        c2.metric("Expected peak", f"{peak_val:.0f}", help=f"Highest hourly forecast at {peak_ts:%d %b %H:%M} IST.",
                  delta=f"{peak_ts:%H:%M} IST", delta_color="off")
        if bw:
            best = bw["best"]
            c3.metric("Cleanest 2-hour window", f"{best['aqi']:.0f}",
                      help=f"{best['start']:%d %b %H:%M} to {best['end']:%H:%M} IST ({best['category']}).",
                      delta=f"{best['start']:%H:%M}–{best['end']:%H:%M}", delta_color="off")
        c4.metric("Trend vs now", trend.capitalize(), delta=f"{diff:+.0f} AQI vs now",
                  delta_color="inverse" if diff > 0 else "normal")

    hist_plot, fc_plot = L.live_chart_frame(live)
    st.plotly_chart(fig_live_aqi(hist_plot, fc_plot, title=f"{station_name}: live AQI"), width="stretch")
    if bw:
        b, w = bw["best"], bw["worst"]
        st.markdown(
            f"**Cleanest time:** {b['start']:%a %d %b, %H:%M}–{b['end']:%H:%M} IST "
            f"(mean AQI **{b['aqi']:.0f}**, {b['category']}). **Most polluted time:** "
            f"{w['start']:%a %d %b, %H:%M}–{w['end']:%H:%M} IST (mean AQI **{w['aqi']:.0f}**, {w['category']})."
        )
    st.caption(L.SOURCE_NOTE)
else:
    # ---- offline fallback: latest CPCB snapshot --------------------------------------
    state_df = D.latest_state()
    snapshot = D.dataset_snapshot_time()
    obs = state_df[state_df["station_id"] == station_row["Station ID"]]
    st.warning("Live data is not reachable right now. Showing the latest saved CPCB reading instead.")
    if not obs.empty:
        r = obs.iloc[0]
        cat = str(r["category"])
        bg, fg = category_pill_style(cat)
        st.markdown(f"""
<div class="nb-hero">
  <div class="nb-live"><span class="nb-live-dot" style="background:#fbbf24"></span> Saved CPCB observation &nbsp;·&nbsp; {pd.Timestamp(r['latest_ts']):%d %b %Y, %H:%M IST}</div>
  <div class="nb-hero-main">
    <div><div class="nb-aqi">{float(r['latest_aqi']):.0f}</div><div class="nb-aqi-label">CPCB AQI (observed)</div></div>
    <div>
      <span class="nb-cat" style="background:{bg};color:{fg}">{cat}</span>
      <div class="nb-place">{station_name} · {city}, {state}</div>
      <div class="nb-advice">{category_advice(cat)}</div>
    </div>
  </div>
  <div class="nb-sub">Dataset snapshot clock: {snapshot:%d %b %Y, %H:%M IST}</div>
</div>
""", unsafe_allow_html=True)
    st.plotly_chart(fig_station_map(state_df[state_df["City"] == city]), width="stretch")

# ---- live national map ---------------------------------------------------------------
st.divider()
st.subheader("Air quality across major cities")
cities = L.major_cities_live()
if not cities.empty and cities["aqi"].notna().any():
    left, right = st.columns([1.45, 1])
    with left:
        cmap = cities.dropna(subset=["latitude", "longitude", "aqi"]).copy()
        cmap["marker_size"] = 18
        fig = px.scatter_map(
            cmap, lat="latitude", lon="longitude", color="aqi", size="marker_size", size_max=18,
            hover_name="City", hover_data={"aqi": ":.0f", "category": True, "prominent": True,
                                           "latitude": False, "longitude": False, "marker_size": False},
            zoom=3.3, height=440, center={"lat": 22.5, "lon": 79.5},
            color_continuous_scale=[
                (0.0, CATEGORY_COLORS["Good"]), (0.10, CATEGORY_COLORS["Good"]),
                (0.20, CATEGORY_COLORS["Satisfactory"]), (0.40, CATEGORY_COLORS["Moderate"]),
                (0.60, CATEGORY_COLORS["Poor"]), (0.80, CATEGORY_COLORS["Very Poor"]),
                (1.0, CATEGORY_COLORS["Severe"]),
            ], range_color=[0, 500], map_style="carto-positron",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), coloraxis_colorbar=dict(title="Live AQI"))
        st.plotly_chart(fig, width="stretch")
    with right:
        cc = cities.sort_values("aqi", ascending=False).copy()
        cc["AQI"] = cc["aqi"].round().astype("Int64")
        st.markdown("**Most polluted right now**")
        st.dataframe(cc.head(7)[["City", "AQI", "category"]], hide_index=True, width="stretch")
        st.markdown("**Cleanest right now**")
        st.dataframe(cc.dropna(subset=["aqi"]).sort_values("aqi").head(6)[["City", "AQI", "category"]],
                     hide_index=True, width="stretch")
    upd = str(cities["updated"].dropna().iloc[0]) if cities["updated"].notna().any() else ""
    st.caption(f"Live modelled AQI for {len(cities)} major cities"
               + (f" · updated {upd} IST" if upd else "") + ". " + L.SOURCE_NOTE)
else:
    st.info("The live city map is not reachable right now. Open the developer tools below for the saved CPCB station map.")

# ---- plan my day callout -------------------------------------------------------------
st.divider()
p1, p2 = st.columns([3, 1.2])
with p1:
    st.subheader("Planning outdoor activity?")
    st.write("Find the cleanest hours for a walk, run, school break or commute in the next 24 hours.")
with p2:
    st.write("")
    st.page_link("pages/0_Plan_My_Day.py", label="Plan my day →", icon="🗓️")

# ---- AQI guide -----------------------------------------------------------------------
with st.expander("What do the AQI colours mean?"):
    guide = pd.DataFrame({
        "Category": CATEGORY_NAMES,
        "AQI range": [f"{lo}–{hi - 1}" for lo, hi in zip(CATEGORY_BREAKPOINTS[:-1], CATEGORY_BREAKPOINTS[1:])],
        "What it means": [category_advice(c) for c in CATEGORY_NAMES],
    })
    st.dataframe(guide, hide_index=True, width="stretch")
    st.caption("Categories follow the CPCB National Air Quality Index (India, 0–500 scale).")

# ---- developer tools (small, opt-in) ---------------------------------------------------
with st.expander("For developers & researchers"):
    st.markdown(
        "Nimbora also contains a research pipeline built with algorithms from the "
        "**Coursera Machine Learning Specialization**: Linear Regression, Random Forest and XGBoost "
        "for AQI / PM2.5 forecasting (one model per horizon: 1, 3, 6, 12, 24 h), and Gaussian "
        "(normal-distribution) anomaly detection for unusual pollution readings. "
        "The models are trained on 350 CPCB stations (2023–2024), validated on 2025 and tested on 2026. "
        "The technical pages below use the saved CPCB dataset snapshot (latest reading 30 Nov 2026)."
    )
    d1, d2, d3 = st.columns(3)
    with d1:
        st.page_link("pages/6_Model_Performance.py", label="Model performance & metrics", icon="🎯")
        st.page_link("pages/1_Forecast.py", label="Forecast lab (XGBoost)", icon="🔮")
        st.page_link("pages/3_Spike_Intelligence.py", label="Spike intelligence", icon="📈")
    with d2:
        st.page_link("pages/2_Station_Explorer.py", label="Station explorer", icon="🗺️")
        st.page_link("pages/4_Historical_Analysis.py", label="Historical analysis", icon="📊")
        st.page_link("pages/5_Safer_Time_Planner.py", label="Time planner (research model)", icon="🕒")
    with d3:
        st.page_link("pages/7_About_and_Data_Sources.py", label="About, data & methods", icon="ℹ️")
    m = D.metrics_csv("temporal_metrics")
    h6 = m[(m["split"] == "test") & (m["horizon"] == 6) & (m["model"] == "xgboost")]
    p6 = m[(m["split"] == "test") & (m["horizon"] == 6) & (m["model"] == "persistence")]
    if len(h6) and len(p6):
        st.caption(f"Headline test result (+6 h, 2026): XGBoost MAE {h6['mae'].iloc[0]:.2f} AQI points vs "
                   f"persistence {p6['mae'].iloc[0]:.2f}. Research pages are optional and not needed for everyday use.")

st.markdown(
    "<div class='nb-foot'>Nimbora is a research and demonstration project by Harshit Kumar. "
    "Live values are modelled estimates, not official CPCB monitor readings. Forecasts and advice are "
    "general information, not medical advice. Follow local official health advisories. "
    "Live data: Open-Meteo (CAMS). Research data: CPCB via Vonter/india-cpcb-aqi (ODbL 1.0); "
    "station coordinates: xKDR Forum (CC-BY 4.0).</div>",
    unsafe_allow_html=True,
)
