"""Shared public-UI helpers (location picker, styling)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

PUBLIC_CSS = """
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display: none !important;}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1200px;}
.nb-brand {font-size: 2.0rem; font-weight: 800; color: #0f172a; letter-spacing: -0.02em; margin: 0;}
.nb-brand span {color: #0f766e;}
.nb-tag {color: #475569; font-size: 0.98rem; margin-top: 0.15rem;}
.nb-hero {border-radius: 22px; padding: 26px 30px; color: #ffffff; margin: 14px 0 6px 0;
          background: linear-gradient(135deg, #0f172a 0%, #134e4a 58%, #0f766e 100%);
          box-shadow: 0 10px 30px rgba(15, 23, 42, 0.18);}
.nb-live {display: inline-flex; align-items: center; gap: 8px; font-size: 0.82rem; font-weight: 700;
          letter-spacing: 0.06em; text-transform: uppercase; color: #a7f3d0;}
.nb-live-dot {width: 9px; height: 9px; border-radius: 50%; background: #34d399; display: inline-block;
              box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.25);}
.nb-hero-main {display: flex; align-items: center; gap: 26px; margin-top: 12px; flex-wrap: wrap;}
.nb-aqi {font-size: 5.2rem; font-weight: 800; line-height: 1; letter-spacing: -0.03em;}
.nb-aqi-label {font-size: 0.8rem; color: #cbd5e1; letter-spacing: 0.04em; text-transform: uppercase;}
.nb-cat {display: inline-block; padding: 5px 16px; border-radius: 999px; font-weight: 700; font-size: 1.0rem;}
.nb-place {font-size: 1.05rem; font-weight: 600; color: #e2e8f0; margin-top: 8px;}
.nb-advice {color: #d1fae5; font-size: 1.0rem; margin-top: 4px; max-width: 680px;}
.nb-sub {color: #94a3b8; font-size: 0.85rem; margin-top: 14px;}
.nb-card {border: 1px solid #e2e8f0; border-radius: 16px; padding: 16px 18px; background: #ffffff;
          box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05); height: 100%;}
.nb-card h4 {margin: 0 0 6px 0; font-size: 0.95rem; color: #0f766e;}
.nb-card p {margin: 0; color: #334155; font-size: 0.92rem;}
.nb-foot {color: #64748b; font-size: 0.82rem; border-top: 1px solid #e2e8f0; padding-top: 14px; margin-top: 24px;}
a[data-testid="stPageLink-NavLink"] {font-weight: 600;}
</style>
"""


def location_picker(stations_df: pd.DataFrame) -> pd.Series:
    """City + monitoring-area picker shown in the main body (no sidebar)."""
    cities = sorted(stations_df["City"].dropna().unique().tolist())
    if "pub_city" not in st.session_state or st.session_state["pub_city"] not in cities:
        st.session_state["pub_city"] = "Delhi" if "Delhi" in cities else cities[0]
    c1, c2 = st.columns([1, 1.6])
    with c1:
        city = st.selectbox("City", cities, key="pub_city")
    cand = stations_df[stations_df["City"] == city].sort_values("Station Name")
    with_coords = cand.dropna(subset=["latitude", "longitude"])
    if len(with_coords):
        cand = with_coords
    names = cand["Station Name"].tolist()
    key = f"pub_station_{city}"
    if key not in st.session_state:
        prev = st.session_state.get("pub_station_name")
        if city == "Delhi" and "Anand Vihar, Delhi - DPCC" in names:
            st.session_state[key] = "Anand Vihar, Delhi - DPCC"
        elif prev in names:
            st.session_state[key] = prev
        else:
            st.session_state[key] = names[0]
    with c2:
        name = st.selectbox("Monitoring area / station", names, key=key)
    st.session_state["pub_station_name"] = name
    row = cand[cand["Station Name"] == name].iloc[0]
    st.session_state["global_station"] = name
    return row


def category_pill_style(category: str) -> tuple[str, str]:
    """Background and text colours for an AQI category pill."""
    bg = {
        "Good": "#16a34a", "Satisfactory": "#65a30d", "Moderate": "#eab308",
        "Poor": "#ea580c", "Very Poor": "#dc2626", "Severe": "#7f1d1d",
    }.get(category, "#64748b")
    fg = "#0f172a" if category in ("Good", "Satisfactory", "Moderate") else "#ffffff"
    return bg, fg
