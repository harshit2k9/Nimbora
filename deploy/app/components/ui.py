"""Shared public-UI helpers (location picker, styling)."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PUBLIC_CSS = """
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display: none !important;}
[data-testid="stHeader"], header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"] {display: none !important; height: 0 !important;}
.block-container {padding-top: 0.9rem; padding-bottom: 3rem; max-width: 1200px;}
[data-testid="stMain"] .block-container {padding-top: 0.9rem !important;}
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
.nb-topbar {display: flex; align-items: center; gap: 10px; padding: 9px 12px 9px 16px; margin: 0 0 16px 0;
            border-radius: 16px; background: linear-gradient(90deg, #0f172a 0%, #134e4a 100%);
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.16); position: relative; z-index: 100000;
            overflow-x: auto; scrollbar-width: thin;}
div[data-testid="stElementContainer"]:has(.nb-topbar) {position: sticky; top: 0; z-index: 100000;
            background: #ffffff; padding-top: 6px; padding-bottom: 4px;}
.nb-topbar-brand {font-size: 1.15rem; font-weight: 800; color: #ffffff !important; letter-spacing: -0.01em;
                  white-space: nowrap; margin-right: 4px; text-decoration: none !important;}
.nb-topbar-brand span {color: #5eead4;}
.nb-topbar-links {display: flex; align-items: center; gap: 4px; margin-left: auto;}
.nb-topbar-link {display: inline-block; padding: 7px 11px; border-radius: 999px; font-size: 0.84rem;
                 font-weight: 600; color: #dbeafe !important; white-space: nowrap; text-decoration: none !important;
                 transition: background 0.15s ease, color 0.15s ease;}
.nb-topbar-link:hover {background: rgba(255, 255, 255, 0.13); color: #ffffff !important;}
.nb-topbar-link.active {background: #0f766e; color: #ffffff !important;
                        box-shadow: inset 0 0 0 1px rgba(94, 234, 212, 0.35);}
@media (max-width: 900px) {
  .nb-topbar {flex-wrap: wrap; row-gap: 6px; border-radius: 12px; padding: 8px 10px; overflow-x: visible;}
  .nb-topbar-links {width: 100%; margin-left: 0; flex-wrap: wrap; gap: 4px;}
  .nb-topbar-link {font-size: 0.8rem; padding: 6px 9px;}
}
</style>
"""

# All user-facing pages. The top bar gives every visitor direct access to every feature.
NAV_ITEMS = [
    ("home", "Home", "/", "Live air quality home"),
    ("plan", "Plan my day", "/Plan_My_Day", "Find cleaner hours for outdoor activity"),
    ("forecast", "Forecast", "/Forecast", "Station-level AQI and PM2.5 forecasts"),
    ("stations", "Stations", "/Station_Explorer", "Search and compare monitoring stations"),
    ("spikes", "Spikes", "/Spike_Intelligence", "Unusual pollution readings and episodes"),
    ("history", "History", "/Historical_Analysis", "Observed air-quality history"),
    ("planner", "Planner", "/Safer_Time_Planner", "Rank upcoming time windows by predicted AQI"),
    ("performance", "Performance", "/Model_Performance", "Model accuracy and error range"),
    ("about", "About", "/About_and_Data_Sources", "About Nimbora, data and methods"),
]


def render_topbar(active: str = "", container=None) -> None:
    """Render the public top bar; links carry the selected station across pages."""
    sid = st.session_state.get("global_station_id") or st.query_params.get("station") or ""
    suffix = f"?station={quote(str(sid))}" if sid else ""
    links = "".join(
        f"<a class='nb-topbar-link{' active' if key == active else ''}' href='{href}{suffix}' "
        f"title='{title}' target='_self'>{label}</a>"
        for key, label, href, title in NAV_ITEMS
    )
    brand_href = "/" + suffix
    html = (
        PUBLIC_CSS
        + "<nav class='nb-topbar' aria-label='Main navigation'>"
        + f"<a class='nb-topbar-brand' href='{brand_href}' target='_self'>🌤️ Nimb<span>ora</span></a>"
        + f"<div class='nb-topbar-links'>{links}</div></nav>"
    )
    target = container if container is not None else st
    target.markdown(html, unsafe_allow_html=True)


def _default_station(stations_df: pd.DataFrame) -> pd.Series:
    names = stations_df["Station Name"].tolist()
    if "Anand Vihar, Delhi - DPCC" in names:
        return stations_df[stations_df["Station Name"] == "Anand Vihar, Delhi - DPCC"].iloc[0]
    if "Delhi" in set(stations_df["City"].dropna()):
        cand = stations_df[stations_df["City"] == "Delhi"].sort_values("Station Name")
        with_coords = cand.dropna(subset=["latitude", "longitude"])
        return (with_coords if len(with_coords) else cand).iloc[0]
    return stations_df.sort_values("Station Name").iloc[0]


def get_selected_station(stations_df: pd.DataFrame) -> pd.Series:
    """Return the shared selected station (session state, URL or default) and keep the URL in sync."""
    ids = stations_df["Station ID"].astype(str)
    row = None
    sid = st.session_state.get("global_station_id")
    if sid is not None and str(sid) in set(ids):
        row = stations_df[ids == str(sid)].iloc[0]
    if row is None:
        qsid = st.query_params.get("station")
        if qsid is not None and str(qsid) in set(ids):
            row = stations_df[ids == str(qsid)].iloc[0]
    if row is None:
        name = st.session_state.get("global_station")
        if name in stations_df["Station Name"].tolist():
            row = stations_df[stations_df["Station Name"] == name].iloc[0]
    if row is None:
        row = _default_station(stations_df)
    sid = str(row["Station ID"])
    st.session_state["global_station_id"] = sid
    st.session_state["global_station"] = str(row["Station Name"])
    if st.query_params.get("station") != sid:
        st.query_params["station"] = sid
    return row


def set_selected_station(stations_df: pd.DataFrame, station_name: str | None = None,
                         station_id: str | None = None) -> pd.Series:
    """Make a station the shared selection and put its ID in the URL for top-bar links."""
    if station_id is not None:
        match = stations_df[stations_df["Station ID"].astype(str) == str(station_id)]
    else:
        match = stations_df[stations_df["Station Name"] == station_name]
    if len(match) == 0:
        return _default_station(stations_df)
    row = match.iloc[0]
    sid = str(row["Station ID"])
    st.session_state["global_station_id"] = sid
    st.session_state["global_station"] = str(row["Station Name"])
    if st.query_params.get("station") != sid:
        st.query_params["station"] = sid
    return row


def _nearest_station(stations_df: pd.DataFrame, lat: float, lon: float) -> tuple[pd.Series, float]:
    """Find the closest monitoring station with coordinates using the haversine distance."""
    cand = stations_df.dropna(subset=["latitude", "longitude"]).copy()
    p1 = np.radians(lat)
    p2 = np.radians(cand["latitude"].to_numpy(dtype=float))
    dphi = p2 - p1
    dl = np.radians(cand["longitude"].to_numpy(dtype=float) - lon)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    cand["distance_km"] = dist
    row = cand.loc[cand["distance_km"].idxmin()]
    return row, float(row["distance_km"])


_LOCATION_COMPONENT = components.declare_component(
    "nimbora_location_button", path=str(Path(__file__).resolve().parent / "location_button")
)


def _use_location_control(stations_df: pd.DataFrame, key: str) -> pd.Series | None:
    """Render the browser location button; return the nearest station when new coordinates arrive."""
    value = _LOCATION_COMPONENT(
        label="📍 Use my location",
        hint="Allow location access to choose the nearest monitoring centre.",
    )
    if not isinstance(value, dict) or value.get("lat") is None or value.get("lon") is None:
        return None
    ts = value.get("ts")
    marker = f"geo_handled_{key}"
    if ts is None or st.session_state.get(marker) == ts:
        return None
    st.session_state[marker] = ts
    row, dist = _nearest_station(stations_df, float(value["lat"]), float(value["lon"]))
    row = set_selected_station(stations_df, station_id=str(row["Station ID"]))
    st.session_state["last_geo_info"] = {
        "station_id": str(row["Station ID"]), "station_name": str(row["Station Name"]),
        "city": str(row["City"]), "state": str(row["State"]), "distance_km": dist,
        "accuracy_m": value.get("accuracy_m"),
    }
    return row


def location_button(stations_df: pd.DataFrame, key: str, selected_row: pd.Series | None = None) -> pd.Series:
    """Render the location button for a page with a station selector and return the selected station."""
    if selected_row is None:
        selected_row = get_selected_station(stations_df)
    nearest = _use_location_control(stations_df, key)
    return nearest if nearest is not None else selected_row


def show_geo_caption(selected_row: pd.Series) -> None:
    info = st.session_state.get("last_geo_info")
    if info and info.get("station_id") == str(selected_row["Station ID"]):
        st.caption(
            f"📍 Nearest monitoring centre to your location: **{info['station_name']}** "
            f"({info['city']}, {info['state']}), about {info['distance_km']:.1f} km away. "
            "Your coordinates are used only to find this centre and are not saved."
        )


def location_picker(stations_df: pd.DataFrame, geo_key: str = "home") -> pd.Series:
    """City + monitoring-area picker shown in the main body (no sidebar).

    The selection is shared across pages through session state and the URL query string.
    """
    selected = get_selected_station(stations_df)

    # Browser location button sits above the pickers. Handle new coordinates before the
    # selectboxes are built so they open on the nearest monitoring centre.
    with st.container():
        nearest = _use_location_control(stations_df, geo_key)
    if nearest is not None:
        selected = nearest
        st.session_state["pub_city"] = str(selected["City"])
        st.session_state[f"pub_station_{selected['City']}"] = str(selected["Station Name"])

    cities = sorted(stations_df["City"].dropna().unique().tolist())
    sel_city = str(selected["City"])
    if sel_city not in cities:
        sel_city = "Delhi" if "Delhi" in cities else cities[0]
    # A fresh session (top-bar navigation) opens on the selected station. Keep explicit
    # picker choices made on this page while the selected station is unchanged.
    if "pub_city" not in st.session_state or st.session_state["pub_city"] not in cities:
        st.session_state["pub_city"] = sel_city
    c1, c2 = st.columns([1, 1.6])
    with c1:
        city = st.selectbox("City", cities, key="pub_city")
    cand = stations_df[stations_df["City"] == city].sort_values("Station Name")
    with_coords = cand.dropna(subset=["latitude", "longitude"])
    if len(with_coords):
        cand = with_coords
    names = cand["Station Name"].tolist()
    key = f"pub_station_{city}"
    if key not in st.session_state or st.session_state[key] not in names:
        selected_name = str(selected["Station Name"])
        if city == sel_city and selected_name in names:
            st.session_state[key] = selected_name
        elif city == "Delhi" and "Anand Vihar, Delhi - DPCC" in names:
            st.session_state[key] = "Anand Vihar, Delhi - DPCC"
        else:
            st.session_state[key] = names[0]
    with c2:
        name = st.selectbox("Monitoring area / station", names, key=key)
    st.session_state["pub_station_name"] = name

    if city != sel_city or name != str(selected["Station Name"]):
        selected = set_selected_station(stations_df, station_name=name)
    else:
        selected = stations_df[stations_df["Station Name"] == name].iloc[0]
        st.session_state["global_station_id"] = str(selected["Station ID"])
        st.session_state["global_station"] = name
    show_geo_caption(selected)
    return selected


def category_pill_style(category: str) -> tuple[str, str]:
    """Background and text colours for an AQI category pill."""
    bg = {
        "Good": "#16a34a", "Satisfactory": "#65a30d", "Moderate": "#eab308",
        "Poor": "#ea580c", "Very Poor": "#dc2626", "Severe": "#7f1d1d",
    }.get(category, "#64748b")
    fg = "#0f172a" if category in ("Good", "Satisfactory", "Moderate") else "#ffffff"
    return bg, fg
