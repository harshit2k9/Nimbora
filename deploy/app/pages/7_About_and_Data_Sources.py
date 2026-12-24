"""Nimbora - About and Data Sources page."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
# Standalone deploy bundle keeps the nimbora package at the project root.
if str(APP_DIR.parent) not in sys.path:
    sys.path.append(str(APP_DIR.parent))

from components import data as D  # noqa: E402
from components.ui import render_topbar  # noqa: E402
from nimbora.utils.aqi import CATEGORY_NAMES, CATEGORY_BREAKPOINTS  # noqa: E402

st.set_page_config(page_title="About & Data Sources | Nimbora", layout="wide", initial_sidebar_state="collapsed")
render_topbar("about")
st.title("ℹ️ About Nimbora and Data Sources")
st.caption("Project objective, data provenance, AQI methodology, model descriptions, limitations and disclaimers.")

st.markdown("""
### Project objective
**Nimbora** (Intelligent Atmospheric Forecasting) is an end-to-end air-quality intelligence platform for India.
The public app shows live air quality and a 24-hour outlook for the chosen monitoring area. The research
pipeline forecasts station-level AQI and PM2.5 at 1, 3, 6, 12 and 24 hour horizons, detects unusual
pollution readings, quantifies forecast error and ranks lower-pollution time windows.

### Algorithms used (Coursera Machine Learning Specialization)
- **Linear Regression** (Course 1: Supervised Machine Learning) - baseline forecast model.
- **Decision trees, Random Forest and XGBoost** (Course 2: Advanced Learning Algorithms) - AQI and PM2.5 forecasts, one model per horizon.
- **Gaussian (normal-distribution) anomaly detection** (Course 3: Unsupervised Learning) - spike detection.

No other machine-learning algorithm is used for prediction or anomaly detection. The 90% error range
is simply the prediction plus/minus the 90th percentile of absolute errors on the 2025 validation year.

### System architecture (data flow)
1. **Data acquisition** - download CPCB 15-minute station measurements and official hourly AQI reports for all India (2023-2026).
2. **Data validation** - schema, duplicate, range, coordinate and coverage checks; data-quality report.
3. **Cleaning** - 15-minute to hourly IST aggregation, merging year-boundary duplicates, complete hourly station grid.
4. **Feature pipeline** - leakage-safe, per-station causal features (lags, rolling statistics, rate of change, pollutant, weather, calendar, static coordinates).
5. **Training pipeline** - chronological split (2023-2024 train, 2025 validation, 2026 test), baselines + Linear Regression + Random Forest + XGBoost, one model per horizon, 90% error range, geographic holdouts, ablations and missing-data robustness tests.
6. **Anomaly pipeline** - Gaussian anomaly detection on causal pollution features with score calibration and sustained-episode analysis.
7. **Feature importance** - built-in XGBoost gain importance.
8. **Live public layer** - Open-Meteo air-quality data (CAMS model, free, no key) converted to CPCB AQI for the live home page and planner.
9. **Application layer** - this Streamlit dashboard, loading saved artefacts without retraining.
""")

st.subheader("Data sources and licences")
meta_path = D.RAW / "source_metadata.json"
if meta_path.exists():
    sm = json.loads(meta_path.read_text())
    st.markdown(f"""
- **Primary dataset (air quality and AQI):** {sm['primary_source']['name']}  
  URL: {sm['primary_source']['url']}  
  Upstream: CPCB Data Repository and CPCB AQI Repository ({sm['primary_source']['upstream']})  
  Licence: {sm['primary_source']['licence']} (attribution and share-alike obligations apply to redistribution of the database)
- **Station coordinates:** {sm['coordinates_source']['name']}  
  URL: {sm['coordinates_source']['url']} - Licence: {sm['coordinates_source']['licence']}
- **Access date (UTC):** {sm['generated_utc'][:10]}
- **Selected stations:** {sm['selection_rule']['stations_selected']} stations in {sm['selection_rule']['states']} states/UTs and {sm['selection_rule']['cities']} cities,
  coordinates available for {sm['selection_rule']['stations_with_coordinates']} stations.
- **Station inclusion rule:** at least {sm['selection_rule']['min_yearly_coverage']:.0%} hourly AQI coverage in every year 2023, 2024, 2025 and 2026 (to 30 Nov), and at least {sm['selection_rule']['min_overall_coverage']:.0%} overall.
- **Hourly aggregation rule:** {sm['hourly_aggregation_rule']}
- **Live data (public pages):** Open-Meteo air-quality API (CAMS atmospheric model), free and keyless. Live values are modelled at station coordinates and converted with CPCB sub-index formulas; they can differ from official CPCB monitors.
- **Research pages:** use the saved CPCB dataset snapshot (latest AQI 30 Nov 2026, 23:00 IST) and label runs as dataset-based/offline.
""")
    with st.expander("File provenance (URLs, sizes, SHA-256 checksums)"):
        for k, v in sm["files"].items():
            st.code(f"{k}: {v['bytes']:,} bytes\nsha256: {v['sha256']}", language="text")
else:
    st.warning("Source metadata file is missing (data/raw/source_metadata.json).")

st.subheader("AQI standard and calculation")
bp = " | ".join(f"{n}: {lo}-{hi-1}" for n, lo, hi in zip(CATEGORY_NAMES, CATEGORY_BREAKPOINTS[:-1], CATEGORY_BREAKPOINTS[1:]))
st.markdown(f"""
- **Standard:** CPCB National Air Quality Index (India, 0-500 scale).
- **Source-provided AQI:** the hourly AQI used as the modelling target and displayed as 'observed AQI' is the official CPCB hourly AQI. Values computed under different standards are never mixed.
- **Categories:** {bp}.
- **Recomputation:** `nimbora.utils.aqi.compute_aqi` implements the CPCB sub-index breakpoints for PM2.5, PM10, NO2, SO2, CO, O3 and NH3 and returns the maximum available sub-index and the responsible pollutant.
- **Model-predicted AQI** is always labelled as forecast/prediction and is visually separated from observations.
""")

st.subheader("Models, targets and features")
st.markdown("""
- **Forecast target:** official CPCB hourly AQI (primary) and PM2.5 concentration (ug/m3, secondary).
- **Forecast horizon:** 1, 3, 6, 12 and 24 hours. One model per horizon (direct multi-horizon strategy).
- **Models compared:** persistence, seasonal-naive (24 h), station-month-hour climatology, Linear Regression (median imputation + scaling fitted on training rows only), Random Forest, XGBoost (selected by validation MAE).
- **Feature groups (62 features):** AQI lags/differences/rolling statistics/data age; pollutant levels and rolling means (PM2.5, PM10, NO2, SO2, CO, O3, NH3); CPCB station weather (temperature, humidity, wind speed and direction, rainfall, rolling weather); calendar cycles; static station coordinates.
- **Leakage control:** chronological splits with an h-hour embargo before each split boundary, all preprocessing fitted on training rows only, all features computed causally per station with no cross-station lags.
- **Error range:** 90% prediction plus/minus the 90th percentile of absolute errors on the 2025 validation year.
- **Anomaly detection:** Gaussian (normal-distribution) anomaly detection on causal pollution features, with per-hour anomaly scores, severity bands and sustained-episode labels.
- **Feature importance:** built-in XGBoost gain importance (no external explanation library).
""")

st.subheader("Data quality summary")
dq = D.data_quality()
if dq:
    st.markdown(f"""
- Raw hourly AQI rows: **{dq['aqi_hourly']['rows']:,}** across {dq['aqi_hourly']['stations']} stations ({dq['aqi_hourly']['start']} to {dq['aqi_hourly']['end']} IST).
- Raw hourly pollutant rows: **{dq['pollutants_hourly']['rows']:,}** ({dq['pollutants_hourly']['start']} to {dq['pollutants_hourly']['end']} IST).
- Duplicate station-hours: AQI {dq['aqi_hourly']['duplicate_station_timestamp_rows']}; pollutants {dq['pollutants_hourly']['duplicate_station_timestamp_rows']} (year-boundary partial hours, merged by averaging in the cleaned panel).
- Missing coordinates: {dq['stations']['missing_coordinates']} stations; coordinates outside India bounds: {dq['stations']['coordinates_outside_india_bounds']}.
- Missingness (fraction null) in hourly pollutants: """ + ", ".join(f"{k}: {v:.0%}" for k, v in list(dq["pollutants_hourly"]["missingness"].items())[:10]) + ".")

st.subheader("Limitations")
st.markdown("""
- **Spatial resolution:** station-level forecasts. A station is not a street; do not read station values as personal exposure.
- **Coverage gaps:** station data are incomplete. Missing hours are never presented as observations; causal forward-fill is limited and data-age features are exposed.
- **Temporal scope:** one dataset snapshot (2023 - Nov 2026). Model performance may change under new emission patterns or sensor changes.
- **Geographic generalization:** models are tested on held-out stations and cities, but all data come from the same CPCB network and instrument types.
- **Error range:** the 90% error range comes from 2025 validation errors and assumes future errors have a similar spread; it is not a guarantee for every hour or station.
- **Anomalies:** statistical anomaly scores are not incident labels; isolated anomalies can be sensor faults.
- **No causal claims:** weather and pollutant associations in the model are not causal attributions.
""")

st.subheader("Privacy statement")
st.markdown("""
Nimbora does not collect, store or process precise personal location. When you press **Use my location**, your browser asks
for location access. Your coordinates are used only in memory to find the nearest monitoring centre and are not saved. You can
also pick a city and monitoring area manually. No accounts, cookies or third-party trackers are used by this application.
""")

st.subheader("Health and forecasting disclaimer")
st.warning("""
Nimbora is not a medical device and does not give medical advice. Forecasts are statistical estimates with uncertainty and may be
wrong. Safer-time windows are a relative comparison among forecast windows, not a guarantee of safety. Always follow official
health advisories and local authority guidance.
""")
