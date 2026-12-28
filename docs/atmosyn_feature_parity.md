# AtmoSyn feature parity matrix

Status values: **Done (tested)** = implemented and checked by unit tests, API integration checks and headless browser interaction tests; **Done (config)** = configuration provided, external owner action required; **Not in source** = capability does not exist in the original repository (documented honestly, not fabricated).

## Weatheroni engine — weather intelligence

| Capability | Source | Integration strategy | Status |
|---|---|---|---|
| Current weather (condition, temperature, feels like) | Weatheroni | Preserved in `/api/weather` and `/api/environment`; shown on Overview and Weather Intelligence | Done (tested) |
| Humidity, wind speed/direction, pressure, cloud cover, precipitation | Weatheroni | Preserved; all shown as metric cards | Done (tested) |
| UV index + note, wind gusts, visibility | Weatheroni | Preserved; shown in current conditions | Done (tested) |
| Sunrise, sunset, UV maximum, local time, day/night | Weatheroni | Preserved; Sun & UV row and location block | Done (tested) |
| Hourly forecast | Weatheroni | 24-hour strip + temperature and rain charts | Done (tested) |
| 7-day forecast | Weatheroni | Day strip + table (max/min, rain probability, rain sum, UV max, max wind) | Done (tested) |
| City search, geocoding suggestions | Weatheroni | `/api/locations` (cached) + top-bar autocomplete | Done (tested) |
| Browser geolocation | Weatheroni | "Use my location" finds nearest CPCB station and live coordinates; permission denial shows a toast | Done (tested, including denial path) |
| °C / °F toggle | Weatheroni | Persisted unit toggle; updates weather cards, charts and tables | Done (tested) |
| Live air quality alongside weather | Weatheroni | Live CAMS AQI card, linked Air Quality page | Done (tested) |
| Refresh, loading, error and empty states | Weatheroni | Refresh button, loaders, retry error panels; no fake values | Done (tested) |
| Request validation, edge caching, retries, rate limiting | Weatheroni | Worker helpers, 400/404/429/502 responses | Done (tested) |

## Nimbora engine — air quality intelligence

| Capability | Source | Integration strategy | Status |
|---|---|---|---|
| Live AQI from CAMS pollutants converted to CPCB AQI | Nimbora | Worker CPCB sub-index logic with 24 h/8 h averaging and CO mg/m³ conversion; `/api/environment`, `/api/weather` | Done (tested, unit + API) |
| Live PM2.5, PM10, NO₂, SO₂, CO, O₃, NH₃, prominent pollutant, health note | Nimbora | Live air panel and pollutant table | Done (tested) |
| Live 24-hour AQI outlook | Nimbora | History + next-24 h forecast from `/api/environment` with live chart | Done (tested) |
| Major cities live AQI map and rankings | Nimbora | `/api/major-cities` (30 cities) + Leaflet map | Done (tested) |
| Plan My Day (cleaner time finder) | Nimbora | Live forecast cleaner-window finder for chosen duration/start | Done (tested) |
| Safer-Time Planner | Nimbora | Live XGBoost forecast-based activity window planner in Forecasting | Done (tested) |
| 350 monitoring stations, directory and latest state | Nimbora | Exported `stations.json`, `latest.json`; `/api/stations` | Done (tested) |
| Station Explorer: search, inspect, map | Nimbora | Air Quality page explorer with search, map, trend, stats, daily table | Done (tested) |
| Station comparison (up to 4 stations) | Nimbora | Compare checkboxes + table + chart | Done (tested) |
| Nearest station finder (lat/lon) | Nimbora | `/api/stations/nearest` + explorer form | Done (tested) |
| Station historical trend and daily summary | Nimbora | `/api/history?station=`; daily/weekly/monthly/hourly explorer chart | Done (tested) |
| AQI forecasting: 1, 3, 6, 12, 24 h | Nimbora | Saved XGBoost trees evaluated live in the Worker at request time on live Open-Meteo inputs; `/api/forecast?target=aqi`; table + chart + 90% range | Done (tested, live API + tree/feature validation) |
| PM2.5 forecasting: 1, 3, 6, 12, 24 h | Nimbora | Saved XGBoost trees evaluated live in the Worker at request time on live Open-Meteo inputs; `/api/forecast?target=pm25` | Done (tested, live API + tree/feature validation) |
| 90% error range | Nimbora | Bounds from 2025 validation error percentile, exported with each forecast | Done (tested) |
| Model performance and evaluation metrics | Nimbora | `metrics.json`; Explainable AI page (MAE, coverage, interval width, geography, ablation, robustness) | Done (tested) |
| Feature importance / explainability | Nimbora | Built-in XGBoost gain importance per target and horizon; `/api` static `explain.json`; Explainable AI page | Done (tested) |
| SHAP explainability | Nimbora | **Not present in the original Nimbora repository.** No SHAP library or SHAP values exist there. AtmoSyn preserves the real method (XGBoost gain importance) and never fabricates SHAP values. | Not in source (documented) |
| Anomaly detection, severity, station-level scoring | Nimbora | Gaussian anomaly model output exported; anomaly map, timeline, filters, ranked table, baseline inspection | Done (tested) |
| Sustained pollution episodes (≥6 h AQI ≥ 201) | Nimbora | `episodes.json.gz` via `/api/episodes`; episode table, labels and counts | Done (tested) |
| High-pollution heatmap and windows | Nimbora | `high_pollution.json.gz` via `/api/high-pollution`; heatmap in Historical Data | Done (tested) |
| Historical analytics: AQI/PM2.5/pollutant trends, filters | Nimbora | Historical Data page: variable, aggregation, date range | Done (tested) |
| Distributions, correlations, hour-of-day, day-of-week | Nimbora | Precomputed full-period summaries per station in `history/*.json.gz` | Done (tested) |
| Downloadable datasets/reports | Nimbora | CSV downloads for anomaly events, forecast tables, daily/hourly history | Done (tested clicks; CSV text generated client-side) |
| About and data sources | Nimbora | Footer source attribution, per-card notes, `docs/atmosyn_data_sources.md` | Done |
| Snapshot fallback and freshness labels | Nimbora | Badges and timestamps distinguish live, snapshot, model forecast and full dataset | Done (tested) |

## Unified environmental intelligence

| Capability | Source | Integration strategy | Status |
|---|---|---|---|
| Unified location and station selection | Both | One state in URL/localStorage across all pages; linked Weather ↔ Air navigation | Done (tested) |
| Overview dashboard (weather + AQI + PM2.5 + forecasts + map + anomalies) | Both | Single landing view combining live engines and snapshot models | Done (tested) |
| Weather vs AQI, temperature vs PM2.5 | Both | Environmental Analytics scatter and summary using live forecast/observed data | Done (tested) |
| Wind vs pollution, humidity vs pollutant | Both | Environmental Analytics scatter plots with correlation coefficients | Done (tested) |
| Precipitation vs air-quality trend | Both | Weather and AQI trend comparison on Analytics | Done (tested) |
| Weather alongside pollution forecasts | Both | Forecasting page combines live CAMS outlook with XGBoost station forecasts | Done (tested) |
| Combined insights without causal claims | Both | Explicit association-only wording | Done |

## Platform, quality and delivery

| Capability | Integration strategy | Status |
|---|---|---|
| Complete rebrand to AtmoSyn (UI, metadata, docs) | New SPA shell, page titles, README, package metadata | Done |
| Consistent design system, light/dark, responsive, accessible | CSS variables, theme toggle, responsive grids, labels/aria/focus | Done (tested theme/unit/responsive CSS; headless viewport checked) |
| API validation, caching, rate limiting, logging, observability | Worker middleware and helpers; Cloudflare observability enabled | Done (tested) |
| Unit tests | `npm test` (10 worker tests), `pytest` (22 pipeline tests) | Done (tested) |
| API integration checks | `scripts/check_api.mjs` 30 checks against running Worker | Done (tested) |
| Browser UI checks | Headless Chromium: all 8 routes, interactions, errors, theme, units, search, station change, geolocation denial | Done (tested; bugs found fixed) |
| Model migration validation | Export vs original Nimbora forecast comparison, max diff < 0.005 | Done (report: `reports/atmosyn_model_validation.json`) |
| GitHub Actions CI and deploy workflow | `.github/workflows/atmosyn.yml`; tests on pushes/PRs, deploy on `main` | Done (config) |
| Cloudflare production deployment and live URL | Worker configured (`wrangler.jsonc`, name `atmosyn`); deploy needs owner secrets | Pending owner secrets |
| Existing Streamlit deployment preserved | `app/`, `deploy/` unchanged | Done |
