# AtmoSyn data sources and contracts

## Sources

| Data | Source | Kind | Notes |
|---|---|---|---|
| Live weather, hourly and 7-day forecasts | Open-Meteo forecast API (`api.open-meteo.com`) | Live API | Free, no API key. Modelled at requested coordinates. |
| Live place search | Open-Meteo geocoding API (`geocoding-api.open-meteo.com`) | Live API | Cached at edge 30–60 min. |
| Live air quality | Open-Meteo air-quality API (`air-quality-api.open-meteo.com`, CAMS atmospheric model) | Live API, modelled | Pollutant concentrations converted to CPCB AQI by the Worker. Not official CPCB monitor readings. |
| Station directory and coordinates | Vonter/india-cpcb-aqi mirror of CPCB; coordinates from xKDR Forum India Air Quality Database | Snapshot metadata | 350 stations; 335 with coordinates. |
| National station map current values | Open-Meteo CAMS hourly pollutant series at station coordinates, batched by the Worker | Live modelled estimates | CPCB rolling-average and minimum-coverage rules; no fallback to archived CPCB readings. Not official monitor observations. |
| Station hourly observations / AQI / PM2.5 / pollutants / weather features | Nimbora processed CPCB panel (1 Jan 2023 – 30 Nov 2026, IST) | Snapshot / full dataset | Official hourly CPCB AQI as published, never recomputed. |
| Live forecasts | Saved Nimbora XGBoost models evaluated in the Worker + live Open-Meteo CAMS hourly pollutants and weather (past 5 days) | Live model forecast | Origin: current IST hour. `/api/forecast/snapshot` keeps the batch snapshot forecast (origin 30 Nov 2026 23:00 IST) for research comparison. |
| Anomalies, episodes, high-pollution windows | Saved Nimbora Gaussian anomaly model and pipeline | Derived / full dataset | Thresholds from 2025 calibration. |
| Evaluation metrics | Nimbora reports (`metrics.json`) | Derived | 2026 test period, geographic holdouts, ablation, robustness. |

Licences: CPCB-derived data via Vonter/india-cpcb-aqi (ODbL 1.0); station coordinates (CC-BY 4.0). Chart.js (MIT), Leaflet (BSD-2-Clause), OpenStreetMap tiles (ODbL, © OpenStreetMap contributors).

## CPCB AQI conversion in the Worker

The Worker ports the CPCB sub-index method (`computeAqi`, `subIndex`, `rollingMean`, `buildCpcbSeries` in `src/index.js`):

1. Pollutant concentrations: PM2.5, PM10, NO₂, SO₂, NH₃ in µg/m³; CO and O₃ use CPCB averaging rules. CO from the API (µg/m³) is divided by 1000 to mg/m³.
2. Rolling averages: PM2.5, PM10, NO₂, SO₂ and NH₃ use a trailing 24-hour mean (minimum 16 valid hourly values); CO and O₃ use a trailing 8-hour mean (minimum 6 valid values).
3. Overall CPCB AQI is published only when at least three pollutant sub-indices are valid and at least one is PM2.5 or PM10. Otherwise AQI is unavailable; the Worker does not silently calculate an overall index from insufficient pollutant coverage.
4. When eligible, each pollutant gets a CPCB sub-index from the documented breakpoints (0–500); overall AQI = maximum sub-index; the pollutant with the maximum is the prominent pollutant.
4. Categories: Good (0–50), Satisfactory (51–100), Moderate (101–200), Poor (201–300), Very Poor (301–400), Severe (401–500).

This logic is covered by unit tests (`tests/node/worker.test.mjs`) and checked against live API responses in `scripts/check_api.mjs`.

## Live collection and retention

The Worker persists eligible station-level CAMS-derived AQI, PM2.5 and PM10 estimates into Cloudflare D1 on a live national-map cache miss. A Cloudflare Cron Trigger requests collection every three hours. Rows are idempotent by `(station_id, observed_at)`; repeated collection updates the fetch timestamp rather than creating duplicates. The `/api/stations/history` endpoint exposes this live model-estimate history separately from CPCB observations.

## Data contracts

### Identifiers
- **Station id**: `site_<number>` (for example `site_5469`); validated by `^[A-Za-z0-9_-]{1,40}$`.
- **Place**: Open-Meteo geocoding id with `latitude`, `longitude`, `name`, `admin1`, `country`, `timezone`.
- **Forecast origin**: ISO-like IST timestamp of the input feature row.

### Time
- Station data timestamps: IST (`Asia/Kolkata`), stored as `YYYY-MM-DD HH:MM:SS`.
- API build/fetch times: UTC ISO 8601 (`generated_utc`, `fetched_at`, `time`).
- Frontend formats all displayed timestamps in IST and labels them "IST".

### Units and pollutant names
| API key | Label | Unit |
|---|---|---|
| `aqi` | CPCB AQI | index 0–500 |
| `pm25` | PM2.5 | µg/m³ |
| `pm10` | PM10 | µg/m³ |
| `no2` | NO₂ | µg/m³ |
| `so2` | SO₂ | µg/m³ |
| `co` | CO | mg/m³ (Worker divides API µg/m³ by 1000) |
| `o3` | O₃ | µg/m³ |
| `nh3` | NH₃ | µg/m³ |

Weather variables: temperature and apparent temperature (°C, display toggle °F), relative humidity (%), wind speed and gusts (km/h), wind direction (degrees), pressure MSL (hPa), cloud cover (%), precipitation (mm), rain probability (%), UV index (unitless), visibility (m in API, km in UI), sunrise/sunset (local time), elevation (m).

### Data-kind labels
The major-city live endpoint now computes CPCB AQI from the preceding hourly CAMS series using the minimum-coverage rules above; it does not use instantaneous pollutant concentrations as a substitute for CPCB averaging. CAMS remains a gridded model estimate, not a CPCB station observation.

Every UI card uses one of: `live` (API at request time), `live_model_forecast` (saved XGBoost models evaluated at request time on live inputs), `observed snapshot` (last CPCB state), `snapshot_model_forecast` (research batch export, not used by the live UI), `derived` / `full dataset` (aggregates, anomalies, metrics). Freshness is computed relative to the dataset clock (snapshot time) and shown with the time of update.

### History file contract (`public/data/history/<station_id>.json.gz`)
- `daily`: full 2023–2026 daily archive (AQI, PM2.5 and pollutant/weather means).
- `hourly`: last 14 days of the snapshot at hourly resolution.
- `patterns`: full-period hour-of-day and day-of-week summaries.
- `distributions`: percentiles/histogram bins per variable.
- `correlations`: pollutant/weather correlation matrix.
- `baseline`: 2023–2024 baseline statistics for anomaly context.
- `station`: station metadata.

### Exported web data (`public/data/`)
| File | Contents | Size |
|---|---|---|
| `manifest.json` | Build time, snapshot time, schema version, file manifest | small |
| `live_models/aqi.bin`, `live_models/pm25.bin` | ASM1 compact XGBoost trees for live inference (all 5 horizons, best_iteration trees) | 6.5 MB, 3.0 MB |
| `stations.json` | 350 station records | small |
| `latest.json` | Latest observed state per station | small |
| `forecasts_aqi.json`, `forecasts_pm25.json` | 5-horizon forecasts, 90% bounds, inputs, origin | ~130 KB each |
| `explain.json` | Gain importance per target/horizon, model info | ~64 KB |
| `metrics.json` | Evaluation metrics, per-station errors, residuals | ~400 KB |
| `anomalies.json.gz` | 196,336 flagged rows (columnar) | 1.46 MB |
| `episodes.json.gz` | 25,650 episode rows | small |
| `high_pollution.json.gz` | Aggregated high-pollution windows | 654 KB |
| `history/<id>.json.gz` × 350 | Per-station history summaries | 15.3 MB total |

`scripts/export_atmosyn_data.py` is the only writer; it validates output forecasts against the original Nimbora implementation (`reports/atmosyn_model_validation.json`).

## Attribution requirements
Keep the footer and in-app notes visible: live data from Open-Meteo (weather and CAMS air quality); research data from CPCB via Vonter/india-cpcb-aqi (ODbL 1.0); station coordinates from xKDR Forum (CC-BY 4.0); map tiles © OpenStreetMap contributors. Live values are modelled estimates, not official CPCB readings and not medical advice.
