# AtmoSyn

**AtmoSyn** is a unified weather and environmental intelligence platform for India. It combines two engines in one product:

| Engine | Role | Main inputs |
|---|---|---|
| **Weatheroni** | Weather intelligence | Open-Meteo live weather, geocoding and forecasts |
| **Nimbora** | Air-quality and environmental intelligence | Live CAMS air quality via Open-Meteo, CPCB research data, saved XGBoost models, Gaussian anomaly detection |

AtmoSyn runs as a **Cloudflare Worker with a static single-page application** (`src/index.js` + `public/`). Every visitor gets live weather, live air-quality data and live XGBoost forecasts from API calls at request time. The **existing saved Nimbora models** run inside the Worker on live Open-Meteo inputs (inference at request time), not on placeholder formulas. Batch snapshot forecasts remain for research comparison and model validation.

> Independent research and demonstration project by **Harshit Kumar**. Live values are modelled estimates, not official CPCB monitor readings. Forecasts are statistical estimates and must not be the only basis for health or policy decisions.

## What AtmoSyn includes

Eight connected pages share one location and one design system:

1. **Overview** — live weather, live CAMS AQI, PM2.5, live 24 h air outlook, XGBoost forecast summary, national station map, environmental trend, top anomalies.
2. **Weather Intelligence (Weatheroni)** — current conditions (feels like, humidity, wind, gusts, pressure, clouds, precipitation, UV, visibility), sun and UV, 24 h hourly strip and charts, 7-day outlook.
3. **Air Quality Intelligence (Nimbora)** — live CPCB AQI from CAMS pollutants, 24 h live outlook, Plan My Day, major-city live map, and a Station Explorer with search, trend, map, comparison and nearest-station finder for 350 stations.
4. **Environmental Analytics** — weather vs AQI associations, temperature vs PM2.5, wind vs pollution, humidity vs pollutant scatter plots, and live outlook in one place. Associations only, no causal claims.
5. **Forecasting** — live 24 h CAMS forecast, saved-model AQI and PM2.5 forecasts at 1, 3, 6, 12 and 24 h with 90% ranges, feature reliance, and the Safer-Time Planner.
6. **Anomaly Detection** — Gaussian anomaly scores against each station's 2023–2024 baseline, map, timeline, filters, event inspection, sustained episodes and anomaly counts.
7. **Explainable AI** — real built-in XGBoost gain importance by target and horizon, model metrics by horizon, geographic holdouts, ablation, robustness and station forecast.
8. **Historical Data** — daily 2023–2026 trends, pollutant distribution and correlation matrix, hour-of-day and day-of-week patterns, high-pollution heatmap, station map, tables and CSV downloads.

A location bar (city search, nearest station, station select, browser geolocation, °C/°F, light/dark theme) is available on every page.

## Data honesty and freshness

Every card and table marks its data kind:

- **Live** — fetched from Open-Meteo at request time (weather, CAMS air quality, geocoding).
- **Live model forecast** — saved Nimbora XGBoost trees evaluated in the Worker at request time on live Open-Meteo CAMS air quality (converted to CPCB AQI) and weather inputs for the past 5 days, from the current IST hour.
- **Snapshot (observed)** — last saved CPCB state, 30 November 2026, 23:00 IST (used for maps, station history, anomalies and model research).
- **Derived / full dataset** — aggregates, baselines, anomaly tables and evaluation metrics built by the Python pipeline.

If a live API is unavailable, AtmoSyn shows an error and **never** replaces it with guessed numbers.

## Repository layout

```
src/index.js             Cloudflare Worker API (Weatheroni + Nimbora live data and live inference)
src/live_model.js        Live feature builder + compact XGBoost tree evaluator
public/                  AtmoSyn SPA (HTML, CSS, JS pages, vendored Chart.js and Leaflet)
public/data/             Generated web data snapshot (19 MB) + live model binaries (9.5 MB)
scripts/export_atmosyn_data.py   Snapshot batch inference and web data export
scripts/export_live_models.py    Export saved XGBoost trees to compact ASM1 binaries
scripts/make_live_feature_fixture.py  Feature-engineering parity fixture
scripts/check_api.mjs    37 API integration checks
tests/node/              Worker unit tests
tests/                   Python pipeline tests
src/nimbora/             Python research package (data, features, models, app assets)
app/, deploy/            Original Nimbora Streamlit app and its free-hosting bundle (kept working)
models/, data/, reports/ Saved model artefacts, processed data and evaluation reports (gitignored)
docs/                    Project, architecture, API, data, ML, deployment and testing docs
.github/workflows/       CI and Cloudflare deployment workflow
wrangler.jsonc           Cloudflare Worker and assets configuration
```

## Local development

Requirements: Node.js 20+ (CI uses 24), npm, Python 3.11+ for the research pipeline.

```bash
npm ci
npm run dev            # Wrangler dev server with the Worker and public/ assets
npm test               # Worker unit tests
node scripts/check_api.mjs   # API checks (start npm run dev first, set ATMOSYN_URL if needed)
```

Python tests:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src pytest -q
```

Regenerate `public/data/` after the Python pipeline or model artefacts change:

```bash
python scripts/export_atmosyn_data.py     # snapshot data, history, anomalies, metrics
python scripts/export_live_models.py      # live inference binaries + validation fixture
```

The snapshot export validates forecasts against the original Nimbora implementation (`reports/atmosyn_model_validation.json`, max difference < 0.005 AQI/PM2.5). The live model export validates both the tree evaluator and the feature builder against the original Python code (`tests/node/live_model.test.mjs`).

## Deployment

The Worker name is `atmosyn` (`wrangler.jsonc`). GitHub Actions (`.github/workflows/atmosyn.yml`) runs:

1. Worker unit tests and API integration checks (Node 24).
2. Python pipeline tests.
3. On pushes to `main`: deploy with `cloudflare/wrangler-action@v3`, then verify `/api/health`, the home page and the API checks against the deployment URL.

Add these **GitHub Actions secrets** in the repository: **Settings → Secrets and variables → Actions → New repository secret**:

| Secret | Value |
|---|---|
| `CLOUDFLARE_API_TOKEN` | Cloudflare API token with **Edit Cloudflare Workers** permission (Workers Scripts: Edit, Workers KV/Assets as prompted, Account Settings: Read) |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare account ID from the Workers dashboard |

No secret goes in a file or in chat. `npm run deploy` also works locally after `npx wrangler login`. Deployment and production verification depend on these owner-side secrets; see [docs/atmosyn_deployment.md](docs/atmosyn_deployment.md).

The original Streamlit Nimbora app in `app/` and `deploy/` is kept unchanged and remains deployable on Streamlit Community Cloud (`deploy/app/streamlit_app.py`, branch `main`). See [docs/deployment.md](docs/deployment.md).

## Documentation

- [AtmoSyn product and architecture](docs/atmosyn_architecture.md)
- [Feature parity matrix](docs/atmosyn_feature_parity.md)
- [API reference](docs/atmosyn_api.md)
- [Data sources and contracts](docs/atmosyn_data_sources.md)
- [ML models and evaluation](docs/atmosyn_ml_models.md)
- [Deployment and environment variables](docs/atmosyn_deployment.md)
- [Testing](docs/atmosyn_testing.md)
- Existing Nimbora research docs: [methodology](docs/methodology.md), [data dictionary](docs/data_dictionary.md), [limitations](docs/limitations.md), [model card](reports/model_card.md)

## Known limitations

- **Live model forecasts use live CAMS and weather inputs**: the saved XGBoost models were trained on CPCB station observations, but live inputs are Open-Meteo CAMS pollutants converted to CPCB AQI and Open-Meteo weather (the best free live inputs). Live values are model estimates from live inputs, not official CPCB readings. Responses are edge-cached for up to 15 minutes. The batch snapshot forecast stays available at `/api/forecast/snapshot` for research comparison.
- **No SHAP implementation exists in the original Nimbora code.** AtmoSyn preserves the real explanation method: built-in XGBoost gain importance. No SHAP values are generated or shown as SHAP.
- **History scope**: the web data keeps full 2023–2026 daily history per station and 14 days of hourly detail; full-period hourly patterns, distributions, correlations and baselines are precomputed.
- **Station coverage**: 350 CPCB stations, 335 with coordinates. Live weather/air at a station without coordinates shows a clear error instead of invented values.
- **Station-level data** does not describe street-level exposure. CAMS live values are modelled estimates, not official CPCB readings.
- **Original Nimbora Streamlit features** that need the Python runtime (some research tables) are represented in the SPA from exported data; the Streamlit app itself is preserved for full research workflows.

## Credits and licences

- Weather and live air quality: [Open-Meteo](https://open-meteo.com/) (free API, no key).
- Research data: CPCB via Vonter/india-cpcb-aqi mirror (ODbL 1.0); station coordinates from xKDR Forum India Air Quality Database (CC-BY 4.0).
- Chart.js and Leaflet are vendored under their original licences (MIT / BSD-2-Clause); map tiles © OpenStreetMap contributors.
