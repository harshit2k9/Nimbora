# Deploying Nimbora free

This guide deploys the Nimbora Streamlit app with no paid services and no API keys.

The app has two layers:

- **Public pages (live):** home page and Plan My Day call the free Open-Meteo air-quality API
  (CAMS modelled pollutant concentrations at the chosen monitoring area, converted to CPCB AQI).
  No key or account is needed. If the internet is unavailable, the home page falls back to the
  saved CPCB snapshot.
- **Research pages:** use the saved CPCB dataset snapshot (latest AQI 30 November 2026, 23:00
  IST) and saved models. They open from the top bar on every page, together with all public
  features.

The public home page uses custom Streamlit styling and `.streamlit/config.toml` hides the default
sidebar (`showSidebarNavigation = false`), so visitors see a clean page with only a city/area picker.

## What the app needs

The training repo keeps large files out of Git (`models/`, `data/interim/`, `data/processed/`).
The app cannot train models when it starts. So a **slim app bundle** is built and committed under
`deploy/`:

| Bundle part | What it is | Size |
|---|---|---|
| `deploy/app/` | app entry point, all user pages, top bar and components (incl. `live.py`) | tiny |
| `deploy/.streamlit/` | theme and hidden-sidebar config | tiny |
| `deploy/nimbora/` | Python package needed at runtime | tiny |
| `deploy/data/interim/hourly_panel_2023..2026.parquet` | rounded hourly observations for history charts (14 columns) | 36-43 MB each |
| `deploy/data/processed/app_features_recent.parquet` | feature rows for the last 9 days only (75,950 rows) | 6.5 MB |
| `deploy/data/processed/app_*.parquet`, `pollution_episodes.parquet`, `eval/` | latest state, anomaly events, episodes, per-station errors and test predictions (+6 h) | about 20 MB |
| `deploy/models/forecasting/aqi/exp_temporal/` | XGBoost point models and metadata | about 85 MB |
| `deploy/models/forecasting/pm25/exp_temporal/` | XGBoost PM2.5 point models and metadata | about 20 MB |
| `deploy/reports/` | metrics CSVs/JSONs and data-quality report | under 1 MB |

The rebuilt bundle has 84 files and is about 258 MB. Every file is under 50 MB; the largest file
is 43.4 MB (well under GitHub's 100 MB limit), so no Git LFS is needed.

It does **not** include `features.parquet` (1.2 GB), raw bulk data, the Gaussian anomaly joblib,
Random Forest / Linear Regression models, or the anomaly parquet.

### Code changes that make the bundle work

- `latest_feature_row` in `src/nimbora/models/predict.py` reads `features.parquet` if present and
  falls back to `data/processed/app_features_recent.parquet` (same schema, last 9 days) when it is
  absent. Latest forecasts and "Choose a timestamp" origins (last 7 days) still work.
- `station_panel` reads every `hourly_panel*.parquet` file in `data/interim/`, so the bundle can
  split history by year. `high_pollution_windows` prefers the compact Parquet table.
- The Historical Analysis download builds station name/state/city from `stations.csv` instead of
  expecting those columns in every history row.
- Each app file appends the project root to `sys.path`, so the bundle's top-level `nimbora/`
  package is found when the app runs from the bundle folder.
- The Model Performance page uses the slim `test_predictions_h6.parquet` (7 columns) in the bundle.
- The app reads the 90% error range from `error_q90` in the model metadata. Forecasts use only
  the point XGBoost models.
- The research pipeline uses only algorithms from the Coursera Machine Learning Specialization:
  Linear Regression, Random Forest and XGBoost for forecasting, and Gaussian (normal-distribution)
  anomaly detection for spikes. Feature importance is XGBoost's built-in gain.

### Rebuild the bundle

With the pipeline artefacts present (models, processed tables and `hourly_panel.parquet`):

```bash
python scripts/build_app_bundle.py
```

The script recreates `deploy/` from scratch. Run from the repository root.

## Option 1: Streamlit Community Cloud (free, recommended)

The live app for this project is `https://nimbora.streamlit.app`, deployed from this GitHub repo
on Streamlit Community Cloud. If it is already deployed from `main` with main file
`deploy/app/streamlit_app.py`, merging the latest changes into `main` is enough: Streamlit Cloud
automatically rebuilds the app. You can also open the app menu (⋮) and click **Reboot app**.

To create the app from scratch:

1. Push or merge the repository to `main`.
2. Sign in at https://share.streamlit.io with your GitHub account (`harshit2k9`).
3. Click **Create app** and choose **Deploy a public app from GitHub**.
4. Fill in the fields:
   - Repository: `harshit2k9/Nimbora`
   - Branch: `main`
   - Main file path: `deploy/app/streamlit_app.py`
5. Open **Advanced settings** and pick Python version **3.12**.
6. Click **Deploy**. The first build takes a few minutes: Cloud installs packages from the root
   `requirements.txt` (pandas, numpy, pyarrow, polars, scikit-learn, xgboost, plotly, streamlit,
   PyYAML, requests, ...). No secrets are needed.
7. Wait for the home page to load. The URL has the form `https://<app-name>.streamlit.app`.

Notes:
- Free limits from Streamlit's docs: about 690 MB to 2.7 GB RAM and up to 2 CPU cores. The app
  caches live API calls for 15 minutes (`st.cache_data(ttl=900)`), so normal browsing makes few
  external requests.
- Apps go to sleep after 12 hours without visits. A visitor wakes the app with one click.
- Streamlit Cloud needs outbound internet for live data (Open-Meteo). If the live call fails, the
  home page shows the saved CPCB snapshot and a warning.
- Streamlit Cloud can also deploy a separate repository that contains only the contents of
  `deploy/`. In that case the main file is `app/streamlit_app.py`.

## Option 2: Hugging Face Spaces (not free for Streamlit now)

Hugging Face deprecated its built-in Streamlit SDK on 30 April 2025. Streamlit apps on Hugging
Face now run as Docker Spaces, and a new Docker Space on the free CPU tier needs a paid PRO plan
(about $9 per month). So this is no longer a free option.

## Other hosts

Freebuff Sites hosts static sites and JavaScript/WASM workers only. It cannot run a Python server
such as Streamlit, so this slim bundle cannot run there as-is.

## Run the bundle locally

To check the exact copy that gets deployed:

```bash
cd deploy
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app/streamlit_app.py
```

Use `--server.enableCORS false --server.enableXsrfProtection false` only when the app runs behind
a preview proxy that rewrites the Host header. Public hosts such as Streamlit Cloud do not need
these flags.

## Verification done for this bundle

- Built with `python scripts/build_app_bundle.py`: 85 files, 257.7 MB, largest file 43.4 MB.
- Started from the repository root with main file `deploy/app/streamlit_app.py` (same setup as
  Streamlit Cloud, Python 3.12, clean virtual environment without the editable package).
- Browser checks: home page loaded live Open-Meteo data (Delhi, updated 24 Dec 2026 11:30 IST,
  AQI 416, pollutant cards, 24-hour chart, live 30-city map), no sidebar and no Streamlit
  exceptions. The top bar on every page shows links to all nine pages, highlights the current page,
  stays visible when the page scrolls and is not covered by the Streamlit header (the header is hidden).
- The selected city and monitoring area persist across top-bar navigation through the `station` URL
  query parameter. **Use my location** is shown on Home, Plan My Day, Forecast, Station Explorer,
  Spike Intelligence, Historical Analysis and Safer-Time Planner. It asks the browser for location
  permission, finds the nearest monitoring centre in memory and selects it; the coordinates are not saved.
- All technical pages loaded with no Streamlit exceptions and no sidebar: Plan My Day, Forecast,
  Station Explorer, Spike Intelligence, Historical Analysis, Safer-Time Planner,
  Model Performance and About & Data Sources.
- Plan My Day page returned a recommended 2-hour window, a forecast chart and a 23-window ranking.
- Unit tests: 22 passed (`pytest -q`).
