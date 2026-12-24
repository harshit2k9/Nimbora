# Deploying Nimbora free

This guide deploys the Streamlit app with no paid services. The app runs on an offline dataset
snapshot (latest AQI 30 November 2026, 23:00 IST). It does not need live API keys.

## What the app needs

The training repo keeps large files out of Git (`models/`, `data/interim/`, `data/processed/`).
The app cannot train models when it starts. So a **slim app bundle** is built and committed under
`deploy/`:

| Bundle part | What it is | Size |
|---|---|---|
| `deploy/app/` | app entry point, pages and components | tiny |
| `deploy/nimbora/` | Python package needed at runtime | tiny |
| `deploy/data/interim/hourly_panel_2023..2026.parquet` | rounded hourly observations for history charts (14 columns) | 36-43 MB each |
| `deploy/data/processed/app_features_recent.parquet` | feature rows for the last 9 days only (75,950 rows) | 6.5 MB |
| `deploy/data/processed/app_*.parquet`, `pollution_episodes.parquet`, `eval/` | latest state, anomaly events, episodes, per-station errors and test predictions (+6 h) | about 20 MB |
| `deploy/models/forecasting/aqi/exp_temporal/` | XGBoost point and quantile models, metadata | about 85 MB |
| `deploy/models/forecasting/pm25/exp_temporal/` | XGBoost PM2.5 models, metadata | about 20 MB |
| `deploy/reports/` | metrics CSVs/JSONs and data-quality report | under 1 MB |

Total: 94 files, about 299 MB. The largest file is 43 MB (GitHub's limit is 100 MB per file;
free hosts accept this bundle without Git LFS, and the 50 MB recommendation is met too).

It does **not** include `features.parquet` (1.2 GB), raw bulk data, Isolation Forest joblib,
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

### Rebuild the bundle

With the pipeline artefacts present (models, processed tables and `hourly_panel.parquet`):

```bash
python scripts/build_app_bundle.py
```

The script recreates `deploy/` from scratch. Run from the repository root.

## Option 1: Streamlit Community Cloud (recommended, free)

The repository is ready for this option. The `deploy/` bundle (94 files, about 299 MB) is on the
branch `freebuff/42b1247dd6db0667e7997620` and in PR #1. Every file is under 50 MB, so Git LFS is
not needed. No secrets are needed.

1. Merge PR #1 into `main` on GitHub: open https://github.com/harshit2k9/Nimbora/pull/1, click
   **Merge pull request**, then **Confirm merge**. The bundle must be on `main` for the steps below.
2. Sign in at https://share.streamlit.io with your GitHub account (`harshit2k9`).
3. Click **Create app** and choose **Deploy a public app from GitHub** (the button may say
   **Yup, I have an app**).
4. Fill in the fields:
   - Repository: `harshit2k9/Nimbora`
   - Branch: `main`
   - Main file path: `deploy/app/streamlit_app.py`
5. Open **Advanced settings** and pick Python version **3.12** (the version used for testing).
6. Click **Deploy**. The first build takes a few minutes: Cloud installs the packages from the
   root `requirements.txt`, which includes all runtime packages (pandas, numpy, pyarrow, polars,
   scikit-learn, xgboost, shap, plotly, streamlit, PyYAML).
7. Wait for the overview page to load. The URL has the form
   `https://<app-name>.streamlit.app`. You can change the subdomain in the app settings.

Notes:
- Free limits from Streamlit's docs: about 690 MB to 2.7 GB RAM and up to 2 CPU cores. In local
  testing the bundle used about 1.1 GB RAM after all 8 pages were opened. That fits, but if the
  app shows a resource-limit message, reboot it from the Streamlit Cloud dashboard.
- Apps go to sleep after 12 hours without visits. A visitor wakes the app with one click.
- The app finds files relative to `deploy/` and does not depend on the working folder. It was
  tested in a browser from the repo root with main file `deploy/app/streamlit_app.py`: all 8 pages
  loaded with no errors.
- Streamlit Cloud can also deploy a separate repository that contains only the contents of
  `deploy/`. In that case the main file is `app/streamlit_app.py`.

## Option 2: Hugging Face Spaces (not free for Streamlit now)

Hugging Face deprecated its built-in Streamlit SDK on 30 April 2025. Streamlit apps on Hugging
Face now run as Docker Spaces, and a new Docker Space on the free CPU tier needs a paid PRO plan
(about $9 per month). So this is no longer a free option. `deploy/README.md` no longer has Hugging
Face Space metadata.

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
a preview proxy that rewrites the Host header. Public hosts such as Spaces and Streamlit Cloud do
not need these flags.

## Verification done for this bundle

- Built with `python scripts/build_app_bundle.py`: 94 files, 298.8 MB, largest file 43.4 MB.
- Installed `deploy/requirements.txt` in a fresh virtual environment (no editable package) and
  started the app from `deploy/`. All 8 pages loaded in a browser with no errors.
- Started the app from the repository root with main file `deploy/app/streamlit_app.py` (the same
  setup as Streamlit Cloud, Python 3.12). All 8 pages loaded in a browser with no errors; memory
  was about 1.1 GB after all pages were opened.
- Browser controls checked: past timestamp slider, PM2.5 toggle, forecast horizon, Safer Time
  Planner window duration and interval-width limit, Model Performance selectors and tabs.
- Forecast intervals are clipped to valid ranges (PM2.5 >= 0, AQI 0-500).
- Past-origin forecast (2026-11-28 12:00) returned a full 62-feature row and a 5-horizon AQI
  trajectory; PM2.5 forecast at +6 h also returned values with intervals.
- Main repository tests: 22 passed (prediction tests 3 passed after the interval fix).
