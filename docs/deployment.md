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

## Option 1: Hugging Face Spaces (recommended, free)

1. Create a free account at https://huggingface.co and open **New Space**.
2. Name it (for example `nimbora`), choose **SDK: Streamlit**, hardware **CPU basic (free)**,
   visibility **Public**, and create it.
3. Upload the **contents of `deploy/`** to the Space repository (not the `deploy` folder itself).
   Either drag and drop the files in the Space's **Files** tab, or push with Git:

   ```bash
   cd deploy
   git init
   git lfs install
   git add .
   git commit -m "Deploy Nimbora app bundle"
   git remote add space https://huggingface.co/spaces/<your-username>/nimbora
   git push space main
   ```

   `deploy/README.md` already has the Space metadata header (`sdk: streamlit`,
   `app_file: app/streamlit_app.py`). Spaces use `deploy/requirements.txt` (runtime packages only).
4. The Space builds and starts by itself. The public URL has the form
   `https://<your-username>-nimbora.hf.space`.

Notes:
- Free CPU Spaces sleep after a period without visits and wake on the next visit (start-up takes
  about 30-60 seconds).
- Memory use is about 1-1.5 GB while loading data; the free CPU tier provides 16 GB and 2 vCPUs.
- `deploy/config/config.yaml` finds paths relative to the bundle folder, so no environment
  variables are needed.

## Option 2: Streamlit Community Cloud (free)

The `deploy/` bundle is committed in this repository and every file is under 50 MB. After the
branch with the bundle is merged into `main`:

1. Sign in at https://share.streamlit.io with GitHub.
2. Choose **Create app** and select repository `harshit2k9/Nimbora`, branch `main`.
3. Set **Main file path** to `deploy/app/streamlit_app.py`.
4. Python version: 3.12. Requirements come from the repository root `requirements.txt`, which
   includes all runtime packages (pandas, numpy, pyarrow, polars, scikit-learn, xgboost, shap,
   plotly, streamlit, PyYAML).
5. Click **Deploy**. The app URL has the form `https://<app-name>.streamlit.app`.

Notes:
- Community Cloud apps sleep after idle time and wake on visit.
- Free apps have about 1 GB RAM. The slim bundle fits; the first page load takes 10-30 seconds.
- No secrets are needed.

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
- Past-origin forecast (2026-11-28 12:00) returned a full 62-feature row and a 5-horizon AQI
  trajectory; PM2.5 forecast at +6 h also returned values with intervals.
- Main repository tests: 22 passed.
