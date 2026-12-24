# Architecture and data flow

```
CPCB repositories (via Vonter/india-cpcb-aqi)      xKDR station locations
        |                                                   |
        v                                                   v
 [1] Acquisition  src/nimbora/data/acquire.py  -----> data/raw/*.parquet, stations.csv, source_metadata.json
        |
        v
 [2] Validation   src/nimbora/data/validate.py -----> reports/data_quality/
        |
        v
 [3] Cleaning     src/nimbora/data/clean.py    -----> data/interim/hourly_panel.parquet
        |
        v
 [4] Features     src/nimbora/features/         -----> data/processed/features.parquet
        |
        +--> [5] Training      src/nimbora/models/train.py      --> models/forecasting/**, reports/metrics/*
        +--> [6] Anomaly       src/nimbora/models/anomaly.py    --> models/anomaly/**, data/processed/anomaly_scores.parquet,
        |                                                           pollution_episodes.parquet, reports/metrics/anomaly_eval.json
        +--> [7] Importance     src/nimbora/models/importance.py  --> reports/metrics/feature_importance_h{6,24}.csv
        |
        v
 [8] App assets  src/nimbora/app_assets.py    -----> data/processed/app_latest_state.parquet, app_anomaly_events.parquet
        |
        v
 [9] Application app/streamlit_app.py + app/pages/*  (public pages call free Open-Meteo live data;
        |                                            research pages load saved artefacts; no retraining)
        v
 [10] Free host (Streamlit Community Cloud) <-- deploy/ slim bundle built by scripts/build_app_bundle.py
```

## Layer responsibilities

| Layer | Module | Responsibility | Output |
|---|---|---|---|
| Acquisition | `nimbora.data.acquire` | Download all-India CPCB bulk files if missing; apply station coverage rule; unpivot AQI; aggregate 15-min data to IST hours in bounded station chunks | Raw station-level Parquet, station directory, provenance JSON with SHA-256 |
| Validation | `nimbora.data.validate` | Schema, duplicate, range, negative-value, sortedness, coordinate checks; missingness by year | Data-quality JSON and coverage CSV |
| Cleaning | `nimbora.data.clean` | Build complete hourly grid; merge year-boundary duplicate hours; join observations; no imputation | Hourly panel |
| Features | `nimbora.features.build_features` | Per-station causal lags, rolling statistics, rate-of-change, pollutant, weather, calendar and static features; raw future targets | Model matrix Parquet |
| Training | `nimbora.models.train` | Chronological split with embargo; baselines; Linear Regression, Random Forest, XGBoost (Coursera ML Specialization); geographic holdouts; ablations; PM2.5; masking robustness | Models and metric tables |
| Prediction | `nimbora.models.predict` | Load saved XGBoost models; trajectory forecasts; 90% error range from 2025 validation errors; XGBoost gain importance | Forecasts for app and tests |
| Anomaly | `nimbora.models.anomaly` | Per-station normalization + Gaussian (normal-distribution) anomaly detection; severity bands; sustained episodes; heuristic evaluation | Scores, episodes, metadata |
| Live data | `app/components/live.py` | Free Open-Meteo air-quality API (CAMS model) at station coordinates, converted to CPCB AQI | Public home + Plan My Day |
| Importance | `nimbora.models.importance` | Built-in XGBoost gain importance for the saved +6 h and +24 h models; used by the app and paper | Feature-importance CSV |
| Application | `app/` | Public home (live AQI, 24 h outlook, live city map), Plan My Day, and all feature pages linked from the top bar on every page | Streamlit app |

## Runtime behaviour

- The app loads saved models and metadata at startup (cached). It never trains.
- Feature rows for forecasting come from `data/processed/features.parquet`, which contains only
  causal features, so a forecast at origin *t* uses only observations at or before *t*.
- If a station has no feature row or models are missing, the page shows an error state and
  other pages continue to work.
- The 90% error range is the prediction plus/minus the stored 90th percentile of 2025 validation
  absolute errors (`error_q90` in the model metadata). Feature importance is XGBoost's built-in gain.
- Public pages call the Open-Meteo air-quality API (no key) for live data and fall back to the
  saved CPCB snapshot when the network fails. Research pages use the saved snapshot only.
- All timestamps are IST.

## Reproducibility

- Fixed random seed 42 for sampling, Random Forest and XGBoost.
- All intermediate artefacts are persisted to Parquet/JSON/CSV.
- `python -m nimbora.cli all` rebuilds everything from the public sources; individual stages can
  be run with `acquire`, `validate`, `panel`, `features`, `train`, `anomaly`, `importance`.
- `python -m nimbora.app_assets` rebuilds the small application tables.
