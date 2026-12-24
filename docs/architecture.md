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
        +--> [7] Explainability src/nimbora/explainability/      --> reports/metrics/shap_*, reports/figures/shap_*
        |
        v
 [8] App assets  src/nimbora/app_assets.py    -----> data/processed/app_latest_state.parquet, app_anomaly_events.parquet
        |
        v
 [9] Application app/streamlit_app.py + app/pages/*  (loads saved artefacts only; no retraining)
```

## Layer responsibilities

| Layer | Module | Responsibility | Output |
|---|---|---|---|
| Acquisition | `nimbora.data.acquire` | Download all-India CPCB bulk files if missing; apply station coverage rule; unpivot AQI; aggregate 15-min data to IST hours in bounded station chunks | Raw station-level Parquet, station directory, provenance JSON with SHA-256 |
| Validation | `nimbora.data.validate` | Schema, duplicate, range, negative-value, sortedness, coordinate checks; missingness by year | Data-quality JSON and coverage CSV |
| Cleaning | `nimbora.data.clean` | Build complete hourly grid; merge year-boundary duplicate hours; join observations; no imputation | Hourly panel |
| Features | `nimbora.features.build_features` | Per-station causal lags, rolling statistics, rate-of-change, pollutant, weather, calendar and static features; raw future targets | Model matrix Parquet |
| Training | `nimbora.models.train` | Chronological split with embargo; baselines; LR/RF/XGB; quantile models and CQR; geographic holdouts; ablations; PM2.5; masking robustness | Models and metric tables |
| Prediction | `nimbora.models.predict` | Load saved models; trajectory forecasts; conformal intervals; local attribution | Forecasts for app and tests |
| Anomaly | `nimbora.models.anomaly` | Robust scaling + Isolation Forest on causal features; severity bands; sustained episodes; heuristic evaluation | Scores, episodes, metadata |
| Explainability | `nimbora.explainability.explain` | Global mean |SHAP| and local SHAP examples on 2026 test data | CSV/JSON/figures |
| Application | `app/` | Overview, Forecast, Station Explorer, Spike Intelligence, Historical Analysis, Safer-Time Planner, Model Performance, About | Streamlit dashboard |

## Runtime behaviour

- The app loads saved models and metadata at startup (cached). It never trains.
- Feature rows for forecasting come from `data/processed/features.parquet`, which contains only
  causal features, so a forecast at origin *t* uses only observations at or before *t*.
- If a station has no feature row or models are missing, the page shows an error state and
  other pages continue to work.
- Prediction intervals are derived from stored CQR calibration quantiles; local explanations are
  computed on demand with SHAP `TreeExplainer`.
- All dataset timestamps are IST. The app labels its runs as dataset-based/offline because no
  live API key is configured.

## Reproducibility

- Fixed random seed 42 for sampling, Isolation Forest, Random Forest and XGBoost.
- All intermediate artefacts are persisted to Parquet/JSON/CSV.
- `python -m nimbora.cli all` rebuilds everything from the public sources; individual stages can
  be run with `acquire`, `validate`, `panel`, `features`, `train`, `anomaly`, `explain`.
- `python -m nimbora.app_assets` rebuilds the small application tables.
