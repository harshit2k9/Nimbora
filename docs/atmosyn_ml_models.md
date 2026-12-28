# AtmoSyn ML models and evaluation

AtmoSyn does not train new models and does not replace the Nimbora pipeline. The trained artefacts in `models/` remain the source of truth. The saved temporal XGBoost trees are exported to compact binaries (`scripts/export_live_models.py`) and **evaluated live inside the Cloudflare Worker at request time** on live Open-Meteo inputs. `scripts/export_atmosyn_data.py` also runs snapshot batch inference for research comparison and validation. The Python package keeps the name `nimbora` for reproducibility.

## Forecasting models

- **Algorithm family:** XGBoost (Coursera Machine Learning Specialization, Course 2), one direct model per horizon, kept from Nimbora. Linear Regression and Random Forest baselines remain in the research code and metrics.
- **Targets:** official CPCB hourly AQI (index) and observed PM2.5 (µg/m³).
- **Horizons:** 1, 3, 6, 12 and 24 hours (10 models per target family as in Nimbora: 5 AQI + 5 PM2.5 point models).
- **Features:** 62 leakage-safe causal features per station-hour (lags, rolling statistics, calendar/time, weather and pollutant inputs). Feature engineering is unchanged from Nimbora.
- **Splits:** chronological — train 2023–2024, validation 2025, test 2026-01-01 to 2026-11-30 — with an h-hour embargo so no target crosses a split boundary. Geographic holdouts: 70 unseen stations and 36 stations in 20 unseen cities (seed 42).
- **Offline uncertainty range:** 90% range = prediction ± the 90th percentile of absolute errors on the 2025 CPCB-observation validation year. This is valid only for the original CPCB-observation evaluation domain.
- **Live inference in AtmoSyn:** `/api/forecast` fetches the past 5 days of live Open-Meteo hourly CAMS pollutants (converted to CPCB AQI) and weather for the station coordinates, builds the 62 causal features for the current IST hour in `src/live_model.js`, and evaluates the exact saved XGBoost trees (up to each model's best_iteration) in the Worker. The former 2025 CPCB-validation q90 is not applied to live CAMS inputs. Live prediction bounds remain unavailable until a separate CAMS-to-CPCB transfer calibration has been evaluated. Node CPU time for all five horizons is about 7.5 ms (AQI) and 2.4 ms (PM2.5). Responses are edge-cached up to 15 minutes. The batch snapshot endpoint `/api/forecast/snapshot` remains for research comparison (origin 30 Nov 2026, 23:00 IST).

### Migration validation
`scripts/export_atmosyn_data.py` compares each snapshot forecast with a fresh call to the original `NimboraForecaster` / `latest_feature_row` on the same inputs. Result (`reports/atmosyn_model_validation.json`): `status: ok`, max absolute difference 0.00495 for AQI and 0.00494 for PM2.5 (JSON rounding only).

For live inference, `scripts/export_live_models.py` validates the ASM1 traversal against `xgboost` predictions, and `scripts/make_live_feature_fixture.py` + `tests/node/live_model.test.mjs` validate the JS feature builder against `build_station_features` on a synthetic 140-hour panel with missing values. The original model JSON files stay in the Python repository; only the compact binaries (9.5 MB total) are served as Worker assets.

## Anomaly detection

- **Model:** multivariate Gaussian (normal-distribution) anomaly detection (Coursera ML Specialization, Course 3) on 11 causal features, normalised per station. No Isolation Forest is used.
- **Training:** fitted on 2023–2024 only (200,000 training rows) with 2% contamination; thresholds calibrated on 2025 held-out scores: flagged at 36.45, high severity at 121.22. Score = negative log-likelihood (higher = more unusual).
- **Events:** 196,336 flagged rows across stations; 25,650 rows inside sustained episodes. **Episode rule:** at least 6 consecutive hours at AQI ≥ 201; rows outside such runs are labelled "Isolated reading". Isolated anomalies can be sensor faults or genuine short spikes.
- **Reference evaluation (2026, heuristic, not ground truth):** precision 0.140, recall 0.374, F1 0.203 against a rule-based heuristic reference (AQI change over 3 h ≥ 60 with AQI ≥ 150, or AQI ≥ station training-period 99.5th percentile). These numbers are labelled as heuristic reference in the UI.
- **UI:** map coloured by maximum score, stacked timeline by severity, filters (state, city, station, dates, severity), top-50 ranked event picker with baseline comparison, episodes table, counts by station/year.

## Explainability

- **Actual method preserved:** built-in XGBoost **gain** feature importance of the saved models, per target and horizon (`src/nimbora/models/importance.py`, exported to `explain.json`). The Explainable AI page shows top inputs, the metric table by model and horizon, geographic holdouts, ablation and robustness results, and the station forecast with its inputs.
- **No SHAP:** the original Nimbora repository contains no SHAP implementation and no SHAP values. AtmoSyn does not add fictional SHAP values or claim SHAP. The page states this explicitly. If SHAP is required later, it must be computed by a new Python pipeline step from the saved models (TreeSHAP), exported as real per-prediction contributions, and labelled as such.

## Evaluation methodology

Metrics exported in `public/data/metrics.json` and shown in the UI and `reports/`:

- **Temporal test (2026):** MAE, RMSE, R², bias per target and horizon; comparison with persistence, seasonal naive and climatology baselines.
- **Interval metrics:** 90% range coverage, mean width, Winkler score.
- **Geographic holdouts:** unseen stations and unseen cities.
- **Ablation and robustness:** feature-group ablation, noise/perturbation robustness, Diebold–Mariano tests (kept from Nimbora).
- **Per-station errors:** MAE per station used in the Explainable AI performance views.
- **Data quality and source metadata:** from Nimbora reports.

Full methodology, tables and the research paper remain in `docs/methodology.md`, `reports/model_card.md` and `paper/`.

## Known ML limitations

- Live forecasts currently apply saved models trained on CPCB station observations to live Open-Meteo CAMS air-quality and weather inputs. This is a domain-transfer experiment, not yet an independently validated live-domain model. The 2025 CPCB validation interval is therefore suppressed for live predictions; no 90% coverage claim is made for CAMS inputs. The next modelling milestone is to build a time- and location-aligned CAMS/CPCB paired dataset, retrain and calibrate on chronological held-out periods, and publish live-domain metrics before restoring intervals. The batch snapshot forecast remains available at `/api/forecast/snapshot` for research comparison only.
- Station-level forecasts do not represent street-level exposure.
- Live CAMS values are modelled estimates converted to CPCB AQI, not official monitor observations.
- The heuristic anomaly reference is not ground-truth incident data.
- Windows/seasonal transfer limits are inherited from Nimbora; see `docs/limitations.md`.
