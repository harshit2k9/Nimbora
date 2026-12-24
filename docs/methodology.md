# Methodology

## 1. Data

- **Source:** all-India CPCB 15-minute station measurements and official hourly AQI reports,
  obtained from the Vonter/india-cpcb-aqi mirror of the CPCB Data Repository and CPCB AQI
  Repository (ODbL 1.0). Station coordinates come from xKDR Air-Quality-Database (CC-BY 4.0).
- **Period:** 1 Jan 2023 00:00 IST to 30 Nov 2026 23:00 IST for AQI (the AQI repository ends
  30 Nov 2026); 15-minute measurements extend to 16 Dec 2026 and are cut to the panel period.
- **Timezone:** all timestamps are IST (UTC+05:30). 15-minute UTC timestamps are shifted by
  +05:30 and floored to the IST clock hour.
- **Station inclusion rule:** at least 50% hourly AQI coverage in every calendar year 2023, 2024,
  2025 and 2026 (to 30 Nov), and at least 60% coverage overall. Result: **350 stations in 25
  states/UTs and 180 cities**. Stations with insufficient history were excluded; coverage values
  for every station are in `reports/data_quality/station_coverage.csv`.
- **Hourly aggregation:** an hourly mean needs at least 2 of 4 fifteen-minute readings; rainfall
  is summed; wind direction uses a circular mean. Partial hourly aggregates at year boundaries
  (same station-hour produced from two adjacent annual files) are merged by averaging.
- **Data quality:** duplicate station-hours, range checks (AQI 0-550, non-negative
  concentrations, humidity 0-100, wind direction 0-360, etc.), coordinate bounds and missingness
  are reported in `reports/data_quality/data_quality_report.json`. Suspicious values are flagged,
  not silently deleted.
- **AQI target:** official source-provided CPCB hourly AQI (CPCB National AQI, 0-500). Not
  recalculated. See `config/aqi_standard_notes.md`.

## 2. Feature engineering (leakage safe)

Each training row is a station at origin time *t*. All features use data at or before *t*:

- **Causal fills:** AQI forward-filled up to 6 hours; pollutant and weather values up to 3 hours.
  Longer gaps stay missing; `aqi_age_h`, `aqi_obs_frac_24/72` and `weather_missing_frac_24` expose
  data availability.
- **AQI features:** lags 1, 2, 3, 6, 12, 24 h; differences over 1, 3, 6, 24 h; rolling mean
  (6, 12, 24, 72 h), std/min/max (24 h); observed fractions.
- **Pollutant features:** current values and lags/rolling means for PM2.5, PM10, NO2, SO2, CO, O3
  and NH3, plus PM2.5/PM10 ratio and PM2.5 observed fraction.
- **Weather features:** CPCB station temperature, humidity, wind speed and direction (sine/cosine),
  rainfall, 24 h rolling means, 6 h rainfall sum, weather missingness.
- **Calendar:** sine/cosine hour, day of week, month, day of year; weekend flag.
- **Static:** station latitude and longitude (enables geographic learning and is ablated).
- **Targets:** raw observed AQI (and PM2.5) at *t + h* for h in {1, 3, 6, 12, 24}. Never imputed.
- **Isolation test:** corrupting future observations leaves all features at earlier origins
  unchanged (`tests/test_no_temporal_leakage.py`).

## 3. Targets and horizons

Primary target: observed AQI at t + h for h in {1, 3, 6, 12, 24} hours. One direct model per
horizon. Secondary target: PM2.5 concentration (µg/m³), same horizons and feature set.

## 4. Splits and evaluation design

- **Chronological (temporal) split:** train 1 Jan 2023 - 31 Dec 2024, validation 1 Jan - 31 Dec
  2025, test 1 Jan - 30 Nov 2026. An h-hour embargo removes origins whose target falls inside the
  next split (train origins require t + h <= 2024-12-31 23:00, validation origins require
  t + h <= 2025-12-31 23:00).
- **Origin sampling for fitting:** deterministic hourly stride (train every 4th hour, validation
  every 2nd hour) across all stations; the test set uses every hour with an observed target. All
  models and baselines are evaluated on the same test rows per horizon.
- **Geographic holdouts** (seed 42): 20% of stations (unseen-station) and 20% of cities
  (unseen-city) are removed from training and validation; models are tested on those stations'
  2026 data. Training uses seen stations/cities only (2023-2024, validation 2025).
- **Preprocessing:** Linear Regression uses median imputation and standard scaling fitted on
  training rows only. Tree models handle missing values natively. Nothing is fitted on validation
  or test data for feature construction.

## 5. Models

| Model | Role | Notes |
|---|---|---|
| Persistence | Baseline | Prediction = latest observed AQI at origin (`aqi_last_obs`) |
| Seasonal naive | Baseline | Value observed 24 h before the target time (fallback: latest observed value) |
| Climatology | Baseline | Station x target-month x target-hour mean fitted on 2023-2024; hierarchical fallback to state x month x hour and global month x hour (used for unseen stations) |
| Linear Regression | Interpretable regression | Median imputation + scaling fitted on training rows |
| Random Forest | Nonlinear ensemble | 120 trees, depth 18, leaf 40, features 0.5, fitted on a systematic 350,000-row subsample |
| XGBoost | Primary model | Histogram trees, early stopping on a 250-300k validation subsample; candidate configurations compared on horizon-6 validation MAE (grid in `train.py`); selected configuration B (max_depth 8, learning_rate 0.05, min_child_weight 30, subsample 0.8, colsample_bytree 0.7) |

Hyperparameter selection uses validation MAE only; the test year is untouched until final
evaluation. A more complex model is only used where it improves validation performance.

## 6. Uncertainty quantification

- **CQR (conformalized quantile regression):** two extra XGBoost models per horizon with
  `reg:quantileerror` at α/2 = 0.05 and 1 - α/2 = 0.95, trained on a 250,000-row systematic
  training subsample with fixed rounds (min(best point iteration + 1, 200), learning rate 0.08).
  Conformity scores E = max(q_lo - y, y - q_hi) on 2025 validation rows; Q is the finite-sample
  (n+1)(1-α)/n quantile. Test interval: [q_lo - Q, q_hi + Q].
- **Split conformal:** symmetric interval y_hat ± Q_abs with Q_abs the conformal quantile of
  validation absolute residuals.
- **Evaluation:** empirical coverage, mean width, Winkler score (α = 0.10) on the 2026 test set;
  target coverage 0.90.
- **Observed result:** both methods reach about 0.91 coverage. Split conformal is much narrower
  and has the lower Winkler score at +1, +3 and +6 h (for example 34.2 vs 61.0 AQI points width
  and 57.0 vs 70.2 Winkler at +6 h); CQR has the lower Winkler score at +12 and +24 h despite
  being wider. The quantile models used a bounded 200-round budget, so this is reported as a
  mixed result rather than a general advantage for CQR.
- **PM2.5:** split-conformal symmetric intervals.

## 7. Statistical comparisons

Diebold-Mariano tests on paired 2026 test errors (absolute and squared loss) with Newey-West
long-run variance (lag h - 1) and the Harvey-Leybourne-Newbold small-sample correction.
Reported pairs: XGBoost vs each baseline and vs Random Forest / Linear Regression, plus
Random Forest and Linear Regression vs persistence.

## 8. Ablations and robustness

- **Feature-group ablations (horizons 6 and 24):** full, minus weather, minus pollutants, minus
  static coordinates, lags + calendar + static only, AQI-only. Trained with the selected XGBoost
  configuration on an every-16th-hour origin stride.
- **Missing-data robustness:** 45 stations (deterministic every-8th selection). Origin AQI history
  before the test period is randomly masked at rates 0/25/50/75%; features are recomputed from
  masked history (targets remain the true observations); the saved horizon-6 and horizon-24
  XGBoost models are evaluated on 2026 test rows.
- **Episode and rapid-change error analysis:** test error by target AQI category, rapid rise
  (target >= origin + 50), input staleness, and season; model compared with persistence.

## 9. Anomaly detection (Spike Intelligence)

- **Features (causal):** AQI level (forward-fill limit 3 h), 1 h and 3 h change, 24 h rolling
  mean and standard deviation, PM2.5/PM10 ratio, hour and month sine/cosine, data gap (capped 24 h).
- **Normalisation:** continuous anomaly features are standardised per station using the median
  and IQR (or standard deviation when IQR is zero) of the station's 2023-2024 rows. A high score
  therefore means "unusual for this station" rather than "high relative to the national median".
- **Model:** RobustScaler + IsolationForest (150 trees, contamination 0.02, max_samples 200,000)
  fitted on a 200,000-row sample of 2023-2024 rows. Thresholds: flag = 98th percentile of 2025
  held-out scores (not in-sample training scores, which are optimistic because every training
  point is in-bag); moderate = 98th, high = 99.5th percentile. The resulting flag rate is about
  1.6-1.9% per year.
- **Sustained episode:** at least 6 consecutive hours at observed AQI >= 201 (Poor or worse).
  Anomalous readings inside episodes are labelled "sustained pollution episode"; others
  "isolated unusual reading".
- **Evaluation:** against a rule-based heuristic reference on 2026 (3 h AQI change >= 60 with
  AQI >= 150, or AQI >= station training-period 99.5th percentile). This is not ground truth.

## 10. Explainability

SHAP `TreeExplainer` on the saved temporal XGBoost models (horizons 6 and 24). Global importance
is mean |SHAP| on a 12,000-row random sample of 2026 test rows. Local examples use the highest-AQI
observed Delhi test row. Attribution describes model behaviour, not physical causation.

## 11. Reproducibility

- Python 3.12, pinned libraries in `requirements.txt`; seed 42.
- Bulk source files are downloaded only if missing; SHA-256 checksums are stored in
  `data/raw/source_metadata.json`.
- Run order: `python -m nimbora.cli acquire`, `validate`, `panel`, `features`, `train`,
  `anomaly`, `explain`, then `python -m nimbora.app_assets`.
