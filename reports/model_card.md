# Nimbora model card

## Model details
- **Name:** Nimbora AQI forecasting models (one XGBoost point model per horizon) and Nimbora Gaussian anomaly detector. Only algorithms from the Coursera Machine Learning Specialization are used: Linear Regression, Random Forest and XGBoost for forecasting; Gaussian anomaly detection for unusual readings.
- **Version:** 1.0 (dataset snapshot 1 January 2023 – 30 November 2026, IST).
- **Developed by:** Harshit Kumar, Nimbora Research Project.
- **Type:** Supervised tabular regression on causal station features (Linear Regression, Random Forest, gradient-boosted trees / XGBoost); unsupervised Gaussian anomaly detection.
- **Target:** CPCB National AQI (integer index, 0–500 scale as published) at +1, +3, +6, +12 and +24 hours. A secondary set of models forecasts observed PM2.5 in µg/m³.
- **Inputs:** 62 causal features at a station-hour: AQI lags and rolling statistics, co-located pollutant concentrations, co-located weather, calendar values and station coordinates. Details in `docs/data_dictionary.md`.
- **Not used as inputs:** future observations, other stations' current values, live API data, satellite or reanalysis data, land-use or emission inventories.

## Intended use
- Public information dashboards that show short-term station-level AQI forecasts with 90% intervals.
- Research benchmarking of spatiotemporal models on a chronological and geographic split.
- Screening unusual readings (anomaly scores) for review by analysts.
- **Not intended for:** clinical or individual health decisions, regulatory compliance, emission attribution, or any use where an erroneous forecast could cause harm. Station-level forecasts do not describe personal exposure.

## Training data and procedure
- **Data:** 350 CPCB monitoring stations in 25 states/UTs and 180 cities, selected by requiring ≥50% hourly AQI coverage in each of 2023, 2024, 2025 and 2026 (to 30 November) and ≥60% overall. Hourly AQI and pollutants come from the Vonter/india-cpcb-aqi mirror (ODbL 1.0); coordinates from xKDR Forum (CC-BY 4.0).
- **Splits:** train 2023–2024, validation 2025, test 2026-01-01 to 2026-11-30 with an h-hour embargo. Test uses every hour with an observed target.
- **XGBoost configuration:** histogram trees, max depth 8, learning rate 0.05, min child weight 30, subsample 0.8, column subsample 0.7, selected from three candidates on 2025 horizon-6 validation MAE. Early stopping on a training subsample. Test rows at +6 h: 2,536,425; training rows: 1,330,753; best iteration at +6 h: 784.
- **90% error range:** prediction ± Q, where Q is the 90th percentile of absolute errors on the 2025 validation year (two-sided, alpha 0.10). At +6 h, Q = 17.1 AQI points. The app does not use quantile or conformal models.
- **Anomaly detector:** Gaussian (normal-distribution) anomaly detection (Coursera ML Specialization, Course 3), multivariate Gaussian with covariance ridge 0.05, fitted on 200,000 rows from 2023–2024 (continuous features normalised per station with the 2023–2024 median and IQR); thresholds are the 98th / 98th / 99.5th percentiles of 2025 held-out scores; flag threshold 36.45.

## Evaluation
All metrics are on the 2026 chronological test set (observed targets only, no imputation).

### Point accuracy (MAE, AQI points)
| Model | +1 h | +3 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|---|
| Persistence | 1.84 | 4.78 | 8.35 | 13.72 | 20.46 |
| Seasonal naive | 19.33 | 19.52 | 19.76 | 20.10 | 20.46 |
| Climatology | 45.82 | 45.81 | 45.80 | 45.78 | 45.71 |
| Linear Regression | 2.38 | 5.21 | 8.59 | 13.65 | 20.36 |
| Random Forest | 1.82 | 4.05 | 7.15 | 11.95 | 18.96 |
| XGBoost | **1.73** | **3.95** | **6.89** | **11.52** | **18.75** |

XGBoost has the lowest test MAE at 5 of 5 horizons. Relative to persistence, MAE falls by 5.7% at +1 h, 17.5% at +6 h and 8.3% at +24 h.

### Hyperparameter selection (validation 2025, +6 h)
| Config | Max depth | Learning rate | Min child weight | Subsample | Colsample | Val MAE (+6 h) | Best iteration |
|---|---|---|---|---|---|---|---|
| B | 8 | 0.05 | 30 | 0.8 | 0.7 | 7.16 | 598 |
| C | 7 | 0.06 | 40 | 0.7 | 0.7 | 7.19 | 595 |
| A | 6 | 0.06 | 20 | 0.8 | 0.8 | 7.23 | 599 |

### Diebold–Mariano tests (absolute loss, XGBoost as model A; negative = XGBoost better; * p<0.05, ** p<0.01, *** p<0.001)
| XGBoost vs. | +1 h | +3 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|---|
| Persistence | -53.21*** (p=0) | -168.32*** (p=0) | -143.42*** (p=0) | -108.08*** (p=0) | -52.19*** (p=0) |
| Climatology | -1563.93*** (p=0) | -924.74*** (p=0) | -632.98*** (p=0) | -414.97*** (p=0) | -245.53*** (p=0) |
| Seasonal naive | -1127.37*** (p=0) | -605.40*** (p=0) | -383.11*** (p=0) | -221.69*** (p=0) | -52.19*** (p=0) |
| Linear Regression | -281.54*** (p=0) | -252.03*** (p=0) | -200.43*** (p=0) | -149.92*** (p=0) | -79.51*** (p=0) |
| Random Forest | -53.22*** (p=0) | -36.01*** (p=0) | -51.15*** (p=0) | -45.67*** (p=0) | -14.16*** (p=0) |

### 90% error range (2026)
| Horizon | Coverage | Mean width (AQI points) | Winkler |
|---|---|---|---|
| +1 h | 0.915 | 8.0 | 17.3 |
| +3 h | 0.909 | 19.4 | 35.9 |
| +6 h | 0.908 | 34.2 | 57.0 |
| +12 h | 0.909 | 56.9 | 89.9 |
| +24 h | 0.909 | 93.3 | 142.7 |

Mean coverage is 0.910 (nominal 0.90). At +6 h, coverage is 0.908 with mean width 34.2 AQI points.

### Geographic generalization (2026, models trained without these stations/cities)
| Setting | Model | +1 h | +3 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|---|---|
| Unseen stations | XGBoost | 1.88 | 4.31 | 7.53 | 12.45 | 19.79 |
| Unseen stations | Persistence | 1.97 | 5.11 | 8.90 | 14.59 | 21.64 |
| Unseen stations | Climatology | 47.15 | 47.15 | 47.13 | 47.11 | 47.03 |
| Unseen stations | Seasonal naive | 20.75 | 20.91 | 21.09 | 21.37 | 21.64 |
| Unseen cities | XGBoost | 2.27 | 4.98 | 8.66 | 14.50 | 23.41 |
| Unseen cities | Persistence | 2.24 | 5.89 | 10.35 | 17.14 | 25.93 |
| Unseen cities | Climatology | 60.03 | 60.00 | 59.97 | 59.90 | 59.76 |
| Unseen cities | Seasonal naive | 24.95 | 25.12 | 25.32 | 25.62 | 25.93 |

On unseen stations, XGBoost MAE is 1.88 at +1 h and 19.79 at +24 h (persistence 21.64). On unseen cities, MAE is 2.27 at +1 h and 23.41 at +24 h (persistence 25.93); gains over persistence at +24 h are 8.5% and 9.7%. Tested on 70 unseen stations and 94 stations in 36 unseen cities.

### Feature-group ablation (test MAE, AQI points)
| Feature set | Features | MAE +6 h | MAE +24 h |
|---|---|---|---|
| Full (all features) | 62 | 7.13 | 18.80 |
| Without weather | 51 | 7.10 | 18.86 |
| Without static coordinates | 60 | 7.13 | 18.89 |
| Without pollutant features | 42 | 7.39 | 19.14 |
| AQI + calendar + static only | 31 | 7.40 | 19.24 |
| AQI lags + calendar + static only | 18 | 8.83 | 20.45 |

### Missing-history robustness (test MAE, 45 stations, origin AQI randomly masked)
| Masked origin AQI | +6 h XGBoost | +6 h Persistence | +24 h XGBoost | +24 h Persistence |
|---|---|---|---|---|
| 0% | 7.19 | 8.77 | 19.71 | 21.60 |
| 25% | 7.71 | 9.13 | 19.99 | 21.75 |
| 50% | 8.55 | 9.80 | 20.34 | 21.99 |
| 75% | 10.25 | 11.54 | 21.07 | 22.74 |

### PM2.5 forecasting (test set, µg/m³, 90% error range)
| Horizon | XGBoost MAE | Persistence MAE | RMSE | R² | Coverage | Width |
|---|---|---|---|---|---|---|
| +1 h | 5.98 | 6.57 | 14.49 | 0.889 | 0.909 | 27.4 |
| +3 h | 9.80 | 13.15 | 20.18 | 0.784 | 0.903 | 44.1 |
| +6 h | 14.05 | 17.83 | 27.31 | 0.602 | 0.919 | 71.0 |
| +12 h | 15.23 | 20.01 | 28.29 | 0.572 | 0.911 | 72.8 |
| +24 h | 14.52 | 15.84 | 27.89 | 0.583 | 0.912 | 68.6 |

At +6 h PM2.5 MAE is 14.05 µg/m³ versus 17.83 for persistence.

### Anomaly detection (Gaussian), 2026 agreement with heuristic reference
Precision 0.140, recall 0.374, F1 0.203. The reference is a rule (3 h AQI rise ≥60 with AQI ≥150, or above the station's training 99.5th percentile), not ground-truth incident labels. Sustained pollution episodes (≥6 consecutive hours at AQI ≥201): 25,650.

### Feature importance
The app shows built-in XGBoost gain importance. For +6 h the top inputs are AQI 1 hour before origin, AQI 2 hours before origin, mean AQI over the last 6 hours and AQI change over the last 3 hours. These describe model behaviour, not causation. No external explanation library is used by the app.

## Limitations and ethical considerations
- **Coverage bias:** stations with poor historical coverage are excluded, so the model represents the well-instrumented part of the network. Rural and low-income areas are under-represented in the CPCB network.
- **Station, not person:** forecasts describe monitor surroundings. They are not personal exposure estimates.
- **Temporal scope:** one dataset snapshot and one test year; pollution regimes in future years may differ.
- **Error-range coverage** uses 2025 validation errors and assumes a similar error spread in 2026, so coverage may drift.
- **Live public data** come from the CAMS atmospheric model via Open-Meteo at station coordinates; they are modelled estimates, not official CPCB monitor readings.
- **Anomalies** are unsupervised and evaluated only against a heuristic; they are signals for review, not incident labels.
- **No causal claims:** feature importance and ablations do not show that changing an emission or weather factor changes AQI.
- **Health advice:** category advice follows CPCB/health guidance for general information only.

## Reproducibility
All settings are in `config/config.yaml`. The pipeline writes models to `models/`, metrics to `reports/metrics/` and figures to `reports/figures/`. Rebuild with `python -m nimbora.cli all`.

## Citation
Harshit Kumar, "Nimbora: A Nationwide Spatiotemporal Benchmark for Multi-Horizon Air-Quality Forecasting in India with Geographic Generalization, Missing-Data Robustness, and Conformal Uncertainty," Nimbora Research Project, 2026.
