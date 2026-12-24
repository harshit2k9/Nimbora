# Nimbora project report

**Author:** Harshit Kumar · **Project:** Nimbora (India air-quality intelligence platform and research benchmark)

## 1. Goal
Build an all-India air-quality intelligence platform from a feature specification, with a reproducible machine-learning pipeline, a working dashboard, a notebook, tests and documentation. In addition, produce an in-depth IEEE-style research paper authored by Harshit Kumar. The platform forecasts the CPCB National AQI for all Indian monitoring stations with adequate data coverage (January 2023 – December 2026), prioritising data completeness and geographic diversity.

## 2. What was built
| Deliverable | Location | Status |
|---|---|---|
| Data acquisition, validation and cleaning | `src/nimbora/data/` | Done |
| Hourly panel and 62 causal features | `src/nimbora/features/` | Done |
| Forecasting models (XGBoost, LR, RF), baselines, intervals, DM tests | `src/nimbora/models/train.py` | Done |
| Geographic holdouts, ablations, missing-history robustness, PM2.5 | `src/nimbora/models/train.py` | Done |
| Gaussian anomaly detection and episodes | `src/nimbora/models/anomaly.py` | Done |
| XGBoost gain feature importance | `src/nimbora/models/predict.py` | Done |
| Public Streamlit app with live data + developer tools | `app/` | Done |
| End-to-end notebook | `notebooks/Nimbora_Complete_Analysis.ipynb` | Done |
| Unit tests | `tests/` | Done |
| Metrics, figures, data-quality report | `reports/` | Done |
| Research paper (LaTeX, PDF, Markdown) | `paper/` | Done |
| Documentation (README, methodology, data dictionary, architecture, limitations, model card, viva) | `docs/`, `README.md` | Done |

## 3. Data
Two public sources were used: the Vonter/india-cpcb-aqi mirror of CPCB 15-minute station measurements and official hourly AQI (ODbL 1.0), and xKDR Forum station coordinates (CC-BY 4.0). Timestamps were converted to IST and 15-minute readings aggregated to hours (mean of at least 2 of 4 readings; rainfall summed; circular mean for wind direction). A station is kept if hourly AQI coverage is at least 50% in each of 2023, 2024, 2025 and 2026 (to 30 November) and at least 60% overall. This gives **350 stations in 25 states/UTs and 180 cities** (10,579,138 raw hourly AQI rows and 11,900,960 hourly pollutant/weather rows). The cleaned panel has 12,012,000 station-hours (350 × 34,320) with observed values only. The validation report flags 2,036 duplicate pollutant station-hours at year boundaries (merged by averaging); AQI has no duplicates and no out-of-range values from the source.

## 4. Method
- **Task:** direct forecast of AQI at +1, +3, +6, +12 and +24 hours from causal station features.
- **Features (62):** AQI dynamics (20), pollutants (20), weather (11), calendar (9), static coordinates (2).
- **Splits:** train 2023–2024, validation 2025, test 2026-01-01 to 2026-11-30, with an h-hour embargo. Geographic holdouts: 70 unseen stations and 94 stations in 36 unseen cities.
- **Models:** XGBoost (selected config from three candidates on validation +6 h MAE), Linear Regression, Random Forest; baselines persistence, seasonal naive and hierarchical climatology. All three ML models are taught in Coursera's Machine Learning Specialization.
- **Error range:** 90% range = prediction ± the 90th percentile of absolute 2025 validation errors; coverage, width and Winkler score.
- **Significance:** Diebold–Mariano tests with Newey–West variance and HLN correction.
- **Anomaly detection:** Gaussian (normal-distribution) anomaly detection (Course 3) on 11 causal features; sustained episodes of at least 6 hours at AQI ≥201; heuristic reference evaluation.
- **Feature importance:** built-in XGBoost gain importance.

## 5. Results (2026 test set)

### Forecasting accuracy (MAE, AQI points)
| Model | +1 h | +3 h | +6 h | +12 h | +24 h |
|---|---|---|---|---|---|
| Persistence | 1.84 | 4.78 | 8.35 | 13.72 | 20.46 |
| Seasonal naive | 19.33 | 19.52 | 19.76 | 20.10 | 20.46 |
| Climatology | 45.82 | 45.81 | 45.80 | 45.78 | 45.71 |
| Linear Regression | 2.38 | 5.21 | 8.59 | 13.65 | 20.36 |
| Random Forest | 1.82 | 4.05 | 7.15 | 11.95 | 18.96 |
| XGBoost | **1.73** | **3.95** | **6.89** | **11.52** | **18.75** |

XGBoost has the lowest MAE at 5 of five horizons. MAE falls relative to persistence by 5.7% at +1 h, 17.5% at +6 h and 8.3% at +24 h. Tests below show whether the differences are statistically significant.

### 90% error range
| Horizon | Coverage | Width (AQI points) | Winkler |
|---|---|---|---|
| +1 h | 0.915 | 8.0 | 17.3 |
| +3 h | 0.909 | 19.4 | 35.9 |
| +6 h | 0.908 | 34.2 | 57.0 |
| +12 h | 0.909 | 56.9 | 89.9 |
| +24 h | 0.909 | 93.3 | 142.7 |

Mean coverage is 0.910 (nominal 0.90).

### Geographic generalization (MAE, AQI points)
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

### Ablation
| Feature set | Features | MAE +6 h | MAE +24 h |
|---|---|---|---|
| Full (all features) | 62 | 7.13 | 18.80 |
| Without weather | 51 | 7.10 | 18.86 |
| Without static coordinates | 60 | 7.13 | 18.89 |
| Without pollutant features | 42 | 7.39 | 19.14 |
| AQI + calendar + static only | 31 | 7.40 | 19.24 |
| AQI lags + calendar + static only | 18 | 8.83 | 20.45 |

### Missing-history robustness
| Masked origin AQI | +6 h XGBoost | +6 h Persistence | +24 h XGBoost | +24 h Persistence |
|---|---|---|---|---|
| 0% | 7.19 | 8.77 | 19.71 | 21.60 |
| 25% | 7.71 | 9.13 | 19.99 | 21.75 |
| 50% | 8.55 | 9.80 | 20.34 | 21.99 |
| 75% | 10.25 | 11.54 | 21.07 | 22.74 |

### PM2.5
| Horizon | XGBoost MAE | Persistence MAE | RMSE | R² | Coverage | Width |
|---|---|---|---|---|---|---|
| +1 h | 5.98 | 6.57 | 14.49 | 0.889 | 0.909 | 27.4 |
| +3 h | 9.80 | 13.15 | 20.18 | 0.784 | 0.903 | 44.1 |
| +6 h | 14.05 | 17.83 | 27.31 | 0.602 | 0.919 | 71.0 |
| +12 h | 15.23 | 20.01 | 28.29 | 0.572 | 0.911 | 72.8 |
| +24 h | 14.52 | 15.84 | 27.89 | 0.583 | 0.912 | 68.6 |

### Spike intelligence
The Gaussian anomaly detector flags unusual readings above the 98th percentile of 2025 held-out scores (threshold 36.45). Against the heuristic reference on 2026 data, agreement is: precision 0.140, recall 0.374, F1 0.203. The panel contains 25,650 sustained pollution episodes (at least 6 consecutive hours at AQI ≥201).

### Feature importance
For +6 h the largest XGBoost gain inputs are AQI 1 hour before origin, AQI 2 hours before origin, mean AQI over the last 6 hours and AQI change over the last 3 hours.

## 6. Application
The public Streamlit app is made for everyone: no sidebar clutter, a live AQI card, a 24-hour live outlook, a live map of major cities, and a Plan My Day page for cleaner outdoor hours. Live values use the free Open-Meteo air-quality API (CAMS model) converted to CPCB AQI, with a fallback to the saved CPCB snapshot. A small "For developers & researchers" section links to technical pages (model performance, forecast lab, station explorer, historical analysis, spike intelligence, research planner and data sources) that use the saved snapshot (latest AQI 30 November 2026, 23:00 IST).

## 7. Reproducibility and checks
- One command rebuilds data, features, models, anomaly scores and explanations: `python -m nimbora.cli all`.
- Unit tests cover data validation, feature construction, temporal leakage, prediction helpers and anomaly scoring.
- The notebook runs end to end and reads the saved artefacts.
- The paper (LaTeX and Markdown) is generated from the same metric files.

## 8. Limitations
Station-level data do not measure personal exposure. The coverage rule excludes poorly covered and new stations. Only one dataset snapshot and one test year are available. Geographic holdouts stay within the same network and AQI method. The 90% error range assumes a similar error spread in future data and may drift under seasonal shift. Anomaly labels are not available, so the detector is evaluated only against a heuristic reference. Feature importance and ablations are not causal. Live public values come from a model at station coordinates and are not official CPCB readings.

## 9. Conclusion
Nimbora delivers a complete, reproducible national benchmark and system for short-term AQI and PM2.5 forecasting in India, with evidence on chronological accuracy, calibrated uncertainty, geographic transfer, missing-data robustness, episode errors, anomaly screening and explainability, together with a research paper and an interactive dashboard.
