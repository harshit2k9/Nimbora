# Nimbora — Viva Preparation

Short, defensible answers to questions a reviewer or examiner is likely to ask. Numeric results are in `reports/metrics/`, `reports/model_card.md` and the paper (`paper/Nimbora_Research_Paper.pdf`).

## 1. Problem and scope

**Q1. What problem does Nimbora solve?**
It forecasts the CPCB National AQI (and PM2.5) at 1, 3, 6, 12 and 24 hours ahead for 350 well-covered monitoring stations across India, with 90% prediction intervals, anomaly detection and explanations, plus a dashboard and a reproducible research pipeline.

**Q2. Why is this different from existing AQI prediction projects in India?**
Most studies train on one city, use random splits, and report neither calibrated intervals nor unseen-station tests. Nimbora trains one national model per horizon on 62 causal features, evaluates chronologically (2026 held out with an embargo) and geographically (unseen stations and cities), compares with five baselines using Diebold–Mariano tests, adds conformal intervals, ablations, missing-history robustness, episode error analysis, anomaly detection and SHAP — in one reproducible pipeline.

**Q3. Why predict the raw AQI and not the category?**
The category is a coarse transformation of AQI. Predicting the continuous value is harder and more informative; categories can be derived from predictions when needed (the app shows both). The category is used only for error stratification.

**Q4. Why is forecasting useful if the dashboard shows only a snapshot?**
Even a short horizon helps people plan outdoor activity and helps health officials anticipate episodes. The app's "Safer Time Planner" turns forecasts into lower-pollution hour suggestions. Live ingestion of CPCB/OpenAQ would make the same models operational without retraining.

## 2. Data

**Q5. Which data are used, and what are the licences?**
Vonter/india-cpcb-aqi (GitHub mirror of CPCB 15-minute station measurements and official hourly AQI, ODbL 1.0) and xKDR Forum India Air Quality Database station locations (CC-BY 4.0). URLs, sizes, access date and SHA-256 checksums are saved in `data/raw/source_metadata.json`.

**Q6. How were stations selected?**
Included if hourly AQI coverage is at least 50% in each of 2023, 2024, 2025 and 2026 (to 30 November) and at least 60% overall: 350 stations in 25 states/UTs and 180 cities; 335 have coordinates. Stations with insufficient history are excluded, as required, and the rule is documented. Coverage thresholds were chosen to keep enough stations across states while avoiding stations with mostly missing data; a stricter rule would reduce coverage but not change the methodology.

**Q7. Why are all timestamps in IST, and how are 15-minute readings aggregated?**
CPCB publishes in IST; the mirror stores UTC timestamps, which we convert to IST (UTC+05:30) and floor to the hour. Hourly means require ≥2 of 4 readings; rainfall is summed; wind direction is a circular mean. This avoids mixing time zones and prevents a single rogue 15-minute reading from creating an hourly value.

**Q8. Did you recompute AQI from pollutants?**
No. Official hourly AQI is used exactly as published under the CPCB standard. Recomputing could disagree with the official sub-index breakpoints and missing pollutants. The AQI standard and limits are documented in `config/aqi_standard_notes.md`.

**Q9. What about data quality?**
The validation report (`reports/data_quality/data_quality_report.json`) checks duplicates, ranges, negative values, unsorted stations and coordinates. Hourly AQI has no duplicates or out-of-range values. Pollutant files have 2,036 duplicate station-hours at year boundaries (partial aggregates in both adjacent annual files), which are merged by averaging. Further quality issues — unusual readings — are surfaced by the anomaly detector rather than deleted, so that real pollution spikes are not removed.

**Q10. How do you handle missing data?**
Missing values stay missing in the panel and targets are never imputed. For features, AQI is forward-filled up to 6 hours and pollutant/weather values up to 3 hours; longer gaps remain missing. Data-age features (hours since last observed AQI, observed fractions) tell the model how stale the inputs are, and tree models handle missing values natively. Linear Regression uses training-only median imputation and scaling.

**Q11. Why exclude stations with missing history instead of imputing them?**
Because the task is forecasting from real observations. Imputing history would create synthetic inputs and hide the missingness problem. Coverage thresholds make results comparable across stations. Robustness to missing history is still tested explicitly by masking origin history.

## 3. Methodology

**Q12. What is the exact prediction task?**
For horizon h, learn f_h(x_{s,t}) ≈ y_{s,t+h} where x_{s,t} uses only information up to t. One direct model per horizon avoids recursive error accumulation and keeps horizon-specific performance transparent.

**Q13. What are the features and how do you prevent leakage?**
62 features in five groups: AQI dynamics (20), pollutants (20), weather (11), calendar (9), static coordinates (2). All lags and rolling statistics are causal and computed within a station. Targets are future observations. Unit tests (`tests/test_no_temporal_leakage.py`) verify that features at an origin do not change when future data are corrupted, and that targets never cross split boundaries.

**Q14. Why a chronological split with an embargo?**
Random splits put adjacent hours of the same station in train and test, which overstates accuracy. We use train 2023–2024, validation 2025, test 2026 (to 30 November) and remove any origin whose target falls in the next split (h-hour embargo), so no future information leaks into training.

**Q15. Why one XGBoost per horizon, and why not LSTM/Transformer?**
Direct per-horizon trees are strong on tabular causal features with missing values, train quickly on 1.33M rows, and are easy to explain (SHAP, TreeSHAP) and calibrate. Deep sequence models would be a natural extension, especially for long horizons and multi-station spatial interactions, and are listed as future work. The benchmark provides baselines and splits against which such models can be compared fairly.

**Q16. How were hyperparameters chosen?**
Grid over three configurations on horizon-6 validation MAE (2025), giving config B (depth 8, learning rate 0.05, min child weight 30, subsample 0.8, column subsample 0.7). The same configuration is used for all horizons and experiments to avoid per-horizon tuning on test data. Early stopping uses an internal training subsample, not the validation or test year.

**Q17. Why is origin sampling used?**
Training on every hour of all stations would be about 3.1M rows per horizon; systematic subsampling (every 4th hour for train, every 2nd for validation) keeps computation feasible. The test set uses every hour with an observed target, so evaluation is not subsampled. The ablation and PM2.5 experiments use coarser strides for speed and are reported as separate experiments.

**Q18. Why these baselines?**
Persistence is the standard naive benchmark for autocorrelated series; seasonal naive captures daily periodicity; climatology captures station-specific season/hour patterns (with hierarchical fallback, which also applies to unseen stations). Linear Regression and Random Forest test whether nonlinearity and shared national patterns add over a linear model and over bagging. This gives a ladder from naive to strong.

## 4. Evaluation and results

**Q19. Which metrics and why?**
MAE (interpretable in AQI points), RMSE (penalises large errors relevant to episodes), R² (variance explained) and MAPE only when all true values are strictly above 1. For intervals: coverage, mean width and Winkler score (a proper interval score). Significance: Diebold–Mariano tests with Newey–West variance and HLN correction.

**Q20. Why report Diebold–Mariano if MAE gaps are visible?**
With millions of test rows, even tiny differences are statistically significant. The DM test formalises that the difference is not noise while MAE gaps show practical size. Positive statistics mean XGBoost has lower loss.

**Q21. What is conformalized quantile regression (CQR)?**
Two XGBoost quantile models estimate the 5th and 95th conditional quantiles. Conformity scores on 2025 validation residuals measure by how much the true value falls outside the quantile band; their finite-sample quantile Q widens the band so that coverage is ≈90% on exchangeable new data. In this study both CQR and split conformal reach about 90% coverage. Split conformal is much narrower and has the lower Winkler score at short horizons; CQR is wider (its quantile models had a 200-round budget) but gets the lower Winkler score at +12 h and +24 h. This trade-off is reported as a mixed result, not a claim that CQR is always better.

**Q22. Why is coverage not exactly 90%?**
Conformal guarantees hold under exchangeability between calibration (2025) and test (2026). Pollution regimes differ between years, so coverage can be slightly above or below 0.90; we report it rather than post-hoc adjust thresholds on test data.

**Q23. What do the geographic holdouts show?**
The model keeps a clear advantage over persistence and climatology on unseen stations and cities, using only each station's own history, co-located weather features and static coordinates, but accuracy is lower than for seen stations, and intervals calibrated on seen stations show some coverage drift. This is a realistic estimate of deploying to a newly commissioned monitor.

**Q24. What do the ablations show?**
Removing pollutant features or restricting to AQI lags hurts most (the lag-only model is about 24% worse at +6 h); removing static coordinates has no effect in the temporal split (stations are seen) but coordinates can matter for geographic transfer. Removing weather leaves MAE essentially unchanged, because co-located weather adds little beyond recent AQI and pollutant dynamics here and is often missing at CPCB stations. We report this as a negative result, not as a weather benefit.

**Q25. How does the model behave during pollution episodes?**
Errors are larger at high AQI and during rapid rises (≥50 points above the origin level), and winter errors are largest. XGBoost still lowers error relative to persistence in most strata, but rapid-rise hours are the hardest and the gap is smaller. This motivates explicit probabilistic intervals rather than relying on a point forecast alone.

**Q26. How does the missing-history robustness test work?**
For 45 stations, random masks are applied to origin AQI history before the test period at 0–75%, features are recomputed causally from the masked history, and the saved +6 h and +24 h models predict unchanged 2026 targets. Performance degrades gradually and the advantage over persistence remains, showing the value of data-age features and native missing-value handling.

**Q27. How is the anomaly detector defined and evaluated?**
Isolation Forest on 11 causal features, normalised per station (2023–2024 median and IQR) and fitted on 2023–2024, with thresholds from 2025 held-out score percentiles (98% flag/moderate, 99.5% high). Held-out calibration is needed because in-sample forest scores are optimistic and inflate the flag rate to about 10%. Agreement with the heuristic reference on 2026: precision 0.178, recall 0.515, F1 0.265.. A sustained episode is ≥6 consecutive hours at AQI ≥ 201. There are no incident labels, so agreement is computed against a transparent heuristic reference (rapid 3-hour rise ≥60 with AQI ≥150, or above the station's training 99.5th percentile). Precision/recall are reported as agreement, not ground-truth accuracy.

**Q28. Do SHAP values show causation?**
No. SHAP explains model outputs in terms of feature contributions for the model; it shows association learned by the model. Emission cuts or weather interventions would need causal designs.

## 5. Engineering, app and limitations

**Q29. How do you ensure reproducibility?**
Fixed seeds, config-driven pipeline (`config/config.yaml`), all artefacts saved, raw-file checksums, one command per stage, unit tests, notebook and paper scripts that read the same metric files. Results can be regenerated from the pipeline outputs.

**Q30. What does the app do, and does it retrain models?**
It is a read-only front end over saved artefacts and models. It shows a national map with real station coordinates, forecasts with 90% intervals and local attributions, station explorer, spike intelligence, historical analysis, a safer-time planner, model performance and data sources. Every value is labelled with unit, timestamp and observed-vs-predicted status; freshness is relative to the dataset snapshot (30 November 2026, 23:00 IST).

**Q31. What are the main limitations?**
Station data are not personal exposure; the coverage rule excludes poorly covered and new stations; one dataset snapshot and one test year; geographic holdouts stay within the same network and AQI method; origin subsampling for fitting; conformal intervals assume exchangeability; anomaly detection is unsupervised and assessed against a heuristic; SHAP and ablations are not causal. The app is an offline snapshot, not a live service.

**Q32. What would you do next?**
Train all 24 hourly horizons; add neighbour-station and satellite covariates with leakage control; compare with deep sequence models under the same splits; test adaptive conformal methods under seasonal shift; add live CPCB/OpenAQ ingestion for operational forecasting; and validate against adverse-health-event data where available.
