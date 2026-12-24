# Data dictionary

## 1. `data/raw/stations.csv`

Station directory for the 350 included CPCB stations.

| Column | Type | Description |
|---|---|---|
| Station ID | string | Stable CPCB station identifier (for example `site_1426`) |
| State | string | State or union territory |
| City | string | City / monitored area |
| Station Name | string | Human-readable CPCB station name (includes operator code) |
| 2023, 2024, 2025, 2026 | int | Number of non-null hourly AQI values in that year |
| cov2023 ... cov2026 | float | Yearly AQI coverage (observed hours / hours in the year to 30 Nov 2026) |
| covall | float | Overall coverage Jan 2023 - 30 Nov 2026 |
| latitude, longitude | float | Station coordinates (xKDR station location files); empty for 15 stations |

## 2. `data/raw/cpcb_aqi_hourly.parquet`

Official CPCB hourly AQI, long format, for the included stations.

| Column | Type | Description |
|---|---|---|
| station_id | string | CPCB station identifier |
| ts | datetime (IST, naive) | Observation hour (IST clock hour) |
| aqi | float32 | Observed official CPCB hourly AQI (0-500) |

## 3. `data/raw/cpcb_pollutants_hourly.parquet`

15-minute CPCB station measurements aggregated to IST clock hours (>= 2 of 4 readings required;
rainfall summed; wind direction circular mean).

| Column | Type | Unit | Description |
|---|---|---|---|
| station_id | string | - | CPCB station identifier |
| ts | datetime (IST) | - | Hour |
| pm25, pm10, no | float32 | µg/m³ | Particulate matter and nitric oxide |
| no2, nh3, so2, o3 | float32 | µg/m³ | Nitrogen dioxide, ammonia, sulfur dioxide, ozone |
| nox | float32 | ppb | Nitrogen oxides |
| co | float32 | mg/m³ | Carbon monoxide |
| at | float32 | °C | Ambient temperature |
| rh | float32 | % | Relative humidity |
| ws | float32 | m/s | Wind speed |
| wd | float32 | degrees | Wind direction (0-360) |
| rf | float32 | mm | Rainfall in the hour |
| bp | float32 | mmHg | Barometric pressure |

Missing values are null. Duplicate station-hours that occur only at year boundaries from
adjacent annual files are merged by averaging in the cleaned panel.

## 4. `data/interim/hourly_panel.parquet`

Complete hourly grid (350 stations x 34,320 hours, Jan 2023 - 30 Nov 2026, IST) joining station
metadata, observed AQI and observed pollutants/weather. **Observed values only; no imputation.**

## 5. `data/processed/features.parquet`

Leakage-safe model matrix: one row per station-hour origin.

Keys and helper columns: `station_id`, `ts`, `aqi_obs` (raw observed AQI at origin, if present),
`pm25_obs`, `aqi_last_obs` (latest observed AQI at or before origin; persistence baseline),
`aqi_sn_h{1,3,6,12,24}` (seasonal-naive helper values).

Feature groups (62 features, all computed causally from information available at or before the origin):

| Group | Columns |
|---|---|
| AQI temporal (20) | `aqi_lag_1/2/3/6/12/24`, `aqi_diff_1/3/6/24`, `aqi_roll_mean_6/12/24/72`, `aqi_roll_std_24`, `aqi_roll_min_24`, `aqi_roll_max_24`, `aqi_age_h` (hours since last observed AQI), `aqi_obs_frac_24`, `aqi_obs_frac_72` |
| Pollutants (20) | `pm25_cur/lag_1/lag_3/lag_24/roll_mean_24/roll_mean_72/obs_frac_24`, `pm10_cur/lag_1/lag_24/roll_mean_24`, `pm25_pm10_ratio`, `no2_cur/lag_1/roll_mean_24`, `o3_cur/roll_mean_24`, `so2_cur`, `co_cur`, `nh3_cur` |
| Weather (11) | `at_cur`, `rh_cur`, `ws_cur`, `wd_sin`, `wd_cos`, `rf_cur`, `at_roll_mean_24`, `rh_roll_mean_24`, `ws_roll_mean_24`, `rf_roll_sum_6`, `weather_missing_frac_24` |
| Calendar (9) | `hour_sin/cos`, `dow_sin/cos`, `month_sin/cos`, `doy_sin/cos`, `is_weekend` |
| Static (2) | `latitude`, `longitude` |

Targets (raw future observations, never imputed): `y_aqi_h{1,3,6,12,24}`, `y_pm25_h{1,3,6,12,24}`.

Causal fill rules: AQI forward-filled up to 6 hours; pollutant/weather forward-filled up to 3 hours.
Longer gaps remain missing (handled natively by tree models; median-imputed for Linear Regression
with medians fitted on training rows only).

## 6. `data/processed/anomaly_scores.parquet`

| Column | Description |
|---|---|
| station_id, ts | Key |
| aqi | Raw observed AQI at the hour (null if missing) |
| aqi_filled | AQI after causal forward-fill (limit 3 h) used for scoring |
| aqi_diff_3 | 3-hour AQI change |
| score | Gaussian anomaly score = negative log-likelihood (higher = more unusual) |
| flag | True when score >= flag threshold (98th percentile of 2025 held-out scores of the Gaussian fitted on 2023-2024; low/moderate/high severity) |
| severity | normal / low / moderate / high (thresholds from 2023-2024 score percentiles 98.0 / 99.5) |

## 7. `data/processed/pollution_episodes.parquet`

Sustained episodes: runs of at least 6 consecutive hours at observed AQI >= 201.
Columns: `station_id`, `start`, `end`, `duration_h`, `peak_aqi`, `mean_aqi`, station metadata.

## 8. `reports/metrics/*.csv`

| File | Contents |
|---|---|
| `temporal_metrics.csv` | MAE, RMSE, R², MAPE, n by horizon, model and split (val 2025, test 2026) |
| `interval_metrics.csv` | 90% error-range coverage, mean width and Winkler score (`split_conformal` row is the 90% error range used by the app; `cqr` is an earlier research comparison) |
| `dm_tests.csv` | Diebold-Mariano statistic and p-value for pairwise model comparisons |
| `episode_analysis.csv` | Error by target category, rapid rise, input staleness and season |
| `geographic_metrics.csv` | Unseen-station and unseen-city 2026 test metrics |
| `geographic_interval_metrics.csv` | Interval quality on held-out stations/cities |
| `geographic_dm_tests.csv` | DM tests on geographic holdouts |
| `ablation_metrics.csv` | Feature-group ablation results (horizons 6 and 24) |
| `robustness_metrics.csv` | Test error under artificial masking of origin AQI history |
| `pm25_metrics.csv`, `pm25_interval_metrics.csv` | PM2.5 concentration forecasting results |
| `hyperparameter_search.csv` | Validation MAE for candidate XGBoost configurations |
| `shap_global_h{6,24}.csv` | Optional research analysis output (not used by the app) |
| `local_explanation_h{6,24}.json` | Optional research analysis output (not used by the app) |
| `anomaly_eval.json` | Anomaly model configuration and heuristic-reference evaluation |
| `holdouts.json` | Station IDs and cities held out for geographic evaluation |
| `training_summary.json` | Features, feature groups, splits, selected XGBoost parameters |
