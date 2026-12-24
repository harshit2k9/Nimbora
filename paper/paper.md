# Nimbora: A Nationwide Spatiotemporal Benchmark for Multi-Horizon Air-Quality Forecasting in India with Geographic Generalization, Missing-Data Robustness, and Calibrated Error Ranges

**Harshit Kumar** — Nimbora Research Project, India

*LaTeX/PDF version: `paper/Nimbora_Research_Paper.pdf`*

# Abstract

Short-term air-quality forecasts that are accurate, uncertainty-aware and transferable across monitoring stations are needed for public communication and policy in India, yet most published models are trained on a single city, evaluated with random splits, and report neither geographic generalization nor calibrated uncertainty. We present Nimbora, a reproducible national benchmark and system for station-level, multi-horizon forecasting of the Central Pollution Control Board (CPCB) National AQI and PM$_{2.5}$ over India. The dataset harmonises official hourly AQI reports and 15-minute station measurements from 350 CPCB monitoring stations in 25 states and union territories and 180 cities (10,579,138 hourly AQI observations, January 2023–30 November 2026), selected by an explicit coverage rule. A leakage-safe causal feature pipeline (62 features in five groups: AQI dynamics, pollutants, station weather, calendar, and static coordinates) feeds one direct gradient-boosted tree per horizon (1, 3, 6, 12 and 24 h). Evaluation uses a strict chronological split (train 2023–2024, validation 2025, test 2026) with an $h$-hour embargo, plus grouped holdouts of 70 unseen stations and 94 stations in 36 unseen cities. On the 2026 test set, XGBoost attains the lowest MAE in 5 of five horizons and reduces MAE relative to persistence by 5.7% at 1 h, 17.5% at 6 h, and 8.3% at 24 h. The 90% error range, formed from the 90th percentile of absolute validation errors, reaches near-nominal coverage (mean 0.910 across the five horizons and 0.908 at 6 h) with mean width 34.2 AQI points and Winkler score 57.0 at 6 h. Geographic holdouts show that the model transfers to unseen stations and cities, but with a clear accuracy gap that we quantify. Ablations, artificial missing-history masking, pollution-episode error analysis, Gaussian anomaly detection and XGBoost gain feature importance complete the benchmark. All code, models, metrics and a public-facing dashboard are reproducible from one pipeline.

# Keywords

air quality forecasting, AQI, PM$_{2.5}$, India, CPCB, spatiotemporal machine learning, XGBoost, prediction intervals, uncertainty quantification, Gaussian anomaly detection, feature importance, geographic generalization

# Introduction

Air pollution is one of the largest environmental health risks in India. The World Health Organization estimates that ambient air pollution causes millions of premature deaths globally each year \[1\], and Indian cities routinely exceed national and international limits, with the Indo-Gangetic Plain experiencing severe winter episodes \[2\]. The Central Pollution Control Board (CPCB) publishes hourly Air Quality Index (AQI) values and pollutant concentrations from a growing national network of continuous monitoring stations \[3, 4\]. These data enable public information, but a current reading alone does not tell a resident or a health officer how conditions may change over the next hours, whether an observed rise is unusual for that station, or how reliable a forecast is.

Machine learning has been widely applied to forecasting particulate matter in India. Many studies focus on a single city or region, for example statistical models for Bengaluru and Delhi \[5\], machine-learning comparisons for Indian cities \[6\], Random Forest and SVM models for Delhi \[7\], imputation and forecasting of Delhi PM$_{2.5}$ \[8\], deep encoder–decoder models \[9\], and spatiotemporal deep networks across Delhi stations \[10, 11, 12\]. Nationwide surface PM$_{2.5}$ estimation from reanalysis has also been explored \[13\]. Three gaps remain common. First, evaluation frequently uses random or single-station splits, which overstate performance because adjacent hours and the same sensor appear in training and test data. Second, forecasts are rarely accompanied by calibrated prediction intervals, and when intervals are absent, users cannot judge reliability. Third, models are seldom tested on stations or cities that were not seen in training, which is precisely the situation faced when a new monitor is commissioned or a national system is deployed to a new region.

This paper addresses these gaps with **Nimbora**, a nationwide benchmark, model suite and interactive system for station-level multi-horizon AQI and PM$_{2.5}$ forecasting. Our contributions are:

1.  **A reproducible national benchmark.** We harmonise official CPCB hourly AQI and 15-minute station measurements for 350 well-covered stations across 25 states/UTs and 180 cities, with documented timezone, coverage, duplicate-resolution and aggregation rules, and a leakage-safe causal feature pipeline that is unit-tested for temporal leakage.

2.  **Chronological and geographic evaluation.** We combine a strict chronological split with an $h$-hour embargo (2026 test year) and grouped holdouts of unseen stations and unseen cities, and we compare XGBoost with persistence, seasonal-naive, hierarchical climatology, Linear Regression and Random Forest using MAE, RMSE, $R^2$ and Diebold–Mariano tests.

3.  **Calibrated uncertainty.** We provide symmetric 90% prediction error ranges calibrated from 2025 validation absolute errors and evaluate coverage, width and Winkler score.

4.  **Robustness and diagnostic evidence.** We quantify accuracy under artificial missing origin history, by target AQI category, during rapid increases, under input staleness and across seasons, and we ablate five feature groups.

5.  **Spike intelligence and feature importance.** We combine a multivariate Gaussian anomaly detector with sustained-episode logic and a heuristic reference evaluation, and we report XGBoost gain feature importance.

The rest of the paper is organised as follows. Section II reviews related work. Section III describes the data. Section IV presents the methodology. Section V gives the experimental setup, Section VI reports results, Section VII discusses findings, limitations and threats to validity, and Section VIII concludes.

# Related Work

**Air-quality data and standards.** The CPCB National AQI maps pollutant concentrations to sub-indices and reports the maximum as the AQI, together with the responsible pollutant \[3\]. Open data platforms provide programmatic access to station observations \[4, 14, 15\], and recent compilations mirror CPCB 15-minute measurements and hourly AQI reports for the whole country. Indian studies show that meteorology, boundary-layer dynamics and local emissions interact strongly, producing winter peaks and large station-to-station differences \[2\].

**Forecasting in India.** Agarwal and Sahu compare statistical models for PM$_{2.5}$ in Bengaluru and Delhi \[5\]. Kumar and Pande evaluate multiple machine-learning models on Indian city data \[6\]. Sharma et al. compare ARIMAX/SARIMAX with Random Forest and SVM for Delhi \[7\], and Karnati et al. analyse imputation and forecasting models for Delhi PM$_{2.5}$ \[8\]. Deep learning approaches include GRU encoder–decoder models for New Delhi \[9\], hybrid BiGRU–1DCNN models across Delhi stations \[10\], DCNN–LSTM classifiers \[11\], and STL–CNN–BiLSTM hybrids \[12\]. These studies establish the value of nonlinear models but typically evaluate within one city and without calibrated uncertainty or unseen-station tests.

**Methods.** Tree ensembles, especially gradient-boosted trees \[18\] and Random Forests \[17\], are strong baselines for tabular time-series features with missing values. Classical forecasting baselines such as persistence, seasonal naive and climatology remain essential references \[16\]. Forecast comparisons should use proper scoring rules and tests of equal accuracy \[19, 20\]; we use the Harvey–Leybourne–Newbold corrected Diebold–Mariano test with Newey–West variance \[21, 22\]. For uncertainty we use a symmetric 90% error range from validation absolute errors. For anomaly detection, multivariate Gaussian density estimation flags readings with low probability under the training distribution. Feature importance uses the built-in gain of the boosted trees.

To our knowledge, Nimbora is the first openly reproducible study that combines (i) national multi-station training and evaluation, (ii) chronological and geographic holdout testing, (iii) calibrated multi-horizon error ranges, (iv) missing-history robustness and episode error analysis, and (v) an integrated anomaly and feature-importance layer in one pipeline.

# Data

## Sources and provenance

We use two public, documented sources. The primary air-quality source is the Vonter/india-cpcb-aqi compilation \[15\], which mirrors the CPCB Data Repository (15-minute pollutant and weather measurements) and the CPCB AQI Repository (official hourly AQI) under the Open Database License (ODbL 1.0). Station coordinates come from the xKDR Forum India Air Quality Database \[14\] under CC-BY 4.0. File URLs, sizes, access date and SHA-256 checksums are stored with the raw data.

## Station selection and hourly panel

All timestamps are converted to Indian Standard Time (IST, UTC+05:30). 15-minute records are floored to the IST clock hour; an hourly mean requires at least two of four readings, rainfall is summed and wind direction uses a circular mean. Official hourly AQI is used as published and is never recalculated or mixed with other standards.

Stations are included if hourly AQI coverage is at least 50% in each of 2023, 2024, 2025 and 2026 (to 30 November) and at least 60% overall. This rule retains **350 stations in 25 states/UTs and 180 cities** (Fig. 1). 15 stations lack coordinates in the public location files; they remain in the modelling data and are omitted from maps. The cleaned panel is a complete hourly grid of 34,320 hours per station (2023-01-01 00:00 to 2026-11-30 23:00 IST) with observed values only; no imputation is applied at this stage.

<figure id="fig:data">
<embed src="figures/fig_dataset.pdf" />
<figcaption>Nimbora dataset. (a) Selected CPCB stations coloured by AQI coverage. (b) Seasonal pattern of weighted mean observed AQI by month. (c) Diurnal pattern (IST). Patterns are computed from observed hours only.</figcaption>
</figure>

## Data quality

Validation checks report 10,579,138 raw hourly AQI rows and 11,900,960 hourly pollutant/weather rows. AQI has no duplicate station-hours, no out-of-range values (0–550) and no unsorted stations. Pollutant rows contain year-boundary duplicate station-hours (partial hourly aggregates produced from two adjacent annual files), which are merged by averaging in the cleaned panel. Across the selected stations, missingness in hourly pollutants averages 10.8% for PM$_{2.5}$, 9.1% for NO$_2$, 25.2% for temperature, 17.1% for wind speed and 30.7% for rainfall; missingness is retained as a signal through data-age and observation-fraction features. Statistics are computed on the raw hourly layer (January 2023 to 2026-11-30).

# Methodology

## Task and formulation

Let $y_{s,t}$ be the observed AQI at station $s$ and hour $t$. For each horizon $h \in \{1,3,6,12,24\}$ we learn a function $\hat{y}_{s,t+h} = f_h(\mathbf{x}_{s,t})$ where $\mathbf{x}_{s,t}$ contains only information available at or before $t$. We use one direct model per horizon, which keeps horizon-specific performance transparent and avoids recursive error accumulation. The same pipeline is applied to PM$_{2.5}$ concentration (μg m<sup>−3</sup>) as a secondary target.

## Causal feature engineering

Features are grouped as follows (62 total):

- **AQI dynamics (20):** lags at 1, 2, 3, 6, 12 and 24 h; differences over 1, 3, 6 and 24 h; rolling mean over 6, 12, 24 and 72 h; rolling standard deviation, minimum and maximum over 24 h; hours since the last observed AQI; observed fractions over 24 and 72 h.

- **Pollutants (20):** current, lagged and rolling values of PM$_{2.5}$, PM$_{10}$, NO$_2$, O$_3$, SO$_2$, CO and NH$_3$, PM$_{2.5}$/PM$_{10}$ ratio and PM$_{2.5}$ observed fraction.

- **Weather (11):** temperature, relative humidity, wind speed and direction (sine/cosine), rainfall, 24 h rolling means, 6 h rainfall sum and a weather-missingness fraction, from co-located CPCB sensors.

- **Calendar (9):** sine/cosine hour, weekday, month and day-of-year; weekend flag.

- **Static (2):** station latitude and longitude.

Missing values are filled causally: AQI forward-filled up to 6 h and pollutants/weather up to 3 h; longer gaps remain missing. Tree models handle missing values natively; Linear Regression uses median imputation and standard scaling fitted on training rows only. All lags and rolling statistics are computed within a station, so no feature crosses station boundaries. Targets are raw future observations and are never imputed. Unit tests verify that corrupting all observations after an origin leaves the features at earlier origins unchanged and that targets never cross split boundaries.

## Baselines and models

**Persistence** predicts the latest observed AQI at the origin ($\hat{y}_{t+h}=y^{\text{last}}_t$). **Seasonal naive** predicts the observation at $t+h-24$ (falling back to persistence when missing). **Climatology** predicts the training-period mean for the station, target month and target hour, with hierarchical fallback to state and national month–hour means (this fallback also applies to unseen stations). **Linear Regression** uses the full feature set with training-only imputation and scaling. **Random Forest** uses 60 trees, maximum depth 14, minimum leaf size 60 and 35% of features per split on a systematic subsample of training rows. **XGBoost** uses histogram trees with early stopping on a validation subsample. Candidate configurations are compared on horizon-6 validation MAE (Table I); configuration B (depth 8, learning rate 0.05, minimum child weight 30, subsample 0.8, column subsample 0.7) is selected and used for all horizons and experiments.

<div id="tab:hp">

| Cfg | Depth |  LR  | MCW | Sub | Col | Val MAE | Best it. |
|:----|:-----:|:----:|:---:|:---:|:---:|:-------:|:--------:|
| A   |   6   | 0.06 | 20  | 0.8 | 0.8 |  7.23   |   599    |
| B   |   8   | 0.05 | 30  | 0.8 | 0.7 |  7.16   |   598    |
| C   |   7   | 0.06 | 40  | 0.7 | 0.7 |  7.19   |   595    |

XGBoost hyperparameter selection at horizon 6 (validation 2025 MAE, AQI points).

</div>

## Chronological and geographic splits

The chronological split uses 2023-01-01 to 2024-12-31 for training, 2025 for validation and 2026-01-01 to 2026-11-30 for testing. An $h$-hour embargo removes origins whose target falls into the next split: training origins satisfy $t+h \le$ 2024-12-31 23:00, validation origins satisfy $t+h \le$ 2025-12-31 23:00. For fitting we use deterministic origin sampling (every fourth hour for training, every second hour for validation) across all stations; the test set uses every hour with an observed target. All models and baselines are evaluated on the same rows per horizon (e.g., 2,536,425 test rows at 6 h; 1,330,753 training origins).

For **geographic holdouts** (seed 42), (i) 70 stations (20%) are removed from training and validation and tested on their 2026 data (unseen stations), and (ii) all stations in 36 cities (20% of cities, 94 stations) are held out as unseen cities. Models are trained on seen stations/cities from 2023–2024 and validated on 2025.

## Uncertainty quantification

We calibrate a symmetric 90% prediction error range on 2025 validation absolute errors. For each horizon, let $e_i = |y_i - \hat{y}_i|$ on validation rows. We take the finite-sample upper quantile $Q = e_{(\lceil (n+1)(1-\alpha)\rceil)}$ with $\alpha=0.10$, and use intervals $\hat{y} \pm Q$ for the test year and in the application. The same procedure is used for PM$_{2.5}$. We report empirical coverage, mean width and the Winkler score \[19\].

## Statistical tests

We compare models with Diebold–Mariano tests \[20\] on paired 2026 test errors (absolute and squared loss) using Newey–West long-run variance with lag $h-1$ \[22\] and the Harvey–Leybourne–Newbold small-sample correction \[21\].

## Ablations, robustness and diagnostics

Feature-group ablations at horizons 6 and 24 remove one group at a time (weather, pollutants, static coordinates) or restrict the model to compact subsets (AQI only; AQI lags only), trained on a 1/16 hourly stride. For **missing-history robustness**, we select 45 stations deterministically, randomly mask origin AQI history before the test period at rates 0–75%, recompute features causally from masked history, and evaluate the saved horizon-6 and horizon-24 models on 2026 targets. Error analysis stratifies test errors by target AQI category, rapid rise (target at least 50 points above the origin level), input staleness and season.

## Spike intelligence and feature importance

A multivariate Gaussian anomaly detector is fitted on a random sample of 200,000 rows from 2023–2024 after per-station normalisation of continuous features using 2023–2024 median and IQR. Causal features are AQI level (forward-fill limit 3 h), 1 h and 3 h change, 24 h rolling mean and standard deviation, PM$_{2.5}$/PM$_{10}$ ratio, hour and month sine/cosine, and data gap (capped at 24 h). The anomaly score is the negative log-likelihood under the fitted Gaussian distribution with covariance regularisation 0.05. Thresholds are the 98th, 98th and 99.5th percentiles of 2025 held-out scores (flag threshold 36.450; contamination 2%). A *sustained pollution episode* is a run of at least 6 consecutive hours with observed AQI $\ge 201$ (CPCB “Poor” or worse); flagged readings inside episodes are labelled sustained, others isolated. Because no incident labels exist, we evaluate agreement with a rule-based heuristic reference on 2026 (3 h AQI rise $\ge 60$ with AQI $\ge 150$, or AQI above the station’s training-period 99.5th percentile). For feature importance we use the built-in total gain of the fitted XGBoost trees at each horizon.

# Experimental Setup

All experiments run on Python 3.12 with Polars, scikit-learn 1.10, XGBoost 3.5 and fixed seed 42. The pipeline is reproducible with `python -m nimbora.cli all`; Table II reports the primary results. Model artefacts, metric tables, data-quality reports and figures are saved and consumed by a Streamlit application that never retrains models.

# Results

## Temporal forecasting accuracy

Table II and Fig. 2 summarise 2026 test MAE by horizon. XGBoost achieves the lowest MAE at 5 of five horizons. At 1 h, MAE is 1.73 AQI points versus 1.84 for persistence (5.7% reduction); at 6 h, 6.89 versus 8.35 (17.5%); at 24 h, 18.75 versus 20.46 (8.3%). Linear Regression (8.59 at 6 h; 20.36 at 24 h) and Random Forest (7.15 at 6 h; 18.96 at 24 h) are competitive at short horizons but are weaker at 24 h, where nonlinear interaction of lagged pollution with meteorology matters more. Climatology (45.80 at 6 h) and seasonal naive (19.76 at 6 h) are substantially worse, confirming that local recent dynamics dominate short-term predictability.

<div class="table*">

| Model             |   +1 h   |   +3 h   |   +6 h   |   +12 h   |   +24 h   |
|:------------------|:--------:|:--------:|:--------:|:---------:|:---------:|
| Persistence       |   1.84   |   4.78   |   8.35   |   13.72   |   20.46   |
| Seasonal naive    |  19.33   |  19.52   |  19.76   |   20.10   |   20.46   |
| Climatology       |  45.82   |  45.81   |  45.80   |   45.78   |   45.71   |
| Linear Regression |   2.38   |   5.21   |   8.59   |   13.65   |   20.36   |
| Random Forest     |   1.82   |   4.05   |   7.15   |   11.95   |   18.96   |
| XGBoost (ours)    | **1.73** | **3.95** | **6.89** | **11.52** | **18.75** |

</div>

<figure id="fig:models">
<embed src="figures/fig_models.pdf" />
<figcaption>Test MAE by forecast horizon on 2026 data.</figcaption>
</figure>

Table III adds RMSE, $R^2$ and relative MAE reduction over persistence. Errors grow with horizon as expected, but gains over persistence remain large even at 24 h (8.3%). $R^2$ values are modest because station-level differences in AQI level are persistent, so the variance available for the model to explain is mostly short-term variation.

<div id="tab:rmse">

| Metric            | +1 h  | +3 h  | +6 h  | +12 h | +24 h |
|:------------------|:-----:|:-----:|:-----:|:-----:|:-----:|
| Persistence       | 5.39  | 9.97  | 15.35 | 23.30 | 33.25 |
| Linear Regression | 6.17  | 10.14 | 14.71 | 21.54 | 30.84 |
| Random Forest     | 5.46  | 8.64  | 12.88 | 19.54 | 29.59 |
| XGBoost (ours)    | 4.80  | 7.98  | 11.92 | 18.46 | 29.12 |
| XGBoost $R^2$     | 0.995 | 0.985 | 0.967 | 0.921 | 0.802 |
| MAE reduction (%) |  5.7  | 17.4  | 17.5  | 16.0  |  8.3  |

Test RMSE (AQI points), XGBoost $R^2$ and relative MAE reduction versus persistence.

</div>

## Uncertainty quality

Table IV and Fig. 3 show the 90% error range. Mean empirical coverage is 0.910 (target 0.90), with 0.908 at 6 h and 0.909 at 24 h. At 6 h the mean width is 34.2 AQI points and the Winkler score is 57.0. Coverage stays close to nominal at every horizon and the width grows with horizon. Coverage is slightly above nominal at most horizons, which we report rather than correct.

<div id="tab:int">

| Horizon | Cov.  | Width | Winkler |
|:--------|:-----:|:-----:|:-------:|
| +1      | 0.915 |  8.0  |  17.3   |
|         |       |       |         |
| +3      | 0.909 | 19.4  |  35.9   |
|         |       |       |         |
| +6      | 0.908 | 34.2  |  57.0   |
|         |       |       |         |
| +12     | 0.909 | 56.9  |  89.9   |
|         |       |       |         |
| +24     | 0.909 | 93.3  |  142.7  |
|         |       |       |         |

90% prediction error range on the 2026 test set: empirical coverage, mean width (AQI points) and Winkler score.

</div>

<figure id="fig:intervals">
<embed src="figures/fig_intervals.pdf" />
<figcaption>90% error range diagnostics: (a) empirical coverage against the 0.90 target and (b) mean interval width.</figcaption>
</figure>

## Statistical significance

Table V reports absolute-loss Diebold–Mariano statistics with XGBoost as model A against each alternative; negative statistics mean that XGBoost has the lower loss. Every statistic is negative and has $p<0.001$, so XGBoost is significantly more accurate than every baseline and every alternative model at every horizon. The smallest margin is against Random Forest at 24 h (statistic -14.2); the largest margins are against climatology. Because $n$ is in the millions, very small differences can be significant, so practical magnitude (the MAE gaps in Table II) should also guide model choice. Seasonal naive collapses to persistence at 24 h by construction, which explains their identical 24 h errors.

<div class="table*">

| XGBoost               |       +1 h       |      +3 h       |      +6 h       |      +12 h      |      +24 h      |
|:----------------------|:----------------:|:---------------:|:---------------:|:---------------:|:---------------:|
| vs. Persistence       |  -53.21$^{***}$  | -168.32$^{***}$ | -143.42$^{***}$ | -108.08$^{***}$ | -52.19$^{***}$  |
| vs. Climatology       | -1563.93$^{***}$ | -924.74$^{***}$ | -632.98$^{***}$ | -414.97$^{***}$ | -245.53$^{***}$ |
| vs. Seasonal naive    | -1127.37$^{***}$ | -605.40$^{***}$ | -383.11$^{***}$ | -221.69$^{***}$ | -52.19$^{***}$  |
| vs. Linear Regression | -281.54$^{***}$  | -252.03$^{***}$ | -200.43$^{***}$ | -149.92$^{***}$ | -79.51$^{***}$  |
| vs. Random Forest     |  -53.22$^{***}$  | -36.01$^{***}$  | -51.15$^{***}$  | -45.67$^{***}$  | -14.16$^{***}$  |

</div>

## Residual diagnostics and episode error analysis

Fig. 4 shows actual-versus-predicted values, the residual distribution and residual-versus-prediction for the 6 h model. Residuals are centred near zero at moderate AQI; the scatter widens with AQI level. Fig. 5 and Table VI stratify errors. For target categories up to Very Poor, XGBoost has lower MAE than persistence (for example 8.58 versus 10.93 at Moderate and 16.21 versus 19.10 at Very Poor at 6 h); in the small Severe stratum (7,591 hours) it is slightly worse (15.02 versus 14.01). Rapid-rise hours (target at least 50 points above the origin) are the hardest stratum: at 6 h MAE is 55.71 versus 76.14 for persistence, but the model systematically under-predicts these jumps (bias $-54.6$ AQI points, i.e. predicted minus observed). Errors grow with input staleness, from 6.76 at 0 h age to 15.37 when the last AQI observation is more than 6 h old, while persistence degrades faster to 25.90. Seasonally, winter errors are the largest (7.89 at 6 h), when AQI levels and hour-to-hour changes are largest.

<div class="figure*">

<embed src="figures/fig_residuals.pdf" />

</div>

<div class="figure*">

<embed src="figures/fig_error_strata.pdf" />

</div>

<div class="table*">

| Group                         | Stratum        |   +6 h    |           |             |        |   +24 h   |           |             |
|:------------------------------|:---------------|:---------:|:---------:|:-----------:|:------:|:---------:|:---------:|:-----------:|
| 3-6(lr)7-9                    |                |    $n$    | MAE (XGB) | MAE (Pers.) |  Bias  |    $n$    | MAE (XGB) | MAE (Pers.) |
| Target AQI category           | Good           |  411,026  |   4.11    |    4.14     | +2.80  |  410,945  |   11.86   |    10.08    |
|                               | Satisfactory   | 1,080,374 |   4.99    |    5.87     | +1.56  | 1,079,183 |   13.26   |    14.22    |
|                               | Moderate       |  822,529  |   8.58    |    10.93    | -0.28  |  819,952  |   22.06   |    26.27    |
|                               | Poor           |  169,666  |   14.62   |    18.70    | -4.77  |  168,684  |   43.42   |    47.77    |
|                               | Very Poor      |  45,239   |   16.21   |    19.10    | -7.39  |  44,399   |   55.40   |    53.24    |
|                               | Severe         |   7,591   |   15.02   |    14.01    | -7.98  |   7,417   |   53.80   |    43.68    |
| Rapid rise ($\geq$ 50 points) | Yes            |  20,175   |   55.71   |    76.14    | -54.64 |  129,146  |   68.00   |    80.43    |
|                               | No             | 2,516,250 |   6.49    |    7.81     | +1.00  | 2,401,434 |   16.11   |    17.23    |
| Input staleness               | 0 h            | 2,497,163 |   6.76    |    8.10     | +0.54  | 2,407,935 |   18.54   |    20.15    |
|                               | 1–3 h          |   4,354   |   10.28   |    11.44    | +2.56  |  12,588   |   20.73   |    23.08    |
|                               | 4–6 h          |   1,243   |   14.21   |    15.65    | +1.77  |  10,446   |   21.98   |    24.69    |
|                               | $>$<!-- -->6 h |  33,665   |   15.37   |    25.90    | +1.12  |  99,611   |   23.31   |    27.17    |

</div>

## Geographic generalization to unseen stations and cities

Table VII and Fig. 6 report 2026 test performance on stations and cities never seen in training. On unseen stations, XGBoost MAE is 1.88 at 1 h and 19.79 at 24 h versus 1.97 and 21.64 for persistence (4.2% and 8.5% reduction). On unseen cities, the corresponding values are 2.27 and 23.41 versus 2.24 and 25.93 (-1.2% and 9.7%). The model therefore transfers across geography using only its own causal history, co-located weather and static coordinates, although accuracy is lower than for seen stations. On unseen cities the 6 h MAE is 8.66 compared with 59.97 for hierarchical climatology and 7.53 on unseen stations. The 90% error range calibrated on seen-station validation rows gives 0.883 coverage on unseen stations at 6 h and 0.837 on unseen cities (mean width 30.7): transfer to unseen stations largely preserves calibration, while unseen cities show a clear shortfall from the 0.90 target, so recalibration on held-out cities is advisable for newly covered cities.

<div id="tab:geo">

| Model             |   +1 h   |   +3 h   |   +6 h   |   +12 h   |   +24 h   |
|:------------------|:--------:|:--------:|:--------:|:---------:|:---------:|
| *Unseen stations* |          |          |          |           |           |
| XGBoost (ours)    | **1.88** | **4.31** | **7.53** | **12.45** | **19.79** |
| Persistence       |   1.97   |   5.11   |   8.90   |   14.59   |   21.64   |
| Seasonal naive    |  20.75   |  20.91   |  21.09   |   21.37   |   21.64   |
| Climatology       |  47.15   |  47.15   |  47.13   |   47.11   |   47.03   |
| *Unseen cities*   |          |          |          |           |           |
| XGBoost (ours)    |   2.27   | **4.98** | **8.66** | **14.50** | **23.41** |
| Persistence       | **2.24** |   5.89   |  10.35   |   17.14   |   25.93   |
| Seasonal naive    |  24.95   |  25.12   |  25.32   |   25.62   |   25.93   |
| Climatology       |  60.03   |  60.00   |  59.97   |   59.90   |   59.76   |

Generalization to held-out stations and cities: 2026 test MAE (AQI points) by horizon. Models are trained on seen stations/cities (2023–2024) and validated on 2025.

</div>

<figure id="fig:generalization">
<embed src="figures/fig_generalization.pdf" />
<figcaption>Geographic generalization on 2026 test data for (a) unseen stations and (b) unseen cities.</figcaption>
</figure>

## Ablations

Table VIII and Fig. 7(a) show the feature-group ablations. Removing weather leaves test MAE essentially unchanged (7.10 versus 7.13 at 6 h; 18.86 versus 18.80 at 24 h), so co-located weather adds little beyond recent AQI and pollutant dynamics in this dataset, where weather variables are also frequently missing. Removing pollutant features raises 6 h MAE to 7.39 (+3.6%) and the compact AQI-only model gives 7.40 (+3.8%), while the lag-only model is markedly worse at 8.83 (+23.9%). Removing static coordinates has no effect on the temporal split (7.13), as expected because stations are seen during training; coordinates can matter for geographic transfer, where they help the model place an unseen station in space. The full feature set gives 7.13 MAE at 6 h and 18.80 at 24 h on the ablation training stride.

<div id="tab:abl">

| Feature set             | $p$ | MAE 6 h | $\Delta$ | MAE 24 h | $\Delta$ |
|:------------------------|:---:|:-------:|:--------:|:--------:|:--------:|
| Full (62 features)      | 62  |  7.13   |   +0.0   |  18.80   |   +0.0   |
| $-$Weather              | 51  |  7.10   |   -0.4   |  18.86   |   +0.3   |
| $-$Static coords        | 60  |  7.13   |   -0.1   |  18.89   |   +0.5   |
| $-$Pollutants           | 42  |  7.39   |   +3.6   |  19.14   |   +1.8   |
| AQI + calendar + static | 31  |  7.40   |   +3.8   |  19.24   |   +2.3   |
| AQI lags only           | 18  |  8.83   |  +23.9   |  20.45   |   +8.8   |

Feature-group ablation: number of features and test MAE at +6 h and +24 h with relative change versus the full feature set.

</div>

## Missing-history robustness

Table IX and Fig. 7(b) show test MAE when origin AQI history is randomly masked. At 6 h, XGBoost MAE rises from 7.19 with complete history to 10.25 when 75% of origin AQI values are masked, while persistence degrades from 8.77 to 11.54; at 24 h the corresponding XGBoost values are 19.71 and 21.07. The causal forward-fill, data-age features and native missing-value handling keep the model useful even under heavy missingness, and its advantage over persistence persists.

<div id="tab:rob">

| Masked     |  +6 h   |             |  +24 h  |             |
|:-----------|:-------:|:-----------:|:-------:|:-----------:|
| 2-3(lr)4-5 | XGBoost | Persistence | XGBoost | Persistence |
| 0%         |  7.19   |    8.77     |  19.71  |    21.60    |
| 25%        |  7.71   |    9.13     |  19.99  |    21.75    |
| 50%        |  8.55   |    9.80     |  20.34  |    21.99    |
| 75%        |  10.25  |    11.54    |  21.07  |    22.74    |

Test MAE (AQI points) under random masking of origin AQI history (45 stations, 2026 targets unchanged).

</div>

<div class="figure*">

<embed src="figures/fig_ablation_robustness.pdf" />

</div>

## PM$_{2.5}$ concentration forecasting

Table X reports PM$_{2.5}$ forecasting on the same split and features. At 6 h, XGBoost achieves MAE 14.05 μg m<sup>−3</sup> versus 17.83 for persistence, with 90% error range coverage 0.919. The target is secondary; the result shows that the pipeline supports pollutant-level forecasting when data volume permits.

<div id="tab:pm">

| Horizon |  MAE  | RMSE  | $R^2$ | Pers. MAE | Cov.  | Width |
|:--------|:-----:|:-----:|:-----:|:---------:|:-----:|:-----:|
| +1      | 5.98  | 14.49 | 0.889 |   6.57    | 0.909 | 27.4  |
| +3      | 9.80  | 20.18 | 0.784 |   13.15   | 0.903 | 44.1  |
| +6      | 14.05 | 27.31 | 0.602 |   17.83   | 0.919 | 71.0  |
| +12     | 15.23 | 28.29 | 0.572 |   20.01   | 0.911 | 72.8  |
| +24     | 14.52 | 27.89 | 0.583 |   15.84   | 0.912 | 68.6  |

PM$_{2.5}$ ($\si{\micro\gram\per\cubic\meter}$) test results: XGBoost MAE, RMSE, $R^2$, persistence MAE, and 90% error range coverage and mean width.

</div>

## Spike intelligence

The Gaussian anomaly detector is fitted on 2023–2024 after normalising continuous features per station (median and IQR from 2023–2024), so a high score means “unusual for this station” rather than “high relative to the national median”; without this step, high-pollution stations were flagged almost continuously. Thresholds are the 98th, 98th and 99.5th percentiles of 2025 held-out scores (flag threshold 36.450). Against the heuristic reference on 2026 data, precision is 0.140, recall 0.374 and $F_1$ 0.203 (Table XI, Fig. 8). Agreement depends strongly on the definition of “unusual”: the reference marks every hour above a station’s historical 99.5th percentile as well as sharp rises, while the detector also responds to multivariate combinations and does not flag a high but steady level as unusual. We therefore present the anomaly layer as a ranked screening signal, not as an incident classifier. We find 25,650 sustained pollution episodes (at least 6 consecutive hours at AQI $\ge 201$) in the panel; flagged readings inside them are labelled sustained episodes, while isolated flags prompt a data-quality review.

<div id="tab:an">

| Scored    |  TP   |   FP   |  FN   | Prec. | Rec.  | $F_1$ |
|:----------|:-----:|:------:|:-----:|:-----:|:-----:|:-----:|
| 2,560,465 | 5,721 | 35,282 | 9,583 | 0.140 | 0.374 | 0.203 |

Anomaly detection agreement with a rule-based heuristic reference on 2026 data (not ground-truth incident labels).

</div>

<figure id="fig:anomaly">
<embed src="figures/fig_anomaly.pdf" />
<figcaption>(a) Anomaly score distribution with calibrated thresholds (2026 sample). (b) Example of a high-scoring anomalous reading with <span class="math inline">±</span>36 h of observed AQI.</figcaption>
</figure>

## Feature importance

Fig. 9 shows the top XGBoost gain features for +6 h forecasts. The most important features are aqi 1 hour before origin (40.6% gain share), mean aqi over the last 6 hours (27.6% gain share), aqi 2 hours before origin (25.3% gain share), aqi 3 hours before origin (2.8% gain share), and mean pm2.5 over the last 24 hours (0.4% gain share). The dominance of recent AQI lags and rolling means confirms that local persistence carries most short-term signal, while pollutant and weather features contribute the incremental predictive value seen in the ablations. Gain importance describes model behaviour, not physical causation.

<div class="figure*">

<embed src="figures/fig_importance.pdf" />

</div>

## Forecast example

Fig. 10 shows observed AQI and +6 h/+24 h forecasts with the 90% error range for a Delhi station during a high-pollution period in the 2026 test set. The model tracks the observed trajectory and widens the interval during the episode.

<figure id="fig:forecast">
<embed src="figures/fig_forecast_example.pdf" />
<figcaption>Observed AQI and +6 h / +24 h forecasts with the 90% error range on a 2026 test window for a Delhi station.</figcaption>
</figure>

# Discussion

## What the results show

Three findings stand out. First, a single national model with causal, station-local features substantially outperforms persistence and climatology at all horizons for well-covered stations, and the gain persists at 24 h where climatological and seasonal-naive baselines are weak. Second, a simple symmetric 90% error range calibrated on 2025 validation absolute errors gives near-nominal coverage at national scale and is cheap to maintain. It is deliberately not adaptive to heteroscedasticity, which remains a topic for future work.

## Limitations

The study has important limitations. Station-level data describe a monitor’s surroundings, not street-level or personal exposure; a nearby station is not necessarily representative of a person. The coverage rule excludes poorly covered and newly commissioned stations, so results describe the well-instrumented part of the CPCB network. The assessment covers one dataset snapshot (2023 to November 2026); the test year is a single year and its pollution regimes may differ from future years. Geographic holdouts remain within the same network, instrument types and AQI methodology. Origin subsampling during fitting trades a small amount of training density for computational feasibility. The 90

## Threats to validity

Internal validity is supported by embargoed chronological splits, leakage unit tests and training-only preprocessing. Construct validity relies on official CPCB AQI as the target and on standard error and interval metrics. External validity is addressed, but not fully established, by unseen-station and unseen-city holdouts. Conclusion validity is supported by Diebold–Mariano tests with Newey–West variance and small-sample correction, while practical significance is assessed with MAE reductions.

## Reproducibility and deployment

The pipeline downloads only public files, records checksums and access dates, fixes random seeds, stores every intermediate artefact and regenerates all models and metrics with one command. The interactive application loads saved models and metadata, reads saved feature importance, and provides the same forecast, anomaly, historical and safer-time views built on the same artefacts, without retraining.

# Conclusion and Future Work

Nimbora provides a reproducible, nationally scoped benchmark for multi-horizon station-level AQI and PM$_{2.5}$ forecasting in India. Using 350 CPCB stations, 62 causal features, chronological and geographic holdouts, calibrated 90% error ranges and a suite of baselines and diagnostics, we show that gradient-boosted trees improve substantially over persistence and climatology, transfer to unseen stations and cities with a measurable gap, remain robust to heavy missing history, and can be paired with anomaly screening and XGBoost gain feature importance. Future work will train all 24 hourly horizons, add neighbour-station and satellite covariates under strict leakage control, evaluate adaptive interval methods under seasonal shift, and integrate live CPCB or OpenAQ ingestion for operational forecasting.

# Data and Code Availability

The data sources are public: Vonter/india-cpcb-aqi (ODbL 1.0) and xKDR Air-Quality-Database station locations (CC-BY 4.0). Code, configuration, tests, notebooks, saved metrics, model card and this paper are part of the Nimbora repository. The benchmark can be rebuilt with `python -m nimbora.cli all` and the dashboard started with `streamlit run app/streamlit_app.py`.

# References

1.  World Health Organization, *WHO Global Air Quality Guidelines: Particulate Matter (PM$_{2.5}$ and PM$_{10}$), Ozone, Nitrogen Dioxide, Sulfur Dioxide and Carbon Monoxide*. Geneva: WHO, 2021.

2.  S. K. Guttikunda, R. Goel, and P. Pant, “Nature of air pollution, emission sources, and management in the Indian cities,” *Atmospheric Environment*, vol. 95, pp. 501–510, 2014.

3.  Central Pollution Control Board, “National Air Quality Index,” CPCB, India, 2014. \[Online\]. Available: https://cpcb.nic.in/

4.  OpenAQ, “OpenAQ API documentation,” \[Online\]. Available: https://docs.openaq.org/

5.  A. Agarwal and M. Sahu, “Forecasting PM$_{2.5}$ concentrations using statistical modeling for Bengaluru and Delhi regions,” *Environmental Monitoring and Assessment*, vol. 195, art. 502, 2023, doi: 10.1007/s10661-023-11045-8.

6.  K. Kumar and B. P. Pande, “Air pollution prediction with machine learning: a case study of Indian cities,” *International Journal of Environmental Science and Technology*, vol. 20, pp. 5333–5348, 2023, doi: 10.1007/s13762-022-04241-5.

7.  D. Sharma, S. Thapar, and K. Sachdeva, “Enhancing particulate matter prediction in Delhi: insights from statistical and machine learning models,” *Environmental Monitoring and Assessment*, vol. 197, art. 723, 2025, doi: 10.1007/s10661-025-14121-3.

8.  H. Karnati, A. Soma, A. Alam, and B. Kalaavathi, “Comprehensive analysis of various imputation and forecasting models for predicting PM$_{2.5}$ pollutant in Delhi,” *Neural Computing and Applications*, vol. 37, pp. 11441–11458, 2025, doi: 10.1007/s00521-025-11047-2.

9.  D. Shakya, V. Deshpande, M. K. Goyal, and M. Agarwal, “PM$_{2.5}$ air pollution prediction through deep learning using meteorological, vehicular, and emission data: A case study of New Delhi, India,” *Journal of Cleaner Production*, vol. 427, art. 139278, 2023, doi: 10.1016/j.jclepro.2023.139278.

10. N. Ahmad and V. Kumar, “Spatio-temporal forecasting using a hybrid BiGRU-1DCNN model for PM$_{2.5}$ concentrations in Delhi, India (2018–2023) across multiple monitoring stations,” *Water, Air, & Soil Pollution*, vol. 236, art. 459, 2025, doi: 10.1007/s11270-025-08103-x.

11. A. Barthwal and A. K. Goel, “Advancing air quality prediction models in urban India: a deep learning approach integrating DCNN and LSTM architectures for AQI time-series classification,” *Modeling Earth Systems and Environment*, vol. 10, pp. 2935–2955, 2024, doi: 10.1007/s40808-023-01934-9.

12. T. Sreenivasulu and G. M. Rayalu, “Enhanced PM$_{2.5}$ prediction in Delhi using a novel optimized STL-CNN-BILSTM-AM hybrid model,” *Asian Journal of Atmospheric Environment*, vol. 18, art. 25, 2024, doi: 10.1007/s44273-024-00048-7.

13. A. Dhandapani, J. Iqbal, and R. N. Kumar, “Application of machine learning (individual vs stacking) models on MERRA-2 data to predict surface PM$_{2.5}$ concentrations over India,” *Chemosphere*, vol. 340, art. 139966, 2023, doi: 10.1016/j.chemosphere.2023.139966.

14. xKDR Forum, “India Air Quality Database,” 2026, doi: 10.5281/zenodo.24869180. \[Online\]. Available: https://github.com/xKDR/Air-Quality-Database

15. Vonter, “india-cpcb-aqi: 15-minutely air quality and hourly AQI measurements in India,” dataset, Open Database License 1.0, 2026. \[Online\]. Available: https://github.com/Vonter/india-cpcb-aqi

16. R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Melbourne, Australia: OTexts, 2021.

17. L. Breiman, “Random forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

18. T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794.

19. T. Gneiting and A. E. Raftery, “Strictly proper scoring rules, prediction, and estimation,” *Journal of the American Statistical Association*, vol. 102, no. 477, pp. 359–378, 2007.

20. F. X. Diebold and R. S. Mariano, “Comparing predictive accuracy,” *Journal of Business & Economic Statistics*, vol. 13, no. 3, pp. 253–263, 1995.

21. D. I. Harvey, S. J. Leybourne, and P. Newbold, “Testing the equality of prediction mean squared errors,” *International Journal of Forecasting*, vol. 13, no. 2, pp. 281–291, 1997.

22. W. K. Newey and K. D. West, “A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix,” *Econometrica*, vol. 55, no. 3, pp. 703–708, 1987.
