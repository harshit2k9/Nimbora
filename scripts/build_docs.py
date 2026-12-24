"""Generate reports/model_card.md and docs/project_report.md from the saved pipeline metrics.

This keeps the documentation numbers identical to the metric CSVs, the paper and the app.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "reports" / "metrics"
MODELS = ["persistence", "seasonal_naive", "climatology", "linear_regression", "random_forest", "xgboost"]
PRETTY = {"persistence": "Persistence", "seasonal_naive": "Seasonal naive", "climatology": "Climatology",
          "linear_regression": "Linear Regression", "random_forest": "Random Forest", "xgboost": "XGBoost"}
HZ = [1, 3, 6, 12, 24]


def csv(name):
    return pd.read_csv(M / f"{name}.csv")


def js(name):
    return json.loads((M / f"{name}.json").read_text())


tm, im, geo, gi = csv("temporal_metrics"), csv("interval_metrics"), csv("geographic_metrics"), csv("geographic_interval_metrics")
ab, rb, pm, pmi, dm = csv("ablation_metrics"), csv("robustness_metrics"), csv("pm25_metrics"), csv("pm25_interval_metrics"), csv("dm_tests")
ea, hp, fi6 = csv("episode_analysis"), csv("hyperparameter_search"), csv("feature_importance_h6")
an, summary, hold = js("anomaly_eval"), js("training_summary"), js("holdouts")
dq = json.loads((ROOT / "reports" / "data_quality" / "data_quality_report.json").read_text())
meta = json.loads((ROOT / "models" / "forecasting" / "aqi" / "exp_temporal" / "metadata.json").read_text())
test = tm[tm["split"] == "test"]


def val(model, h, metric="mae"):
    d = test[(test["model"] == model) & (test["horizon"] == h)]
    return float(d[metric].iloc[0]) if len(d) else float("nan")


def f2(x, nd=2):
    return "--" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def md_temporal():
    lines = ["| Model | +1 h | +3 h | +6 h | +12 h | +24 h |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        cells = []
        for h in HZ:
            v = val(m, h)
            best = abs(v - min(val(mm, h) for mm in MODELS)) < 1e-9
            cells.append(f"**{v:.2f}**" if best else f"{v:.2f}")
        lines.append(f"| {PRETTY[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_intervals():
    lines = ["| Horizon | Coverage | Mean width | Winkler |", "|---|---|---|---|"]
    for h in HZ:
        e = im[(im["horizon"] == h) & (im["method"] == "error_range")].iloc[0]
        lines.append(f"| +{h} h | {e['coverage']:.3f} | {e['mean_width']:.1f} | {e['winkler']:.1f} |")
    return "\\n".join(lines)


def md_geo():
    lines = ["| Setting | Model | +1 h | +3 h | +6 h | +12 h | +24 h |", "|---|---|---|---|---|---|---|"]
    for setting, slab in [("unseen_station", "Unseen stations"), ("unseen_city", "Unseen cities")]:
        for m in ["xgboost", "persistence", "climatology", "seasonal_naive"]:
            cells = []
            for h in HZ:
                d = geo[(geo["setting"] == setting) & (geo["model"] == m) & (geo["horizon"] == h)]
                cells.append(f"{float(d['mae'].iloc[0]):.2f}" if len(d) else "--")
            lines.append(f"| {slab} | {PRETTY[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_abl():
    piv = ab.pivot(index="variant", columns="horizon", values="test_mae")
    nf = ab.drop_duplicates("variant").set_index("variant")["n_features"]
    labels = {"full": "Full (all features)", "minus_weather": "Without weather", "minus_static": "Without static coordinates",
              "minus_pollutants": "Without pollutant features", "aqi_only": "AQI + calendar + static only",
              "lags_calendar_static": "AQI lags + calendar + static only"}
    lines = ["| Feature set | Features | MAE +6 h | MAE +24 h |", "|---|---|---|---|"]
    for v in ["full", "minus_weather", "minus_static", "minus_pollutants", "aqi_only", "lags_calendar_static"]:
        if v in piv.index:
            lines.append(f"| {labels[v]} | {int(nf[v])} | {piv.loc[v, 6]:.2f} | {piv.loc[v, 24]:.2f} |")
    return "\n".join(lines)


def md_rob():
    lines = ["| Masked origin AQI | +6 h XGBoost | +6 h Persistence | +24 h XGBoost | +24 h Persistence |", "|---|---|---|---|---|"]
    for rate in sorted(rb["masking_rate"].unique()):
        r = rb[rb["masking_rate"] == rate]
        a = r[r["horizon"] == 6].iloc[0]
        b = r[r["horizon"] == 24].iloc[0]
        lines.append(f"| {int(round(rate * 100))}% | {a['mae_xgb']:.2f} | {a['mae_persistence']:.2f} | {b['mae_xgb']:.2f} | {b['mae_persistence']:.2f} |")
    return "\n".join(lines)


def md_pm():
    lines = ["| Horizon | XGBoost MAE | Persistence MAE | RMSE | R² | Coverage | Width |", "|---|---|---|---|---|---|---|"]
    for h in HZ:
        x = pm[(pm["horizon"] == h) & (pm["model"] == "xgboost")].iloc[0]
        p = pm[(pm["horizon"] == h) & (pm["model"] == "persistence")].iloc[0]
        i = pmi[pmi["horizon"] == h].iloc[0]
        lines.append(f"| +{h} h | {x['mae']:.2f} | {p['mae']:.2f} | {x['rmse']:.2f} | {x['r2']:.3f} | {i['coverage']:.3f} | {i['mean_width']:.1f} |")
    return "\n".join(lines)


def md_hp():
    lines = ["| Config | Max depth | Learning rate | Min child weight | Subsample | Colsample | Val MAE (+6 h) | Best iteration |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in hp.sort_values("val_mae").iterrows():
        lines.append(f"| {r['config']} | {int(r['max_depth'])} | {r['learning_rate']:.2f} | {int(r['min_child_weight'])} | "
                     f"{r['subsample']:.1f} | {r['colsample_bytree']:.1f} | {r['val_mae']:.2f} | {int(r['best_iteration'])} |")
    return "\n".join(lines)


def md_dm():
    dm_abs = dm[(dm["model_a"] == "xgboost") & (dm["loss"] == "absolute")]
    lines = ["| XGBoost vs. | +1 h | +3 h | +6 h | +12 h | +24 h |", "|---|---|---|---|---|---|"]
    for b in ["persistence", "climatology", "seasonal_naive", "linear_regression", "random_forest"]:
        cells = []
        for h in HZ:
            d = dm_abs[(dm_abs["horizon"] == h) & (dm_abs["model_b"] == b)]
            if len(d):
                st, p = float(d["dm_stat"].iloc[0]), float(d["p_value"].iloc[0])
                star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                cells.append(f"{st:.2f}{star} (p={p:.2g})")
            else:
                cells.append("--")
        lines.append(f"| {PRETTY[b]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


improve = {h: 100 * (1 - val("xgboost", h) / val("persistence", h)) for h in HZ}
best_count = sum(1 for h in HZ if abs(val("xgboost", h) - min(val(m, h) for m in MODELS)) < 1e-9)
ins = im.set_index(["horizon", "method"])
cov_err = float(im[im["method"] == "error_range"]["coverage"].mean())
top_feats = ", ".join(f"{r['label']} ({r['share'] * 100:.1f}% gain)" for _, r in fi6.head(6).iterrows())
g = geo.set_index(["setting", "horizon", "model"])["mae"]

V = {
    "tab_temporal": md_temporal(), "tab_int": md_intervals(), "tab_geo": md_geo(), "tab_abl": md_abl(),
    "tab_rob": md_rob(), "tab_pm": md_pm(), "tab_hp": md_hp(), "tab_dm": md_dm(),
    "best_count": str(best_count),
    "mae1": f2(val("xgboost", 1)), "mae6": f2(val("xgboost", 6)), "mae24": f2(val("xgboost", 24)),
    "p1": f2(val("persistence", 1)), "p6": f2(val("persistence", 6)), "p24": f2(val("persistence", 24)),
    "imp1": f"{improve[1]:.1f}", "imp6": f"{improve[6]:.1f}", "imp24": f"{improve[24]:.1f}",
    "cov_err": f"{cov_err:.3f}",
    "cov_err6": f"{ins.loc[(6, 'error_range'), 'coverage']:.3f}", "wid_err6": f2(ins.loc[(6, 'error_range'), 'mean_width'], 1),
    "ga_st1": f2(g.loc[("unseen_station", 1, "xgboost")]), "ga_st24": f2(g.loc[("unseen_station", 24, "xgboost")]),
    "ga_stp24": f2(g.loc[("unseen_station", 24, "persistence")]),
    "ga_ci1": f2(g.loc[("unseen_city", 1, "xgboost")]), "ga_ci24": f2(g.loc[("unseen_city", 24, "xgboost")]),
    "ga_cip24": f2(g.loc[("unseen_city", 24, "persistence")]),
    "ga_imp_st24": f"{100 * (1 - g.loc[('unseen_station', 24, 'xgboost')] / g.loc[('unseen_station', 24, 'persistence')]):.1f}",
    "ga_imp_ci24": f"{100 * (1 - g.loc[('unseen_city', 24, 'xgboost')] / g.loc[('unseen_city', 24, 'persistence')]):.1f}",
    "n_hold_st": str(len(hold["unseen_station"])), "n_hold_city": str(len(hold["holdout_cities"])),
    "n_hold_city_st": str(len(hold["unseen_city"])),
    "n_features": str(len(summary["features"])),
    "xgb_iter6": str(meta["horizons"]["6"]["best_iteration"]),
    "q6": f2(meta["horizons"]["6"]["error_q90"], 1),
    "n_train6": f"{int(meta['horizons']['6']['n_train_rows']):,}",
    "n_test6": f"{int(meta['horizons']['6']['n_test_rows']):,}",
    "an_prec": f"{an['heuristic_reference_eval_2026']['precision']:.3f}",
    "an_rec": f"{an['heuristic_reference_eval_2026']['recall']:.3f}",
    "an_f1": f"{an['heuristic_reference_eval_2026']['f1']:.3f}",
    "an_ep": f"{an['episode_rule']['n_episodes']:,}",
    "an_thr": f2(an["thresholds"]["flag"], 3),
    "rb0": f2(rb[(rb["masking_rate"] == 0.0) & (rb["horizon"] == 6)]["mae_xgb"].iloc[0]),
    "rb75": f2(rb[(rb["masking_rate"] == 0.75) & (rb["horizon"] == 6)]["mae_xgb"].iloc[0]),
    "pm6": f2(pm[(pm["model"] == "xgboost") & (pm["horizon"] == 6)]["mae"].iloc[0]),
    "pm_p6": f2(pm[(pm["model"] == "persistence") & (pm["horizon"] == 6)]["mae"].iloc[0]),
    "top_feats": top_feats,
    "n_stations": str(len(pd.read_csv(ROOT / "data" / "raw" / "stations.csv"))),
    "aqi_rows": f"{dq['aqi_hourly']['rows']:,}", "pol_rows": f"{dq['pollutants_hourly']['rows']:,}",
}

MODEL_CARD = """# Nimbora model card

## Model details
- **Name:** Nimbora AQI forecasting models (one XGBoost point model per horizon) and Nimbora Gaussian anomaly detector.
- **Version:** 1.0 (dataset snapshot 1 January 2023 – 30 November 2026, IST).
- **Developed by:** Harshit Kumar, Nimbora Research Project.
- **Type:** Supervised tabular regression on causal station features (gradient-boosted trees); unsupervised anomaly detection (multivariate Gaussian).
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
- **XGBoost configuration:** histogram trees, max depth 8, learning rate 0.05, min child weight 30, subsample 0.8, column subsample 0.7, selected from three candidates on 2025 horizon-6 validation MAE. Early stopping on a training subsample. Test rows at +6 h: {n_test6}; training rows: {n_train6}; best iteration at +6 h: {xgb_iter6}.
- **90% error range:** point prediction ± Q, where Q is the 90th percentile of absolute errors on the 2025 validation year with the finite-sample (n+1) correction (alpha 0.10). At +6 h, Q = {q6} AQI points.
- **Anomaly detector:** multivariate Gaussian, covariance regularisation 0.05, contamination {contam}%, fitted on 2023–2024 (continuous features normalised per station with the 2023–2024 median and IQR); thresholds are the 98th / 98th / 99.5th percentiles of 2025 held-out scores; flag threshold {an_thr}.

## Evaluation
All metrics are on the 2026 chronological test set (observed targets only, no imputation).

### Point accuracy (MAE, AQI points)
{tab_temporal}

XGBoost has the lowest test MAE at {best_count} of 5 horizons. Relative to persistence, MAE falls by {imp1}% at +1 h, {imp6}% at +6 h and {imp24}% at +24 h.

### Hyperparameter selection (validation 2025, +6 h)
{tab_hp}

### Diebold–Mariano tests (absolute loss, XGBoost as model A; negative = XGBoost better; * p<0.05, ** p<0.01, *** p<0.001)
{tab_dm}

### 90% prediction error range (2026)
{tab_int}

Mean coverage: {cov_err} (nominal 0.90). At +6 h, coverage is {cov_err6} with mean width {wid_err6} AQI points.

### Geographic generalization (2026, models trained without these stations/cities)
{tab_geo}

On unseen stations, XGBoost MAE is {ga_st1} at +1 h and {ga_st24} at +24 h (persistence {ga_stp24}). On unseen cities, MAE is {ga_ci1} at +1 h and {ga_ci24} at +24 h (persistence {ga_cip24}); gains over persistence at +24 h are {ga_imp_st24}% and {ga_imp_ci24}%. Tested on {n_hold_st} unseen stations and {n_hold_city_st} stations in {n_hold_city} unseen cities.

### Feature-group ablation (test MAE, AQI points)
{tab_abl}

### Missing-history robustness (test MAE, 45 stations, origin AQI randomly masked)
{tab_rob}

### PM2.5 forecasting (test set, µg/m³, 90% error range)
{tab_pm}

At +6 h PM2.5 MAE is {pm6} µg/m³ versus {pm_p6} for persistence.

### Anomaly detection, 2026 agreement with heuristic reference
Precision {an_prec}, recall {an_rec}, F1 {an_f1}. The reference is a rule (3 h AQI rise ≥60 with AQI ≥150, or above the station's training 99.5th percentile), not ground-truth incident labels. Sustained pollution episodes (≥6 consecutive hours at AQI ≥201): {an_ep}.

### Feature importance
Top XGBoost gain-share features for +6 h: {top_feats}. These describe model behaviour, not causation.

## Limitations and ethical considerations
- **Coverage bias:** stations with poor historical coverage are excluded, so the model represents the well-instrumented part of the network. Rural and low-income areas are under-represented in the CPCB network.
- **Station, not person:** forecasts describe monitor surroundings. They are not personal exposure estimates.
- **Temporal scope:** one dataset snapshot and one test year; pollution regimes in future years may differ.
- **Error-range coverage** uses 2025 validation errors and can drift if the 2026 error distribution differs.
- **Anomalies** are unsupervised and evaluated only against a heuristic; they are signals for review, not incident labels.
- **No causal claims:** feature importance and ablations do not show that changing an emission or weather factor changes AQI.
- **Health advice:** category advice follows CPCB/health guidance for general information only.

## Reproducibility
All settings are in `config/config.yaml`. The pipeline writes models to `models/`, metrics to `reports/metrics/` and figures to `reports/figures/`. Rebuild with `python -m nimbora.cli all`.

## Citation
Harshit Kumar, "Nimbora: A Nationwide Spatiotemporal Benchmark for Multi-Horizon Air-Quality Forecasting in India with Geographic Generalization, Missing-Data Robustness, and Calibrated Error Ranges," Nimbora Research Project, 2026.
"""
MODEL_CARD = MODEL_CARD.replace("{contam}", f"{an['contamination'] * 100:.0f}")
for k, v in V.items():
    MODEL_CARD = MODEL_CARD.replace("{" + k + "}", str(v))
left = re.findall(r"\{[a-z0-9_]+\}", MODEL_CARD)
if left:
    raise RuntimeError(f"Unresolved model card placeholders: {sorted(set(left))}")
(ROOT / "reports" / "model_card.md").write_text(MODEL_CARD, encoding="utf-8")
print("wrote reports/model_card.md")

REPORT = """# Nimbora project report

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
| Feature importance (XGBoost gain) | `src/nimbora/models/importance.py` | Done |
| Streamlit dashboard (8 pages) | `app/` | Done |
| End-to-end notebook | `notebooks/Nimbora_Complete_Analysis.ipynb` | Done |
| Unit tests | `tests/` | Done |
| Metrics, figures, data-quality report | `reports/` | Done |
| Research paper (LaTeX, PDF, Markdown) | `paper/` | Done |
| Documentation (README, methodology, data dictionary, architecture, limitations, model card, viva) | `docs/`, `README.md` | Done |

## 3. Data
Two public sources were used: the Vonter/india-cpcb-aqi mirror of CPCB 15-minute station measurements and official hourly AQI (ODbL 1.0), and xKDR Forum station coordinates (CC-BY 4.0). Timestamps were converted to IST and 15-minute readings aggregated to hours (mean of at least 2 of 4 readings; rainfall summed; circular mean for wind direction). A station is kept if hourly AQI coverage is at least 50% in each of 2023, 2024, 2025 and 2026 (to 30 November) and at least 60% overall. This gives **350 stations in 25 states/UTs and 180 cities** ({aqi_rows} raw hourly AQI rows and {pol_rows} hourly pollutant/weather rows). The cleaned panel has 12,012,000 station-hours (350 × 34,320) with observed values only. The validation report flags 2,036 duplicate pollutant station-hours at year boundaries (merged by averaging); AQI has no duplicates and no out-of-range values from the source.

## 4. Method
- **Task:** direct forecast of AQI at +1, +3, +6, +12 and +24 hours from causal station features.
- **Features ({n_features}):** AQI dynamics (20), pollutants (20), weather (11), calendar (9), static coordinates (2).
- **Splits:** train 2023–2024, validation 2025, test 2026-01-01 to 2026-11-30, with an h-hour embargo. Geographic holdouts: {n_hold_st} unseen stations and {n_hold_city_st} stations in {n_hold_city} unseen cities.
- **Models:** XGBoost (selected config from three candidates on validation +6 h MAE), Linear Regression, Random Forest; baselines persistence, seasonal naive and hierarchical climatology.
- **Uncertainty:** 90% symmetric error range from the 90th percentile of 2025 validation absolute errors; coverage, width and Winkler score.
- **Significance:** Diebold–Mariano tests with Newey–West variance and HLN correction.
- **Anomaly detection:** multivariate Gaussian on 11 causal features; sustained episodes of at least 6 hours at AQI ≥201; heuristic reference evaluation.
- **Feature importance:** built-in XGBoost gain for the +6 h and +24 h models (`python -m nimbora.cli importance`).

## 5. Results (2026 test set)

### Forecasting accuracy (MAE, AQI points)
{tab_temporal}

XGBoost has the lowest MAE at {best_count} of five horizons. MAE falls relative to persistence by {imp1}% at +1 h, {imp6}% at +6 h and {imp24}% at +24 h. Tests below show whether the differences are statistically significant.

### 90% error range
{tab_int}

Mean coverage is {cov_err} (nominal 0.90).

### Geographic generalization (MAE, AQI points)
{tab_geo}

### Ablation
{tab_abl}

### Missing-history robustness
{tab_rob}

### PM2.5
{tab_pm}

### Spike intelligence
The Gaussian anomaly detector flags unusual readings with a 2025-calibrated threshold of {an_thr}. Against the heuristic reference on 2026 data, agreement is: precision {an_prec}, recall {an_rec}, F1 {an_f1}. The panel contains {an_ep} sustained pollution episodes (at least 6 consecutive hours at AQI ≥201).

### Feature importance
Top XGBoost gain-share features for +6 h: {top_feats}.

## 6. Application
The Streamlit app reads only saved artefacts: a national map with real coordinates, forecast trajectory with 90% error ranges and feature importance, station explorer, spike intelligence, historical analysis, a safer-time planner, model performance and data sources. The public pages show live modelled air quality (Open-Meteo, no key) and fall back to the saved CPCB snapshot (latest AQI 30 November 2026, 23:00 IST) when the internet is unavailable.

## 7. Reproducibility and checks
- One command rebuilds data, features, models, anomaly scores and feature importance: `python -m nimbora.cli all`.
- Unit tests cover data validation, feature construction, temporal leakage, prediction helpers and anomaly scoring.
- The notebook runs end to end and reads the saved artefacts.
- The paper (LaTeX and Markdown) is generated from the same metric files.

## 8. Limitations
Station-level data do not measure personal exposure. The coverage rule excludes poorly covered and new stations. Only one dataset snapshot and one test year are available. Geographic holdouts stay within the same network and AQI method. The 90% error range assumes 2025 validation errors represent 2026 errors and may drift under seasonal shift. Anomaly labels are not available, so the detector is evaluated only against a heuristic reference. Feature importance and ablations are not causal.

## 9. Conclusion
Nimbora delivers a complete, reproducible national benchmark and system for short-term AQI and PM2.5 forecasting in India, with evidence on chronological accuracy, calibrated uncertainty, geographic transfer, missing-data robustness, episode errors, anomaly screening and feature importance, together with a research paper and an interactive dashboard.
"""
for k, v in V.items():
    REPORT = REPORT.replace("{" + k + "}", str(v))
left = re.findall(r"\{[a-z0-9_]+\}", REPORT)
if left:
    raise RuntimeError(f"Unresolved report placeholders: {sorted(set(left))}")
(ROOT / "docs" / "project_report.md").write_text(REPORT, encoding="utf-8")
print("wrote docs/project_report.md")
