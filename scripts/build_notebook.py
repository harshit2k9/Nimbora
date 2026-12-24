"""Generate the Nimbora analysis notebook (notebooks/Nimbora_Complete_Analysis.ipynb)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "Nimbora_Complete_Analysis.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = []

cells.append(md("""
# Nimbora: Nationwide Multi-Horizon Air-Quality Forecasting for India
### Complete, reproducible analysis notebook (CPCB stations, Jan 2023 - Nov 2026)

**Author:** Harshit Kumar

This notebook is the reproducible analytical record of the Nimbora project. It loads the artefacts produced by the
`nimbora` pipeline (`src/nimbora/`), walks through data quality, exploratory analysis, leakage-safe feature engineering,
chronological and geographic validation, model comparison, uncertainty quantification, ablations, missing-data robustness,
pollution-episode error analysis, Isolation Forest anomaly detection, SHAP explainability and a safer-time example.

**Research questions**
1. Can a national station-level model forecast CPCB AQI at 1-24 h horizons better than persistence, seasonal-naive and climatology baselines?
2. Does it generalize to unseen monitoring stations and unseen cities?
3. How robust is it when origin history is missing, and how accurate is it during high-pollution and rapid-change periods?
4. Are the 90% prediction intervals calibrated?
5. Which feature groups and model inputs drive forecast accuracy and individual predictions?
6. Can a causal Isolation Forest detect unusual pollution behaviour, and how does it compare with a rule-based reference?
"""))

cells.append(md("""
## 1. Environment and reproducibility settings
Fixed seed 42 is used for all sampling and model fitting. All timestamps in the data are Indian Standard Time (IST).
"""))
cells.append(code("""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
%matplotlib inline

import sklearn, xgboost, shap, polars
from nimbora.utils.config import load_config, resolve
from nimbora.features.build_features import FEATURE_COLUMNS, FEATURE_GROUPS, HUMAN_READABLE, build_station_features

CFG = load_config()
SEED = int(CFG["project"]["random_seed"])
np.random.seed(SEED)
print("python:", sys.version.split()[0], "| polars:", polars.__version__, "| pandas:", pd.__version__,
      "| numpy:", np.__version__, "| scikit-learn:", sklearn.__version__, "| xgboost:", xgboost.__version__, "| shap:", shap.__version__)
print("seed:", SEED, "| horizons:", CFG["features"]["horizons"])
RAW = resolve(CFG["data"]["raw_dir"]); INTERIM = resolve(CFG["data"]["interim_dir"])
PROCESSED = resolve(CFG["data"]["processed_dir"]); METRICS = resolve(CFG["paths"]["metrics_dir"])
FIG = resolve(CFG["paths"]["figures_dir"])
FIG.mkdir(parents=True, exist_ok=True)
"""))

cells.append(md("""
## 2. Dataset source, schema and station selection
Primary source: CPCB 15-minute station measurements and official hourly AQI reports for all India, retrieved through the
Vonter/india-cpcb-aqi mirror (ODbL 1.0) of the CPCB Data and AQI repositories. Station coordinates: xKDR Air-Quality-Database (CC-BY 4.0).
Stations are included when hourly AQI coverage is at least 50% in every year 2023-2026 (to 30 Nov) and at least 60% overall.
"""))
cells.append(code("""
stations = pl.read_csv(RAW / "stations.csv").to_pandas()
print("stations:", len(stations), "| states/UTs:", stations["State"].nunique(), "| cities:", stations["City"].nunique())
print("stations with coordinates:", stations["latitude"].notna().sum())
display(stations[["Station ID","Station Name","State","City","cov2023","cov2024","cov2025","cov2026","covall"]].head(8).round(3))
stations["covall"].describe().round(3).to_frame().T
"""))
cells.append(code("""
meta = json.loads((RAW / "source_metadata.json").read_text())
print("generated:", meta["generated_utc"])
print("primary source:", meta["primary_source"]["name"], "| licence:", meta["primary_source"]["licence"])
print("selection rule:", meta["selection_rule"]["min_yearly_coverage"], "yearly,", meta["selection_rule"]["min_overall_coverage"], "overall")
for k, v in meta["files"].items():
    print(f"  {k}: {v['bytes']:,} bytes  sha256={v['sha256'][:16]}...")
"""))

cells.append(md("## 3. Data-quality assessment"))
cells.append(code("""
dq = json.loads((resolve(CFG["paths"]["data_quality_dir"]) / "data_quality_report.json").read_text())
print("AQI hourly rows:", f"{dq['aqi_hourly']['rows']:,}", "| duplicates:", dq["aqi_hourly"]["duplicate_station_timestamp_rows"],
      "| out of range:", dq["aqi_hourly"]["out_of_range"])
print("Pollutant rows:", f"{dq['pollutants_hourly']['rows']:,}", "| year-boundary duplicate hours:",
      dq["pollutants_hourly"]["duplicate_station_timestamp_rows"])
print("Missing coordinates:", dq["stations"]["missing_coordinates"], "| outside India bounds:", dq["stations"]["coordinates_outside_india_bounds"])
display(pd.DataFrame(dq["aqi_hourly"]["by_year"]))
display(pd.DataFrame(dq["pollutants_hourly"]["by_year"]))
miss = pd.Series(dq["pollutants_hourly"]["missingness"]).sort_values(ascending=False)
miss.round(3).to_frame("missing_fraction")
"""))

cells.append(md("## 4. Exploratory data analysis"))
cells.append(code("""
# Station map
fig, ax = plt.subplots(figsize=(7, 6))
s = stations.dropna(subset=["latitude","longitude"])
sc = ax.scatter(s["longitude"], s["latitude"], c=s["covall"], cmap="viridis", s=18, edgecolor="k", linewidth=0.2)
plt.colorbar(sc, ax=ax, label="AQI coverage 2023-2026")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title(f"Nimbora CPCB stations ({len(stations)} selected; {len(s)} with coordinates)")
plt.tight_layout(); plt.savefig(FIG / "nb_station_map.png", dpi=130); plt.show()
print("coverage quantiles:", stations["covall"].quantile([0.1, 0.5, 0.9]).round(3).to_dict())
"""))
cells.append(code("""
# Seasonality and hour-of-day patterns from the station-month-hour summary (observed hours only)
hp = pd.read_csv(PROCESSED / "app_high_pollution_windows.csv")
monthly = hp.groupby("month").apply(lambda d: pd.Series({
    "mean_aqi": np.average(d["mean_aqi"], weights=d["n_obs"]),
    "poor_plus_share": np.average(d["poor_plus_share"], weights=d["n_obs"]),
})).round(2)
display(monthly)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
monthly["mean_aqi"].plot.bar(ax=ax[0], color="#b3261e"); ax[0].set_title("Weighted mean observed AQI by month (all stations, all years)")
ax[0].set_xlabel("Month"); ax[0].set_ylabel("AQI")
hourly = hp.groupby("hour").apply(lambda d: np.average(d["mean_aqi"], weights=d["n_obs"]))
hourly.plot(ax=ax[1], color="#1f3b57", marker="o"); ax[1].set_title("Mean observed AQI by hour of day (IST)")
ax[1].set_xlabel("Hour of day"); ax[1].set_ylabel("AQI")
plt.tight_layout(); plt.savefig(FIG / "nb_seasonality.png", dpi=130); plt.show()
"""))
cells.append(code("""
# Single-station inspection: Delhi Anand Vihar (or the first available Delhi station)
stn = stations[stations["City"] == "Delhi"].iloc[0]
sid = stn["Station ID"]
panel = pl.scan_parquet(INTERIM / "hourly_panel.parquet").filter(pl.col("station_id") == sid).collect().to_pandas()
panel["ts"] = pd.to_datetime(panel["ts"])
print(sid, stn["Station Name"], "| rows:", len(panel), "| observed AQI fraction:", round(panel["aqi"].notna().mean(), 3))
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].plot(panel["ts"], panel["aqi"], lw=0.5, color="#1f3b57"); ax[0].set_title(f"{stn['Station Name']}: observed hourly AQI (2023-2026)")
ax[0].set_ylabel("AQI")
for c in ["pm25", "pm10"]:
    ax[1].plot(panel["ts"], panel[c], lw=0.4, label=c)
ax[1].set_ylabel("ug/m3"); ax[1].legend(); ax[1].set_xlabel("Time (IST)")
plt.tight_layout(); plt.savefig(FIG / "nb_station_series.png", dpi=130); plt.show()
"""))
cells.append(code("""
# Distribution of latest observed AQI across stations and correlation of pollutants at the sample station
state = pl.read_parquet(PROCESSED / "app_latest_state.parquet").to_pandas()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
state["latest_aqi"].plot.hist(bins=30, ax=ax[0], color="#2a6f97"); ax[0].set_title("Latest observed AQI across stations (dataset snapshot)"); ax[0].set_xlabel("AQI")
cats = state["category"].value_counts().reindex(["Good","Satisfactory","Moderate","Poor","Very Poor","Severe"]).fillna(0)
cats.plot.bar(ax=ax[1], color=["#2E8B57","#9ACD32","#FFD700","#FF8C00","#DC143C","#8B0000"]); ax[1].set_title("Category of latest observed AQI"); ax[1].set_xlabel("")
plt.tight_layout(); plt.show()
pol_cols = ["aqi","pm25","pm10","no2","so2","co","o3","nh3"]
corr = panel.set_index("ts")[pol_cols].resample("1D").mean().corr()
display(corr.round(2))
"""))

cells.append(md("""
## 5. Leakage-safe feature engineering and chronological split
Features are computed per station using only observations at or before the origin time `t`. The check below corrupts all
future observations after an origin and confirms the features at earlier origins do not change.
"""))
cells.append(code("""
col_sid = stn["Station ID"]
sample_panel = pl.scan_parquet(INTERIM / "hourly_panel.parquet").filter(pl.col("station_id") == col_sid).collect()
feat = build_station_features(sample_panel, CFG).to_pandas()
print("feature rows:", len(feat), "| features:", len(FEATURE_COLUMNS))
feature_table = pd.DataFrame({"feature": FEATURE_COLUMNS,
                              "group": [g for g, cols in FEATURE_GROUPS.items() for _ in cols],
                              "description": [HUMAN_READABLE.get(c, c) for c in FEATURE_COLUMNS]})
display(feature_table.groupby("group").size().to_frame("n_features"))
display(feat[["ts","aqi_obs","aqi_lag_1","aqi_roll_mean_24","aqi_age_h","y_aqi_h1","y_aqi_h24"]].dropna().head(5).round(2))

# leakage check: corrupt everything after row 5000
cut = 5000
corrupt = sample_panel.with_columns(pl.when(pl.int_range(0, pl.len()) > cut).then(pl.lit(500.0)).otherwise(pl.col("aqi")).alias("aqi"))
feat2 = build_station_features(corrupt, CFG).to_pandas()
cols = ["ts"] + FEATURE_COLUMNS
print("Features at origins <= cut unchanged after corrupting future observations:",
      feat[cols].iloc[:cut+1].reset_index(drop=True).equals(feat2[cols].iloc[:cut+1].reset_index(drop=True)))
"""))
cells.append(code("""
# Split summary: origins per split/horizon (from saved metadata) and embargo logic
meta_t = json.loads((resolve(CFG["paths"]["models_dir"]) / "forecasting/aqi/exp_temporal/metadata.json").read_text())
rows = []
for h, info in meta_t["horizons"].items():
    rows.append({"horizon_h": int(h), "n_train_rows": info["n_train_rows"], "n_test_rows": info["n_test_rows"],
                 "xgb_best_iteration": info["best_iteration"], "cqr_q": round(info["conformal"]["cqr_q"], 2),
                 "split_conformal_q": round(info["split_q"], 2), "trained_utc": info["trained_utc"]})
display(pd.DataFrame(rows).sort_values("horizon_h"))
print("Chronological split (IST): train 2023-01-01..2024-12-31 | validation 2025-01-01..2025-12-31 | test 2026-01-01..2026-11-30")
print("Embargo: origins require t + h <= split end, so targets never cross into the next split.")
"""))

cells.append(md("## 6. Model comparison on chronological test data (2026)"))
cells.append(code("""
tm = pd.read_csv(METRICS / "temporal_metrics.csv")
pretty = {"persistence":"Persistence","seasonal_naive":"Seasonal naive","climatology":"Climatology","linear_regression":"Linear Regression","random_forest":"Random Forest","xgboost":"XGBoost"}
test = tm[tm["split"] == "test"].copy(); test["model"] = test["model"].map(pretty)
piv_mae = test.pivot_table(index="model", columns="horizon", values="mae").round(2); piv_mae.columns = [f"+{c}h" for c in piv_mae.columns]
piv_rmse = test.pivot_table(index="model", columns="horizon", values="rmse").round(2); piv_rmse.columns = [f"+{c}h" for c in piv_rmse.columns]
print("Test MAE (AQI points) by horizon"); display(piv_mae)
print("Test RMSE (AQI points) by horizon"); display(piv_rmse)
fig, ax = plt.subplots(figsize=(8, 4))
for m, d in test.groupby("model"):
    ax.plot(d["horizon"], d["mae"], marker="o", label=m)
ax.set_xlabel("Forecast horizon (hours)"); ax.set_ylabel("Test MAE (AQI points)"); ax.set_title("Test MAE by horizon and model (2026)")
ax.legend(); plt.tight_layout(); plt.savefig(FIG / "nb_model_mae.png", dpi=130); plt.show()

improvement = test[test["model"]=="XGBoost"].set_index("horizon")["mae"] / test[test["model"]=="Persistence"].set_index("horizon")["mae"]
print("XGBoost MAE as % of persistence MAE by horizon:", (improvement*100).round(1).to_dict())
"""))
cells.append(code("""
# Validation (2025) table used for model selection and hyperparameter choice
val = tm[tm["split"] == "val"].copy(); val["model"] = val["model"].map(pretty)
display(val.pivot_table(index="model", columns="horizon", values="mae").round(2))
display(pd.read_csv(METRICS / "hyperparameter_search.csv").round(3))
"""))

cells.append(md("## 7. Uncertainty quantification: CQR vs split conformal intervals"))
cells.append(code("""
im = pd.read_csv(METRICS / "interval_metrics.csv")
display(im.sort_values(["horizon","method"]).round(3))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for m, d in im.groupby("method"):
    d = d.sort_values("horizon"); ax[0].plot(d["horizon"], d["coverage"], marker="o", label=m); ax[1].plot(d["horizon"], d["mean_width"], marker="o", label=m)
ax[0].axhline(0.90, ls="--", c="k"); ax[0].set_title("Empirical coverage (target 0.90)"); ax[0].set_xlabel("Horizon (h)"); ax[0].set_ylabel("Coverage"); ax[0].legend()
ax[1].set_title("Mean interval width"); ax[1].set_xlabel("Horizon (h)"); ax[1].set_ylabel("AQI points"); ax[1].legend()
plt.tight_layout(); plt.savefig(FIG / "nb_intervals.png", dpi=130); plt.show()
dm = pd.read_csv(METRICS / "dm_tests.csv")
display(dm[(dm["model_a"]=="xgboost") & (dm["loss"]=="absolute")][["horizon","model_b","dm_stat","p_value","n"]].round(4))
"""))

cells.append(md("## 8. Geographic generalization to unseen stations and cities (test 2026)"))
cells.append(code("""
geo = pd.read_csv(METRICS / "geographic_metrics.csv")
g = geo.pivot_table(index=["setting","horizon"], columns="model", values="mae").round(2)
display(g)
fig, ax = plt.subplots(figsize=(8, 4))
for (setting, model), d in geo[geo["model"].isin(["xgboost","persistence","climatology","seasonal_naive"])].groupby(["setting","model"]):
    ax.plot(d["horizon"], d["mae"], marker="o", label=f"{setting} | {model}")
ax.set_xlabel("Horizon (h)"); ax.set_ylabel("Test MAE (AQI)"); ax.set_title("Generalization to held-out stations and cities (2026)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "nb_geographic.png", dpi=130); plt.show()
hold = json.loads((METRICS / "holdouts.json").read_text())
print("held-out stations:", len(hold["unseen_station"]), "| held-out stations in held-out cities:", len(hold["unseen_city"]), "| cities:", len(hold["holdout_cities"]))
display(pd.read_csv(METRICS / "geographic_interval_metrics.csv").round(3))
"""))

cells.append(md("## 9. Ablations and missing-data robustness"))
cells.append(code("""
ab = pd.read_csv(METRICS / "ablation_metrics.csv")
display(ab.round(2))
fig, ax = plt.subplots(figsize=(9, 3.8))
ab.pivot(index="variant", columns="horizon", values="test_mae").plot.bar(ax=ax)
ax.set_ylabel("Test MAE (AQI)"); ax.set_title("Feature-group ablation (test 2026)"); plt.xticks(rotation=20, ha="right")
plt.tight_layout(); plt.savefig(FIG / "nb_ablation.png", dpi=130); plt.show()

rb = pd.read_csv(METRICS / "robustness_metrics.csv")
display(rb.round(2))
fig, ax = plt.subplots(figsize=(8, 3.6))
for h, d in rb.groupby("horizon"):
    ax.plot(d["masking_rate"], d["mae_xgb"], marker="o", label=f"XGBoost +{h}h")
    ax.plot(d["masking_rate"], d["mae_persistence"], marker="x", ls="--", label=f"Persistence +{h}h")
ax.set_xlabel("Share of origin AQI history masked"); ax.set_ylabel("Test MAE (AQI)"); ax.set_title("Robustness to missing origin history (2026 test)")
ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG / "nb_robustness.png", dpi=130); plt.show()
"""))

cells.append(md("## 10. Error analysis during pollution episodes and rapid changes"))
cells.append(code("""
ea = pd.read_csv(METRICS / "episode_analysis.csv")
for grp in ["target_category","rapid_rise","input_staleness","season"]:
    d = ea[(ea["group"] == grp) & (ea["horizon"].isin([6, 24]))]
    print(f"--- {grp} ---")
    display(d[["horizon","stratum","n","mae_model","rmse_model","mae_persistence","bias"]].round(2))
"""))

cells.append(md("## 11. Actual vs predicted and residual diagnostics (+6 h, test 2026)"))
cells.append(code("""
tp = pl.read_parquet(PROCESSED / "eval" / "test_predictions_h6.parquet").sample(fraction=0.5, seed=SEED).to_pandas()
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].scatter(tp["y"], tp["pred"], s=1, alpha=0.15, color="#1f3b57"); lim = [0, max(tp["y"].max(), tp["pred"].max())]; ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("Observed AQI (test)"); ax[0].set_ylabel("Predicted AQI (+6 h)"); ax[0].set_title("Actual vs predicted")
tp["resid"] = tp["pred"] - tp["y"]
ax[1].hist(tp["resid"], bins=60, color="#2a6f97"); ax[1].axvline(0, ls="--", c="k"); ax[1].set_title("Residual distribution"); ax[1].set_xlabel("predicted - observed")
ax[2].scatter(tp["pred"], tp["resid"], s=1, alpha=0.15, color="#b3261e"); ax[2].axhline(0, ls="--", c="k"); ax[2].set_title("Residual vs predicted"); ax[2].set_xlabel("Predicted AQI")
plt.tight_layout(); plt.savefig(FIG / "nb_residuals.png", dpi=130); plt.show()
print("residual mean:", round(tp["resid"].mean(), 3), "| residual std:", round(tp["resid"].std(), 3))
"""))

cells.append(md("## 12. Pollution Spike Intelligence: Isolation Forest anomaly detection"))
cells.append(code("""
an_meta = json.loads((METRICS / "anomaly_eval.json").read_text())
print("model:", an_meta["model"], "| contamination:", an_meta["contamination"], "| features:", an_meta["features"])
print("thresholds:", {k: round(v, 4) for k, v in an_meta["thresholds"].items()})
print("heuristic reference eval (2026):", an_meta["heuristic_reference_eval_2026"])
print("episode rule:", an_meta["episode_rule"])
events = pl.read_parquet(PROCESSED / "app_anomaly_events.parquet").to_pandas()
events["ts"] = pd.to_datetime(events["ts"])
print("notable anomalous readings (low+):", len(events), "| sustained-episode share:", round(events["in_sustained_episode"].mean(), 3))
display(events.sort_values("score", ascending=False)[["ts","station_name","City","State","aqi_filled","aqi_diff_3","score","severity","event_label"]].head(8).round(3))
# example event plot
ev = events.sort_values("score", ascending=False).iloc[0]
sid_e = ev["station_id"]; t0 = ev["ts"]
pan = pl.scan_parquet(INTERIM / "hourly_panel.parquet").filter((pl.col("station_id") == sid_e) & (pl.col("ts") >= t0 - pd.Timedelta(hours=36)) & (pl.col("ts") <= t0 + pd.Timedelta(hours=36))).collect().to_pandas()
pan["ts"] = pd.to_datetime(pan["ts"])
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(pan["ts"], pan["aqi"], marker="o", ms=3, color="#1f3b57"); ax.axvline(t0, c="#b3261e", ls="--", label=f"flagged event (score {ev['score']:.2f})")
ax.set_title(f"{ev['station_name']}: AQI around the highest-scoring anomalous reading"); ax.set_ylabel("Observed AQI"); ax.legend(); plt.tight_layout(); plt.savefig(FIG / "nb_anomaly_example.png", dpi=130); plt.show()
eps = pl.read_parquet(PROCESSED / "pollution_episodes.parquet").to_pandas()
print("sustained episodes (>=6h at AQI>=201):", len(eps), "| states:", eps["State"].nunique() if len(eps) else 0)
display(eps.sort_values("peak_aqi", ascending=False)[["Station Name","State","City","start","end","duration_h","peak_aqi","mean_aqi"]].head(6).round(1))
"""))

cells.append(md("## 13. Explainability: global and local SHAP explanations"))
cells.append(code("""
shap6 = pd.read_csv(METRICS / "shap_global_h6.csv")
display(shap6.head(15))
fig, ax = plt.subplots(figsize=(8, 4.5))
top = shap6.head(15).iloc[::-1]
ax.barh(top["label"], top["mean_abs_shap"], color="#2a6f97"); ax.set_xlabel("Mean |SHAP value| (AQI points)"); ax.set_title("Global feature importance, +6 h (2026 test sample)")
plt.tight_layout(); plt.savefig(FIG / "nb_shap_global.png", dpi=130); plt.show()
loc = json.loads((METRICS / "local_explanation_h6.json").read_text())
print("Local example:", loc["station_id"], loc["ts"], "| observed AQI:", loc["observed_target"], "| base value:", loc["base_value"])
print("Top positive contributors:"); [print("  ", c["label"], "=", c["value"], "->", c["shap"]) for c in loc["top_positive"][:4]]
print("Top negative contributors:"); [print("  ", c["label"], "=", c["value"], "->", c["shap"]) for c in loc["top_negative"][:4]]
"""))

cells.append(md("## 14. Example: forecast trajectory and safer-time window ranking from saved models"))
cells.append(code("""
from nimbora.models.predict import NimboraForecaster, latest_feature_row
fc = NimboraForecaster(CFG, target="aqi")
row, origin = latest_feature_row(CFG, sid)
traj = fc.forecast_trajectory(row).to_pandas()
print("station:", stn["Station Name"], "| origin (input timestamp):", origin)
display(traj.round(1))
origin_dt = pd.Timestamp(origin)
hours = np.arange(1, 25)
pa = np.interp(hours, traj["horizon_h"].to_numpy(), traj["predicted"].to_numpy())
lo = np.interp(hours, traj["horizon_h"].to_numpy(), traj["lower"].to_numpy())
hi = np.interp(hours, traj["horizon_h"].to_numpy(), traj["upper"].to_numpy())
hist = pl.scan_parquet(INTERIM / "hourly_panel.parquet").filter((pl.col("station_id") == sid) & (pl.col("ts") >= origin_dt - pd.Timedelta(hours=48))).collect().to_pandas()
hist["ts"] = pd.to_datetime(hist["ts"])
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(hist["ts"], hist["aqi"], color="#1f3b57", label="Observed AQI")
fts = [origin_dt + pd.Timedelta(hours=int(h)) for h in hours]
ax.plot(fts, pa, color="#e07a1f", ls="--", marker="o", ms=3, label="Forecast (interpolated hourly)")
ax.fill_between(fts, lo, hi, color="#2a6f97", alpha=0.18, label="90% prediction interval")
ax.axvline(origin_dt, color="gray", ls=":"); ax.set_title(f"{stn['Station Name']}: observed history + 24 h forecast (dataset-based/offline)")
ax.set_ylabel("AQI"); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG / "nb_forecast_example.png", dpi=130); plt.show()
win = pd.DataFrame({"start_h": range(1, 24), "predicted_2h_mean": [pa[i:i+2].mean() for i in range(23)]})
win["start_time"] = [(origin_dt + pd.Timedelta(hours=int(h))).strftime("%d %b %H:%M") for h in win["start_h"]]
print("Lowest predicted 2-hour windows (relative comparison only, not safety advice):")
display(win.sort_values("predicted_2h_mean").head(5)[["start_time","predicted_2h_mean"]].round(1))
"""))

cells.append(md("""
## 15. Limitations and conclusions
- Evaluation is station-level; it does not establish street-level or personal exposure.
- Station selection requires high AQI coverage in every year; low-coverage and newly commissioned stations are excluded.
- Geographic holdouts test transfer to unseen stations/cities within the same CPCB network and methodology.
- Conformal intervals assume exchangeability of calibration (2025) and test (2026) data; empirical coverage is reported.
- Anomaly detection is unsupervised and evaluated against a rule-based heuristic reference, not incident labels.
- SHAP attributions describe model behaviour, not physical causation.
- Safer-time windows are relative comparisons among forecast windows, not a guarantee of safety and not medical advice.

All artefacts (models, metrics, figures, data-quality reports, model card, methodology and research paper) are saved in the
repository and can be regenerated with `python -m nimbora.cli all` followed by `python -m nimbora.app_assets`.
"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Nimbora", "language": "python", "name": "nimbora"},
    "language_info": {"name": "python"},
})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(OUT))
print("notebook written:", OUT, "cells:", len(cells))
