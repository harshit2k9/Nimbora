"""Generate the figures used in the Nimbora research paper (PDF, IEEE column width)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from nimbora.utils.config import load_config, resolve  # noqa: E402

CFG = load_config()
RAW = resolve(CFG["data"]["raw_dir"])
INTERIM = resolve(CFG["data"]["interim_dir"])
PROCESSED = resolve(CFG["data"]["processed_dir"])
METRICS = resolve(CFG["paths"]["metrics_dir"])
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
})
COLORS = {"persistence": "#7f7f7f", "seasonal_naive": "#bcbd22", "climatology": "#8c564b",
          "linear_regression": "#9467bd", "random_forest": "#2ca02c", "xgboost": "#d62728"}
PRETTY = {"persistence": "Persistence", "seasonal_naive": "Seasonal naive", "climatology": "Climatology",
          "linear_regression": "Linear Regression", "random_forest": "Random Forest", "xgboost": "XGBoost"}


def fig_dataset():
    stations = pd.read_csv(RAW / "stations.csv")
    hp = pd.read_csv(PROCESSED / "app_high_pollution_windows.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3))
    s = stations.dropna(subset=["latitude", "longitude"])
    sc = ax[0].scatter(s["longitude"], s["latitude"], c=s["covall"] * 100, cmap="viridis", s=6, edgecolor="k", linewidth=0.15)
    plt.colorbar(sc, ax=ax[0], label="AQI coverage (%)", shrink=0.85)
    ax[0].set_xlabel("Longitude"); ax[0].set_ylabel("Latitude"); ax[0].set_title("(a) CPCB stations (n=%d)" % len(stations))
    monthly = hp.groupby("month").apply(lambda d: np.average(d["mean_aqi"], weights=d["n_obs"])).reindex(range(1, 13))
    ax[1].bar(monthly.index, monthly.values, color="#b3261e")
    ax[1].set_xticks(range(1, 13)); ax[1].set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax[1].set_xlabel("Month"); ax[1].set_ylabel("Mean observed AQI"); ax[1].set_title("(b) Seasonal AQI pattern")
    hourly = hp.groupby("hour").apply(lambda d: np.average(d["mean_aqi"], weights=d["n_obs"]))
    ax[2].plot(hourly.index, hourly.values, marker="o", ms=2.5, color="#1f3b57")
    ax[2].set_xlabel("Hour of day (IST)"); ax[2].set_ylabel("Mean observed AQI"); ax[2].set_title("(c) Diurnal AQI pattern")
    fig.tight_layout()
    fig.savefig(OUT / "fig_dataset.pdf"); plt.close(fig)


def fig_models():
    tm = pd.read_csv(METRICS / "temporal_metrics.csv")
    test = tm[tm["split"] == "test"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in ["persistence", "seasonal_naive", "climatology", "linear_regression", "random_forest", "xgboost"]:
        d = test[test["model"] == m].sort_values("horizon")
        if len(d) == 0:
            continue
        ax.plot(d["horizon"], d["mae"], marker="o", ms=3, lw=1.4, color=COLORS[m], label=PRETTY[m])
    ax.set_xlabel("Forecast horizon (hours)"); ax.set_ylabel("Test MAE (AQI points)")
    ax.set_title("(a) Temporal test MAE (2026)")
    ax.set_xticks([1, 3, 6, 12, 24]); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_models.pdf"); plt.close(fig)


def fig_intervals():
    im = pd.read_csv(METRICS / "interval_metrics.csv")
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 2.4))
    for m, lab, c in [("cqr", "CQR", "#d62728"), ("split_conformal", "Split conformal", "#1f77b4")]:
        d = im[im["method"] == m].sort_values("horizon")
        ax[0].plot(d["horizon"], d["coverage"], marker="o", ms=3, color=c, label=lab)
        ax[1].plot(d["horizon"], d["mean_width"], marker="o", ms=3, color=c, label=lab)
    ax[0].axhline(0.90, ls="--", c="k", lw=0.8); ax[0].set_ylim(0.5, 1.0)
    ax[0].set_xlabel("Horizon (h)"); ax[0].set_ylabel("Coverage"); ax[0].set_title("(a) Empirical coverage"); ax[0].legend(frameon=False)
    ax[1].set_xlabel("Horizon (h)"); ax[1].set_ylabel("Mean width (AQI)"); ax[1].set_title("(b) Interval width")
    for a in ax:
        a.set_xticks([1, 3, 6, 12, 24])
    fig.tight_layout(); fig.savefig(OUT / "fig_intervals.pdf"); plt.close(fig)


def fig_residuals():
    tp = pl.read_parquet(PROCESSED / "eval" / "test_predictions_h6.parquet").to_pandas()
    tp["resid"] = tp["pred"] - tp["y"]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.25))
    ax[0].scatter(tp["y"], tp["pred"], s=0.5, alpha=0.12, color="#1f3b57", rasterized=True)
    lim = [0, max(tp["y"].max(), tp["pred"].max())]
    ax[0].plot(lim, lim, "k--", lw=0.8); ax[0].set_xlabel("Observed AQI"); ax[0].set_ylabel("Predicted AQI (+6 h)")
    ax[0].set_title("(a) Actual vs predicted")
    ax[1].hist(tp["resid"], bins=70, color="#2a6f97"); ax[1].axvline(0, ls="--", c="k", lw=0.8)
    ax[1].set_xlabel("Residual (predicted - observed)"); ax[1].set_ylabel("Count"); ax[1].set_title("(b) Residual distribution")
    ax[2].scatter(tp["pred"], tp["resid"], s=0.5, alpha=0.12, color="#b3261e", rasterized=True)
    ax[2].axhline(0, ls="--", c="k", lw=0.8); ax[2].set_xlabel("Predicted AQI"); ax[2].set_ylabel("Residual")
    ax[2].set_title("(c) Residual vs predicted")
    fig.tight_layout(); fig.savefig(OUT / "fig_residuals.pdf"); plt.close(fig)


def fig_generalization():
    geo = pd.read_csv(METRICS / "geographic_metrics.csv")
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 2.4), sharey=False)
    for a, setting, title in [(ax[0], "unseen_station", "(a) Unseen stations"), (ax[1], "unseen_city", "(b) Unseen cities")]:
        for m in ["persistence", "seasonal_naive", "climatology", "xgboost"]:
            d = geo[(geo["setting"] == setting) & (geo["model"] == m)].sort_values("horizon")
            if len(d):
                a.plot(d["horizon"], d["mae"], marker="o", ms=3, color=COLORS[m], label=PRETTY[m])
        a.set_xticks([1, 3, 6, 12, 24]); a.set_xlabel("Horizon (h)"); a.set_title(title)
    ax[0].set_ylabel("Test MAE (AQI, 2026)"); ax[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(OUT / "fig_generalization.pdf"); plt.close(fig)


def fig_ablation_robustness():
    ab = pd.read_csv(METRICS / "ablation_metrics.csv")
    rb = pd.read_csv(METRICS / "robustness_metrics.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    piv = ab.pivot(index="variant", columns="horizon", values="test_mae")
    piv = piv.reindex(["full", "minus_weather", "minus_static", "minus_pollutants", "aqi_only", "lags_calendar_static"])
    labels = {"full": "Full", "minus_weather": "-Weather", "minus_static": "-Static", "minus_pollutants": "-Pollutants",
              "aqi_only": "AQI+cal+static", "lags_calendar_static": "Lags+cal+static"}
    x = np.arange(len(piv)); w = 0.38
    for i, h in enumerate(sorted(piv.columns)):
        ax[0].bar(x + (i - 0.5) * w, piv[h].values, width=w, label=f"+{int(h)} h")
    ax[0].set_xticks(x); ax[0].set_xticklabels([labels.get(i, i) for i in piv.index], rotation=25, ha="right")
    ax[0].set_ylabel("Test MAE (AQI)"); ax[0].set_title("(a) Feature-group ablation"); ax[0].legend(frameon=False)
    for h in sorted(rb["horizon"].unique()):
        d = rb[rb["horizon"] == h].sort_values("masking_rate")
        ax[1].plot(d["masking_rate"] * 100, d["mae_xgb"], marker="o", ms=3, label=f"XGBoost +{int(h)} h")
        ax[1].plot(d["masking_rate"] * 100, d["mae_persistence"], marker="x", ls="--", color="#7f7f7f", label=f"Persistence +{int(h)} h")
    ax[1].set_xlabel("Origin AQI history masked (%)"); ax[1].set_ylabel("Test MAE (AQI)")
    ax[1].set_title("(b) Missing-history robustness"); ax[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(OUT / "fig_ablation_robustness.pdf"); plt.close(fig)


def fig_error_strata():
    ea = pd.read_csv(METRICS / "episode_analysis.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    cat = ea[(ea["group"] == "target_category") & (ea["horizon"] == 6)]
    order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    cat = cat.set_index("stratum").reindex([o for o in order if o in set(cat["stratum"])])
    x = np.arange(len(cat))
    ax[0].bar(x - 0.2, cat["mae_model"], width=0.4, label="XGBoost", color=COLORS["xgboost"])
    ax[0].bar(x + 0.2, cat["mae_persistence"], width=0.4, label="Persistence", color=COLORS["persistence"])
    ax[0].set_xticks(x); ax[0].set_xticklabels(cat.index, rotation=20, ha="right")
    ax[0].set_ylabel("Test MAE (AQI, +6 h)"); ax[0].set_title("(a) Error by target AQI category"); ax[0].legend(frameon=False)
    for h, mk in [(6, "o"), (24, "s")]:
        rr = ea[(ea["group"] == "rapid_rise") & (ea["horizon"] == h)].set_index("stratum")
        vals = [rr.loc["rapid_rise_ge50", "mae_model"] if "rapid_rise_ge50" in rr.index else np.nan,
                rr.loc["other", "mae_model"] if "other" in rr.index else np.nan]
        prs = [rr.loc["rapid_rise_ge50", "mae_persistence"] if "rapid_rise_ge50" in rr.index else np.nan,
               rr.loc["other", "mae_persistence"] if "other" in rr.index else np.nan]
        xs = np.array([0, 1]) + (0.0 if h == 6 else 2.2)
        ax[1].bar(xs - 0.2, vals, width=0.4, color=COLORS["xgboost"], label="XGBoost" if h == 6 else None)
        ax[1].bar(xs + 0.2, prs, width=0.4, color=COLORS["persistence"], label="Persistence" if h == 6 else None)
        ax[1].set_xticks(np.array([0, 1, 2.2, 3.2])); ax[1].set_xticklabels(["+6h rise", "+6h other", "+24h rise", "+24h other"], rotation=15)
    ax[1].set_ylabel("Test MAE (AQI)"); ax[1].set_title("(b) Rapid-rise vs other periods"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_error_strata.pdf"); plt.close(fig)


def fig_shap():
    sh = pd.read_csv(METRICS / "shap_global_h6.csv").head(15)
    loc = json.loads((METRICS / "local_explanation_h6.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7))
    top = sh.iloc[::-1]
    ax[0].barh(top["label"], top["mean_abs_shap"], color="#2a6f97")
    ax[0].set_xlabel("Mean |SHAP value| (AQI points)"); ax[0].set_title("(a) Global importance (+6 h)")
    contrib = loc["top_positive"][:6] + loc["top_negative"][:6]
    contrib = sorted(contrib, key=lambda c: abs(c["shap"]))[-10:]
    ax[1].barh([c["label"] for c in contrib], [c["shap"] for c in contrib],
               color=["#d62728" if c["shap"] > 0 else "#1f77b4" for c in contrib])
    ax[1].set_xlabel("SHAP contribution (AQI points)")
    ax[1].set_title(f"(b) Local example: {loc['station_id']} at {str(loc['ts'])[:13]}")
    fig.tight_layout(); fig.savefig(OUT / "fig_shap.pdf"); plt.close(fig)


def fig_anomaly():
    import json as _json
    an = _json.loads((METRICS / "anomaly_eval.json").read_text())
    scores = (pl.scan_parquet(PROCESSED / "anomaly_scores.parquet")
              .filter(pl.col("ts") >= pd.Timestamp("2026-01-01"))
              .gather_every(25)
              .select("station_id", "ts", "aqi", "aqi_filled", "aqi_diff_3", "score", "severity", "flag")
              .collect().to_pandas())
    scores["ts"] = pd.to_datetime(scores["ts"])
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    s = scores["score"].dropna()
    ax[0].hist(s, bins=80, color="#5f6368", log=True)
    for key, c in [("flag", "#c45000"), ("moderate", "#b3261e"), ("high", "#7a0b0b")]:
        ax[0].axvline(an["thresholds"][key], color=c, ls="--", lw=0.9, label={"flag": "flag (98%)", "moderate": "moderate (98%)", "high": "high (99.5%)"}[key])
    ax[0].set_xlabel("Anomaly score"); ax[0].set_ylabel("Count (log)"); ax[0].set_title("(a) Score distribution (2026 sample)")
    ax[0].legend(frameon=False, fontsize=6.5)
    # example event: highest score in 2026 sample
    ev = scores.sort_values("score", ascending=False).iloc[0]
    t0 = ev["ts"]; sid = ev["station_id"]
    pan = (pl.scan_parquet(INTERIM / "hourly_panel.parquet")
           .filter((pl.col("station_id") == sid) & (pl.col("ts") >= t0 - pd.Timedelta(hours=36)) & (pl.col("ts") <= t0 + pd.Timedelta(hours=36)))
           .select("ts", "aqi").collect().to_pandas())
    pan["ts"] = pd.to_datetime(pan["ts"])
    ax[1].plot(pan["ts"], pan["aqi"], marker="o", ms=2.5, lw=1, color="#1f3b57")
    ax[1].axvline(t0, color="#b3261e", ls="--", lw=1, label="flagged reading")
    ax[1].set_title("(b) Example anomalous reading +/- 36 h"); ax[1].set_ylabel("Observed AQI"); ax[1].legend(frameon=False, fontsize=6.5)
    ax[1].tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(OUT / "fig_anomaly.pdf"); plt.close(fig)


def fig_forecast_example():
    tp6 = pl.read_parquet(PROCESSED / "eval" / "test_predictions_h6.parquet").to_pandas()
    tp24 = pl.read_parquet(PROCESSED / "eval" / "test_predictions_h24.parquet").to_pandas()
    stations = pd.read_csv(RAW / "stations.csv")
    delhi = stations[stations["City"] == "Delhi"].sort_values("covall", ascending=False)
    sid = delhi.iloc[0]["Station ID"]; sname = delhi.iloc[0]["Station Name"]
    panel = (pl.scan_parquet(INTERIM / "hourly_panel.parquet").filter(pl.col("station_id") == sid).select("ts", "aqi").collect().to_pandas())
    panel["ts"] = pd.to_datetime(panel["ts"])
    start, end = pd.Timestamp("2026-10-28"), pd.Timestamp("2026-11-12")
    w6 = tp6[(tp6["station_id"] == sid) & (tp6["ts"] >= start) & (tp6["ts"] <= end)].copy(); w6["ts"] = pd.to_datetime(w6["ts"])
    w24 = tp24[(tp24["station_id"] == sid) & (tp24["ts"] >= start) & (tp24["ts"] <= end)].copy(); w24["ts"] = pd.to_datetime(w24["ts"])
    hist = panel[(panel["ts"] >= start) & (panel["ts"] <= end)]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(hist["ts"], hist["aqi"], lw=1.1, color="#1f3b57", label="Observed AQI")
    if len(w6):
        ax.fill_between(w6["ts"] + pd.Timedelta(hours=6), w6["lo"], w6["hi"], color="#1f77b4", alpha=0.18, label="90% interval (+6 h)")
        ax.plot(w6["ts"] + pd.Timedelta(hours=6), w6["pred"], lw=0.9, color="#d62728", label="Predicted (+6 h)")
    if len(w24):
        ax.plot(w24["ts"] + pd.Timedelta(hours=24), w24["pred"], lw=0.9, ls="--", color="#ff7f0e", label="Predicted (+24 h)")
    ax.set_ylabel("AQI (CPCB)"); ax.set_title(sname.split(" - ")[0] + ", Delhi (2026 test)")
    ax.legend(frameon=False, fontsize=6); ax.tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(OUT / "fig_forecast_example.pdf"); plt.close(fig)


def main():
    fig_dataset(); fig_models(); fig_intervals(); fig_residuals(); fig_generalization()
    fig_ablation_robustness(); fig_error_strata(); fig_shap(); fig_anomaly(); fig_forecast_example()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
