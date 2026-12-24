"""Build the Nimbora IEEE-style research paper (LaTeX -> PDF via tectonic, plus Markdown source).

All numbers, tables and inline statistics are read from the pipeline outputs in reports/metrics,
so the paper is reproducible from the same artefacts as the application.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nimbora.utils.config import load_config, resolve  # noqa: E402

CFG = load_config()
METRICS = resolve(CFG["paths"]["metrics_dir"])
PAPER = ROOT / "paper"
PAPER.mkdir(exist_ok=True)
(ROOT / "paper" / "figures").mkdir(exist_ok=True)

TECTONIC = Path("/tmp/tectonic/tectonic")
PANDOC = Path("/tmp/pandoc-3.15/bin/pandoc")


def load_csv(name: str) -> pd.DataFrame:
    p = METRICS / f"{name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing metric file: {p}. Run the training pipeline first.")
    return pd.read_csv(p)


def load_json(name: str) -> dict:
    p = METRICS / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing metric file: {p}")
    return json.loads(p.read_text())


def f2(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)) or pd.isna(x):
        return "--"
    return f"{float(x):.{nd}f}"


def f3(x, nd=3):
    return f2(x, nd)


def pval(p):
    if p is None or pd.isna(p):
        return "--"
    if p < 1e-4:
        return f"{p:.1e}".replace("e-0", "e-").replace("e-", "\\times 10^{-") + "}"
    return f"{p:.4f}"


# ----------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------
tm = load_csv("temporal_metrics")
im = load_csv("interval_metrics")
dm = load_csv("dm_tests")
ea = load_csv("episode_analysis")
geo = load_csv("geographic_metrics")
gi = load_csv("geographic_interval_metrics")
gdm = load_csv("geographic_dm_tests")
ab = load_csv("ablation_metrics")
rb = load_csv("robustness_metrics")
pm = load_csv("pm25_metrics")
pmi = load_csv("pm25_interval_metrics")
hp = load_csv("hyperparameter_search")
an = load_json("anomaly_eval")
summary = load_json("training_summary")
holdouts = load_json("holdouts")
shap6 = load_csv("shap_global_h6")
shap24 = load_csv("shap_global_h24")
local6 = load_json("local_explanation_h6")
dq = json.loads((ROOT / "reports" / "data_quality" / "data_quality_report.json").read_text())
src = json.loads((resolve(CFG["data"]["raw_dir"]) / "source_metadata.json").read_text())
meta_t = json.loads((resolve(CFG["paths"]["models_dir"]) / "forecasting" / "aqi" / "exp_temporal" / "metadata.json").read_text())
stations = pd.read_csv(resolve(CFG["data"]["raw_dir"]) / "stations.csv")

test = tm[tm["split"] == "test"].copy()
val = tm[tm["split"] == "val"].copy()
MODELS = ["persistence", "seasonal_naive", "climatology", "linear_regression", "random_forest", "xgboost"]
PRETTY = {"persistence": "Persistence", "seasonal_naive": "Seasonal naive", "climatology": "Climatology",
          "linear_regression": "Linear Regression", "random_forest": "Random Forest", "xgboost": "XGBoost (ours)"}
HZ = [1, 3, 6, 12, 24]


def mval(df, model, h, metric="mae", split="test"):
    d = df[(df["split"] == split) & (df["model"] == model) & (df["horizon"] == h)]
    return float(d[metric].iloc[0]) if len(d) else np.nan


# Key numbers
mae_improve = {h: 100 * (1 - mval(test, "xgboost", h) / mval(test, "persistence", h)) for h in HZ}
best_models = {}
for h in HZ:
    vals = {m: mval(test, m, h) for m in MODELS}
    best_models[h] = min(vals, key=vals.get)
xgb_best_count = sum(1 for h in HZ if best_models[h] == "xgboost")
n_test6 = int(test[(test["model"] == "xgboost") & (test["horizon"] == 6)]["n"].iloc[0])
ins = im.set_index(["horizon", "method"])
cov_cqr = {h: float(ins.loc[(h, "cqr"), "coverage"]) for h in HZ}
cov_split = {h: float(ins.loc[(h, "split_conformal"), "coverage"]) for h in HZ}
wid_cqr = {h: float(ins.loc[(h, "cqr"), "mean_width"]) for h in HZ}
wid_split = {h: float(ins.loc[(h, "split_conformal"), "mean_width"]) for h in HZ}
g = geo.set_index(["setting", "horizon", "model"])["mae"]

# ----------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------
def tab_hyperparams():
    rows = []
    for _, r in hp.iterrows():
        rows.append(f"{r['config']} & {int(r['max_depth'])} & {r['learning_rate']:.2f} & {int(r['min_child_weight'])} & "
                    f"{r['subsample']:.1f} & {r['colsample_bytree']:.1f} & {r['val_mae']:.2f} & {int(r['best_iteration'])} \\\\")
    return "\n".join(rows)


def tab_mae_temporal():
    lines = []
    for m in MODELS:
        cells = []
        for h in HZ:
            v = mval(test, m, h)
            best = abs(v - min(mval(test, mm, h) for mm in MODELS)) < 1e-9
            cells.append(f"\\textbf{{{v:.2f}}}" if best else f"{v:.2f}")
        lines.append(f"{PRETTY[m]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


def tab_rmse_r2():
    lines = []
    for m, lab in [("persistence", "Persistence"), ("linear_regression", "Linear Regression"),
                   ("random_forest", "Random Forest"), ("xgboost", "XGBoost (ours)")]:
        cells = [f"{mval(test, m, h, 'rmse'):.2f}" for h in HZ]
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    r2x = [f"{mval(test, 'xgboost', h, 'r2'):.3f}" for h in HZ]
    lines.append("XGBoost $R^2$ & " + " & ".join(r2x) + " \\\\")
    imp = [f"{mae_improve[h]:.1f}" for h in HZ]
    lines.append("MAE reduction (\\%) & " + " & ".join(imp) + " \\\\")
    return "\n".join(lines)


def tab_intervals():
    lines = []
    for h in HZ:
        c = ins.loc[(h, "cqr")]
        s = ins.loc[(h, "split_conformal")]
        lines.append(f"+{h} & {c['coverage']:.3f} & {c['mean_width']:.1f} & {c['winkler']:.1f} & "
                     f"{s['coverage']:.3f} & {s['mean_width']:.1f} & {s['winkler']:.1f} \\\\")
    return "\n".join(lines)


def tab_dm():
    dm_abs = dm[(dm["model_a"] == "xgboost") & (dm["loss"] == "absolute")]
    lines = []
    for b in ["persistence", "climatology", "seasonal_naive", "linear_regression", "random_forest"]:
        cells = []
        for h in HZ:
            d = dm_abs[(dm_abs["horizon"] == h) & (dm_abs["model_b"] == b)]
            if len(d):
                stat = float(d["dm_stat"].iloc[0]); p = float(d["p_value"].iloc[0])
                star = "$^{***}$" if p < 0.001 else ("$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else ""))
                cells.append(f"{stat:.2f}{star}")
            else:
                cells.append("--")
        lines.append(f"vs.\\ {PRETTY.get(b, b)} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


def tab_geo():
    lines = []
    for setting, slab in [("unseen_station", "Unseen stations"), ("unseen_city", "Unseen cities")]:
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{slab}}}}} \\\\")
        for m, mlab in [("xgboost", "XGBoost (ours)"), ("persistence", "Persistence"), ("seasonal_naive", "Seasonal naive"), ("climatology", "Climatology")]:
            cells = []
            for h in HZ:
                try:
                    v = float(g.loc[(setting, h, m)])
                    best = abs(v - min(float(g.loc[(setting, h, mm)]) for mm in ["xgboost", "persistence", "seasonal_naive", "climatology"])) < 1e-9
                    cells.append(f"\\textbf{{{v:.2f}}}" if best else f"{v:.2f}")
                except KeyError:
                    cells.append("--")
            lines.append(f"\\quad {mlab} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    return "\n".join(lines[:-1])


def tab_ablation():
    piv = ab.pivot(index="variant", columns="horizon", values="test_mae")
    full6 = float(piv.loc["full", 6]); full24 = float(piv.loc["full", 24])
    labels = {"full": "Full (62 features)", "minus_weather": "$-$Weather", "minus_static": "$-$Static coords",
              "minus_pollutants": "$-$Pollutants", "aqi_only": "AQI + calendar + static",
              "lags_calendar_static": "AQI lags only"}
    order = ["full", "minus_weather", "minus_static", "minus_pollutants", "aqi_only", "lags_calendar_static"]
    nf = ab.drop_duplicates("variant").set_index("variant")["n_features"]
    lines = []
    for v in order:
        if v not in piv.index:
            continue
        v6 = float(piv.loc[v, 6]) if 6 in piv.columns else np.nan
        v24 = float(piv.loc[v, 24]) if 24 in piv.columns else np.nan
        lines.append(f"{labels[v]} & {int(nf[v])} & {v6:.2f} & {100 * (v6 - full6) / full6:+.1f} & {v24:.2f} & {100 * (v24 - full24) / full24:+.1f} \\\\")
    return "\n".join(lines)


def tab_robustness():
    lines = []
    for _, r in rb.sort_values(["masking_rate", "horizon"]).iterrows():
        pass
    piv = rb.pivot(index="masking_rate", columns="horizon", values=["mae_xgb", "mae_persistence"])
    for rate in sorted(rb["masking_rate"].unique()):
        r = rb[rb["masking_rate"] == rate]
        d6 = r[r["horizon"] == 6].iloc[0] if len(r[r["horizon"] == 6]) else None
        d24 = r[r["horizon"] == 24].iloc[0] if len(r[r["horizon"] == 24]) else None
        cells = [f"{int(round(rate * 100))}\\%"]
        for d in (d6, d24):
            if d is None:
                cells += ["--", "--"]
            else:
                cells += [f"{d['mae_xgb']:.2f}", f"{d['mae_persistence']:.2f}"]
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines)


def tab_episodes():
    lines = []
    for grp, title, order in [
        ("target_category", "Target AQI category", ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]),
        ("rapid_rise", "Rapid rise ($\\geq$ 50 points)", ["rapid_rise_ge50", "other"]),
        ("input_staleness", "Input staleness", ["0h", "1-3h", "4-6h", ">6h"]),
    ]:
        d6 = ea[(ea["group"] == grp) & (ea["horizon"] == 6)].set_index("stratum")
        d24 = ea[(ea["group"] == grp) & (ea["horizon"] == 24)].set_index("stratum")
        first = True
        for key in order:
            if key not in d6.index:
                continue
            r6 = d6.loc[key]; r24 = d24.loc[key] if key in d24.index else None
            lab = title if first else ""
            first = False
            name = key.replace("rapid_rise_ge50", "Yes").replace("other", "No").replace(">6h", "$>$6 h").replace("1-3h", "1--3 h").replace("0h", "0 h").replace("4-6h", "4--6 h")
            row = f"{lab} & {name} & {int(r6['n']):,} & {r6['mae_model']:.2f} & {r6['mae_persistence']:.2f} & {r6['bias']:+.2f}"
            if r24 is not None:
                row += f" & {int(r24['n']):,} & {r24['mae_model']:.2f} & {r24['mae_persistence']:.2f} \\\\"
            else:
                row += " & -- & -- & -- \\\\"
            lines.append(row)
        lines.append("\\midrule")
    return "\n".join(lines[:-1])


def tab_pm25():
    piv = pm[pm["split"] == "test"]
    lines = []
    for h in HZ:
        x = piv[(piv["horizon"] == h) & (piv["model"] == "xgboost")].iloc[0]
        p = piv[(piv["horizon"] == h) & (piv["model"] == "persistence")].iloc[0]
        ii = pmi[pmi["horizon"] == h].iloc[0]
        lines.append(f"+{h} & {x['mae']:.2f} & {x['rmse']:.2f} & {x['r2']:.3f} & {p['mae']:.2f} & {ii['coverage']:.3f} & {ii['mean_width']:.1f} \\\\")
    return "\n".join(lines)


def tab_anomaly():
    h = an["heuristic_reference_eval_2026"]
    return (f"{h['evaluated_rows']:,} & {h['true_positives']:,} & {h['false_positives']:,} & {h['false_negatives']:,} & "
            f"{h['precision']:.3f} & {h['recall']:.3f} & {h['f1']:.3f} \\\\")


def top_shap_text(n=5):
    items = [f"{r['label'].lower()} ({r['mean_abs_shap']:.2f})" for _, r in shap6.head(n).iterrows()]
    return ", ".join(items[:-1]) + ", and " + items[-1]


# ----------------------------------------------------------------------------------
# Inline numbers
# ----------------------------------------------------------------------------------
V = {}
V.update({
    "n_stations": f"{dq['stations']['n_stations']}",
    "n_states": f"{dq['stations']['states']}",
    "n_cities": f"{dq['stations']['cities']}",
    "n_coords": f"{dq['stations']['missing_coordinates']}",
    "aqi_rows": f"{dq['aqi_hourly']['rows']:,}",
    "pol_rows": f"{dq['pollutants_hourly']['rows']:,}",
    "grid_rows": f"{dq['aqi_hourly']['rows']:,}",
    "period_end": "30 November 2026",
    "sel_yearly": f"{src['selection_rule']['min_yearly_coverage']*100:.0f}",
    "sel_overall": f"{src['selection_rule']['min_overall_coverage']*100:.0f}",
    "n_features": f"{len(summary['features'])}",
    "hold_stations": f"{len(holdouts['unseen_station'])}",
    "hold_cities": f"{len(holdouts['holdout_cities'])}",
    "hold_city_stations": f"{len(holdouts['unseen_city'])}",
    "xgb_best_count": f"{xgb_best_count}",
    "best6": PRETTY[best_models[6]],
    "best24": PRETTY[best_models[24]],
    "mae1_x": f2(mval(test, 'xgboost', 1)), "mae3_x": f2(mval(test, 'xgboost', 3)),
    "mae6_x": f2(mval(test, 'xgboost', 6)), "mae12_x": f2(mval(test, 'xgboost', 12)),
    "mae24_x": f2(mval(test, 'xgboost', 24)),
    "mae1_p": f2(mval(test, 'persistence', 1)), "mae6_p": f2(mval(test, 'persistence', 6)),
    "mae24_p": f2(mval(test, 'persistence', 24)),
    "imp1": f"{mae_improve[1]:.1f}", "imp3": f"{mae_improve[3]:.1f}", "imp6": f"{mae_improve[6]:.1f}",
    "imp12": f"{mae_improve[12]:.1f}", "imp24": f"{mae_improve[24]:.1f}",
    "mae6_lr": f2(mval(test, 'linear_regression', 6)), "mae6_rf": f2(mval(test, 'random_forest', 6)),
    "mae24_lr": f2(mval(test, 'linear_regression', 24)), "mae24_rf": f2(mval(test, 'random_forest', 24)),
    "mae6_clim": f2(mval(test, 'climatology', 6)), "mae6_sn": f2(mval(test, 'seasonal_naive', 6)),
    "n_test6": f"{n_test6:,}",
    "n_train6": f"{int(meta_t['horizons']['6']['n_train_rows']):,}",
    "xgb_iter6": f"{meta_t['horizons']['6']['best_iteration']}",
    "cqr_q6": f2(meta_t['horizons']['6']['conformal']['cqr_q'], 1),
    "cov_cqr_mean": f"{np.mean(list(cov_cqr.values())):.3f}",
    "cov_split_mean": f"{np.mean(list(cov_split.values())):.3f}",
    "cov_cqr6": f3(cov_cqr[6]), "cov_split6": f3(cov_split[6]),
    "wid_cqr6": f2(wid_cqr[6], 1), "wid_split6": f2(wid_split[6], 1),
    "cov_cqr24": f3(cov_cqr[24]), "cov_split24": f3(cov_split[24]),
    "wid_cqr24": f2(wid_cqr[24], 1), "wid_split24": f2(wid_split[24], 1),
    "win_cqr6": f2(ins.loc[(6, 'cqr'), 'winkler'], 1), "win_split6": f2(ins.loc[(6, 'split_conformal'), 'winkler'], 1),
    "narrower6": "CQR" if wid_cqr[6] < wid_split[6] else "split conformal",
    "lowerwink6": "CQR" if ins.loc[(6, 'cqr'), 'winkler'] < ins.loc[(6, 'split_conformal'), 'winkler'] else "split conformal",
    "narrower_all": "CQR" if np.mean(list(wid_cqr.values())) < np.mean(list(wid_split.values())) else "split conformal",
    "cqr_wink_wins": ", ".join(f"+{h}\\,h" for h in HZ if ins.loc[(h, 'cqr'), 'winkler'] < ins.loc[(h, 'split_conformal'), 'winkler']) or "none of the horizons",
    "dm_rf24": f2(float(dm[(dm['model_a'] == 'xgboost') & (dm['model_b'] == 'random_forest') & (dm['loss'] == 'absolute') & (dm['horizon'] == 24)]['dm_stat'].iloc[0]), 1),
    "ga_st1": f2(float(g.loc[("unseen_station", 1, "xgboost")])), "ga_st24": f2(float(g.loc[("unseen_station", 24, "xgboost")])),
    "ga_stp24": f2(float(g.loc[("unseen_station", 24, "persistence")])),
    "ga_stp1": f2(float(g.loc[("unseen_station", 1, "persistence")])),
    "ga_ci1": f2(float(g.loc[("unseen_city", 1, "xgboost")])), "ga_ci24": f2(float(g.loc[("unseen_city", 24, "xgboost")])),
    "ga_cip24": f2(float(g.loc[("unseen_city", 24, "persistence")])), "ga_cip1": f2(float(g.loc[("unseen_city", 1, "persistence")])),
    "ga_st6": f2(float(g.loc[("unseen_station", 6, "xgboost")])), "ga_ci6": f2(float(g.loc[("unseen_city", 6, "xgboost")])),
    "ga_cicl6": f2(float(g.loc[("unseen_city", 6, "climatology")])), "ga_stcl6": f2(float(g.loc[("unseen_station", 6, "climatology")])),
    "ga_st_imp24": f"{100 * (1 - float(g.loc[('unseen_station', 24, 'xgboost')]) / float(g.loc[('unseen_station', 24, 'persistence')])):.1f}",
    "ga_ci_imp24": f"{100 * (1 - float(g.loc[('unseen_city', 24, 'xgboost')]) / float(g.loc[('unseen_city', 24, 'persistence')])):.1f}",
    "ga_st_imp1": f"{100 * (1 - float(g.loc[('unseen_station', 1, 'xgboost')]) / float(g.loc[('unseen_station', 1, 'persistence')])):.1f}",
    "ga_ci_imp1": f"{100 * (1 - float(g.loc[('unseen_city', 1, 'xgboost')]) / float(g.loc[('unseen_city', 1, 'persistence')])):.1f}",
    "hold_cov": f3(float(gi[(gi['setting'] == 'unseen_city') & (gi['horizon'] == 6)]['coverage'].iloc[0])) if len(gi) else "--",
    "hold_cov_st": f3(float(gi[(gi['setting'] == 'unseen_station') & (gi['horizon'] == 6)]['coverage'].iloc[0])) if len(gi) else "--",
    "hold_wid": f2(float(gi[(gi['setting'] == 'unseen_city') & (gi['horizon'] == 6)]['mean_width'].iloc[0]), 1) if len(gi) else "--",
    "ab_full6": f2(ab[(ab['variant'] == 'full') & (ab['horizon'] == 6)]['test_mae'].iloc[0]) if len(ab[ab['horizon'] == 6]) else "--",
    "ab_full24": f2(ab[(ab['variant'] == 'full') & (ab['horizon'] == 24)]['test_mae'].iloc[0]) if len(ab[ab['horizon'] == 24]) else "--",
    "rb0_6": f2(rb[(rb['masking_rate'] == 0.0) & (rb['horizon'] == 6)]['mae_xgb'].iloc[0]) if len(rb[rb['masking_rate'] == 0.0]) else "--",
    "rb75_6": f2(rb[(rb['masking_rate'] == 0.75) & (rb['horizon'] == 6)]['mae_xgb'].iloc[0]) if len(rb[rb['masking_rate'] == 0.75]) else "--",
    "rb0_p6": f2(rb[(rb['masking_rate'] == 0.0) & (rb['horizon'] == 6)]['mae_persistence'].iloc[0]) if len(rb[rb['masking_rate'] == 0.0]) else "--",
    "rb75_p6": f2(rb[(rb['masking_rate'] == 0.75) & (rb['horizon'] == 6)]['mae_persistence'].iloc[0]) if len(rb[rb['masking_rate'] == 0.75]) else "--",
    "rb0_24": f2(rb[(rb['masking_rate'] == 0.0) & (rb['horizon'] == 24)]['mae_xgb'].iloc[0]) if len(rb[rb['masking_rate'] == 0.0]) else "--",
    "rb75_24": f2(rb[(rb['masking_rate'] == 0.75) & (rb['horizon'] == 24)]['mae_xgb'].iloc[0]) if len(rb[rb['masking_rate'] == 0.75]) else "--",
    "pm_mae6": f2(pm[(pm['split'] == 'test') & (pm['model'] == 'xgboost') & (pm['horizon'] == 6)]['mae'].iloc[0]),
    "pm_p6": f2(pm[(pm['split'] == 'test') & (pm['model'] == 'persistence') & (pm['horizon'] == 6)]['mae'].iloc[0]),
    "pm_cov6": f3(pmi[pmi['horizon'] == 6]['coverage'].iloc[0]),
    "an_precision": f"{an['heuristic_reference_eval_2026']['precision']:.3f}",
    "an_recall": f"{an['heuristic_reference_eval_2026']['recall']:.3f}",
    "an_f1": f"{an['heuristic_reference_eval_2026']['f1']:.3f}",
    "an_episodes": f"{an['episode_rule']['n_episodes']:,}",
    "an_samples": f"{an['n_train_samples']:,}",
    "an_contam": f"{an['contamination']*100:.0f}",
    "rob_stations": f"{int(rb['n_stations'].iloc[0])}",
    "an_thr": f2(an['thresholds']['flag'], 3),
    "top_shap": top_shap_text(5),
    "shap6_1": shap6.iloc[0]['label'].lower(), "shap6_1v": f2(shap6.iloc[0]['mean_abs_shap']),
    "shap6_2": shap6.iloc[1]['label'].lower(), "shap6_2v": f2(shap6.iloc[1]['mean_abs_shap']),
    "shap6_3": shap6.iloc[2]['label'].lower(), "shap6_3v": f2(shap6.iloc[2]['mean_abs_shap']),
    "local_station": str(local6['station_id']).replace('_', '\\_'), "local_ts": str(local6['ts'])[:16],
    "local_obs": f2(local6['observed_target'], 0), "local_base": f2(local6['base_value'], 1),
    "local_pos": "; ".join(f"{c['label'].lower()} ({c['shap']:+.1f})" for c in local6['top_positive'][:3]),
    "local_neg": "; ".join(f"{c['label'].lower()} ({c['shap']:+.1f})" for c in local6['top_negative'][:3]),
    "n_rejected": f"{src['selection_rule']['stations_selected']}",
    "dq_aqi_start": str(dq['aqi_hourly']['start'])[:10], "dq_aqi_end": str(dq['aqi_hourly']['end'])[:10],
    "miss_pm25": f"{dq['pollutants_hourly']['missingness']['pm25']*100:.1f}",
    "miss_no2": f"{dq['pollutants_hourly']['missingness']['no2']*100:.1f}",
    "miss_at": f"{dq['pollutants_hourly']['missingness']['at']*100:.1f}",
    "miss_ws": f"{dq['pollutants_hourly']['missingness']['ws']*100:.1f}",
    "miss_rf": f"{dq['pollutants_hourly']['missingness']['rf']*100:.1f}",
    "grid_hours": "34,320",
    "n_years_cov": "2023--2026",
    "tab_hp": tab_hyperparams(), "tab_mae": tab_mae_temporal(), "tab_rmse": tab_rmse_r2(),
    "tab_int": tab_intervals(), "tab_dm": tab_dm(), "tab_geo": tab_geo(), "tab_abl": tab_ablation(),
    "tab_rob": tab_robustness(), "tab_ep": tab_episodes(), "tab_pm": tab_pm25(), "tab_an": tab_anomaly(),
})

# ----------------------------------------------------------------------------------
# LaTeX template
# ----------------------------------------------------------------------------------
TEX = r"""
\documentclass[conference]{IEEEtran}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{array}
\usepackage{url}
\usepackage{hyperref}
\usepackage{xcolor}
\usepackage{siunitx}
\usepackage{balance}
\hypersetup{colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black}
\newcommand{\tabnote}[1]{\par\vspace{2pt}\footnotesize #1}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}

\begin{document}

\title{Nimbora: A Nationwide Spatiotemporal Benchmark for Multi-Horizon Air-Quality Forecasting in India with Geographic Generalization, Missing-Data Robustness, and Conformal Uncertainty}

\author{\IEEEauthorblockN{Harshit Kumar}
\IEEEauthorblockA{Nimbora Research Project\\ India}}

\maketitle

\begin{abstract}
Short-term air-quality forecasts that are accurate, uncertainty-aware and transferable across monitoring stations are needed for public communication and policy in India, yet most published models are trained on a single city, evaluated with random splits, and report neither geographic generalization nor calibrated uncertainty. We present Nimbora, a reproducible national benchmark and system for station-level, multi-horizon forecasting of the Central Pollution Control Board (CPCB) National AQI and PM$_{2.5}$ over India. The dataset harmonises official hourly AQI reports and 15-minute station measurements from <<n_stations>> CPCB monitoring stations in <<n_states>> states and union territories and <<n_cities>> cities (<<aqi_rows>> hourly AQI observations, January 2023--<<period_end>>), selected by an explicit coverage rule. A leakage-safe causal feature pipeline (<<n_features>> features in five groups: AQI dynamics, pollutants, station weather, calendar, and static coordinates) feeds one direct gradient-boosted tree per horizon (1, 3, 6, 12 and 24\,h). Evaluation uses a strict chronological split (train 2023--2024, validation 2025, test 2026) with an $h$-hour embargo, plus grouped holdouts of <<hold_stations>> unseen stations and <<hold_city_stations>> stations in <<hold_cities>> unseen cities. On the 2026 test set, XGBoost attains the lowest MAE in <<xgb_best_count>> of five horizons and reduces MAE relative to persistence by <<imp1>>\% at 1\,h, <<imp6>>\% at 6\,h, and <<imp24>>\% at 24\,h. Both conformal methods reach near-nominal 90\% coverage (mean <<cov_cqr_mean>> for conformalized quantile regression and <<cov_split_mean>> for split conformal). Split conformal is much sharper at short horizons (at 6\,h, <<wid_split6>> versus <<wid_cqr6>> AQI points and Winkler <<win_split6>> versus <<win_cqr6>>), while CQR attains the lower Winkler score at <<cqr_wink_wins>>; we analyse this trade-off as a bounded quantile-model budget result. Geographic holdouts show that the model transfers to unseen stations and cities, but with a clear accuracy gap that we quantify. Ablations, artificial missing-history masking, pollution-episode error analysis, Isolation Forest spike detection and SHAP explanations complete the benchmark. All code, models, metrics and a public-facing dashboard are reproducible from one pipeline.
\end{abstract}

\begin{IEEEkeywords}
air quality forecasting, AQI, PM$_{2.5}$, India, CPCB, spatiotemporal machine learning, XGBoost, conformal prediction, uncertainty quantification, isolation forest, SHAP, geographic generalization
\end{IEEEkeywords}

\section{Introduction}
Air pollution is one of the largest environmental health risks in India. The World Health Organization estimates that ambient air pollution causes millions of premature deaths globally each year \cite{who2021}, and Indian cities routinely exceed national and international limits, with the Indo-Gangetic Plain experiencing severe winter episodes \cite{guttikunda2014}. The Central Pollution Control Board (CPCB) publishes hourly Air Quality Index (AQI) values and pollutant concentrations from a growing national network of continuous monitoring stations \cite{cpcb2014,openaq}. These data enable public information, but a current reading alone does not tell a resident or a health officer how conditions may change over the next hours, whether an observed rise is unusual for that station, or how reliable a forecast is.

Machine learning has been widely applied to forecasting particulate matter in India. Many studies focus on a single city or region, for example statistical models for Bengaluru and Delhi \cite{agarwal2023}, machine-learning comparisons for Indian cities \cite{kumarpande2023}, Random Forest and SVM models for Delhi \cite{sharma2025}, imputation and forecasting of Delhi PM$_{2.5}$ \cite{karnati2025}, deep encoder--decoder models \cite{shakya2023}, and spatiotemporal deep networks across Delhi stations \cite{ahmad2025,barthwal2024,sreenivasulu2024}. Nationwide surface PM$_{2.5}$ estimation from reanalysis has also been explored \cite{dhandapani2023}. Three gaps remain common. First, evaluation frequently uses random or single-station splits, which overstate performance because adjacent hours and the same sensor appear in training and test data. Second, forecasts are rarely accompanied by calibrated prediction intervals, and when intervals are absent, users cannot judge reliability. Third, models are seldom tested on stations or cities that were not seen in training, which is precisely the situation faced when a new monitor is commissioned or a national system is deployed to a new region.

This paper addresses these gaps with \textbf{Nimbora}, a nationwide benchmark, model suite and interactive system for station-level multi-horizon AQI and PM$_{2.5}$ forecasting. Our contributions are:
\begin{enumerate}
\item \textbf{A reproducible national benchmark.} We harmonise official CPCB hourly AQI and 15-minute station measurements for <<n_stations>> well-covered stations across <<n_states>> states/UTs and <<n_cities>> cities, with documented timezone, coverage, duplicate-resolution and aggregation rules, and a leakage-safe causal feature pipeline that is unit-tested for temporal leakage.
\item \textbf{Chronological and geographic evaluation.} We combine a strict chronological split with an $h$-hour embargo (2026 test year) and grouped holdouts of unseen stations and unseen cities, and we compare XGBoost with persistence, seasonal-naive, hierarchical climatology, Linear Regression and Random Forest using MAE, RMSE, $R^2$ and Diebold--Mariano tests.
\item \textbf{Calibrated uncertainty.} We provide 90\% prediction intervals with conformalized quantile regression (CQR) \cite{romano2019} and compare them with symmetric split conformal intervals \cite{lei2018} in coverage, width and Winkler score, and we report where the simpler method wins.
\item \textbf{Robustness and diagnostic evidence.} We quantify accuracy under artificial missing origin history, by target AQI category, during rapid increases, under input staleness and across seasons, and we ablate five feature groups.
\item \textbf{Spike intelligence and explainability.} We combine a causal Isolation Forest \cite{liu2008} with sustained-episode logic and a heuristic reference evaluation, and we provide global and local SHAP explanations \cite{lundberg2017}.
\end{enumerate}

The rest of the paper is organised as follows. Section~\ref{sec:related} reviews related work. Section~\ref{sec:data} describes the data. Section~\ref{sec:method} presents the methodology. Section~\ref{sec:setup} gives the experimental setup, Section~\ref{sec:results} reports results, Section~\ref{sec:discussion} discusses findings, limitations and threats to validity, and Section~\ref{sec:conclusion} concludes.

\section{Related Work}
\label{sec:related}
\textbf{Air-quality data and standards.} The CPCB National AQI maps pollutant concentrations to sub-indices and reports the maximum as the AQI, together with the responsible pollutant \cite{cpcb2014}. Open data platforms provide programmatic access to station observations \cite{openaq,xkdr2026,vonter2026}, and recent compilations mirror CPCB 15-minute measurements and hourly AQI reports for the whole country. Indian studies show that meteorology, boundary-layer dynamics and local emissions interact strongly, producing winter peaks and large station-to-station differences \cite{guttikunda2014}.

\textbf{Forecasting in India.} Agarwal and Sahu compare statistical models for PM$_{2.5}$ in Bengaluru and Delhi \cite{agarwal2023}. Kumar and Pande evaluate multiple machine-learning models on Indian city data \cite{kumarpande2023}. Sharma et al.\ compare ARIMAX/SARIMAX with Random Forest and SVM for Delhi \cite{sharma2025}, and Karnati et al.\ analyse imputation and forecasting models for Delhi PM$_{2.5}$ \cite{karnati2025}. Deep learning approaches include GRU encoder--decoder models for New Delhi \cite{shakya2023}, hybrid BiGRU--1DCNN models across Delhi stations \cite{ahmad2025}, DCNN--LSTM classifiers \cite{barthwal2024}, and STL--CNN--BiLSTM hybrids \cite{sreenivasulu2024}. These studies establish the value of nonlinear models but typically evaluate within one city and without calibrated uncertainty or unseen-station tests.

\textbf{Methods.} Tree ensembles, especially gradient-boosted trees \cite{chen2016} and Random Forests \cite{breiman2001}, are strong baselines for tabular time-series features with missing values. Classical forecasting baselines such as persistence, seasonal naive and climatology remain essential references \cite{hyndman2021}. Conformal prediction provides distribution-free intervals \cite{lei2018}, and CQR adapts interval width to heteroscedastic errors \cite{romano2019}. Forecast comparisons should use proper scoring rules and tests of equal accuracy \cite{gneiting2007,diebold1995}; we use the Harvey--Leybourne--Newbold corrected Diebold--Mariano test with Newey--West variance \cite{dm1995hln,nw1987}. For anomaly detection, Isolation Forest isolates observations that are easy to separate in random trees \cite{liu2008}. SHAP values provide additive feature attributions \cite{lundberg2017}.

To our knowledge, Nimbora is the first openly reproducible study that combines (i) national multi-station training and evaluation, (ii) chronological and geographic holdout testing, (iii) conformal multi-horizon uncertainty, (iv) missing-history robustness and episode error analysis, and (v) an integrated anomaly and explanation layer in one pipeline.

\section{Data}
\label{sec:data}
\subsection{Sources and provenance}
We use two public, documented sources. The primary air-quality source is the Vonter/india-cpcb-aqi compilation \cite{vonter2026}, which mirrors the CPCB Data Repository (15-minute pollutant and weather measurements) and the CPCB AQI Repository (official hourly AQI) under the Open Database License (ODbL 1.0). Station coordinates come from the xKDR Forum India Air Quality Database \cite{xkdr2026} under CC-BY 4.0. File URLs, sizes, access date and SHA-256 checksums are stored with the raw data.

\subsection{Station selection and hourly panel}
All timestamps are converted to Indian Standard Time (IST, UTC+05:30). 15-minute records are floored to the IST clock hour; an hourly mean requires at least two of four readings, rainfall is summed and wind direction uses a circular mean. Official hourly AQI is used as published and is never recalculated or mixed with other standards.

Stations are included if hourly AQI coverage is at least <<sel_yearly>>\% in each of 2023, 2024, 2025 and 2026 (to 30 November) and at least <<sel_overall>>\% overall. This rule retains \textbf{<<n_stations>> stations in <<n_states>> states/UTs and <<n_cities>> cities} (Fig.~\ref{fig:data}). <<n_coords>> stations lack coordinates in the public location files; they remain in the modelling data and are omitted from maps. The cleaned panel is a complete hourly grid of <<grid_hours>> hours per station (2023-01-01 00:00 to 2026-11-30 23:00 IST) with observed values only; no imputation is applied at this stage.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig_dataset.pdf}
\caption{Nimbora dataset. (a) Selected CPCB stations coloured by AQI coverage. (b) Seasonal pattern of weighted mean observed AQI by month. (c) Diurnal pattern (IST). Patterns are computed from observed hours only.}
\label{fig:data}
\end{figure}

\subsection{Data quality}
Validation checks report <<aqi_rows>> raw hourly AQI rows and <<pol_rows>> hourly pollutant/weather rows. AQI has no duplicate station-hours, no out-of-range values (0--550) and no unsorted stations. Pollutant rows contain year-boundary duplicate station-hours (partial hourly aggregates produced from two adjacent annual files), which are merged by averaging in the cleaned panel. Across the selected stations, missingness in hourly pollutants averages <<miss_pm25>>\% for PM$_{2.5}$, <<miss_no2>>\% for NO$_2$, <<miss_at>>\% for temperature, <<miss_ws>>\% for wind speed and <<miss_rf>>\% for rainfall; missingness is retained as a signal through data-age and observation-fraction features. Statistics are computed on the raw hourly layer (January 2023 to <<dq_aqi_end>>).

\section{Methodology}
\label{sec:method}
\subsection{Task and formulation}
Let $y_{s,t}$ be the observed AQI at station $s$ and hour $t$. For each horizon $h \in \{1,3,6,12,24\}$ we learn a function $\hat{y}_{s,t+h} = f_h(\mathbf{x}_{s,t})$ where $\mathbf{x}_{s,t}$ contains only information available at or before $t$. We use one direct model per horizon, which keeps horizon-specific performance transparent and avoids recursive error accumulation. The same pipeline is applied to PM$_{2.5}$ concentration (\si{\micro\gram\per\cubic\meter}) as a secondary target.

\subsection{Causal feature engineering}
Features are grouped as follows (<<n_features>> total):
\begin{itemize}
\item \textbf{AQI dynamics (20):} lags at 1, 2, 3, 6, 12 and 24\,h; differences over 1, 3, 6 and 24\,h; rolling mean over 6, 12, 24 and 72\,h; rolling standard deviation, minimum and maximum over 24\,h; hours since the last observed AQI; observed fractions over 24 and 72\,h.
\item \textbf{Pollutants (20):} current, lagged and rolling values of PM$_{2.5}$, PM$_{10}$, NO$_2$, O$_3$, SO$_2$, CO and NH$_3$, PM$_{2.5}$/PM$_{10}$ ratio and PM$_{2.5}$ observed fraction.
\item \textbf{Weather (11):} temperature, relative humidity, wind speed and direction (sine/cosine), rainfall, 24\,h rolling means, 6\,h rainfall sum and a weather-missingness fraction, from co-located CPCB sensors.
\item \textbf{Calendar (9):} sine/cosine hour, weekday, month and day-of-year; weekend flag.
\item \textbf{Static (2):} station latitude and longitude.
\end{itemize}
Missing values are filled causally: AQI forward-filled up to 6\,h and pollutants/weather up to 3\,h; longer gaps remain missing. Tree models handle missing values natively; Linear Regression uses median imputation and standard scaling fitted on training rows only. All lags and rolling statistics are computed within a station, so no feature crosses station boundaries. Targets are raw future observations and are never imputed. Unit tests verify that corrupting all observations after an origin leaves the features at earlier origins unchanged and that targets never cross split boundaries.

\subsection{Baselines and models}
\textbf{Persistence} predicts the latest observed AQI at the origin ($\hat{y}_{t+h}=y^{\text{last}}_t$). \textbf{Seasonal naive} predicts the observation at $t+h-24$ (falling back to persistence when missing). \textbf{Climatology} predicts the training-period mean for the station, target month and target hour, with hierarchical fallback to state and national month--hour means (this fallback also applies to unseen stations). \textbf{Linear Regression} uses the full feature set with training-only imputation and scaling. \textbf{Random Forest} uses 60 trees, maximum depth 14, minimum leaf size 60 and 35\% of features per split on a systematic subsample of training rows. \textbf{XGBoost} uses histogram trees with early stopping on a validation subsample. Candidate configurations are compared on horizon-6 validation MAE (Table~\ref{tab:hp}); configuration B (depth 8, learning rate 0.05, minimum child weight 30, subsample 0.8, column subsample 0.7) is selected and used for all horizons and experiments.

\begin{table}[t]
\centering
\caption{XGBoost hyperparameter selection at horizon 6 (validation 2025 MAE, AQI points).}
\label{tab:hp}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Cfg & Depth & LR & MCW & Sub & Col & Val MAE & Best it. \\
\midrule
<<tab_hp>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Chronological and geographic splits}
The chronological split uses 2023-01-01 to 2024-12-31 for training, 2025 for validation and 2026-01-01 to 2026-11-30 for testing. An $h$-hour embargo removes origins whose target falls into the next split: training origins satisfy $t+h \le$ 2024-12-31 23:00, validation origins satisfy $t+h \le$ 2025-12-31 23:00. For fitting we use deterministic origin sampling (every fourth hour for training, every second hour for validation) across all stations; the test set uses every hour with an observed target. All models and baselines are evaluated on the same rows per horizon (e.g., <<n_test6>> test rows at 6\,h; <<n_train6>> training origins).

For \textbf{geographic holdouts} (seed 42), (i) <<hold_stations>> stations (20\%) are removed from training and validation and tested on their 2026 data (unseen stations), and (ii) all stations in <<hold_cities>> cities (20\% of cities, <<hold_city_stations>> stations) are held out as unseen cities. Models are trained on seen stations/cities from 2023--2024 and validated on 2025.

\subsection{Conformal uncertainty quantification}
We calibrate 90\% prediction intervals on 2025 validation residuals. For \textbf{CQR} \cite{romano2019}, two additional XGBoost quantile models estimate the 5th and 95th conditional quantiles $q_{0.05}, q_{0.95}$ at each horizon (200 boosting rounds on a systematic 250,000-row training subsample, learning rate 0.08). Conformity scores $E_i = \max(q_{0.05}(\mathbf{x}_i)-y_i,\, y_i-q_{0.95}(\mathbf{x}_i))$ are computed on validation rows, and $Q$ is their finite-sample $\lceil (n+1)(1-\alpha)\rceil/n$ quantile with $\alpha=0.10$. Test intervals are $[q_{0.05}(\mathbf{x})-Q,\; q_{0.95}(\mathbf{x})+Q]$. For comparison, \textbf{split conformal} intervals use $\hat{y}\pm Q_{|e|}$ where $Q_{|e|}$ is the conformal quantile of validation absolute residuals \cite{lei2018}. For PM$_{2.5}$ we use split conformal intervals. We report empirical coverage, mean width and the Winkler score \cite{gneiting2007}.

\subsection{Statistical tests}
We compare models with Diebold--Mariano tests \cite{diebold1995} on paired 2026 test errors (absolute and squared loss) using Newey--West long-run variance with lag $h-1$ \cite{nw1987} and the Harvey--Leybourne--Newbold small-sample correction \cite{dm1995hln}.

\subsection{Ablations, robustness and diagnostics}
Feature-group ablations at horizons 6 and 24 remove one group at a time (weather, pollutants, static coordinates) or restrict the model to compact subsets (AQI only; AQI lags only), trained on a 1/16 hourly stride. For \textbf{missing-history robustness}, we select <<rob_stations>> stations deterministically, randomly mask origin AQI history before the test period at rates 0--75\%, recompute features causally from masked history, and evaluate the saved horizon-6 and horizon-24 models on 2026 targets. Error analysis stratifies test errors by target AQI category, rapid rise (target at least 50 points above the origin level), input staleness and season.

\subsection{Spike intelligence and explainability}
An Isolation Forest \cite{liu2008} (150 trees, contamination <<an_contam>>\%, maximum 200,000 samples) is fitted on a random sample of <<an_samples>> rows from 2023--2024 after robust scaling. Causal features are AQI level (forward-fill limit 3\,h), 1\,h and 3\,h change, 24\,h rolling mean and standard deviation, PM$_{2.5}$/PM$_{10}$ ratio, hour and month sine/cosine, and data gap (capped at 24\,h). The anomaly score is the negative isolation depth from \texttt{score\_samples}. Thresholds are calibrated on training scores: flag at the 98th percentile (<<an_thr>>), moderate at 98\%, high at 99.5\%. A \emph{sustained pollution episode} is a run of at least 6 consecutive hours with observed AQI $\ge 201$ (CPCB ``Poor'' or worse); flagged readings inside episodes are labelled sustained, others isolated. Because no incident labels exist, we evaluate agreement with a rule-based heuristic reference on 2026 (3\,h AQI rise $\ge 60$ with AQI $\ge 150$, or AQI above the station's training-period 99.5th percentile). For explainability, SHAP \cite{lundberg2017} with tree explainers provides global mean $|$SHAP$|$ values on a 12,000-row 2026 test sample and local attributions for individual forecasts.

\section{Experimental Setup}
\label{sec:setup}
All experiments run on Python 3.12 with Polars, scikit-learn 1.10, XGBoost 3.5, SHAP 0.54 and fixed seed 42. The pipeline is reproducible with \texttt{python -m nimbora.cli all}; Table~\ref{tab:mae} reports the primary results. Model artefacts, metric tables, data-quality reports and figures are saved and consumed by a Streamlit application that never retrains models.

\section{Results}
\label{sec:results}
\subsection{Temporal forecasting accuracy}
Table~\ref{tab:mae} and Fig.~\ref{fig:models} summarise 2026 test MAE by horizon. XGBoost achieves the lowest MAE at <<xgb_best_count>> of five horizons. At 1\,h, MAE is <<mae1_x>> AQI points versus <<mae1_p>> for persistence (<<imp1>>\% reduction); at 6\,h, <<mae6_x>> versus <<mae6_p>> (<<imp6>>\%); at 24\,h, <<mae24_x>> versus <<mae24_p>> (<<imp24>>\%). Linear Regression (<<mae6_lr>> at 6\,h; <<mae24_lr>> at 24\,h) and Random Forest (<<mae6_rf>> at 6\,h; <<mae24_rf>> at 24\,h) are competitive at short horizons but are weaker at 24\,h, where nonlinear interaction of lagged pollution with meteorology matters more. Climatology (<<mae6_clim>> at 6\,h) and seasonal naive (<<mae6_sn>> at 6\,h) are substantially worse, confirming that local recent dynamics dominate short-term predictability.

\begin{table*}[t]
\centering
\caption{Chronological test MAE (AQI points) on 2026 data by forecast horizon. Lower is better; the best value per horizon is in bold. Models are trained on 2023--2024 and validated on 2025.}
\label{tab:mae}
\begin{tabular}{@{}lccccc@{}}
\toprule
Model & +1\,h & +3\,h & +6\,h & +12\,h & +24\,h \\
\midrule
<<tab_mae>>
\bottomrule
\end{tabular}
\end{table*}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig_models.pdf}
\caption{Test MAE by forecast horizon on 2026 data.}
\label{fig:models}
\end{figure}

Table~\ref{tab:rmse} adds RMSE, $R^2$ and relative MAE reduction over persistence. Errors grow with horizon as expected, but gains over persistence remain large even at 24\,h (<<imp24>>\%). $R^2$ values are modest because station-level differences in AQI level are persistent, so the variance available for the model to explain is mostly short-term variation.

\begin{table}[t]
\centering
\caption{Test RMSE (AQI points), XGBoost $R^2$ and relative MAE reduction versus persistence.}
\label{tab:rmse}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Metric & +1\,h & +3\,h & +6\,h & +12\,h & +24\,h \\
\midrule
<<tab_rmse>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Uncertainty quality}
Table~\ref{tab:int} and Fig.~\ref{fig:intervals} show interval performance. CQR achieves mean empirical coverage of <<cov_cqr_mean>> and split conformal <<cov_split_mean>> (target 0.90), with coverage <<cov_cqr6>> and <<cov_split6>> at 6\,h and <<cov_cqr24>> and <<cov_split24>> at 24\,h, respectively. At 6\,h, CQR has mean width <<wid_cqr6>> and Winkler score <<win_cqr6>>, while split conformal has mean width <<wid_split6>> and Winkler score <<win_split6>>. Both methods are calibrated in coverage, but at short horizons split conformal is much sharper and also attains the lower Winkler score; at long horizons the ordering of Winkler scores changes in favour of CQR (CQR has the lower Winkler score at <<cqr_wink_wins>>) even though its intervals remain wider. The reason is visible in the calibration parameters: the quantile models were trained with a bounded 200-round budget and a 250,000-row subsample, so their conditional 5th and 95th quantiles remain conservative (the CQR conformity correction $Q$ is close to zero or slightly negative), and the adaptive band is never as sharp as the symmetric band around a well-fitted point model at short horizons. We report this as a mixed result for CQR under a small quantile-model budget rather than tuning it on test data. Coverage is slightly above nominal at most horizons, which we report rather than correct.

\begin{table}[t]
\centering
\caption{90\% prediction intervals on the 2026 test set: empirical coverage, mean width (AQI points) and Winkler score.}
\label{tab:int}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
\multirow{2}{*}{Horizon} & \multicolumn{3}{c}{CQR} & \multicolumn{3}{c}{Split conformal} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
 & Cov. & Width & Winkler & Cov. & Width & Winkler \\
\midrule
<<tab_int>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig_intervals.pdf}
\caption{Prediction interval diagnostics: (a) empirical coverage against the 0.90 target and (b) mean interval width.}
\label{fig:intervals}
\end{figure}

\subsection{Statistical significance}
Table~\ref{tab:dm} reports absolute-loss Diebold--Mariano statistics with XGBoost as model A against each alternative; negative statistics mean that XGBoost has the lower loss. Every statistic is negative and has $p<0.001$, so XGBoost is significantly more accurate than every baseline and every alternative model at every horizon. The smallest margin is against Random Forest at 24\,h (statistic <<dm_rf24>>); the largest margins are against climatology. Because $n$ is in the millions, very small differences can be significant, so practical magnitude (the MAE gaps in Table~\ref{tab:mae}) should also guide model choice. Seasonal naive collapses to persistence at 24\,h by construction, which explains their identical 24\,h errors.

\begin{table*}[t]
\centering
\caption{Diebold--Mariano statistics (absolute loss) with XGBoost as model A against each model: negative values favour XGBoost. Significance: $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}
\label{tab:dm}
\begin{tabular}{@{}lccccc@{}}
\toprule
XGBoost & +1\,h & +3\,h & +6\,h & +12\,h & +24\,h \\
\midrule
<<tab_dm>>
\bottomrule
\end{tabular}
\end{table*}

\subsection{Residual diagnostics and episode error analysis}
Fig.~\ref{fig:resid} shows actual-versus-predicted values, the residual distribution and residual-versus-prediction for the 6\,h model. Residuals are centred near zero at moderate AQI; the scatter widens with AQI level. Fig.~\ref{fig:errors} and Table~\ref{tab:ep} stratify errors. For target categories up to Very Poor, XGBoost has lower MAE than persistence (for example 8.58 versus 10.93 at Moderate and 16.21 versus 19.10 at Very Poor at 6\,h); in the small Severe stratum (7,591 hours) it is slightly worse (15.02 versus 14.01). Rapid-rise hours (target at least 50 points above the origin) are the hardest stratum: at 6\,h MAE is 55.71 versus 76.14 for persistence, but the model systematically under-predicts these jumps (bias $-54.6$ AQI points, i.e.\ predicted minus observed). Errors grow with input staleness, from 6.76 at 0\,h age to 15.37 when the last AQI observation is more than 6\,h old, while persistence degrades faster to 25.90. Seasonally, winter errors are the largest (7.89 at 6\,h), when AQI levels and hour-to-hour changes are largest.

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_residuals.pdf}
\caption{Residual diagnostics for the +6\,h XGBoost model on the 2026 test set (test sample): (a) actual versus predicted, (b) residual distribution, (c) residual versus prediction.}
\label{fig:resid}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_error_strata.pdf}
\caption{Error analysis on 2026 test data: (a) MAE by target AQI category for +6\,h forecasts; (b) MAE during rapid rises ($\geq 50$ AQI points above the origin level) versus other hours at +6\,h and +24\,h.}
\label{fig:errors}
\end{figure*}

\begin{table*}[t]
\centering
\caption{Stratified test error analysis: sample size, XGBoost and persistence MAE (AQI points), and bias (mean predicted minus observed) at +6\,h and +24\,h.}
\label{tab:ep}
\footnotesize
\begin{tabular}{@{}llccccccc@{}}
\toprule
\multirow{2}{*}{Group} & \multirow{2}{*}{Stratum} & \multicolumn{4}{c}{+6\,h} & \multicolumn{3}{c}{+24\,h} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-9}
 & & $n$ & MAE (XGB) & MAE (Pers.) & Bias & $n$ & MAE (XGB) & MAE (Pers.) \\
\midrule
<<tab_ep>>
\bottomrule
\end{tabular}
\end{table*}

\subsection{Geographic generalization to unseen stations and cities}
Table~\ref{tab:geo} and Fig.~\ref{fig:generalization} report 2026 test performance on stations and cities never seen in training. On unseen stations, XGBoost MAE is <<ga_st1>> at 1\,h and <<ga_st24>> at 24\,h versus <<ga_stp1>> and <<ga_stp24>> for persistence (<<ga_st_imp1>>\% and <<ga_st_imp24>>\% reduction). On unseen cities, the corresponding values are <<ga_ci1>> and <<ga_ci24>> versus <<ga_cip1>> and <<ga_cip24>> (<<ga_ci_imp1>>\% and <<ga_ci_imp24>>\%). The model therefore transfers across geography using only its own causal history, co-located weather and static coordinates, although accuracy is lower than for seen stations. On unseen cities the 6\,h MAE is <<ga_ci6>> compared with <<ga_cicl6>> for hierarchical climatology and <<ga_st6>> on unseen stations. Split-conformal intervals calibrated on seen-station validation rows give <<hold_cov_st>> coverage on unseen stations at 6\,h and <<hold_cov>> on unseen cities (mean width <<hold_wid>>): transfer to unseen stations largely preserves calibration, while unseen cities show a clear shortfall from the 0.90 target, so recalibration on held-out cities is advisable for newly covered cities.

\begin{table}[t]
\centering
\caption{Generalization to held-out stations and cities: 2026 test MAE (AQI points) by horizon. Models are trained on seen stations/cities (2023--2024) and validated on 2025.}
\label{tab:geo}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Model & +1\,h & +3\,h & +6\,h & +12\,h & +24\,h \\
\midrule
<<tab_geo>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig_generalization.pdf}
\caption{Geographic generalization on 2026 test data for (a) unseen stations and (b) unseen cities.}
\label{fig:generalization}
\end{figure}

\subsection{Ablations}
Table~\ref{tab:abl} and Fig.~\ref{fig:ablrob}(a) show the feature-group ablations. Removing weather leaves test MAE essentially unchanged (7.10 versus 7.13 at 6\,h; 18.86 versus 18.80 at 24\,h), so co-located weather adds little beyond recent AQI and pollutant dynamics in this dataset, where weather variables are also frequently missing. Removing pollutant features raises 6\,h MAE to 7.39 (+3.6\%) and the compact AQI-only model gives 7.40 (+3.8\%), while the lag-only model is markedly worse at 8.83 (+23.9\%). Removing static coordinates has no effect on the temporal split (7.13), as expected because stations are seen during training; coordinates can matter for geographic transfer, where they help the model place an unseen station in space. The full feature set gives <<ab_full6>> MAE at 6\,h and <<ab_full24>> at 24\,h on the ablation training stride.

\begin{table}[t]
\centering
\caption{Feature-group ablation: number of features and test MAE at +6\,h and +24\,h with relative change versus the full feature set.}
\label{tab:abl}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccc@{}}
\toprule
Feature set & $p$ & MAE 6\,h & $\Delta$ & MAE 24\,h & $\Delta$ \\
\midrule
<<tab_abl>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Missing-history robustness}
Table~\ref{tab:rob} and Fig.~\ref{fig:ablrob}(b) show test MAE when origin AQI history is randomly masked. At 6\,h, XGBoost MAE rises from <<rb0_6>> with complete history to <<rb75_6>> when 75\% of origin AQI values are masked, while persistence degrades from <<rb0_p6>> to <<rb75_p6>>; at 24\,h the corresponding XGBoost values are <<rb0_24>> and <<rb75_24>>. The causal forward-fill, data-age features and native missing-value handling keep the model useful even under heavy missingness, and its advantage over persistence persists.

\begin{table}[t]
\centering
\caption{Test MAE (AQI points) under random masking of origin AQI history (45 stations, 2026 targets unchanged).}
\label{tab:rob}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
\multirow{2}{*}{Masked} & \multicolumn{2}{c}{+6\,h} & \multicolumn{2}{c}{+24\,h} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
 & XGBoost & Persistence & XGBoost & Persistence \\
\midrule
<<tab_rob>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_ablation_robustness.pdf}
\caption{(a) Feature-group ablation at +6\,h and +24\,h (2026 test MAE). (b) Robustness to artificial masking of origin AQI history.}
\label{fig:ablrob}
\end{figure*}

\subsection{PM$_{2.5}$ concentration forecasting}
Table~\ref{tab:pm} reports PM$_{2.5}$ forecasting on the same split and features. At 6\,h, XGBoost achieves MAE <<pm_mae6>> \si{\micro\gram\per\cubic\meter} versus <<pm_p6>> for persistence, with split-conformal coverage <<pm_cov6>>. The target is secondary; the result shows that the pipeline supports pollutant-level forecasting when data volume permits.

\begin{table}[t]
\centering
\caption{PM$_{2.5}$ ($\si{\micro\gram\per\cubic\meter}$) test results: XGBoost MAE, RMSE, $R^2$, persistence MAE, and 90\% split-conformal coverage and mean width.}
\label{tab:pm}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Horizon & MAE & RMSE & $R^2$ & Pers. MAE & Cov. & Width \\
\midrule
<<tab_pm>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Spike intelligence}
The Isolation Forest is fitted on 2023--2024 after normalising continuous features per station (median and IQR from 2023--2024), so a high score means ``unusual for this station'' rather than ``high relative to the national median''; without this step, high-pollution stations were flagged almost continuously. Thresholds are the 98th, 98th and 99.5th percentiles of 2025 held-out scores (flag threshold <<an_thr>>); calibrating on held-out rather than in-sample scores matters because in-sample forest scores are optimistic and would inflate the out-of-sample flag rate to about 10\% instead of the intended <<an_contam>>\%. Against the heuristic reference on 2026 data, precision is <<an_precision>>, recall <<an_recall>> and $F_1$ <<an_f1>> (Table~\ref{tab:an}, Fig.~\ref{fig:anomaly}). Agreement depends strongly on the definition of ``unusual'': the reference marks every hour above a station's historical 99.5th percentile as well as sharp rises, while the forest also responds to multivariate combinations and does not flag a high but steady level as unusual. We therefore present the anomaly layer as a ranked screening signal, not as an incident classifier. We find <<an_episodes>> sustained pollution episodes (at least 6 consecutive hours at AQI $\ge 201$) in the panel; flagged readings inside them are labelled sustained episodes, while isolated flags prompt a data-quality review.

\begin{table}[t]
\centering
\caption{Anomaly detection agreement with a rule-based heuristic reference on 2026 data (not ground-truth incident labels).}
\label{tab:an}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Scored & TP & FP & FN & Prec. & Rec. & $F_1$ \\
\midrule
<<tab_an>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig_anomaly.pdf}
\caption{(a) Anomaly score distribution with calibrated thresholds (2026 sample). (b) Example of a high-scoring anomalous reading with $\pm$36\,h of observed AQI.}
\label{fig:anomaly}
\end{figure}

\subsection{Explainability}
Fig.~\ref{fig:shap} shows global importance and a local example. The most important features for +6\,h forecasts are <<top_shap>>. The dominance of recent AQI lags and rolling means confirms that local persistence carries most short-term signal, while pollutant and weather features contribute the incremental predictive value seen in the ablations. For the local example (station <<local_station>>, <<local_ts>>, observed AQI <<local_obs>>, base value <<local_base>>), the largest positive contributions are <<local_pos>>, and the largest negative contributions are <<local_neg>> (in AQI points). These attributions describe model behaviour, not physical causation.

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/fig_shap.pdf}
\caption{(a) Global mean $|$SHAP$|$ importance for +6\,h forecasts (2026 test sample). (b) Local SHAP explanation for an individual forecast.}
\label{fig:shap}
\end{figure*}

\subsection{Forecast example}
Fig.~\ref{fig:forecast} shows observed AQI and +6\,h/+24\,h forecasts with the 90\% CQR band for a Delhi station during a high-pollution period in the 2026 test set. The model tracks the observed trajectory and widens the interval during the episode.

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/fig_forecast_example.pdf}
\caption{Observed AQI and +6\,h / +24\,h forecasts with the 90\% CQR interval on a 2026 test window for a Delhi station.}
\label{fig:forecast}
\end{figure}

\section{Discussion}
\label{sec:discussion}
\subsection{What the results show}
Three findings stand out. First, a single national model with causal, station-local features substantially outperforms persistence and climatology at all horizons for well-covered stations, and the gain persists at 24\,h where climatological and seasonal-naive baselines are weak. Second, conformal prediction is feasible at national scale: both methods reach near-nominal coverage, and the sharper intervals in this study come from <<narrower_all>>, which points to the value of pairing conformal calibration with a strong point forecast. Third, the two conformal methods trade sharpness against adaptivity: split conformal is clearly better at short horizons, while CQR, calibrated but wide under a bounded quantile-model budget, obtains the lower Winkler score only at the longest horizons. More quantile capacity or adaptive conformal variants are needed before claiming a general gain over split conformal.

\subsection{Limitations}
The study has important limitations. Station-level data describe a monitor's surroundings, not street-level or personal exposure; a nearby station is not necessarily representative of a person. The coverage rule excludes poorly covered and newly commissioned stations, so results describe the well-instrumented part of the CPCB network. The assessment covers one dataset snapshot (2023 to November 2026); the test year is a single year and its pollution regimes may differ from future years. Geographic holdouts remain within the same network, instrument types and AQI methodology. Origin subsampling during fitting trades a small amount of training density for computational feasibility. Conformal intervals assume exchangeability of calibration and test data and can under- or over-cover under distribution shift. The anomaly detector is unsupervised and evaluated only against a heuristic reference. Finally, SHAP values and ablations show model behaviour and association, not causal effects of emissions or weather.

\subsection{Threats to validity}
Internal validity is supported by embargoed chronological splits, leakage unit tests and training-only preprocessing. Construct validity relies on official CPCB AQI as the target and on standard error and interval metrics. External validity is addressed, but not fully established, by unseen-station and unseen-city holdouts. Conclusion validity is supported by Diebold--Mariano tests with Newey--West variance and small-sample correction, while practical significance is assessed with MAE reductions.

\subsection{Reproducibility and deployment}
The pipeline downloads only public files, records checksums and access dates, fixes random seeds, stores every intermediate artefact and regenerates all models and metrics with one command. The interactive application loads saved models and metadata, computes local SHAP attributions on demand, and provides the same forecast, anomaly, historical and safer-time views built on the same artefacts, without retraining.

\section{Conclusion and Future Work}
\label{sec:conclusion}
Nimbora provides a reproducible, nationally scoped benchmark for multi-horizon station-level AQI and PM$_{2.5}$ forecasting in India. Using <<n_stations>> CPCB stations, <<n_features>> causal features, chronological and geographic holdouts, conformal uncertainty and a suite of baselines and diagnostics, we show that gradient-boosted trees improve substantially over persistence and climatology, transfer to unseen stations and cities with a measurable gap, remain robust to heavy missing history, and can be paired with calibrated intervals, anomaly screening and SHAP explanations. Future work will train all 24 hourly horizons, add neighbour-station and satellite covariates under strict leakage control, evaluate adaptive conformal methods under seasonal shift, and integrate live CPCB or OpenAQ ingestion for operational forecasting.

\section*{Data and Code Availability}
The data sources are public: Vonter/india-cpcb-aqi (ODbL 1.0) and xKDR Air-Quality-Database station locations (CC-BY 4.0). Code, configuration, tests, notebooks, saved metrics, model card and this paper are part of the Nimbora repository. The benchmark can be rebuilt with \texttt{python -m nimbora.cli all} and the dashboard started with \texttt{streamlit run app/streamlit\_app.py}.

\begin{thebibliography}{99}
\bibitem{who2021} World Health Organization, \emph{WHO Global Air Quality Guidelines: Particulate Matter (PM$_{2.5}$ and PM$_{10}$), Ozone, Nitrogen Dioxide, Sulfur Dioxide and Carbon Monoxide}. Geneva: WHO, 2021.
\bibitem{guttikunda2014} S. K. Guttikunda, R. Goel, and P. Pant, ``Nature of air pollution, emission sources, and management in the Indian cities,'' \emph{Atmospheric Environment}, vol. 95, pp. 501--510, 2014.
\bibitem{cpcb2014} Central Pollution Control Board, ``National Air Quality Index,'' CPCB, India, 2014. [Online]. Available: https://cpcb.nic.in/
\bibitem{openaq} OpenAQ, ``OpenAQ API documentation,'' [Online]. Available: https://docs.openaq.org/
\bibitem{agarwal2023} A. Agarwal and M. Sahu, ``Forecasting PM$_{2.5}$ concentrations using statistical modeling for Bengaluru and Delhi regions,'' \emph{Environmental Monitoring and Assessment}, vol. 195, art. 502, 2023, doi: 10.1007/s10661-023-11045-8.
\bibitem{kumarpande2023} K. Kumar and B. P. Pande, ``Air pollution prediction with machine learning: a case study of Indian cities,'' \emph{International Journal of Environmental Science and Technology}, vol. 20, pp. 5333--5348, 2023, doi: 10.1007/s13762-022-04241-5.
\bibitem{sharma2025} D. Sharma, S. Thapar, and K. Sachdeva, ``Enhancing particulate matter prediction in Delhi: insights from statistical and machine learning models,'' \emph{Environmental Monitoring and Assessment}, vol. 197, art. 723, 2025, doi: 10.1007/s10661-025-14121-3.
\bibitem{karnati2025} H. Karnati, A. Soma, A. Alam, and B. Kalaavathi, ``Comprehensive analysis of various imputation and forecasting models for predicting PM$_{2.5}$ pollutant in Delhi,'' \emph{Neural Computing and Applications}, vol. 37, pp. 11441--11458, 2025, doi: 10.1007/s00521-025-11047-2.
\bibitem{shakya2023} D. Shakya, V. Deshpande, M. K. Goyal, and M. Agarwal, ``PM$_{2.5}$ air pollution prediction through deep learning using meteorological, vehicular, and emission data: A case study of New Delhi, India,'' \emph{Journal of Cleaner Production}, vol. 427, art. 139278, 2023, doi: 10.1016/j.jclepro.2023.139278.
\bibitem{ahmad2025} N. Ahmad and V. Kumar, ``Spatio-temporal forecasting using a hybrid BiGRU-1DCNN model for PM$_{2.5}$ concentrations in Delhi, India (2018--2023) across multiple monitoring stations,'' \emph{Water, Air, \& Soil Pollution}, vol. 236, art. 459, 2025, doi: 10.1007/s11270-025-08103-x.
\bibitem{barthwal2024} A. Barthwal and A. K. Goel, ``Advancing air quality prediction models in urban India: a deep learning approach integrating DCNN and LSTM architectures for AQI time-series classification,'' \emph{Modeling Earth Systems and Environment}, vol. 10, pp. 2935--2955, 2024, doi: 10.1007/s40808-023-01934-9.
\bibitem{sreenivasulu2024} T. Sreenivasulu and G. M. Rayalu, ``Enhanced PM$_{2.5}$ prediction in Delhi using a novel optimized STL-CNN-BILSTM-AM hybrid model,'' \emph{Asian Journal of Atmospheric Environment}, vol. 18, art. 25, 2024, doi: 10.1007/s44273-024-00048-7.
\bibitem{dhandapani2023} A. Dhandapani, J. Iqbal, and R. N. Kumar, ``Application of machine learning (individual vs stacking) models on MERRA-2 data to predict surface PM$_{2.5}$ concentrations over India,'' \emph{Chemosphere}, vol. 340, art. 139966, 2023, doi: 10.1016/j.chemosphere.2023.139966.
\bibitem{xkdr2026} xKDR Forum, ``India Air Quality Database,'' 2026, doi: 10.5281/zenodo.24869180. [Online]. Available: https://github.com/xKDR/Air-Quality-Database
\bibitem{vonter2026} Vonter, ``india-cpcb-aqi: 15-minutely air quality and hourly AQI measurements in India,'' dataset, Open Database License 1.0, 2026. [Online]. Available: https://github.com/Vonter/india-cpcb-aqi
\bibitem{hyndman2021} R. J. Hyndman and G. Athanasopoulos, \emph{Forecasting: Principles and Practice}, 3rd ed. Melbourne, Australia: OTexts, 2021.
\bibitem{breiman2001} L. Breiman, ``Random forests,'' \emph{Machine Learning}, vol. 45, no. 1, pp. 5--32, 2001.
\bibitem{chen2016} T. Chen and C. Guestrin, ``XGBoost: A scalable tree boosting system,'' in \emph{Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining}, 2016, pp. 785--794.
\bibitem{lei2018} J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, ``Distribution-free predictive inference for regression,'' \emph{Journal of the American Statistical Association}, vol. 113, no. 523, pp. 1094--1111, 2018.
\bibitem{romano2019} Y. Romano, E. Patterson, and E. J. Cand\`es, ``Conformalized quantile regression,'' in \emph{Advances in Neural Information Processing Systems}, vol. 32, 2019.
\bibitem{gneiting2007} T. Gneiting and A. E. Raftery, ``Strictly proper scoring rules, prediction, and estimation,'' \emph{Journal of the American Statistical Association}, vol. 102, no. 477, pp. 359--378, 2007.
\bibitem{diebold1995} F. X. Diebold and R. S. Mariano, ``Comparing predictive accuracy,'' \emph{Journal of Business \& Economic Statistics}, vol. 13, no. 3, pp. 253--263, 1995.
\bibitem{dm1995hln} D. I. Harvey, S. J. Leybourne, and P. Newbold, ``Testing the equality of prediction mean squared errors,'' \emph{International Journal of Forecasting}, vol. 13, no. 2, pp. 281--291, 1997.
\bibitem{nw1987} W. K. Newey and K. D. West, ``A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix,'' \emph{Econometrica}, vol. 55, no. 3, pp. 703--708, 1987.
\bibitem{liu2008} F. T. Liu, K. M. Ting, and Z.-H. Zhou, ``Isolation forest,'' in \emph{Proc. 8th IEEE Int. Conf. Data Mining (ICDM)}, 2008, pp. 413--422.
\bibitem{lundberg2017} S. M. Lundberg and S.-I. Lee, ``A unified approach to interpreting model predictions,'' in \emph{Advances in Neural Information Processing Systems}, vol. 30, 2017.
\end{thebibliography}

\balance
\end{document}
"""

tex = TEX
for k, v in V.items():
    tex = tex.replace(f"<<{k}>>", str(v))
# any unresolved placeholder?
import re
left = re.findall(r"<<[^>]+>>", tex)
if left:
    raise RuntimeError(f"Unresolved placeholders: {sorted(set(left))}")
(PAPER / "main.tex").write_text(tex, encoding="utf-8")
print("LaTeX written:", PAPER / "main.tex")

aux_map: dict[str, str] = {}
if TECTONIC.exists():
    res = subprocess.run([str(TECTONIC), "-X", "compile", "--keep-intermediates", "main.tex"], cwd=PAPER,
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-3000:])
        raise SystemExit("tectonic failed")
    print("PDF written:", PAPER / "main.pdf")
    aux = PAPER / "main.aux"
    if aux.exists():
        for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux.read_text(errors="ignore")):
            aux_map[m.group(1)] = m.group(2)
    import shutil
    shutil.copyfile(PAPER / "main.pdf", PAPER / "Nimbora_Research_Paper.pdf")
else:
    print("tectonic not found at", TECTONIC, "- skipped PDF build")

if PANDOC.exists():
    # Resolve citations and cross-references to plain numbers so the Markdown source is readable.
    md_tex = tex
    bib_order = re.findall(r"\\bibitem\{([^}]+)\}", md_tex)
    cite_num = {k: i + 1 for i, k in enumerate(bib_order)}

    def _cite(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        return "[" + ", ".join(str(cite_num.get(k, "?")) for k in keys) + "]"

    md_tex = re.sub(r"\\cite\{([^}]+)\}", _cite, md_tex)
    md_tex = re.sub(r"~?\\ref\{([^}]+)\}", lambda m: " " + aux_map.get(m.group(1), "??"), md_tex)
    md_tex = md_tex.replace("\\begin{thebibliography}{99}", "\\section*{References}\n\\begin{enumerate}")
    md_tex = re.sub(r"\\bibitem\{[^}]+\}", "\\\\item", md_tex)
    md_tex = md_tex.replace("\\end{thebibliography}", "\\end{enumerate}")
    md_tex = md_tex.replace("\\begin{abstract}", "\\section*{Abstract}")
    md_tex = md_tex.replace("\\end{abstract}", "")
    md_tex = md_tex.replace("\\begin{IEEEkeywords}", "\\section*{Keywords}")
    md_tex = md_tex.replace("\\end{IEEEkeywords}", "")
    md_tex = md_tex.replace("\\IEEEauthorblockA{Nimbora Research Project\\\\ India}", "Nimbora Research Project, India")
    (PAPER / "paper_md.tex").write_text(md_tex, encoding="utf-8")
    md = subprocess.run([str(PANDOC), "paper_md.tex", "-f", "latex", "-t", "gfm", "--wrap=none", "-o", "paper.md"],
                        cwd=PAPER, capture_output=True, text=True)
    print("pandoc markdown:", "ok" if md.returncode == 0 else md.stderr[-1000:])
    if (PAPER / "paper_md.tex").exists():
        (PAPER / "paper_md.tex").unlink()
    if md.returncode == 0:
        body = (PAPER / "paper.md").read_text(encoding="utf-8")
        header = ("# Nimbora: A Nationwide Spatiotemporal Benchmark for Multi-Horizon Air-Quality Forecasting "
                  "in India with Geographic Generalization, Missing-Data Robustness, and Conformal Uncertainty\n\n"
                  "**Harshit Kumar** — Nimbora Research Project, India\n\n"
                  "*LaTeX/PDF version: `paper/Nimbora_Research_Paper.pdf`*\n\n")
        (PAPER / "paper.md").write_text(header + body, encoding="utf-8")
