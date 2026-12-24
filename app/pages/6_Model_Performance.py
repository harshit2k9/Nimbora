"""Nimbora - Model Performance page."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
# Standalone deploy bundle keeps the nimbora package at the project root.
if str(APP_DIR.parent) not in sys.path:
    sys.path.append(str(APP_DIR.parent))

from components import data as D  # noqa: E402
from components.ui import render_topbar  # noqa: E402

st.set_page_config(page_title="Model Performance | Nimbora", layout="wide", initial_sidebar_state="collapsed")
render_topbar("performance")
st.title("🎯 Model Performance")
st.caption("All metrics are computed on held-out chronological test data (2026) unless stated otherwise. "
           "Predictions come from saved model artefacts produced by the training pipeline.")

tm = D.metrics_csv("temporal_metrics")
if tm.empty:
    st.warning("Evaluation metrics are not available yet. Run the training pipeline.")
    st.stop()

test = tm[tm["split"] == "test"].copy()
models_pretty = {"persistence": "Persistence (baseline)", "seasonal_naive": "Seasonal naive 24 h (baseline)",
                 "climatology": "Climatology by station-month-hour (baseline)", "linear_regression": "Linear Regression",
                 "random_forest": "Random Forest", "xgboost": "XGBoost (Nimbora)"}
test["model_name"] = test["model"].map(models_pretty).fillna(test["model"])
val = tm[tm["split"] == "val"].copy()
val["model_name"] = val["model"].map(models_pretty).fillna(val["model"])

summary = D.metrics_json("training_summary")
meta = D.metrics_json("training_meta") if D.metrics_json("training_meta") else {}

# ---- top line ------------------------------------------------------------------------
h6 = test[(test["horizon"] == 6) & (test["model"] == "xgboost")]
p6 = test[(test["horizon"] == 6) & (test["model"] == "persistence")]
if len(h6) and len(p6):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test MAE, +6 h (XGBoost)", f"{h6['mae'].iloc[0]:.2f} AQI pts")
    c2.metric("Persistence MAE, +6 h", f"{p6['mae'].iloc[0]:.2f}")
    c3.metric("MAE reduction vs persistence", f"{(1 - h6['mae'].iloc[0] / p6['mae'].iloc[0]) * 100:.1f}%")
    c4.metric("Test rows, +6 h", f"{int(h6['n'].iloc[0]):,}")

# ---- main comparison -------------------------------------------------------------------
st.subheader("1. Model comparison by forecast horizon (test 2026)")
g1, g2 = st.columns([1.35, 1])
with g1:
    fig = px.line(test, x="horizon", y="mae", color="model_name", markers=True,
                  labels={"horizon": "Forecast horizon (hours)", "mae": "Test MAE (AQI points)", "model_name": "Model"},
                  title="Test MAE by horizon (lower is better)")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.3))
    st.plotly_chart(fig, width="stretch")
with g2:
    piv = test.pivot_table(index="model_name", columns="horizon", values="mae").round(2)
    piv.columns = [f"+{c} h" for c in piv.columns]
    st.dataframe(piv.sort_values(piv.columns[0]), width="stretch", height=280)
    st.caption("MAE in AQI points. Same test rows per horizon (target observed).")

with st.expander("Full metric table (MAE, RMSE, R², MAPE) - validation 2025 and test 2026"):
    cols_show = ["split", "horizon", "model_name", "n", "mae", "rmse", "r2", "mape"]
    st.dataframe(tm.assign(model_name=tm["model"].map(models_pretty).fillna(tm["model"]))[cols_show].sort_values(["split", "horizon", "mae"]),
                 hide_index=True, width="stretch")
    st.caption("MAPE is reported only when every true value is strictly positive. R² is a supplementary measure and can be low when "
               "AQI variance is dominated by station differences already explained by persistence.")

# ---- intervals & statistical tests -----------------------------------------------------
st.subheader("2. Error band and statistical comparison")
im = D.metrics_csv("interval_metrics")
if not im.empty:
    im = im[im["method"] == "error_range"].copy()
    im["method"] = "90% error range"
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**90% error range quality (test 2026)**")
        st.dataframe(im[["horizon", "method", "n", "coverage", "mean_width", "winkler"]].sort_values(["horizon", "method"]),
                     hide_index=True, width="stretch")
        figi = px.bar(im, x="horizon", y="coverage", color="method", barmode="group", range_y=[0, 1],
                      labels={"horizon": "Horizon (hours)", "coverage": "Empirical coverage"}, title="Error-band coverage (target 0.90)")
        figi.add_hline(y=0.90, line_dash="dash", line_color="black")
        figi.update_layout(height=300, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(figi, width="stretch")
        st.caption("The 90% error range is the prediction plus/minus the 90th percentile of absolute errors on the "
                   "2025 validation year. Coverage close to 0.90 is desired; a narrower range is better when coverage is met.")
    with c2:
        dm = D.metrics_csv("dm_tests")
        if not dm.empty:
            st.markdown("**Diebold-Mariano tests vs XGBoost (absolute-error loss)**")
            dm_abs = dm[(dm["model_a"] == "xgboost") & (dm["loss"] == "absolute")][["horizon", "model_b", "dm_stat", "p_value", "n"]].copy()
            dm_abs["better_model"] = np.where(dm_abs["dm_stat"] < 0, "XGBoost", dm_abs["model_b"])
            dm_abs["significant_5pct"] = dm_abs["p_value"] < 0.05
            st.dataframe(dm_abs.round(4), hide_index=True, width="stretch")
            st.caption("Negative statistic = XGBoost has lower loss than the compared model. Small p-values indicate the difference is "
                       "unlikely under identical expected loss; large n makes small differences significant, so effect size (MAE gap) matters.")

# ---- per-station error -----------------------------------------------------------------
st.subheader("3. Error by station and horizon (XGBoost, test 2026)")
sel_h = st.selectbox("Horizon for per-station view", [1, 3, 6, 12, 24], index=2)
ps = D.per_station(sel_h)
if not ps.empty:
    stn = D.stations()
    ps = ps.merge(stn[["Station ID", "Station Name", "City", "State", "latitude", "longitude"]].rename(columns={"Station ID": "station_id"}),
                  on="station_id", how="left")
    e1, e2 = st.columns([1.25, 1])
    with e1:
        fmap = px.scatter_map(ps.dropna(subset=["latitude", "longitude"]), lat="latitude", lon="longitude", color="mae",
                              hover_name="Station Name", hover_data={"City": True, "State": True, "mae": ":.2f", "bias": ":.2f", "n": True},
                              color_continuous_scale="Viridis_r", zoom=3.3, height=430, center={"lat": 22.5, "lon": 79.5},
                              map_style="carto-positron", title=f"Station MAE at +{sel_h} h")
        fmap.update_layout(margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fmap, width="stretch")
    with e2:
        worst = ps.sort_values("mae", ascending=False).head(10)[["Station Name", "City", "mae", "rmse", "bias", "n"]]
        best = ps.sort_values("mae").head(10)[["Station Name", "City", "mae", "rmse", "bias", "n"]]
        st.markdown("**Highest error stations**")
        st.dataframe(worst.round(2), hide_index=True, width="stretch", height=180)
        st.markdown("**Lowest error stations**")
        st.dataframe(best.round(2), hide_index=True, width="stretch", height=180)
    st.caption("MAE by station uses the same chronological test year. Stations with few test rows have noisier estimates.")

# ---- residual diagnostics ---------------------------------------------------------------
st.subheader("4. Actual vs predicted and residual diagnostics")
tp6 = D.test_predictions(6)
if not tp6.empty:
    s = tp6.sample(min(6000, len(tp6)), random_state=42)
    r1, r2, r3 = st.columns(3)
    with r1:
        fa = px.scatter(s, x="y", y="pred", opacity=0.25, labels={"y": "Observed AQI (test)", "pred": "Predicted AQI (+6 h)"},
                        title="Actual vs predicted (+6 h)")
        lim = [0, max(float(s["y"].max()), float(s["pred"].max()))]
        fa.add_shape(type="line", x0=lim[0], y0=lim[0], x1=lim[1], y1=lim[1], line=dict(dash="dash", color="black"))
        fa.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fa, width="stretch")
    with r2:
        s["residual"] = s["pred"] - s["y"]
        fr = px.histogram(s, x="residual", nbins=60, title="Residual distribution (predicted - observed)",
                          labels={"residual": "Residual (AQI points)"})
        fr.add_vline(x=0, line_dash="dash", line_color="black")
        fr.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10), yaxis_title="Count")
        st.plotly_chart(fr, width="stretch")
    with r3:
        fp = px.scatter(s, x="pred", y="residual", opacity=0.25, title="Residual vs predicted",
                        labels={"pred": "Predicted AQI", "residual": "Residual"})
        fp.add_hline(y=0, line_dash="dash", line_color="black")
        fp.update_layout(height=330, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fp, width="stretch")
    st.caption("Residual = predicted minus observed. A negative residual means the model under-predicted AQI. "
               "Residual spread grows with AQI level, so absolute errors matter most during high-pollution periods.")

# ---- stratified error analysis ------------------------------------------------------------
ea = D.metrics_csv("episode_analysis")
if not ea.empty:
    st.subheader("5. Error analysis during high-pollution and rapid-change periods")
    g = st.selectbox("Grouping", ["target_category", "rapid_rise", "input_staleness", "season"], index=0)
    sel_h2 = st.selectbox("Horizon for error analysis", [1, 6, 24], index=1)
    sub = ea[(ea["group"] == g) & (ea["horizon"] == sel_h2)]
    st.dataframe(sub[["stratum", "n", "mae_model", "rmse_model", "mae_persistence", "bias"]].round(2), hide_index=True, width="stretch")
    st.caption("Strata: target AQI category, rapid rise (observed target >= origin level + 50), input staleness (hours since last observed AQI), "
               "and season. Bias = mean(predicted - observed).")

# ---- feature importance -------------------------------------------------------------------
st.subheader("6. Feature importance (built into XGBoost)")
try:
    from nimbora.models.predict import xgb_feature_importance
    sel_imp = st.selectbox("Horizon for feature importance", [1, 3, 6, 12, 24], index=2)
    fi = xgb_feature_importance(D.forecaster("aqi"), sel_imp).to_pandas()
    fi["gain share %"] = (fi["share"] * 100).round(1)
    top = fi.head(15).iloc[::-1]
    fs = px.bar(top, x="gain share %", y="label", orientation="h",
                title=f"XGBoost gain importance (+{sel_imp} h model)",
                labels={"gain share %": "Share of total split gain (%)", "label": ""})
    fs.update_layout(height=430, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fs, width="stretch")
    st.caption("Gain importance is a standard output of XGBoost: it sums how much each input improves the trees. "
               "It shows how the model uses inputs overall, not physical causation. No external explanation library is used.")
except Exception as exc:  # noqa: BLE001
    st.info(f"Feature importance is not available: {exc}")

# ---- generalization, ablation, robustness ---------------------------------------------------
st.subheader("7. Generalization, ablations and missing-data robustness")
tabs = st.tabs(["Unseen stations & cities", "Feature ablation", "Missing-data robustness", "PM2.5 target", "Anomaly detector"])
with tabs[0]:
    geo = D.metrics_csv("geographic_metrics")
    if not geo.empty:
        gp = geo.pivot_table(index=["setting", "horizon"], columns="model", values="mae").round(2).reset_index()
        st.dataframe(gp, hide_index=True, width="stretch")
        figg = px.line(geo[geo["model"].isin(["xgboost", "persistence", "climatology"])], x="horizon", y="mae", color="model",
                       facet_col="setting", markers=True, labels={"horizon": "Horizon (h)", "mae": "Test MAE (2026)", "model": "Model"},
                       title="Geographic generalization: 2026 test MAE on unseen stations / unseen cities")
        figg.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figg, width="stretch")
        gi = D.metrics_csv("geographic_interval_metrics")
        if not gi.empty:
            st.markdown("**90% error-range quality on held-out stations/cities**")
            st.dataframe(gi.round(3), hide_index=True, width="stretch")
        st.caption("Unseen-station and unseen-city holdouts: models are trained on 2023-2024 (80% of stations or 80% of cities), "
                   "validated on 2025, and tested on 2026 data from stations/cities never seen in training.")
    else:
        st.info("Geographic evaluation results are not available yet.")
with tabs[1]:
    ab = D.metrics_csv("ablation_metrics")
    if not ab.empty:
        st.dataframe(ab.round(2), hide_index=True, width="stretch")
        figa = px.bar(ab, x="variant", y="test_mae", color=ab["horizon"].astype(str), barmode="group",
                      labels={"test_mae": "Test MAE (AQI)", "variant": "Feature set", "color": "Horizon"},
                      title="Ablation study: test MAE by feature set")
        figa.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figa, width="stretch")
    else:
        st.info("Ablation results are not available yet.")
with tabs[2]:
    rb = D.metrics_csv("robustness_metrics")
    if not rb.empty:
        st.dataframe(rb.round(2), hide_index=True, width="stretch")
        figr = px.line(rb, x="masking_rate", y=["mae_xgb", "mae_persistence"], markers=True,
                       labels={"masking_rate": "Share of origin AQI history masked", "value": "Test MAE (AQI)", "variable": "Model"},
                       title="Robustness to missing origin history (2026 test, 45 stations)")
        figr.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figr, width="stretch")
        st.caption("Observed AQI values before the forecast origin are randomly masked. Targets stay unchanged. "
                   "This simulates gaps in station history at forecast time.")
    else:
        st.info("Robustness results are not available yet.")
with tabs[3]:
    pm = D.metrics_csv("pm25_metrics")
    if not pm.empty:
        st.dataframe(pm.round(2), hide_index=True, width="stretch")
        pmi = D.metrics_csv("pm25_interval_metrics")
        if not pmi.empty:
            st.dataframe(pmi.round(3), hide_index=True, width="stretch")
        st.caption("PM2.5 concentration forecasts (ug/m3) use XGBoost with a 90% error range from 2025 validation errors. "
                   "Evaluation on chronological 2026 test data.")
    else:
        st.info("PM2.5 results are not available yet.")
with tabs[4]:
    an = D.metrics_json("anomaly_eval")
    if an:
        h = an["heuristic_reference_eval_2026"]
        st.markdown(f"**{an.get('model', 'Gaussian anomaly detection')}** (flag rate {an['contamination']:.0%}, covariance ridge "
                    f"{an.get('covariance_regularization', 0.05)}, trained on {an['n_train_samples']:,} rows "
                    f"from {an['train_period'][0]} to {an['train_period'][1]})")
        st.markdown(f"Heuristic reference evaluation on 2026: precision **{h['precision']:.3f}**, recall **{h['recall']:.3f}**, F1 **{h['f1']:.3f}** "
                    f"({h['evaluated_rows']:,} scored hours).")
        st.caption(an.get("algorithm", "") + ". " + h["note"] + " Reference rule: " + h["rule"])
        st.markdown(f"Sustained episode rule: at least {an['episode_rule']['min_hours']} consecutive hours with AQI >= {int(an['episode_rule']['aqi_threshold'])}. "
                    f"Episodes detected: {an['episode_rule']['n_episodes']:,}.")
    else:
        st.info("Anomaly evaluation is not available yet.")

# ---- model card metadata --------------------------------------------------------------------
st.divider()
st.subheader("8. Model card summary and caveats")
hs = D.metrics_csv("hyperparameter_search")
if summary:
    m1, m2, m3 = st.columns(3)
    m1.markdown(f"**Data period:** {summary['splits']['train_start']} to {summary['splits']['test_end']} (IST)")
    m2.markdown(f"**Chronological split:** train 2023-2024, validation 2025, test 2026")
    m3.markdown(f"**Features:** {len(summary['features'])} in {len(summary['feature_groups'])} groups "
                f"({', '.join(summary['feature_groups'].keys())})")
if not hs.empty:
    st.markdown("**Hyperparameter selection (horizon 6, validation 2025 MAE)**")
    st.dataframe(hs, hide_index=True, width="stretch")
meta_file = D.resolve(D.CFG["paths"]["models_dir"]) / "forecasting" / "aqi" / "exp_temporal" / "metadata.json"
if meta_file.exists():
    import json
    mj = json.loads(meta_file.read_text())
    rows = []
    for h_str, info in mj["horizons"].items():
        rows.append({"horizon": int(h_str), "xgb_best_iteration": info.get("best_iteration"),
                     "error_band_q_90": round(info.get("error_q90", float("nan")), 2),
                     "n_train_rows": info.get("n_train_rows"), "n_test_rows": info.get("n_test_rows"),
                     "trained_utc": info.get("trained_utc")})
    st.markdown("**Saved model artefacts (temporal experiment, AQI)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.markdown("""
**Known limitations**
- Station-level evaluation; it does not establish street-level or personal exposure.
- The model is trained on 2023-2024 and validated on 2025; the 2026 test year is a single year and contains unseen weather episodes.
- Missing pollutant/weather inputs are handled by the model's native missing-value handling and causal forward-fill; very long gaps degrade accuracy and are visible through data-age features.
- Geographic holdouts test transfer to unseen stations/cities, but all stations still belong to the same national monitoring network and CPCB methodology.
- Anomaly labels are not ground truth; the detector is evaluated against a rule-based heuristic reference.
- Forecasts are statistical associations; they do not attribute pollution to specific sources.
""")
