// Explainable AI + Model Performance - real XGBoost gain importance, evaluation metrics, diagnostics.
import * as C from "../core.js";
import { api } from "../api.js";
import { createChart, lineDataset, registerPlugins } from "../charts.js";
import { createMap } from "../map.js";

const state = { target: "aqi", horizon: 6, psHorizon: 6, eaGroup: "target_category", eaHorizon: 6 };

export async function render(root, ctx) {
  root.innerHTML = `<div id="exBody">${C.loadingHtml("Loading explainability data and evaluation metrics…")}</div>`;
  const body = root.querySelector("#exBody");
  let mapRef = null;

  try {
    const [explain, metrics] = await Promise.all([api.explain(), api.metrics()]);
    const station = ctx.activeStation();
    const explainPage = () => {
      if (mapRef) { mapRef.remove(); mapRef = null; }
      const imp = explain.targets[state.target]?.[String(state.horizon)] || [];
      const info = explain.model_info[state.target]?.horizons?.[String(state.horizon)] || {};
      const top15 = imp.slice(0, 15);
      const topFeatures = imp.slice(0, 6).map(f => f.feature);
      const labelByFeature = Object.fromEntries(imp.map(f => [f.feature, f.label]));
      const horizonShare = (feature) => C.HORIZONS.map(h => {
        const row = (explain.targets[state.target]?.[String(h)] || []).find(r => r.feature === feature);
        return row ? Number((row.share * 100).toFixed(2)) : null;
      });
      const vm = info.val_metrics || {};
      const targetLabel = C.POLLUTANT_META[state.target].label;
      const fc = state.target === "aqi" ? ctx.latest[station.id] : ctx.latest[station.id];

      const tm = metrics.temporal_metrics || [];
      const test = tm.filter(r => r.split === "test");
      const models = ["persistence", "seasonal_naive", "climatology", "linear_regression", "random_forest", "xgboost"];
      const pretty = { persistence: "Persistence", seasonal_naive: "Seasonal naive 24 h", climatology: "Climatology", linear_regression: "Linear Regression", random_forest: "Random Forest", xgboost: "XGBoost (Nimbora)" };
      const colors = { persistence: "#94a3b8", seasonal_naive: "#cbd5e1", climatology: "#a78bfa", linear_regression: "#38bdf8", random_forest: "#34d399", xgboost: "#f59e0b" };
      const h6x = test.find(r => r.horizon === 6 && r.model === "xgboost");
      const h6p = test.find(r => r.horizon === 6 && r.model === "persistence");
      const im = (metrics.interval_metrics || []).filter(r => r.method === "error_range");
      const dm = (metrics.dm_tests || []).filter(r => r.model_a === "xgboost" && r.loss === "absolute");
      const ps = (metrics.per_station?.[String(state.psHorizon)] || []).map(r => ({ ...r, st: ctx.station(r.station_id) })).filter(r => r.st && r.st.lat !== null);
      const psSorted = [...ps].sort((a, b) => b.mae - a.mae);
      const res = metrics.residuals_h6 || [];
      const ea = (metrics.episode_analysis || []).filter(r => r.group === state.eaGroup && r.horizon === state.eaHorizon);
      const geo = metrics.geographic_metrics || [];
      const gi = metrics.geographic_interval_metrics || [];
      const ab = metrics.ablation_metrics || [];
      const rb = metrics.robustness_metrics || [];
      const pm = metrics.pm25_metrics || [];
      const pmi = metrics.pm25_interval_metrics || [];
      const an = metrics.anomaly_eval || {};
      const hre = an.heuristic_reference_eval_2026 || null;
      const summary = metrics.training_summary || {};
      const hs = metrics.hyperparameter_search || [];

      body.innerHTML = `
        <div class="page-head">
          <div>
            <p class="eyebrow">Nimbora engine · explainability &amp; evaluation</p>
            <h1>Explainable AI</h1>
            <p class="subtitle">Which inputs the saved XGBoost models rely on, how the forecasts were generated, and how accurate they are on held-out 2026 test data. Explanation method: built-in XGBoost gain importance.</p>
          </div>
          <div class="flex"><a class="btn small" href="#/forecast">Forecast a station →</a></div>
        </div>

        <div class="note small" style="margin-bottom:14px">
          <strong>Explanation method:</strong> AtmoSyn reports the real built-in <strong>XGBoost gain importance</strong> of the saved models. Nimbora does not contain a SHAP implementation (the project's models are limited to the Coursera Machine Learning Specialization algorithms), and no fictional SHAP values are generated. Gain importance shows which inputs the model uses most overall; it does not show physical causation or per-prediction contributions.
        </div>

        <section class="section">
          <div class="section-head"><h2>What the models rely on</h2><span class="badge forecast">XGBOOST GAIN IMPORTANCE</span></div>
          <div class="card">
            <div class="controls" style="margin-bottom:10px">
              <div class="field" style="max-width:200px"><label for="exTarget">Target variable</label><select id="exTarget"><option value="aqi"${state.target === "aqi" ? " selected" : ""}>AQI (CPCB)</option><option value="pm25"${state.target === "pm25" ? " selected" : ""}>PM2.5 (µg/m³)</option></select></div>
              <div class="field" style="max-width:200px"><label for="exHorizon">Forecast horizon</label><select id="exHorizon">${C.HORIZONS.map(h => `<option value="${h}"${h === state.horizon ? " selected" : ""}>+${h} hours</option>`).join("")}</select></div>
            </div>
            <div class="grid cols-4" style="margin-bottom:12px">
              <article class="card kpi pad-sm"><span class="k-label">Model</span><span class="k-value" style="font-size:1.05rem">XGBoost · +${state.horizon} h</span><span class="k-sub">Target: ${C.esc(targetLabel)} · temporal experiment</span></article>
              <article class="card kpi pad-sm"><span class="k-label">Best iteration (early stopping)</span><span class="k-value" style="font-size:1.2rem">${C.num(info.best_iteration, 0)}</span><span class="k-sub">${C.num(info.n_train_rows, 0)} training rows</span></article>
              <article class="card kpi pad-sm"><span class="k-label">90% error band (q90)</span><span class="k-value" style="font-size:1.2rem">±${C.num(info.error_q90, 2)}</span><span class="k-sub">${state.target === "aqi" ? "AQI points" : "µg/m³"} · 2025 validation errors</span></article>
              <article class="card kpi pad-sm"><span class="k-label">Validation MAE (+${state.horizon} h)</span><span class="k-value" style="font-size:1.2rem">${C.num(vm.xgboost?.mae, 2)}</span><span class="k-sub">Persistence ${C.num(vm.persistence?.mae, 2)} · Random Forest ${C.num(vm.random_forest?.mae, 2)}</span></article>
            </div>
            <div class="grid cols-2">
              <div>
                <h3>Top 15 inputs · +${state.horizon} h ${C.esc(targetLabel)} model</h3>
                <div class="chart-box tall"><canvas id="exImpChart" aria-label="Top feature importance bar chart"></canvas></div>
                <p class="small muted" style="margin:8px 0 0">Share of total split gain used by the +${state.horizon} h ${C.esc(targetLabel)} model (${imp.length} features). Sum of shares = 100%.</p>
              </div>
              <div>
                <h3>How forecast horizons differ · top 6 inputs</h3>
                <div class="chart-box tall"><canvas id="exHorizonChart" aria-label="Feature share by forecast horizon chart"></canvas></div>
                <p class="small muted" style="margin:8px 0 0">Gain share (%) of the same six inputs across the +1, +3, +6, +12 and +24 h models. Horizon models weight recent lags, rolling statistics and weather differently.</p>
              </div>
            </div>
            <details class="accordion" style="margin-top:10px"><summary>Full feature importance table (all ${imp.length} features)</summary>
              ${C.tableHtml(["Rank", "Feature", "Description", "Gain", "Share %"], imp.map((f, i) => [i + 1, `<code>${C.esc(f.feature)}</code>`, C.esc(f.label), C.num(f.gain, 1), C.num((f.share || 0) * 100, 2)]), { numeric: [0, 3, 4], maxHeight: 360 })}
            </details>
          </div>
        </section>

        <section class="section">
          <div class="card">
            <div class="card-title"><h3>How a forecast is generated</h3><span class="badge live">XGBOOST · LIVE INFERENCE</span></div>
            <div class="grid cols-3">
              <div>
                <h4>1 · Inputs at the origin</h4>
                <p class="small muted">The current IST hour at ${C.esc(station.name.split(" - ")[0])}: the Worker fetches the past 5 days of live Open-Meteo hourly data and builds 62 causal features — AQI lags, differences and rolling statistics (from CAMS pollutants converted to CPCB AQI); PM2.5, PM10, NO₂, SO₂, CO, O₃ and NH₃ levels and rolling means; station weather (temperature, humidity, wind, rainfall); calendar cycles; station coordinates. The saved XGBoost trees then run at request time.</p>
              </div>
              <div>
                <h4>2 · Which inputs matter</h4>
                <p class="small muted">For this +${state.horizon} h ${C.esc(targetLabel)} model, the largest gain shares come from: ${topFeatures.slice(0, 4).map(f => `<strong>${C.esc(labelByFeature[f] || f)}</strong>`).join(", ")}. The model is a tree ensemble trained on 2023–2024, early-stopped on 2025 validation data, and tested on chronological 2026 data.</p>
              </div>
              <div>
                <h4>3 · Prediction with uncertainty</h4>
                <p class="small muted">Each horizon has its own model. The predicted value is the ensemble output; the 90% error range is the prediction ± the 90th percentile of absolute errors on the 2025 validation year. For ${C.esc(station.name.split(" - ")[0])}, the live forecast gives +${state.horizon} h ${C.esc(targetLabel)}: <span id="exStationFc" class="muted">loading…</span>.</p>
              </div>
            </div>
            <p class="tiny muted" style="margin:8px 0 0">An input with high gain share is used frequently to split trees. This does not establish physical causation. For per-prediction attribution, no SHAP values are computed by this project.</p>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Model performance · AQI forecasting (test 2026)</h2><span class="subtitle">All metrics are computed on held-out chronological 2026 test data from the saved model artefacts.</span></div>
          <div class="grid cols-4" style="margin-bottom:12px">
            <article class="card kpi"><span class="k-label">Test MAE, +6 h (XGBoost)</span><span class="k-value">${C.num(h6x?.mae, 2)}</span><span class="k-sub">AQI points · n = ${C.num(h6x?.n, 0)}</span></article>
            <article class="card kpi"><span class="k-label">Persistence MAE, +6 h</span><span class="k-value">${C.num(h6p?.mae, 2)}</span><span class="k-sub">Baseline: last observed value</span></article>
            <article class="card kpi good"><span class="k-label">MAE reduction vs persistence</span><span class="k-value">${h6x && h6p ? ((1 - h6x.mae / h6p.mae) * 100).toFixed(1) + "%" : "–"}</span><span class="k-sub">At +6 hours</span></article>
            <article class="card kpi"><span class="k-label">Test RMSE, +6 h (XGBoost)</span><span class="k-value">${C.num(h6x?.rmse, 2)}</span><span class="k-sub">R² ${C.num(h6x?.r2, 4)}</span></article>
          </div>
          <div class="grid sidebar">
            <div class="card">
              <div class="card-title"><h3>Test MAE by forecast horizon</h3><span class="badge observed">TEST 2026</span></div>
              <div class="chart-box"><canvas id="exMaeChart" aria-label="Test MAE by horizon line chart"></canvas></div>
              <p class="small muted" style="margin:8px 0 0">Lower is better. Same test rows per horizon. XGBoost is compared with persistence, seasonal-naive, climatology, Linear Regression and Random Forest.</p>
            </div>
            <div class="card">
              <div class="card-title"><h3>Metric table by model and horizon</h3></div>
              <div class="table-scroll" style="max-height:320px">
                ${C.tableHtml(["Model", "Horizon", "MAE", "RMSE", "R²"], test.slice().sort((a, b) => a.horizon - b.horizon || a.mae - b.mae).map(r => [
                  C.esc(pretty[r.model] || r.model), `+${r.horizon} h`, C.num(r.mae, 2), C.num(r.rmse, 2), C.num(r.r2, 4),
                ]), { numeric: [1, 2, 3, 4] })}
              </div>
            </div>
          </div>
          <details class="accordion" style="margin-top:10px"><summary>Full metric table (MAE, RMSE, R², MAPE) · validation 2025 and test 2026</summary>
            ${C.tableHtml(["Split", "Horizon", "Model", "n", "MAE", "RMSE", "R²", "MAPE"], tm.slice().sort((a, b) => a.split.localeCompare(b.split) || a.horizon - b.horizon || a.mae - b.mae).map(r => [
              C.esc(r.split), `+${r.horizon} h`, C.esc(pretty[r.model] || r.model), C.num(r.n, 0), C.num(r.mae, 4), C.num(r.rmse, 4), C.num(r.r2, 4), C.num(r.mape, 3),
            ]), { numeric: [1, 3, 4, 5, 6, 7], maxHeight: 360 })}
            <p class="tiny muted" style="margin:6px 0 0">MAPE is reported only when every true value is strictly positive. R² is supplementary and can be low when AQI variance is dominated by station differences already explained by persistence.</p>
          </details>

          <div class="grid cols-2" style="margin-top:12px">
            <div class="card">
              <div class="card-title"><h3>90% error range quality (test 2026)</h3></div>
              ${C.tableHtml(["Horizon", "n", "Coverage", "Mean width", "Winkler"], im.map(r => [`+${r.horizon} h`, C.num(r.n, 0), C.num(r.coverage, 3), C.num(r.mean_width, 2), C.num(r.winkler, 2)]), { numeric: [0, 1, 2, 3, 4] })}
              <div class="chart-box short" style="margin-top:8px"><canvas id="exCoverageChart" aria-label="Error band coverage bar chart"></canvas></div>
              <p class="tiny muted" style="margin:6px 0 0">Target coverage is 0.90. The 90% error range is prediction ± the 90th percentile of absolute errors on the 2025 validation year. Coverage near 0.90 is desired; a narrower range is better when coverage is met.</p>
            </div>
            <div class="card">
              <div class="card-title"><h3>Diebold–Mariano tests vs XGBoost (absolute-error loss)</h3></div>
              ${C.tableHtml(["Horizon", "Compared model", "DM statistic", "p-value", "Better model", "Significant 5%"], dm.slice().sort((a, b) => a.horizon - b.horizon).map(r => [
                `+${r.horizon} h`, C.esc(pretty[r.model_b] || r.model_b), C.num(r.dm_stat, 3), Number(r.p_value) < 0.0001 ? "< 0.0001" : C.num(r.p_value, 4),
                r.dm_stat < 0 ? "XGBoost" : C.esc(pretty[r.model_b] || r.model_b), r.p_value < 0.05 ? "Yes" : "No",
              ]), { numeric: [0, 2, 3], maxHeight: 300 })}
              <p class="tiny muted" style="margin:6px 0 0">Negative statistic = XGBoost has lower loss. Large n makes small differences significant; effect size (MAE gap) matters too.</p>
            </div>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Error by station and horizon (XGBoost, test 2026)</h2></div>
          <div class="card">
            <div class="controls" style="margin-bottom:10px"><div class="field" style="max-width:220px"><label for="exPsHorizon">Horizon for per-station view</label><select id="exPsHorizon">${C.HORIZONS.map(h => `<option value="${h}"${h === state.psHorizon ? " selected" : ""}>+${h} hours</option>`).join("")}</select></div></div>
            <div class="grid sidebar">
              <div><div class="map" id="exPsMap" role="application" aria-label="Station MAE map"></div>
                <p class="tiny muted" style="margin:6px 0 0">Marker colour shows test MAE at +${state.psHorizon} h (darker red = higher error). Stations with few test rows have noisier estimates.</p></div>
              <div class="grid" style="grid-template-columns:1fr;align-content:start">
                <div><h4>Highest error stations</h4>${C.tableHtml(["Station", "City", "MAE", "RMSE", "Bias", "n"], psSorted.slice(0, 8).map(r => [C.esc(r.st.name.split(" - ")[0]), C.esc(r.st.city), C.num(r.mae, 2), C.num(r.rmse, 2), C.num(r.bias, 2), C.num(r.n, 0)]), { numeric: [2, 3, 4, 5] })}</div>
                <div><h4>Lowest error stations</h4>${C.tableHtml(["Station", "City", "MAE", "RMSE", "Bias", "n"], [...psSorted].reverse().slice(0, 8).map(r => [C.esc(r.st.name.split(" - ")[0]), C.esc(r.st.city), C.num(r.mae, 2), C.num(r.rmse, 2), C.num(r.bias, 2), C.num(r.n, 0)]), { numeric: [2, 3, 4, 5] })}</div>
              </div>
            </div>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Actual vs predicted &amp; residual diagnostics (+6 h, sampled test rows)</h2><span class="subtitle">${C.num(res.length, 0)} sampled rows from the 2026 test set</span></div>
          <div class="grid cols-3">
            <div class="card"><div class="card-title"><h3>Actual vs predicted</h3></div><div class="chart-box short"><canvas id="exScatterChart" aria-label="Actual versus predicted scatter plot"></canvas></div></div>
            <div class="card"><div class="card-title"><h3>Residual distribution</h3></div><div class="chart-box short"><canvas id="exResidChart" aria-label="Residual histogram"></canvas></div></div>
            <div class="card"><div class="card-title"><h3>Residual vs predicted</h3></div><div class="chart-box short"><canvas id="exResidPredChart" aria-label="Residual versus predicted scatter plot"></canvas></div></div>
          </div>
          <p class="small muted" style="margin:8px 0 0">Residual = predicted − observed. A negative residual means the model under-predicted AQI. Residual spread grows with AQI level, so absolute errors matter most during high-pollution periods. Dashed line in the first chart is the perfect-prediction line.</p>
        </section>

        <section class="section">
          <div class="card">
            <div class="card-title"><h3>Error analysis during high-pollution and rapid-change periods</h3></div>
            <div class="controls" style="margin-bottom:10px">
              <div class="field" style="max-width:220px"><label for="exEaGroup">Grouping</label><select id="exEaGroup">${[["target_category", "Target AQI category"], ["rapid_rise", "Rapid rise"], ["input_staleness", "Input staleness"], ["season", "Season"]].map(([v, l]) => `<option value="${v}"${v === state.eaGroup ? " selected" : ""}>${l}</option>`).join("")}</select></div>
              <div class="field" style="max-width:190px"><label for="exEaHorizon">Horizon</label><select id="exEaHorizon">${[1, 6, 24].map(h => `<option value="${h}"${h === state.eaHorizon ? " selected" : ""}>+${h} hours</option>`).join("")}</select></div>
            </div>
            ${C.tableHtml(["Stratum", "n", "MAE (XGBoost)", "RMSE (XGBoost)", "MAE (persistence)", "Bias"], ea.map(r => [C.esc(r.stratum), C.num(r.n, 0), C.num(r.mae_model, 2), C.num(r.rmse_model, 2), C.num(r.mae_persistence, 2), C.num(r.bias, 2)]), { numeric: [1, 2, 3, 4, 5] })}
            <p class="tiny muted" style="margin:6px 0 0">Strata: target AQI category, rapid rise (observed target ≥ origin level + 50), input staleness (hours since last observed AQI) and season. Bias = mean(predicted − observed).</p>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Generalization, ablations and missing-data robustness</h2></div>
          <div class="grid cols-2">
            <div class="card">
              <h3>Geographic holdouts: unseen stations &amp; unseen cities</h3>
              <div class="chart-box short"><canvas id="exGeoChart" aria-label="Geographic generalization chart"></canvas></div>
              <details class="accordion"><summary>Full geographic metrics table</summary>
                ${C.tableHtml(["Setting", "Horizon", "Model", "n", "MAE", "RMSE", "R²"], geo.filter(r => r.split === "test").sort((a, b) => a.setting.localeCompare(b.setting) || a.horizon - b.horizon || a.model.localeCompare(b.model)).map(r => [C.esc(r.setting.replace(/_/g, " ")), `+${r.horizon} h`, C.esc(pretty[r.model] || r.model), C.num(r.n, 0), C.num(r.mae, 2), C.num(r.rmse, 2), C.num(r.r2, 4)]), { numeric: [1, 3, 4, 5, 6], maxHeight: 300 })}
              </details>
              <p class="tiny muted" style="margin:6px 0 0">Models are trained on 2023–2024 (80% of stations or cities), validated on 2025 and tested on 2026 data from stations/cities never seen in training.</p>
              <details class="accordion"><summary>90% error-range quality on held-out stations/cities</summary>
                ${C.tableHtml(["Setting", "Horizon", "n", "Coverage", "Mean width", "Winkler"], gi.map(r => [C.esc(r.setting.replace(/_/g, " ")), `+${r.horizon} h`, C.num(r.n, 0), C.num(r.coverage, 3), C.num(r.mean_width, 2), C.num(r.winkler, 2)]), { numeric: [1, 2, 3, 4, 5] })}
              </details>
            </div>
            <div class="card">
              <h3>Feature ablation (test MAE by feature set)</h3>
              <div class="chart-box short"><canvas id="exAblationChart" aria-label="Feature ablation chart"></canvas></div>
              ${C.tableHtml(["Variant", "Features", "Horizon", "Val MAE", "Test MAE", "Test R²"], ab.map(r => [C.esc(r.variant), C.num(r.n_features, 0), `+${r.horizon} h`, C.num(r.val_mae, 2), C.num(r.test_mae, 2), C.num(r.test_r2, 4)]), { numeric: [1, 2, 3, 4, 5] })}
            </div>
          </div>
          <div class="grid cols-2" style="margin-top:12px">
            <div class="card">
              <h3>Missing-data robustness (45 stations, +6 h)</h3>
              <div class="chart-box short"><canvas id="exRobustChart" aria-label="Robustness to masked history chart"></canvas></div>
              ${C.tableHtml(["Masking rate", "n", "MAE XGBoost", "MAE persistence", "R² XGBoost"], rb.filter(r => r.horizon === 6).map(r => [C.pct(r.masking_rate, 0), C.num(r.n, 0), C.num(r.mae_xgb, 2), C.num(r.mae_persistence, 2), C.num(r.r2_xgb, 4)]), { numeric: [0, 1, 2, 3, 4] })}
              <p class="tiny muted" style="margin:6px 0 0">Observed AQI values before the forecast origin are randomly masked; targets stay unchanged. This simulates gaps in station history at forecast time.</p>
            </div>
            <div class="card">
              <h3>PM2.5 forecasting (µg/m³, test 2026)</h3>
              ${C.tableHtml(["Horizon", "Model", "n", "MAE", "RMSE", "R²"], pm.filter(r => r.split === "test").map(r => [`+${r.horizon} h`, C.esc(pretty[r.model] || r.model), C.num(r.n, 0), C.num(r.mae, 2), C.num(r.rmse, 2), C.num(r.r2, 4)]), { numeric: [0, 2, 3, 4, 5], maxHeight: 220 })}
              <details class="accordion"><summary>PM2.5 90% error range quality</summary>
                ${C.tableHtml(["Horizon", "n", "Coverage", "Mean width", "Winkler"], pmi.map(r => [`+${r.horizon} h`, C.num(r.n, 0), C.num(r.coverage, 3), C.num(r.mean_width, 2), C.num(r.winkler, 2)]), { numeric: [0, 1, 2, 3, 4] })}
              </details>
            </div>
          </div>
        </section>

        <section class="section grid cols-2">
          <div class="card">
            <h3>Anomaly detector evaluation</h3>
            <p class="small">${C.esc(an.model || "Gaussian anomaly detection")} · flag rate ${C.pct(an.contamination, 0)} · covariance ridge ${C.num(an.covariance_regularization, 2)} · ${C.num(an.n_train_samples, 0)} training rows (${C.esc((an.train_period || []).join(" to "))}).</p>
            ${hre ? `<p class="small">Heuristic reference evaluation on 2026: precision <strong>${C.num(hre.precision, 3)}</strong>, recall <strong>${C.num(hre.recall, 3)}</strong>, F1 <strong>${C.num(hre.f1, 3)}</strong> (${C.num(hre.evaluated_rows, 0)} scored hours).</p><p class="tiny muted">${C.esc(hre.note || "")} Rule: ${C.esc(hre.rule || "")}</p>` : `<p class="small muted">Heuristic reference evaluation is not present in this metrics file.</p>`}
            <p class="tiny muted">Sustained episode rule: ≥ ${C.num(an.episode_rule?.min_hours, 0)} consecutive hours at AQI ≥ ${C.num(an.episode_rule?.aqi_threshold, 0)}. Episodes detected: ${C.num(an.episode_rule?.n_episodes, 0)}.</p>
          </div>
          <div class="card">
            <h3>Model card summary &amp; hyperparameter selection</h3>
            <p class="small"><strong>Data period:</strong> ${C.esc(summary.splits?.train_start || "2023")} to ${C.esc(summary.splits?.test_end || "2026")} IST · <strong>Split:</strong> train 2023–2024, validation 2025, test 2026 · <strong>Features:</strong> ${C.num((summary.features || []).length, 0)} in ${Object.keys(summary.feature_groups || {}).length} groups (${C.esc(Object.keys(summary.feature_groups || {}).join(", "))}).</p>
            ${hs.length ? C.tableHtml(["Config", "Depth", "LR", "Min child", "Val MAE", "Best iter"], hs.map(r => [C.esc(r.config), C.num(r.max_depth, 0), C.num(r.learning_rate, 2), C.num(r.min_child_weight, 0), C.num(r.val_mae, 4), C.num(r.best_iteration, 0)]), { numeric: [1, 2, 3, 4, 5] }) : ""}
            <p class="tiny muted" style="margin:6px 0 0">Saved artefacts: <code>models/forecasting/aqi/exp_temporal/xgb_h*.json</code> and <code>models/forecasting/pm25/exp_temporal/xgb_h*.json</code>, with metadata (features, best iterations, 2025 q90 error). The AtmoSyn Worker evaluates these saved trees live at request time on live Open-Meteo inputs; the tree export is validated against the original Python Nimbora predictions by <code>tests/node/live_model.test.mjs</code>, and snapshot model validation is recorded in <code>reports/atmosyn_model_validation.json</code>.</p>
          </div>
        </section>

        <details class="accordion section"><summary>Known limitations</summary>
          <ul class="small" style="margin:0;padding-left:18px">
            <li>Station-level evaluation; it does not establish street-level or personal exposure.</li>
            <li>The model is trained on 2023–2024 and validated on 2025; the 2026 test year is a single year and contains unseen weather episodes.</li>
            <li>Missing pollutant/weather inputs are handled by XGBoost native missing-value handling and causal forward-fill; very long gaps degrade accuracy and are visible through data-age features.</li>
            <li>Geographic holdouts test transfer to unseen stations/cities, but all stations belong to the same national CPCB network and methodology.</li>
            <li>Anomaly labels are not ground truth; the detector is evaluated against a rule-based heuristic reference.</li>
            <li>Forecasts are statistical associations; they do not attribute pollution to specific sources. Gain importance is not causation and is not SHAP.</li>
            <li>XGBoost forecasts are evaluated live at request time from Open-Meteo CAMS air-quality and weather inputs (past 5 days). The models were trained on CPCB station observations, so transfer to CAMS inputs is not yet independently validated. Live prediction intervals are withheld until paired CAMS/CPCB calibration is complete; the live CAMS API forecast runs alongside as a separate live prediction.</li>
          </ul>
        </details>`;

      // ---- station forecast line (API) -----------------------------------------
      api.forecast(station.id, state.target).then(f => {
        const slot = body.querySelector("#exStationFc");
        if (!slot) return;
        const v = f.horizons_data?.[String(state.horizon)];
        slot.textContent = `${C.num(v?.[0], 2)} (live-domain interval not calibrated) from live inputs at ${C.fmtDateTime(f.origin)} IST${f.mode === "live" ? " · live inference" : ""}${state.target === "aqi" ? " · " + C.aqiCategory(v?.[0]) : " µg/m³"}`;
        slot.classList.remove("muted");
      }).catch(() => { const slot = body.querySelector("#exStationFc"); if (slot) slot.textContent = "unavailable"; });

      // ---- charts -------------------------------------------------------------
      registerPlugins();
      createChart(body.querySelector("#exImpChart"), {
        type: "bar",
        data: { labels: top15.map(f => f.label), datasets: [{ label: "Gain share (%)", data: top15.map(f => Math.round((f.share || 0) * 1000) / 10), backgroundColor: "rgba(45,212,191,0.65)", borderRadius: 4 }] },
        options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { beginAtZero: true, title: { display: true, text: "Share of total split gain (%)", color: "#64748b", font: { size: 11 } } }, y: { ticks: { font: { size: 10 } } } } },
      });
      createChart(body.querySelector("#exHorizonChart"), {
        type: "bar",
        data: {
          labels: ["+1 h", "+3 h", "+6 h", "+12 h", "+24 h"],
          datasets: topFeatures.map((f, i) => ({
            label: (labelByFeature[f] || f).slice(0, 30), data: horizonShare(f),
            backgroundColor: ["#2dd4bf", "#60a5fa", "#f59e0b", "#a78bfa", "#f472b6", "#34d399"][i % 6], borderRadius: 3,
          })),
        },
        options: { plugins: { legend: { position: "bottom", labels: { font: { size: 9 } } } }, scales: { y: { beginAtZero: true, title: { display: true, text: "Gain share (%)", color: "#64748b", font: { size: 11 } } } } },
      });

      const horizons = C.HORIZONS;
      createChart(body.querySelector("#exMaeChart"), {
        type: "line",
        data: {
          labels: horizons.map(h => `+${h} h`),
          datasets: models.map(m => lineDataset(pretty[m], horizons.map(h => test.find(r => r.horizon === h && r.model === m)?.mae ?? null), colors[m], { tension: 0.25, pointRadius: 3, width: m === "xgboost" ? 3 : 1.8 })),
        },
        options: { plugins: { legend: { position: "bottom" } }, scales: { y: { title: { display: true, text: "Test MAE (AQI points)", color: "#64748b", font: { size: 11 } } } } },
      });
      createChart(body.querySelector("#exCoverageChart"), {
        type: "bar",
        data: {
          labels: im.map(r => `+${r.horizon} h`),
          datasets: [
            { label: "Empirical coverage", data: im.map(r => r.coverage), backgroundColor: "rgba(45,212,191,0.65)", borderRadius: 4 },
            { label: "Target 0.90", data: im.map(() => 0.9), type: "line", borderColor: "#f59e0b", borderDash: [6, 4], borderWidth: 2, pointRadius: 0, fill: false },
          ],
        },
        options: { plugins: { legend: { position: "bottom" } }, scales: { y: { min: 0, max: 1, title: { display: true, text: "Coverage", color: "#64748b", font: { size: 11 } } } } },
      });

      mapRef = createMap(body.querySelector("#exPsMap"), {
        points: ps.map(r => ({ ...r.st, mae: r.mae, rmse: r.rmse, n: r.n })),
        center: [22.5, 79.5], zoom: 5,
        colorFn: p => {
          const maxMae = Math.max(...ps.map(x => x.mae), 1);
          const t = Math.min(1, Number(p.mae) / maxMae);
          return `rgb(${Math.round(254 - t * 110)},${Math.round(215 - t * 170)},${Math.round(170 - t * 140)})`;
        },
        radiusFn: () => 6,
        tooltipFn: p => `${p.name.split(" - ")[0]} · MAE ${C.num(p.mae, 2)} · RMSE ${C.num(p.rmse, 2)} · n ${C.num(p.n, 0)}`,
        onClick: p => { if (p.id !== ctx.state.stationId) ctx.setStation(p.id, { rerender: false }); },
      });

      // residual diagnostics
      const lim = Math.max(...res.map(r => Math.max(r.y, r.pred)), 100) * 1.05;
      createChart(body.querySelector("#exScatterChart"), {
        type: "scatter",
        data: {
          datasets: [
            { label: "Test rows", data: res.map(r => ({ x: r.y, y: r.pred })), backgroundColor: "rgba(96,165,250,0.35)", pointRadius: 2 },
            { label: "Perfect prediction", data: [{ x: 0, y: 0 }, { x: lim, y: lim }], type: "line", borderColor: "#f59e0b", borderDash: [6, 4], borderWidth: 2, pointRadius: 0, fill: false },
          ],
        },
        options: { plugins: { legend: { position: "bottom" } }, scales: { x: { type: "linear", title: { display: true, text: "Observed AQI (test)", color: "#64748b", font: { size: 10 } } }, y: { title: { display: true, text: "Predicted AQI (+6 h)", color: "#64748b", font: { size: 10 } } } } },
      });
      const residuals = res.map(r => r.pred - r.y);
      const rMin = Math.min(...residuals), rMax = Math.max(...residuals);
      const nb = 50, bw = (rMax - rMin) / nb || 1;
      const bins = new Array(nb).fill(0);
      const binLabels = [];
      for (let i = 0; i < nb; i++) binLabels.push((rMin + i * bw).toFixed(0));
      for (const v of residuals) bins[Math.min(nb - 1, Math.max(0, Math.floor((v - rMin) / bw)))] += 1;
      createChart(body.querySelector("#exResidChart"), {
        type: "bar",
        data: { labels: binLabels, datasets: [{ label: "Rows", data: bins, backgroundColor: "rgba(96,165,250,0.6)", borderRadius: 2 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Residual (predicted − observed, AQI)", color: "#64748b", font: { size: 10 } }, ticks: { maxTicksLimit: 7 } }, y: { title: { display: true, text: "Count", color: "#64748b", font: { size: 10 } } } } },
      });
      createChart(body.querySelector("#exResidPredChart"), {
        type: "scatter",
        data: { datasets: [{ label: "Residual", data: res.map(r => ({ x: r.pred, y: r.pred - r.y })), backgroundColor: "rgba(167,139,250,0.4)", pointRadius: 2 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: { type: "linear", title: { display: true, text: "Predicted AQI", color: "#64748b", font: { size: 10 } } }, y: { title: { display: true, text: "Residual (predicted − observed)", color: "#64748b", font: { size: 10 } } } } },
      });

      // geographic + ablation + robustness
      const settings = [...new Set(geo.map(r => r.setting))];
      createChart(body.querySelector("#exGeoChart"), {
        type: "line",
        data: {
          labels: horizons.map(h => `+${h} h`),
          datasets: settings.flatMap((setting, si) => ["xgboost", "persistence", "climatology"].map((m, mi) => {
            const row = geo.filter(r => r.setting === setting && r.split === "test" && r.model === m);
            return lineDataset(`${setting.replace(/_/g, " ")} · ${pretty[m]}`, horizons.map(h => row.find(r => r.horizon === h)?.mae ?? null), ["#2dd4bf", "#60a5fa", "#f59e0b", "#a78bfa", "#f472b6", "#94a3b8"][(si * 3 + mi) % 6], { dash: mi === 0 ? [] : [5, 4], tension: 0.25, pointRadius: 2.5 });
          })),
        },
        options: { plugins: { legend: { position: "bottom", labels: { font: { size: 9 } } } }, scales: { y: { title: { display: true, text: "Test MAE (2026)", color: "#64748b", font: { size: 10 } } } } },
      });
      const variants = [...new Set(ab.map(r => r.variant))];
      const abH = [...new Set(ab.map(r => r.horizon))];
      createChart(body.querySelector("#exAblationChart"), {
        type: "bar",
        data: {
          labels: variants,
          datasets: abH.map((h, i) => ({ label: `+${h} h`, data: variants.map(v => ab.find(r => r.variant === v && r.horizon === h)?.test_mae ?? null), backgroundColor: ["#2dd4bf", "#60a5fa", "#f59e0b", "#a78bfa", "#f472b6"][i % 5], borderRadius: 3 })),
        },
        options: { plugins: { legend: { position: "bottom" } }, scales: { x: { ticks: { font: { size: 9 } } }, y: { title: { display: true, text: "Test MAE (AQI)", color: "#64748b", font: { size: 10 } } } } },
      });
      const rb6 = rb.filter(r => r.horizon === 6).sort((a, b) => a.masking_rate - b.masking_rate);
      createChart(body.querySelector("#exRobustChart"), {
        type: "line",
        data: {
          labels: rb6.map(r => C.pct(r.masking_rate, 0)),
          datasets: [
            lineDataset("XGBoost MAE", rb6.map(r => r.mae_xgb), "#2dd4bf", { tension: 0.25, pointRadius: 3 }),
            lineDataset("Persistence MAE", rb6.map(r => r.mae_persistence), "#94a3b8", { dash: [5, 4], tension: 0.25, pointRadius: 3 }),
          ],
        },
        options: { plugins: { legend: { position: "bottom" } }, scales: { x: { title: { display: true, text: "Share of origin AQI history masked", color: "#64748b", font: { size: 10 } } }, y: { title: { display: true, text: "Test MAE (AQI)", color: "#64748b", font: { size: 10 } } } } },
      });

      // bindings
      body.querySelector("#exTarget").addEventListener("change", e => { state.target = e.target.value; drawPreserveScroll(); });
      body.querySelector("#exHorizon").addEventListener("change", e => { state.horizon = Number(e.target.value); drawPreserveScroll(); });
      body.querySelector("#exPsHorizon").addEventListener("change", e => { state.psHorizon = Number(e.target.value); drawPreserveScroll(); });
      body.querySelector("#exEaGroup").addEventListener("change", e => { state.eaGroup = e.target.value; drawPreserveScroll(); });
      body.querySelector("#exEaHorizon").addEventListener("change", e => { state.eaHorizon = Number(e.target.value); drawPreserveScroll(); });
    };
    const drawPreserveScroll = () => {
      const y = window.scrollY;
      explainPage();
      window.scrollTo(0, y);
    };
    explainPage();
  } catch (error) {
    console.error(error);
    body.innerHTML = C.errorHtml("Explainability data is unavailable", error.message || "The explanation and metric files could not be loaded.");
    body.querySelector("[data-retry]")?.addEventListener("click", () => render(root, ctx));
  }
}
