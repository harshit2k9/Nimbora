// Forecasting - live CAMS 24 h API forecast + saved-model XGBoost forecasts + Safer-Time Planner.
import * as C from "../core.js";
import { api } from "../api.js";
import { createChart, lineDataset, registerPlugins } from "../charts.js";
import { fetchLive, bestAirWindows, liveAirChart } from "../live.js";

const state = { target: "aqi", horizon: 6, windowH: 2, maxWidth: 160 };

export async function render(root, ctx) {
  const station = ctx.activeStation();
  root.innerHTML = `
    <div class="page-head">
      <div>
        <p class="eyebrow">Nimbora engine · model forecasting</p>
        <h1>Forecasting</h1>
        <p class="subtitle">Two live forecasts for <strong>${C.esc(station.name)}</strong>: a live 24-hour CAMS API air-quality forecast, and station-level AQI / PM2.5 forecasts at 1, 3, 6, 12 and 24 hours. The saved Nimbora XGBoost trees run live in the Worker on the current Open-Meteo air-quality and weather inputs. Predicted values are always separated from observations.</p>
      </div>
      <div class="flex"><a class="btn small" href="#/explain">Model performance &amp; explainability →</a></div>
    </div>
    <div id="fcBody">${C.loadingHtml("Loading forecasts…")}</div>`;

  const body = root.querySelector("#fcBody");
  const load = async () => {
    body.innerHTML = C.loadingHtml("Loading forecasts…");
    try {
      const [liveRes, fcAqi, fcPm, explain, hist] = await Promise.all([
        fetchLive(ctx).catch(error => ({ error })),
        api.forecast(station.id, "aqi"),
        api.forecast(station.id, "pm25"),
        api.explain(),
        api.history(station.id),
      ]);
      const env = liveRes.env || null;
      const air = env?.airQuality || null;
      const fc = state.target === "aqi" ? fcAqi : fcPm;
      const meta = C.POLLUTANT_META[state.target];
      const origin = fc.origin;
      const originHours = C.isoToHours(origin);
      const hVals = fc.horizons_data[String(state.horizon)];
      const isLive = fc.mode === "live";
      const freshness = isLive ? "current" : C.freshnessOf(origin, ctx.manifest.snapshot_time);
      const latestObs = state.target === "aqi" ? fc.inputs?.aqi_last_obs : fc.inputs?.pm25;
      const iso = ctx.units;

      // ---- live forecast block -------------------------------------------------
      let liveHtml = `<div class="note warn">Live CAMS forecast is not reachable right now. The saved-model forecast below is still available.</div>`;
      if (env && air) {
        const list = air.forecast || [];
        const mean = list.length ? list.reduce((s, r) => s + Number(r.aqi), 0) / list.length : null;
        const peak = list.length ? list.reduce((a, b) => Number(b.aqi) > Number(a.aqi) ? b : a) : null;
        const bw = bestAirWindows(list, 2);
        liveHtml = `
          <div class="grid cols-4" style="margin-bottom:10px">
            <article class="card kpi"><span class="k-label">Now (live)</span><span class="k-value">${C.num(air.aqi, 0)}</span><span class="k-sub">${C.esc(air.category)} · updated ${C.esc(C.fmtDateTime(air.updated))} IST</span></article>
            <article class="card kpi"><span class="k-label">Next 24 h mean</span><span class="k-value">${C.num(mean, 0)}</span><span class="k-sub">CAMS hourly forecast</span></article>
            <article class="card kpi"><span class="k-label">Expected peak</span><span class="k-value">${C.num(peak?.aqi, 0)}</span><span class="k-sub">${peak ? "at " + C.esc(C.fmtHour(peak.time)) + " IST" : "–"}</span></article>
            <article class="card kpi"><span class="k-label">Cleanest 2 h window</span><span class="k-value">${bw ? C.num(bw.best.aqi, 0) : "–"}</span><span class="k-sub">${bw ? C.esc(C.fmtHour(bw.best.start)) + "–" + C.esc(C.fmtHour(bw.best.end)) + " IST · " + C.esc(bw.best.category) : "–"}</span></article>
          </div>
          <div class="chart-box"><canvas id="fcLiveChart" aria-label="Live 24 hour AQI forecast chart"></canvas></div>
          <p class="small muted" style="margin:8px 0 0">Live API forecast: CAMS atmospheric model via Open-Meteo at this location, converted to CPCB AQI. It updates on each request (cached briefly at the edge). This is different from the station XGBoost model forecast below.</p>`;
      }

      // ---- XGBoost forecast block ---------------------------------------------
      const important = (explain.targets?.[state.target]?.[String(state.horizon)] || []).slice(0, 12);
      const impMax = Math.max(...important.map(i => i.share || 0), 0.001);
      const inputs = fc.inputs || {};
      const ctxLabels = [["pm25", "PM2.5 (µg/m³)"], ["pm10", "PM10 (µg/m³)"], ["no2", "NO₂ (µg/m³)"], ["so2", "SO₂ (µg/m³)"], ["co", "CO (mg/m³)"], ["o3", "O₃ (µg/m³)"], ["nh3", "NH₃ (µg/m³)"], ["at", "Temperature (°C)"], ["rh", "Humidity (%)"], ["ws", "Wind speed (m/s)"], ["wd", "Wind direction (°)"], ["rf", "Rainfall (mm)"]];
      const rowsForecast = C.HORIZONS.map(h => {
        const v = fc.horizons_data[String(h)];
        return [`+${h} h`, C.esc(C.fmtDateTime(C.hoursToIso(originHours + h))), C.num(v?.[0], 2), C.num(v?.[1], 2), C.num(v?.[2], 2), state.target === "aqi" ? C.categoryPill(C.aqiCategory(v?.[0])) : "µg/m³"];
      });

      body.innerHTML = `
        <div class="controls card pad-sm" style="margin-bottom:14px">
          <div class="field" style="max-width:190px"><label for="fcTarget">Target variable</label><select id="fcTarget"><option value="aqi"${state.target === "aqi" ? " selected" : ""}>AQI (CPCB)</option><option value="pm25"${state.target === "pm25" ? " selected" : ""}>PM2.5 (µg/m³)</option></select></div>
          <div class="field" style="max-width:190px"><label for="fcHorizon">Forecast horizon (hours)</label><select id="fcHorizon">${C.HORIZONS.map(h => `<option value="${h}"${h === state.horizon ? " selected" : ""}>+${h} hours</option>`).join("")}</select></div>
          <div class="field" style="max-width:330px"><label for="fcStation">Change station</label><select id="fcStation">${ctx.stations.slice().sort((a, b) => a.state.localeCompare(b.state) || a.name.localeCompare(b.name)).map(s => `<option value="${C.esc(s.id)}"${s.id === station.id ? " selected" : ""}>${C.esc(s.name)} · ${C.esc(s.city)}</option>`).join("")}</select></div>
          <span class="badge ${isLive ? "live" : "snapshot"}">${isLive ? "LIVE INPUTS · EVALUATED AT REQUEST" : "SNAPSHOT MODEL FORECAST"}</span>
        </div>

        <section class="section">
          <div class="section-head"><h2>Live API forecast · next 24 hours</h2><span class="badge live">LIVE CAMS FORECAST</span></div>
          <div class="card">${liveHtml}</div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Live station model forecast · ${C.esc(meta.label)}</h2><span class="badge live">XGBOOST · LIVE INFERENCE</span></div>
          <div class="card">
            <div class="grid cols-4">
              <article class="card kpi pad-sm"><span class="k-label">Live input ${state.target === "aqi" ? "AQI (CAMS-based)" : "PM2.5 (CAMS)"} at origin</span><span class="k-value">${C.num(latestObs, 1)}</span><span class="k-sub">${C.esc(C.fmtDateTime(origin))} IST</span></article>
              <article class="card kpi pad-sm"><span class="k-label">Predicted ${meta.label} (+${state.horizon} h)</span><span class="k-value">${C.num(hVals?.[0], 1)}</span><span class="k-sub">${state.target === "aqi" ? "CPCB AQI category: " + C.esc(C.aqiCategory(hVals?.[0])) : meta.unit}</span></article>
              <article class="card kpi pad-sm"><span class="k-label">Live uncertainty</span><span class="k-value" style="font-size:1.05rem">Not calibrated</span><span class="k-sub">CPCB validation errors are not transferred to CAMS inputs</span></article>
              <article class="card kpi pad-sm"><span class="k-label">Model</span><span class="k-value" style="font-size:1.15rem">XGBoost · temporal</span><span class="k-sub">Saved trees run live in the Worker · trained 2023–24, validated 2025, tested 2026</span></article>
            </div>
            <div class="note ${isLive ? "" : "warn"}" style="margin-top:10px">
              <strong>Live input timestamp:</strong> ${C.esc(C.fmtDateTime(origin))} IST · <strong>Mode:</strong> ${isLive ? "live inference at request time (edge cache up to 15 minutes)" : "research snapshot forecast"}
              <br><span class="small">${isLive ? "Inputs: Open-Meteo CAMS hourly pollutants for the past 5 days, converted to CPCB AQI with 24 h / 8 h averaging, plus Open-Meteo hourly weather. The saved Nimbora XGBoost trees are evaluated in the Worker on this live feature row for the current IST hour. The models were trained on CPCB station observations; live inputs come from CAMS and weather APIs, so these values are model estimates from live inputs, not official CPCB readings." : "This is the saved snapshot forecast, not a live evaluation."}</span>
            </div>
            <div class="chart-box" style="margin-top:10px"><canvas id="fcModelChart" aria-label="Observed history and XGBoost forecast trajectory chart"></canvas></div>
            <p class="small muted" style="margin:8px 0 0">Solid: live CAMS ${meta.label} hourly values for the last hours before origin. Dashed: live XGBoost predictions at +1, +3, +6, +12 and +24 hours. No uncertainty band is shown until the model is calibrated on live-domain inputs. Lines between horizon points are guide lines only.</p>
            <div class="flex between" style="margin-top:10px;align-items:center">
              <h3>Forecast table</h3>
              <button class="btn small" type="button" id="fcDownload">⬇ Download forecast CSV</button>
            </div>
            ${C.tableHtml(["Horizon", "Forecast time (IST)", `Predicted ${meta.label}`, "Lower bound", "Upper bound", "Category / unit"], rowsForecast, { numeric: [0, 2, 3, 4] })}
            <details class="accordion" style="margin-top:10px"><summary>Pollutant and weather context at the origin (live inputs)</summary>
              ${C.tableHtml(["Variable", "Value at origin"], ctxLabels.map(([k, label]) => [C.esc(label), C.num(inputs[k], 2)]), { numeric: [1], hidden: true })}
              <p class="tiny muted" style="margin:6px 0 0">Live CAMS pollutant values and Open-Meteo weather at the origin hour. Missing inputs are shown as "–". Weather context is shown for information and is not a causal attribution.</p>
            </details>
          </div>
        </section>

        <section class="section">
          <div class="card">
            <div class="card-title"><h3>What the model relies on · +${state.horizon} h ${C.esc(meta.label)} model</h3><a class="small" href="#/explain">Explainable AI →</a></div>
            ${important.length ? `<div class="chart-box"><canvas id="fcImpChart" aria-label="Top feature importance bar chart"></canvas></div>
            <p class="small muted" style="margin:8px 0 0">Built-in XGBoost gain importance for the +${state.horizon} h model: the share of total split gain used by each input. It shows which inputs the model uses most overall; it does not show physical causation, and these are not SHAP values.</p>` : `<div class="empty">Feature importance is unavailable for this model.</div>`}
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Safer-Time Planner · +24 h AQI model</h2><span class="badge forecast">XGBOOST FORECAST</span></div>
          <div class="card" id="plannerCard"></div>
        </section>

        <div class="note small" style="margin-top:14px">Forecasts are statistical estimates with uncertainty and can be wrong. The Safer-Time Planner compares forecast windows for one station; a lower predicted AQI is not a guarantee of safety and is not medical advice. Follow local official health advisories.</div>`;

      registerPlugins();
      if (env && air) liveAirChart(body.querySelector("#fcLiveChart"), env);

      // ---- model trajectory chart ----------------------------------------------
      const valueFor = (h, col) => (col === "pred" ? h?.[0] : col === "lo" ? h?.[1] : h?.[2]);
      const obsStart = originHours - 24;
      const obsLabels = [], obsValues = [];
      const liveHist = isLive && air && Array.isArray(air.history) ? air.history.filter(r => Number.isFinite(Number(r[state.target]))).slice(-25) : [];
      if (liveHist.length) {
        for (const r of liveHist) { obsLabels.push(r.time); obsValues.push(Number(r[state.target])); }
      } else if (!isLive) {
        const histTs = hist.hourly.ts, histVal = hist.hourly[state.target];
        for (let i = 0; i < histTs.length; i++) {
          if (histTs[i] > originHours || histTs[i] < obsStart) continue;
          obsLabels.push(C.hoursToIso(histTs[i]));
          obsValues.push(histVal[i]);
        }
      }
      // thin observed points so labels stay readable on long windows
      const observedIdx = obsLabels.map((_, i) => i).filter(i => i % 2 === 0 || i === obsLabels.length - 1);
      const fcTimes = C.HORIZONS.map(h => C.hoursToIso(originHours + h));
      const allTimes = [...observedIdx.map(i => obsLabels[i]), ...fcTimes];
      const obsSeries = [...observedIdx.map(i => obsValues[i]), ...fcTimes.map(() => null)];
      const base = Number(latestObs);
      const fcSeries = [...observedIdx.map(() => null), base, ...C.HORIZONS.map(h => valueFor(fc.horizons_data[String(h)], "pred"))];
      const loSeries = [...observedIdx.map(() => null), base, ...C.HORIZONS.map(h => valueFor(fc.horizons_data[String(h)], "lo"))];
      const hiSeries = [...observedIdx.map(() => null), base, ...C.HORIZONS.map(h => valueFor(fc.horizons_data[String(h)], "hi"))];
      const bandColor = state.target === "aqi" ? "rgba(42,111,151,0.18)" : "rgba(245,158,11,0.18)";
      const colorLine = state.target === "aqi" ? "#f59e0b" : "#a78bfa";
      createChart(body.querySelector("#fcModelChart"), {
        type: "line",
        data: {
          labels: allTimes.map(t => C.fmtDateShort(t) + " " + C.fmtHour(t)),
          datasets: [
            { label: "90% error range upper", data: hiSeries, borderColor: "transparent", backgroundColor: "transparent", pointRadius: 0, fill: false, spanGaps: false },
            { label: "90% error range", data: loSeries, borderColor: "transparent", backgroundColor: bandColor, pointRadius: 0, fill: "-1", spanGaps: false },
            lineDataset(isLive ? `Live CAMS ${state.target === "aqi" ? "AQI" : "PM2.5"} (last 24 h)` : "Observed (measured)", obsSeries, "#60a5fa", { tension: 0.2, pointRadius: 1.5, spanGaps: false }),
            lineDataset("Forecast (predicted)", fcSeries, colorLine, { dash: [6, 4], pointRadius: 4, tension: 0, spanGaps: false }),
          ],
        },
        options: {
          plugins: { legend: { position: "bottom" }, aqiBands: { enabled: state.target === "aqi" } },
          scales: { y: { title: { display: true, text: state.target === "aqi" ? "CPCB AQI" : "PM2.5 (µg/m³)", color: "#64748b", font: { size: 11 } } } },
        },
      });

      // ---- feature importance chart --------------------------------------------
      if (important.length) {
        createChart(body.querySelector("#fcImpChart"), {
          type: "bar",
          data: {
            labels: important.map(i => i.label),
            datasets: [{ label: "Gain share (%)", data: important.map(i => Math.round((i.share || 0) * 1000) / 10), backgroundColor: "rgba(45,212,191,0.65)", borderRadius: 4 }],
          },
          options: {
            indexAxis: "y",
            plugins: { legend: { display: false } },
            scales: { x: { beginAtZero: true, title: { display: true, text: "Share of total split gain (%)", color: "#64748b", font: { size: 11 } } }, y: { ticks: { font: { size: 10 } } } },
          },
        });
      }

      // ---- download CSV ---------------------------------------------------------
      body.querySelector("#fcDownload")?.addEventListener("click", () => {
        const headers = ["station_id", "station_name", "target", "origin_ts", "horizon_h", "forecast_ts", "predicted", "lower", "upper", "category", "model", "generated_utc"];
        const rows = C.HORIZONS.map(h => {
          const v = fc.horizons_data[String(h)];
          return [station.id, station.name, state.target, origin, h, C.hoursToIso(originHours + h), v?.[0], v?.[1], v?.[2], state.target === "aqi" ? C.aqiCategory(v?.[0]) : "", "xgboost_temporal_v1.0", fc.generated_utc];
        });
        C.downloadCsv(`atmosyn_forecast_${station.id}_${state.target}.csv`, headers, rows);
      });

      // ---- Safer-Time Planner ---------------------------------------------------
      renderPlanner(body.querySelector("#plannerCard"), ctx, station, fcAqi, hist, env);

      // bindings
      body.querySelector("#fcTarget").addEventListener("change", e => { state.target = e.target.value; load(); });
      body.querySelector("#fcHorizon").addEventListener("change", e => { state.horizon = Number(e.target.value); load(); });
      body.querySelector("#fcStation").addEventListener("change", e => { ctx.setStation(e.target.value, { rerender: false }); load(); });
    } catch (error) {
      console.error(error);
      body.innerHTML = C.errorHtml("Forecasts are unavailable", error.message || "Forecast data could not be loaded. No placeholder values are shown.");
      body.querySelector("[data-retry]")?.addEventListener("click", load);
    }
  };

  await load();
}

function interp(knownX, knownY, x) {
  if (x <= knownX[0]) return knownY[0];
  for (let i = 0; i < knownX.length - 1; i++) {
    if (x >= knownX[i] && x <= knownX[i + 1]) {
      const t = (x - knownX[i]) / (knownX[i + 1] - knownX[i]);
      return knownY[i] + t * (knownY[i + 1] - knownY[i]);
    }
  }
  return knownY[knownY.length - 1];
}

function renderPlanner(el, ctx, station, fcAqi, hist, env) {
  const isLiveFc = fcAqi.mode === "live";
  const origin = fcAqi.origin;
  const originHours = C.isoToHours(origin);
  const hs = C.HORIZONS;
  const predKnown = [Number(fcAqi.inputs?.aqi_last_obs), ...hs.map(h => Number(fcAqi.horizons_data[String(h)]?.[0]))];
  const loKnown = hs.map(h => {
    const v = fcAqi.horizons_data[String(h)]?.[1];
    return v === null || v === undefined ? NaN : Number(v);
  });
  const hiKnown = hs.map(h => {
    const v = fcAqi.horizons_data[String(h)]?.[2];
    return v === null || v === undefined ? NaN : Number(v);
  });
  const hourly = [];
  for (let h = 0; h <= 24; h++) {
    const pred = h === 0 ? predKnown[0] : interp([0, ...hs], predKnown, h);
    const lo = h === 0 ? null : interp(hs, loKnown, h);
    const hi = h === 0 ? null : interp(hs, hiKnown, h);
    hourly.push({ h, ts: C.hoursToIso(originHours + h), pred, lo, hi });
  }
  const planner = () => {
    const winH = state.windowH, maxWidth = state.maxWidth;
    const staleHours = isLiveFc ? 0 : Math.max(0, C.hoursBetween(ctx.manifest.snapshot_time, origin));
    const finiteCount = hs.filter(h => Number.isFinite(Number(fcAqi.horizons_data[String(h)]?.[0]))).length;
    const coverage = finiteCount / hs.length;
    const reasons = [];
    if (staleHours > 6) reasons.push(`input data is stale (${staleHours.toFixed(1)} h older than the dataset clock; limit 6 h)`);
    if (coverage < 0.75) reasons.push(`forecast coverage is insufficient (${Math.round(coverage * 100)}%)`);
    if (!hourly.slice(1).every(x => Number.isFinite(x.lo) && Number.isFinite(x.hi))) reasons.push("prediction intervals are unavailable");
    const rows = [];
    for (let startH = 1; startH + winH - 1 <= 24; startH++) {
      const win = hourly.filter(x => x.h >= startH && x.h < startH + winH);
      if (win.length < winH) continue;
      const pred = win.reduce((s, x) => s + x.pred, 0) / win.length;
      const lo = win.reduce((s, x) => s + x.lo, 0) / win.length;
      const hi = win.reduce((s, x) => s + x.hi, 0) / win.length;
      rows.push({
        startH, start: win[0].ts, end: C.hoursToIso(originHours + startH + winH), pred, lo, hi,
        width: hi - lo, category: C.aqiCategory(pred),
      });
    }
    rows.sort((a, b) => a.pred - b.pred);
    const best = rows[0];
    if (best && best.width > maxWidth) reasons.push(`uncertainty is too high for the best window (90% interval width ${best.width.toFixed(0)} > limit ${maxWidth})`);
    const dayMean = hourly.slice(1).reduce((s, x) => s + x.pred, 0) / 24;
    const peakRow = hourly.slice(1).reduce((a, b) => b.pred > a.pred ? b : a);
    return { rows, best, reasons, dayMean, peakRow, staleHours, coverage };
  };

  const draw = () => {
    const res = planner();
    el.innerHTML = `
      <div class="controls" style="margin-bottom:10px">
        <div class="field" style="max-width:190px"><label for="plWin">Activity window duration</label><select id="plWin">${[1, 2, 3].map(w => `<option value="${w}"${w === state.windowH ? " selected" : ""}>${w} hour${w > 1 ? "s" : ""}</option>`).join("")}</select></div>
        <div class="field" style="max-width:260px"><label for="plWidth">Maximum acceptable interval width (AQI)</label><input id="plWidth" type="number" min="40" max="300" step="10" value="${state.maxWidth}"></div>
      </div>
      <div class="grid cols-4" style="margin-bottom:10px">
        <article class="card kpi pad-sm"><span class="k-label">Forecast origin (input data)</span><span class="k-value" style="font-size:1.05rem">${C.esc(C.fmtDateTime(origin))}</span><span class="k-sub">IST</span></article>
        <article class="card kpi pad-sm"><span class="k-label">Input freshness</span><span class="k-value" style="font-size:1.15rem">${isLiveFc ? "live" : C.esc(ctx.manifest.snapshot_time && C.freshnessOf(origin, ctx.manifest.snapshot_time))}</span><span class="k-sub">${isLiveFc ? "Live inputs for the current IST hour" : res.staleHours.toFixed(1) + " h older than dataset clock"}</span></article>
        <article class="card kpi pad-sm"><span class="k-label">Forecast coverage</span><span class="k-value">${Math.round(res.coverage * 100)}%</span><span class="k-sub">of 5 horizons</span></article>
        <article class="card kpi pad-sm"><span class="k-label">Planning window</span><span class="k-value" style="font-size:1.05rem">Next 24 h</span><span class="k-sub">from forecast origin</span></article>
      </div>
      ${res.reasons.length ? `<div class="note danger"><strong>No recommendation is made for this station/time.</strong> Reason(s): ${C.esc(res.reasons.join("; "))}. The planner withholds recommendations when inputs are stale, coverage is insufficient or uncertainty is excessive.</div>` : `
        <div class="note ok" style="margin-bottom:10px"><strong>Recommended relative-low window:</strong> ${C.esc(C.fmtDateTime(res.best.start))} – ${C.esc(C.fmtHour(res.best.end))} IST · predicted mean AQI <strong>${C.num(res.best.pred, 0)} (${C.esc(res.best.category)})</strong>, 90% interval ${C.num(res.best.lo, 0)}–${C.num(res.best.hi, 0)}.</div>
        <div class="grid cols-3" style="margin-bottom:10px">
          <article class="card kpi pad-sm"><span class="k-label">Best window predicted AQI</span><span class="k-value">${C.num(res.best.pred, 0)}</span><span class="k-sub">${res.best.pred - res.dayMean >= 0 ? "+" : ""}${C.num(res.best.pred - res.dayMean, 0)} vs 24 h mean</span></article>
          <article class="card kpi pad-sm"><span class="k-label">Predicted 24 h mean</span><span class="k-value">${C.num(res.dayMean, 0)}</span><span class="k-sub">Interpolated hourly trajectory</span></article>
          <article class="card kpi pad-sm"><span class="k-label">Predicted 24 h peak</span><span class="k-value">${C.num(res.peakRow.pred, 0)}</span><span class="k-sub">at ${C.esc(C.fmtHour(res.peakRow.ts))} IST</span></article>
        </div>`}
      <div class="chart-box"><canvas id="plChart" aria-label="Safer-time planner forecast chart"></canvas></div>
      <p class="small muted" style="margin:8px 0 10px">${fcAqi.mode === "live" ? "Live CAMS AQI for recent hours" : "Observed AQI (last 48 hours before origin)"}, with hourly predictions interpolated between the saved model horizons. No 90% interval is reported because live-domain calibration is pending; the planner withholds a recommended window until that uncertainty is validated.</p>
      <div class="flex between" style="align-items:center"><h3>Ranked forecast windows</h3><button class="btn small" type="button" id="plDownload">⬇ Download window ranking CSV</button></div>
      ${C.tableHtml(["Rank", "Start (IST)", "End (IST)", "Predicted AQI", "90% lower", "90% upper", "Interval width", "Category"], res.rows.slice(0, 12).map((w, i) => [
        res.reasons.length === 0 && i === 0 ? "<strong>1 · best</strong>" : String(i + 1),
        C.esc(C.fmtDay(w.start)) + " " + C.esc(C.fmtHour(w.start)), C.esc(C.fmtHour(w.end)),
        C.num(w.pred, 1), C.num(w.lo, 1), C.num(w.hi, 1), C.num(w.width, 1),
        C.num(w.category ? 0 : 0, 0) === "0" ? (C.AQI_CATEGORIES.includes(w.category) ? C.categoryPill(w.category) : C.esc(w.category)) : "",
      ]), { numeric: [0, 3, 4, 5, 6] })}
      <p class="small muted" style="margin:8px 0 0">${res.rows.length} possible ${winHLabel} windows ranked by mean predicted AQI. <strong>Relative comparison only:</strong> a lower predicted AQI is not a guarantee of safety. Nimbora is not a medical device and gives no medical advice.</p>`;

    // chart
    registerPlugins();
    const obsStart = originHours - 48;
    const obs = [];
    if (fcAqi.mode === "live" && env?.airQuality?.history?.length) {
      for (const r of env.airQuality.history.filter(x => Number.isFinite(Number(x.aqi))).slice(-48)) obs.push({ ts: r.time, aqi: r.aqi });
    } else {
      for (let i = 0; i < hist.hourly.ts.length; i++) {
        const t = hist.hourly.ts[i];
        if (t <= originHours && t >= obsStart) obs.push({ ts: C.hoursToIso(t), aqi: hist.hourly.aqi[i] });
      }
    }
    const step = Math.max(1, Math.ceil(obs.length / 24));
    const obsThin = obs.filter((_, i) => i % step === 0 || i === obs.length - 1);
    const fcRows = hourly.slice(1);
    const labels = [...obsThin.map(o => o.ts), ...fcRows.map(x => x.ts)];
    const obsData = [...obsThin.map(o => o.aqi), ...fcRows.map(() => null)];
    const predData = [...obsThin.map(() => null), ...fcRows.map(x => x.pred)];
    const loData = [...obsThin.map(() => null), ...fcRows.map(x => x.lo)];
    const hiData = [...obsThin.map(() => null), ...fcRows.map(x => x.hi)];
    createChart(el.querySelector("#plChart"), {
      type: "line",
      data: {
        labels: labels.map(t => C.fmtDateShort(t) + " " + C.fmtHour(t)),
        datasets: [
          { label: "90% error range upper", data: hiData, borderColor: "transparent", backgroundColor: "transparent", pointRadius: 0, fill: false, spanGaps: false },
          { label: "90% error range", data: loData, borderColor: "transparent", backgroundColor: "rgba(42,111,151,0.18)", pointRadius: 0, fill: "-1", spanGaps: false },
          lineDataset(fcAqi.mode === "live" ? "Live CAMS AQI" : "Observed AQI (measured)", obsData, "#60a5fa", { tension: 0.2, pointRadius: 1.5 }),
          lineDataset("Forecast AQI (interpolated)", predData, "#f59e0b", { dash: [6, 4], pointRadius: 2, tension: 0 }),
        ],
      },
      options: {
        plugins: { legend: { position: "bottom" }, aqiBands: { enabled: true } },
        scales: { y: { title: { display: true, text: "CPCB AQI", color: "#64748b", font: { size: 11 } } } },
      },
    });

    el.querySelector("#plWin").addEventListener("change", e => { state.windowH = Number(e.target.value); draw(); });
    el.querySelector("#plWidth").addEventListener("change", e => { state.maxWidth = Math.min(300, Math.max(40, Number(e.target.value) || 160)); draw(); });
    el.querySelector("#plDownload").addEventListener("click", () => {
      C.downloadCsv(`atmosyn_safer_time_${station.id}.csv`,
        ["rank", "start_ist", "end_ist", "predicted_aqi", "lower", "upper", "interval_width", "category"],
        res.rows.map((w, i) => [i + 1, w.start, w.end, C.num(w.pred, 1).replace(/,/g, ""), C.num(w.lo, 1), C.num(w.hi, 1), C.num(w.width, 1), w.category]));
    });
  };
  const winHLabel = () => `${state.windowH}-hour`;
  el._plannerRedraw = draw;
  draw();
}
