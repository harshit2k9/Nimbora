// Environmental Analytics - weather and air-quality connections for one location.
import * as C from "../core.js";
import { api } from "../api.js";
import { createChart, lineDataset, registerPlugins } from "../charts.js";
import { fetchLive, hourlySlice, liveAirChart } from "../live.js";

const WEATHER_VARS = [
  { key: "at", label: "Temperature", unit: "°C" },
  { key: "rh", label: "Humidity", unit: "%" },
  { key: "ws", label: "Wind speed", unit: "m/s" },
  { key: "rf", label: "Rainfall", unit: "mm" },
];

export async function render(root, ctx) {
  const station = ctx.activeStation();
  const state = { period: 365, weatherVar: "at" };
  root.innerHTML = `
    <div class="page-head">
      <div>
        <p class="eyebrow">Unified environmental intelligence</p>
        <h1>Environmental Analytics</h1>
        <p class="subtitle">How weather and air quality move together at <strong>${C.esc(station.name)}</strong>. All relationships are associations in observed or forecast data. They do not prove that weather causes pollution.</p>
      </div>
      <div class="flex"><a class="btn small" href="#/forecast">Forecast for this station →</a></div>
    </div>
    <div id="anBody">${C.loadingHtml("Loading weather and air-quality data…")}</div>`;

  const body = root.querySelector("#anBody");
  const load = async () => {
    body.innerHTML = C.loadingHtml("Loading weather and air-quality data…");
    try {
      const [hist, liveRes, fcAqi] = await Promise.all([
        api.history(station.id),
        fetchLive(ctx).catch(error => ({ error })),
        api.forecast(station.id, "aqi").catch(error => ({ error })),
      ]);
      const daily = hist.daily;
      const lastDay = daily.d.length ? daily.d[daily.d.length - 1] : 0;
      const pairsFor = (wKey, aKey) => {
        const out = [];
        const start = lastDay - state.period + 1;
        for (let i = 0; i < daily.d.length; i++) {
          if (daily.d[i] < start) continue;
          const x = daily[wKey][i], y = daily[aKey][i];
          if (x !== null && y !== null) out.push([Number(x), Number(y)]);
        }
        return out;
      };
      const dailySeries = (startDay) => {
        const idx = [];
        for (let i = 0; i < daily.d.length; i++) if (daily.d[i] >= startDay) idx.push(i);
        return {
          labels: idx.map(i => C.fmtDateShort(C.dayToIso(daily.d[i]))),
          aqi: idx.map(i => daily.aqi[i]),
          weather: idx.map(i => daily[state.weatherVar][i]),
        };
      };

      const env = liveRes.env || null;
      const air = env?.airQuality || null;
      const cur = env?.current || {};
      const weatherNow = env ? `<div class="card">
        <div class="card-title"><h3>Now at this location</h3><span class="badge live">LIVE API</span></div>
        <div class="grid cols-3">
          <article class="kpi"><span class="k-label">Temperature</span><span class="k-value">${C.fmtTemp(cur.temperature_2m, ctx.units)}</span><span class="k-sub">${C.esc(cur.description || "")} · feels ${C.fmtTemp(cur.apparent_temperature, ctx.units)}</span></article>
          <article class="kpi"><span class="k-label">Wind &amp; humidity</span><span class="k-value">${C.num(cur.wind_speed_10m, 1)} <span class="small muted">km/h</span></span><span class="k-sub">${C.windDir(cur.wind_direction_10m)} · humidity ${C.num(cur.relative_humidity_2m, 0)}%</span></article>
          <article class="kpi"><span class="k-label">${air?.data_kind === "cpcb_observed" ? "CPCB measured AQI" : "CAMS modelled AQI (fallback)"}</span><span class="k-value">${air ? C.num(air.aqi, 0) : "–"}</span><span class="k-sub">${air ? C.esc(air.category) + " · PM2.5 " + C.num(air.now?.pm25, 1) + " µg/m³" : "Air quality unavailable"}</span></article>
        </div>
        <p class="small muted" style="margin:8px 0 0">Weather is from Open-Meteo. Current AQI uses CPCB monitor observations when fresh; otherwise it is a clearly labelled CAMS grid estimate.</p>
      </div>` : `<div class="note warn">Live weather and air quality are not reachable right now. Observed history and model forecasts are still shown below.</div>`;

      // Forecast alignment table + chart (live 24h)
      let liveForecastHtml = `<div class="note">Live 24-hour weather/AQI forecast is not available right now. No values are filled in.</div>`;
      if (env && air) {
        const hours = hourlySlice(env, 24);
        const airFc = air.forecast || [];
        const rows = [];
        const len = Math.max(hours.length, airFc.length);
        for (let i = 0; i < len; i++) {
          const h = hours[i], a = airFc[i];
          rows.push([
            C.esc(C.fmtDateTime(h?.time || a?.time)), C.fmtTemp(h?.temp, ctx.units), C.num(h?.wind, 1) + " km/h " + C.windDir(h?.windDir),
            h?.rainProb !== null && h?.rainProb !== undefined ? C.num(h.rainProb, 0) + "%" : "–",
            a ? C.num(a.aqi, 0) : "–", a ? C.categoryPill(a.category) : "–",
          ]);
        }
        liveForecastHtml = `
          <div class="grid wide-left">
            <div class="chart-box"><canvas id="anFcChart" aria-label="Next 24 hours weather and AQI forecast chart"></canvas></div>
            <div class="table-scroll" style="max-height:320px">${C.tableHtml(["Time (IST)", "Temp", "Wind", "Rain chance", "CAMS AQI", "Category"], rows, { numeric: [1, 3, 4] })}</div>
          </div>
          <p class="tiny muted" style="margin:8px 0 0">Next 24 hours: Open-Meteo weather forecast and live CAMS AQI forecast at the same location. AQI forecast uses CPCB rolling-average formulas. These are predictions, not observations.</p>`;
      }

      // Insights
      const insights = [];
      for (const w of WEATHER_VARS) {
        insights.push({ title: `${w.label} vs AQI`, stat: C.pearson(pairsFor(w.key, "aqi")), a: w.label.toLowerCase(), b: "AQI" });
        insights.push({ title: `${w.label} vs PM2.5`, stat: C.pearson(pairsFor(w.key, "pm25")), a: w.label.toLowerCase(), b: "PM2.5" });
      }

      body.innerHTML = `
        ${weatherNow}

        <section class="section">
          <div class="section-head"><h2>Weather vs AQI over time</h2><span class="subtitle">Observed daily means at ${C.esc(station.name.split(" - ")[0])} · full 2023–2026 archive available</span></div>
          <div class="card">
            <div class="controls" style="margin-bottom:10px">
              <div class="field" style="max-width:190px"><label for="anPeriod">Period</label>
                <select id="anPeriod">${[[90, "Last 90 days"], [365, "Last 365 days"], [1500, "All (2023–2026)"]].map(([v, l]) => `<option value="${v}"${v === state.period ? " selected" : ""}>${l}</option>`).join("")}</select></div>
              <div class="field" style="max-width:210px"><label for="anVar">Weather variable (second axis)</label>
                <select id="anVar">${WEATHER_VARS.map(w => `<option value="${w.key}"${w.key === state.weatherVar ? " selected" : ""}>${w.label} (${w.unit})${state.weatherVar === w.key ? "" : ""}</option>`).join("")}</select></div>
            </div>
            <div class="chart-box tall"><canvas id="anTrendChart" aria-label="Daily AQI and weather variable chart"></canvas></div>
            <p class="small muted" style="margin:8px 0 0">Left axis: observed daily mean CPCB AQI. Right axis: observed daily mean weather variable from the CPCB station record. Missing days are gaps, not interpolated.</p>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Weather and pollutant associations</h2><span class="subtitle">Each dot is one observed day (last ${state.period >= 1500 ? "full archive" : state.period + " days"}) · dashed line is a linear fit</span></div>
          <div class="grid cols-2" id="anScatterGrid">
            ${[["at", "aqi", "Temperature vs AQI", "Temperature (°C)"], ["ws", "aqi", "Wind speed vs AQI", "Wind speed (m/s)"], ["rh", "pm25", "Humidity vs PM2.5", "Humidity (%)"], ["rf", "aqi", "Rainfall vs AQI", "Rainfall (mm)"]].map(([w, a, title, xl], i) => `
              <div class="card">
                <div class="card-title"><h3>${title}</h3><span class="badge" id="anR${i}">r = …</span></div>
                <div class="chart-box short"><canvas id="anScatter${i}" aria-label="${title} scatter plot"></canvas></div>
                <p class="tiny muted" style="margin:6px 0 0" id="anScatterNote${i}"></p>
              </div>`).join("")}
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Next 24 hours · weather alongside air quality</h2><span class="subtitle">Live API forecast at the same location</span></div>
          <div class="card">${liveForecastHtml}</div>
        </section>

        <section class="section grid sidebar">
          <div class="card">
            <div class="card-title"><h3>Association summary (daily observed data)</h3><span class="subtitle">Pearson correlation over the selected period</span></div>
            ${C.tableHtml(["Pair", "Pearson r", "Days", "Reading"], insights.map(i => {
              const r = i.stat.r;
              return [C.esc(i.title), r === null ? "–" : r.toFixed(3), C.num(i.stat.n, 0), r === null ? "Not enough data" : assocRead(r)];
            }), { numeric: [1, 2], wrap: [3] })}
            <p class="tiny muted" style="margin:8px 0 0">r ranges from −1 to +1. Values near zero mean no linear association. Correlation describes co-movement only; it does not show that one variable causes another. Meteorology, emissions, season and station siting can all influence both.</p>
          </div>
          <div>
            <div class="section-head"><h3>Insights</h3></div>
            <div class="insight-list">
              ${insights.map(i => {
                const r = i.stat.r;
                if (r === null) return `<div class="insight"><span class="i-icon">◌</span><div><strong>${C.esc(i.title)}</strong><span>Not enough paired observations for this period.</span></div></div>`;
                const nearZero = Math.abs(r) < 0.1;
                return `<div class="insight"><span class="i-icon">${nearZero ? "◌" : r > 0 ? "↗" : "↘"}</span><div><strong>${C.esc(i.title)} · r = ${r.toFixed(2)}</strong><span>${C.esc(nearZero ? `Almost no linear association between ${i.a} and ${i.b} in this period (n = ${i.stat.n} days).` : `A ${strength(r)} ${r > 0 ? "positive" : "negative"} association: days with higher ${i.a} tend to have ${r > 0 ? "higher" : "lower"} ${i.b}. Association only, not causation.`)}</span></div></div>`;
              }).join("")}
            </div>
          </div>
        </section>

        ${fcAqi.horizons_data ? `<section class="section">
          <div class="card">
            <div class="card-title"><h3>Live XGBoost forecast with weather at origin</h3><span class="badge live">XGBOOST · LIVE INFERENCE</span></div>
            <p class="small muted" style="margin:0 0 8px">Model predictions at +1, +3, +6, +12 and +24 hours from live Open-Meteo inputs at ${C.esc(C.fmtDateTime(fcAqi.origin))} IST, evaluated by the saved Nimbora XGBoost trees in the Worker. No uncertainty interval is shown because CPCB validation errors are not calibrated for CAMS inputs. Weather at the origin: temperature ${C.num(fcAqi.inputs?.at, 1)} °C, humidity ${C.num(fcAqi.inputs?.rh, 0)}%, wind ${C.num(fcAqi.inputs?.ws, 1)} m/s, rainfall ${C.num(fcAqi.inputs?.rf, 1)} mm. These are separate predictions from the live CAMS forecast above.</p>
            ${C.tableHtml(["Horizon", "Forecast time (IST)", "Predicted AQI", "Live-domain interval", "Category"], C.HORIZONS.map(h => {
              const v = fcAqi.horizons_data[String(h)];
              return [`+${h} h`, C.esc(C.fmtDateTime(C.hoursToIso(C.isoToHours(fcAqi.origin) + h))), C.num(v?.[0], 1), "Not calibrated", C.categoryPill(C.aqiCategory(v?.[0]))];
            }), { numeric: [0, 2] })}
          </div>
        </section>` : ""}`;

      // ---- charts -------------------------------------------------------------
      registerPlugins();
      const series = dailySeries(lastDay - state.period + 1);
      const wVar = WEATHER_VARS.find(w => w.key === state.weatherVar);
      createChart(body.querySelector("#anTrendChart"), {
        type: "line",
        data: {
          labels: series.labels,
          datasets: [
            lineDataset("Observed daily AQI", series.aqi, "#f59e0b", { tension: 0.3, pointRadius: 0, yAxisID: "y" }),
            lineDataset(`${wVar.label} (${wVar.unit})`, series.weather, "#38bdf8", { tension: 0.3, pointRadius: 0, yAxisID: "y1" }),
          ],
        },
        options: {
          plugins: { legend: { position: "bottom" }, aqiBands: { enabled: true } },
          scales: {
            y: { title: { display: true, text: "AQI", color: "#64748b", font: { size: 11 } } },
            y1: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: wVar.unit, color: "#64748b", font: { size: 11 } } },
          },
        },
      });

      const scatterDefs = [["at", "aqi", "Temperature (°C)", "AQI"], ["ws", "aqi", "Wind speed (m/s)", "AQI"], ["rh", "pm25", "Humidity (%)", "PM2.5 (µg/m³)"], ["rf", "aqi", "Rainfall (mm)", "AQI"]];
      scatterDefs.forEach(([w, a, xl, yl], i) => {
        const pairs = pairsFor(w, a);
        const fit = C.pearson(pairs);
        const badge = body.querySelector(`#anR${i}`);
        if (badge) badge.textContent = fit.r === null ? "r = –" : `r = ${fit.r.toFixed(2)} · n = ${fit.n}`;
        const note = body.querySelector(`#anScatterNote${i}`);
        if (note) note.textContent = fit.r === null ? "Not enough paired daily observations." : `${assocRead(fit.r)} · linear fit slope ${fit.slope.toFixed(3)} per unit. Association only, not causation.`;
        const canvas = body.querySelector(`#anScatter${i}`);
        if (!canvas) return;
        const xs = pairs.map(p => p[0]);
        let lineData = [];
        if (xs.length && fit.slope !== null) {
          const minX = Math.min(...xs), maxX = Math.max(...xs);
          lineData = [{ x: minX, y: fit.intercept + fit.slope * minX }, { x: maxX, y: fit.intercept + fit.slope * maxX }];
        }
        createChart(canvas, {
          type: "scatter",
          data: {
            datasets: [
              { label: "Daily observations", data: pairs.map(([x, y]) => ({ x, y })), backgroundColor: "rgba(96,165,250,0.55)", pointRadius: 2.5, pointHoverRadius: 4 },
              { label: "Linear fit", data: lineData, type: "line", borderColor: "#f59e0b", borderWidth: 2, borderDash: [6, 4], pointRadius: 0, fill: false },
            ],
          },
          options: {
            plugins: { legend: { position: "bottom" } },
            scales: {
              x: { type: "linear", title: { display: true, text: xl, color: "#64748b", font: { size: 11 } } },
              y: { title: { display: true, text: yl, color: "#64748b", font: { size: 11 } } },
            },
          },
        });
      });

      if (env && air) {
        const hours = hourlySlice(env, 24);
        const airFc = air.forecast || [];
        const labels = [...new Set([...hours.map(h => h.time), ...airFc.map(a => a.time)])].sort();
        const tempByTime = new Map(hours.map(h => [h.time, C.tempValue(h.temp, ctx.units)]));
        const aqiByTime = new Map(airFc.map(a => [a.time, a.aqi]));
        createChart(body.querySelector("#anFcChart"), {
          type: "line",
          data: {
            labels: labels.map(l => C.fmtHour(l)),
            datasets: [
              lineDataset(`CAMS AQI forecast (CPCB)`, labels.map(l => aqiByTime.get(l) ?? null), "#2dd4bf", { tension: 0.3, pointRadius: 2, yAxisID: "y" }),
              lineDataset(`Temperature forecast (°${ctx.units})`, labels.map(l => tempByTime.get(l) ?? null), "#f59e0b", { tension: 0.3, pointRadius: 2, yAxisID: "y1" }),
            ],
          },
          options: {
            plugins: { legend: { position: "bottom" }, aqiBands: { enabled: true } },
            scales: {
              y: { title: { display: true, text: "AQI", color: "#64748b", font: { size: 11 } } },
              y1: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: `°${ctx.units}`, color: "#64748b", font: { size: 11 } } },
            },
          },
        });
      }

      body.querySelector("#anPeriod")?.addEventListener("change", e => { state.period = Number(e.target.value); load(); });
      body.querySelector("#anVar")?.addEventListener("change", e => { state.weatherVar = e.target.value; load(); });
    } catch (error) {
      console.error(error);
      body.innerHTML = C.errorHtml("Environmental analytics are unavailable", error.message || "Data could not be loaded.");
      body.querySelector("[data-retry]")?.addEventListener("click", load);
    }
  };

  await load();
}

function strength(r) { const a = Math.abs(r); return a >= 0.6 ? "strong" : a >= 0.3 ? "moderate" : a >= 0.1 ? "weak" : "very weak"; }
function assocRead(r) {
  if (r === null) return "Not enough data";
  if (Math.abs(r) < 0.1) return "Almost no linear association";
  return `${strength(r)[0].toUpperCase() + strength(r).slice(1)} ${r > 0 ? "positive" : "negative"} association`;
}
