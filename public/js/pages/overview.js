// Overview - unified live weather + air-quality landing dashboard.
import * as C from "../core.js";
import { api } from "../api.js";
import { createChart, lineDataset, registerPlugins } from "../charts.js";
import { createMap, addAqiLegend } from "../map.js";
import { fetchLive, airHeroHtml, weatherHeroHtml, hourlyStripHtml, dailyStripHtml, statusBadge, liveAirChart, hourlySlice } from "../live.js";

export async function render(root, ctx) {
  root.innerHTML = `
    <div class="page-head">
      <div>
        <p class="eyebrow">AtmoSyn · unified environmental dashboard</p>
        <h1>Overview</h1>
        <p class="subtitle">Live weather and air quality together for <strong>${C.esc(ctx.liveLabel())}</strong>. Weather from Open-Meteo, measured AQI from CPCB monitors where fresh readings are available, clearly labelled CAMS fallback estimates, and Nimbora forecasts.</p>
      </div>
      <div class="flex">
        <button class="btn small" type="button" id="ovRefresh">Refresh live data</button>
        <a class="btn small" href="#/weather">Weather details →</a>
        <a class="btn small" href="#/air">Air quality →</a>
      </div>
    </div>
    <div id="ovBody">${C.loadingHtml("Loading live weather and air quality…")}</div>`;

  const load = async () => {
    const body = root.querySelector("#ovBody");
    body.innerHTML = C.loadingHtml("Loading live weather and air quality…");
    const station = ctx.activeStation();
    if (!station) { body.innerHTML = C.errorHtml("No station selected", "Select a monitoring station from the location bar."); return; }
    try {
      const [liveRes, fcAqi, fcPm, hist, liveStationsData] = await Promise.all([
        fetchLive(ctx),
        api.forecast(station.id, "aqi"),
        api.forecast(station.id, "pm25"),
        api.history(station.id),
        api.stationsLive().catch(() => ({ stations: [] })),
      ]);
      const { env } = liveRes;
      const air = env.airQuality;
      const latest = ctx.latest[station.id] || {};
      const hours = hourlySlice(env, 24);
      const fcList = air?.forecast || [];
      const fcMean = fcList.length ? fcList.reduce((s, r) => s + Number(r.aqi), 0) / fcList.length : null;
      const fcPeak = fcList.length ? Math.max(...fcList.map(r => Number(r.aqi))) : null;
      const xAqi24 = fcAqi.horizons_data?.["24"];
      const xPm24 = fcPm.horizons_data?.["24"];
      const xAqi1 = fcAqi.horizons_data?.["1"];
      const airNow = air?.now || {};
      const isMeasured = air?.data_kind === "cpcb_observed";
      const color = C.AQI_COLORS[air?.category] || C.AQI_COLORS.Unavailable;
      const fg = ["Good", "Satisfactory", "Moderate"].includes(air?.category) ? "#0f172a" : "#ffffff";

      // Daily history for trends + weather/AQI association insights
      const daily = hist.daily;
      const lastDay = daily.d.length ? daily.d[daily.d.length - 1] : 0;
      const tStart = lastDay - 89;
      const trendIdx = daily.d.map((d, i) => ({ d, i })).filter(o => o.d >= tStart);
      const trendLabels = trendIdx.map(o => C.fmtDateShort(C.dayToIso(o.d)));
      const trendAqi = trendIdx.map(o => daily.aqi[o.i]);
      const trendTemp = trendIdx.map(o => daily.at[o.i]);

      // Association insights from daily means (Pearson r, association only)
      const pairs = (col, other) => daily.aqi.map((_, i) => [daily[col][i], daily[other][i]]);
      const ins = [
        { title: "Temperature vs AQI", stat: C.pearson(pairs("at", "aqi")), xLabel: "Daily mean temperature (°C)", a: "temperature", b: "AQI" },
        { title: "Wind speed vs AQI", stat: C.pearson(pairs("ws", "aqi")), xLabel: "Daily mean wind speed (m/s)", a: "wind speed", b: "AQI" },
        { title: "Rainfall vs AQI", stat: C.pearson(pairs("rf", "aqi")), xLabel: "Daily rainfall (mm)", a: "rainfall", b: "AQI" },
        { title: "Humidity vs PM2.5", stat: C.pearson(pairs("rh", "pm25")), xLabel: "Daily mean humidity (%)", a: "humidity", b: "PM2.5" },
      ];

      const liveStations = (liveStationsData.stations || [])
        .map(s => ({ ...s, latest: s.latest }))
        .filter(s => s.latest && s.latest.aqi !== null);
      const sortedObs = [...liveStations].sort((a, b) => b.latest.aqi - a.latest.aqi);

      body.innerHTML = `
        <section class="hero">
          <div class="hero-grid">
            ${airHeroHtml(env)}
            ${weatherHeroHtml(env, ctx.units)}
            <div class="hero-block">
              <div class="label">Unified outlook</div>
              <div style="font-size:1rem;font-weight:750;margin-top:6px">Live forecast (next 24 h)</div>
              <div class="meta">CAMS AQI: mean <strong style="color:#fff">${C.num(fcMean, 0)}</strong> · peak <strong style="color:#fff">${C.num(fcPeak, 0)}</strong>${fcList.length ? ` (${C.esc(C.fmtHour(fcList.reduce((a, b) => Number(b.aqi) > Number(a.aqi) ? b : a).time))} IST)` : ""}</div>
              <div class="meta" style="margin-top:8px">Live XGBoost forecast · live inputs at ${C.esc(C.fmtDateTime(fcAqi.origin))} IST</div>
              <div class="meta">AQI +24 h: <strong style="color:#fff">${C.num(xAqi24?.[0], 1)}</strong> <span style="opacity:.8">(live-domain interval not calibrated)</span></div>
              <div class="meta">PM2.5 +24 h: <strong style="color:#fff">${C.num(xPm24?.[0], 1)} µg/m³</strong> <span style="opacity:.8">(live-domain interval not calibrated)</span></div>
              <div class="meta" style="margin-top:8px;font-size:0.76rem">${statusBadge(env)}</div>
            </div>
          </div>
        </section>

        <section class="section">
          <div class="grid cols-6">
            <article class="card kpi"><span class="k-label">${isMeasured ? "Live CPCB measured AQI" : "Live CAMS modelled AQI (fallback)"}</span><span class="k-value" style="color:${color === "#FFD700" ? "#b45309" : color}">${air ? C.num(air.aqi, 0) : "–"}</span><span class="k-sub">${air ? C.esc(air.category) : "Unavailable"}</span></article>
            <article class="card kpi"><span class="k-label">PM2.5 (live)</span><span class="k-value">${C.num(airNow.pm25, 1)} <span class="small muted">µg/m³</span></span><span class="k-sub">${isMeasured ? "CPCB monitor pollutant metrics" : "CAMS model estimate"}</span></article>
            <article class="card kpi"><span class="k-label">CPCB observed AQI (archive)</span><span class="k-value">${C.num(latest.aqi, 0)}</span><span class="k-sub">${C.esc(latest.category || "–")} · ${C.esc(C.fmtDateTime(latest.ts))} IST</span></article>
            <article class="card kpi"><span class="k-label">30-day mean AQI</span><span class="k-value">${C.num(latest.mean_aqi_30d, 0)}</span><span class="k-sub">Observed CPCB hours</span></article>
            <article class="card kpi"><span class="k-label">Live XGBoost AQI +1 h</span><span class="k-value">${C.num(xAqi1?.[0], 1)}</span><span class="k-sub">${C.esc(C.aqiCategory(xAqi1?.[0]))} · live interval not calibrated</span></article>
            <article class="card kpi"><span class="k-label">Live XGBoost AQI +24 h</span><span class="k-value">${C.num(xAqi24?.[0], 1)}</span><span class="k-sub">${C.esc(C.aqiCategory(xAqi24?.[0]))} · live interval not calibrated</span></article>
          </div>
        </section>

        <section class="section grid sidebar">
          <div class="card">
            <div class="card-title"><h3>Live AQI context · CAMS history and forecast</h3><span class="badge forecast">CAMS FORECAST</span></div>
            <div class="chart-box"><canvas id="ovAirChart" aria-label="Live air quality history and forecast chart"></canvas></div>
            <p class="small muted" style="margin:8px 0 0">The current marker uses a fresh CPCB monitor reading when available; the trailing time series and 24-hour outlook are CAMS model data. When CPCB data is unavailable, the current AQI falls back to a labelled CAMS grid estimate. Archived CPCB history snapshot: ${C.esc(C.fmtDateTime(latest.ts))} IST.</p>
          </div>
          <div class="card">
            <div class="card-title"><h3>Station map · CPCB monitor observations</h3><span class="badge observed">LIVE CPCB FEED</span></div>
            <div class="map" id="ovMap" role="application" aria-label="Map of monitoring stations coloured by latest CPCB monitor AQI"></div>
            <div id="ovLegend"></div>
            <p class="small muted" style="margin:8px 0 0">Click a marker to select that station everywhere in AtmoSyn. ${liveStations.length} stations with valid CPCB observations${liveStationsData.fetched_at ? " · fetched " + C.fmtDateTime(liveStationsData.fetched_at) + " UTC" : ""}. These are CPCB station observations; delayed and missing readings are excluded from the map.</p>
          </div>
        </section>

        <section class="section grid cols-2">
          <div>
            <div class="section-head"><h2>Environmental trends · ${C.esc(station.name.split(" - ")[0])}</h2><span class="subtitle">Daily means · last 90 days of observed data</span></div>
            <div class="card">
              <div class="chart-box"><canvas id="ovTrendChart" aria-label="Daily AQI and temperature trend chart"></canvas></div>
            </div>
          </div>
          <div>
            <div class="section-head"><h2>Weather ↔ air-quality insights</h2><span class="subtitle">Associations in observed daily data · not causation</span></div>
            <div class="insight-list">
              ${ins.map(i => insightHtml(i)).join("")}
            </div>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Weather forecast overview</h2><span class="subtitle">Next 24 hours hourly · 7-day outlook · live Open-Meteo</span></div>
          <div class="card"><div class="hourly-strip">${hourlyStripHtml(env, ctx.units)}</div></div>
          <div class="card" style="margin-top:12px"><div class="day-strip">${dailyStripHtml(env, ctx.units)}</div></div>
        </section>

        <section class="section grid sidebar">
          <div class="card">
            <div class="card-title"><h3>Important anomalies · recent high severity</h3><a class="small" href="#/anomalies">Open anomaly detection →</a></div>
            <div id="ovAnomalies"><div class="skeleton" style="height:70px"></div></div>
            <p class="small muted" style="margin:8px 0 0">Detected by Gaussian anomaly detection on causal pollution features. A statistical anomaly is not proof of an incident or a specific source.</p>
          </div>
          <div class="card">
            <div class="card-title"><h3>Most polluted and cleanest stations</h3><span class="badge observed">LIVE CPCB</span></div>
            <div class="grid cols-2">
              <div>
                <h4 class="small muted" style="text-transform:uppercase;letter-spacing:.06em">Most polluted now</h4>
                ${miniList(sortedObs.slice(0, 5))}
              </div>
              <div>
                <h4 class="small muted" style="text-transform:uppercase;letter-spacing:.06em">Cleanest now</h4>
                ${miniList([...sortedObs].reverse().slice(0, 5))}
              </div>
            </div>
          </div>
        </section>

        <div class="note small" style="margin-top:16px">
          <strong>Data kinds:</strong> live weather, selected-location CPCB observations come from the CPCB public live feed when fresh; CAMS estimates are a labelled fallback and forecast input. The national station map uses CPCB readings. Historical CPCB observations, station baselines and anomaly events remain from the research snapshot (${C.esc(C.fmtDateTime(ctx.manifest?.snapshot_time))} IST). XGBoost forecasts are live model predictions: the saved Nimbora trees run in the Worker on live Open-Meteo CAMS air-quality and weather inputs at request time. Automatic online retraining is not yet enabled. No value is replaced with a mock value when a source is unavailable.
        </div>`;

      // Charts
      registerPlugins();
      liveAirChart(body.querySelector("#ovAirChart"), env);
      createChart(body.querySelector("#ovTrendChart"), {
        type: "line",
        data: {
          labels: trendLabels,
          datasets: [
            lineDataset("Observed daily AQI", trendAqi, "#f59e0b", { tension: 0.3, pointRadius: 0, yAxisID: "y" }),
            lineDataset("Daily mean temperature (°C)", trendTemp, "#38bdf8", { tension: 0.3, pointRadius: 0, yAxisID: "y1" }),
          ],
        },
        options: {
          plugins: { legend: { position: "bottom" }, aqiBands: { enabled: true } },
          scales: {
            y: { title: { display: true, text: "AQI", color: "#64748b", font: { size: 11 } } },
            y1: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "°C", color: "#64748b", font: { size: 11 } } },
          },
        },
      });

      // Map
      const map = createMap(body.querySelector("#ovMap"), {
        points: liveStations, center: [22.5, 79.5], zoom: 5,
        colorFn: p => C.aqiColor(p.latest.aqi),
        radiusFn: p => 5 + Math.min(7, Number(p.latest.aqi || 0) / 70),
        tooltipFn: p => `${p.name.split(" - ")[0]} · AQI ${C.num(p.latest.aqi, 0)} (${p.latest.category})`,
        onClick: p => { if (p.id !== ctx.state.stationId) ctx.setStation(p.id); },
      });
      addAqiLegend(body.querySelector("#ovLegend"));
      body.querySelectorAll("[data-goto]").forEach(btn => btn.addEventListener("click", () => ctx.setStation(btn.dataset.goto)));
      if (station.lat !== null && station.lon !== null) {
        map.map.setView([station.lat, station.lon], 5);
      }

      // Recent important anomalies (loaded after main render)
      (async () => {
        const slot = body.querySelector("#ovAnomalies");
        try {
          const an = await api.anomalies();
          const rows = [];
          for (let i = 0; i < an.si.length; i++) {
            if (an.sev[i] === 2) rows.push({ i, ts: an.ts[i] });
          }
          rows.sort((a, b) => b.ts - a.ts);
          const top = rows.slice(0, 6);
          if (!top.length) { slot.innerHTML = `<div class="empty">No high-severity anomalies in the dataset.</div>`; return; }
          slot.innerHTML = C.tableHtml(
            ["Time (IST)", "Station", "AQI", "Score", "Label"],
            top.map(r => {
              const st = ctx.stations[an.si[r.i]];
              return [
                C.esc(C.fmtDateTime(C.hoursToIso(an.ts[r.i]))), st ? C.esc(st.name.split(" - ")[0]) + `<br><span class="muted tiny">${C.esc(st.city)}, ${C.esc(st.state)}</span>` : "–",
                `${C.num(an.aqi[r.i], 0)} ${categoryInline(an.cat[r.i])}`, C.num(an.score[r.i], 1),
                an.ep[r.i] ? "Sustained episode" : "Isolated reading",
              ];
            }),
            { numeric: [2, 3] }
          );
        } catch (error) {
          slot.innerHTML = `<div class="note warn">Anomaly data could not load: ${C.esc(error.message || "unavailable")}</div>`;
        }
      })();
    } catch (error) {
      console.error(error);
      body.innerHTML = C.errorHtml("Overview data is unavailable", error.message || "Live weather, air quality or model data could not be loaded. No guessed values are shown.");
      body.querySelector("[data-retry]")?.addEventListener("click", load);
    }
  };

  root.querySelector("#ovRefresh")?.addEventListener("click", load);
  await load();
}

function categoryInline(catIdx) {
  const cat = C.AQI_CATEGORIES[catIdx] || "Unavailable";
  return `<span class="muted tiny">${C.esc(cat)}</span>`;
}

function assocStrength(r) {
  const a = Math.abs(r);
  if (a >= 0.6) return "strong";
  if (a >= 0.3) return "moderate";
  if (a >= 0.1) return "weak";
  return "almost no";
}

function insightHtml(ins) {
  const { r, n } = ins.stat;
  if (r === null || r === undefined) {
    return `<div class="insight"><span class="i-icon">◌</span><div><strong>${C.esc(ins.title)}</strong><span>Not enough paired observations for this station to measure an association.</span></div></div>`;
  }
  const dir = r > 0 ? "positive" : "negative";
  const icon = Math.abs(r) < 0.1 ? "◌" : r > 0 ? "↗" : "↘";
  const nearZero = Math.abs(r) < 0.1;
  const sentence = nearZero
    ? `${ins.a} and ${ins.b} show almost no linear association in daily observations (r = ${r.toFixed(2)}, n = ${n.toLocaleString("en-IN")} days). Other factors dominate at this station.`
    : `${ins.a} and ${ins.b} have a ${assocStrength(r)} ${dir} association in daily observations (r = ${r.toFixed(2)}, n = ${n.toLocaleString("en-IN")} days). Days with higher ${ins.a} tend to have ${dir === "positive" ? "higher" : "lower"} ${ins.b}. This is an association, not proof of cause.`;
  return `<div class="insight"><span class="i-icon" aria-hidden="true">${icon}</span><div><strong>${C.esc(ins.title)} · r = ${r.toFixed(2)}</strong><span>${C.esc(sentence)}</span></div></div>`;
}

function miniList(list) {
  return `<div class="stack" style="gap:6px">${list.map(s => `
    <button class="suggestion-option" type="button" data-goto="${C.esc(s.id)}" style="border:1px solid var(--border);border-radius:10px;padding:7px 9px">
      <span class="loc-dot" style="background:${C.aqiColor(s.latest.aqi)};box-shadow:none"></span>
      <span class="suggestion-copy"><strong>${C.esc(s.name.split(" - ")[0])}</strong><small>${C.esc(s.city)}, ${C.esc(s.state)}</small></span>
      <span style="margin-left:auto;font-weight:750">${C.num(s.latest.aqi, 0)}</span>
    </button>`).join("")}</div>`;
}
