// Anomaly Detection - Nimbora Spike Intelligence (Gaussian anomaly detection, episodes, inspection).
import * as C from "../core.js";
import { api } from "../api.js";
import { createChart, lineDataset, registerPlugins } from "../charts.js";
import { createMap } from "../map.js";

const SEV_LABELS = ["low", "moderate", "high"];

export async function render(root, ctx) {
  root.innerHTML = `
    <div class="page-head">
      <div>
        <p class="eyebrow">Nimbora engine · spike intelligence</p>
        <h1>Anomaly Detection</h1>
        <p class="subtitle">Unusual pollution readings detected by Gaussian (normal-distribution) anomaly detection on causal pollution features. An anomaly is a statistical signal, not proof of an incident or of a specific emission source.</p>
      </div>
      <div class="flex"><a class="btn small" href="#/forecast">Forecast a station →</a></div>
    </div>
    <div id="anLoader">${C.loadingHtml("Loading anomaly events and episodes…")}</div>`;

  const holder = root.querySelector("#anLoader");
  let anomalies, episodes, meta;
  try {
    [anomalies, episodes, meta] = await Promise.all([api.anomalies(), api.episodes(), api.metrics()]);
  } catch (error) {
    holder.innerHTML = C.errorHtml("Anomaly data is unavailable", error.message || "The anomaly data files could not be loaded.");
    holder.querySelector("[data-retry]")?.addEventListener("click", () => render(root, ctx));
    return;
  }

  const stations = ctx.stations;
  let maxTs = -Infinity, minTs = Infinity;
  for (let i = 0; i < anomalies.ts.length; i++) {
    const t = anomalies.ts[i];
    if (t > maxTs) maxTs = t;
    if (t < minTs) minTs = t;
  }
  const maxDay = C.hoursToIso(maxTs).slice(0, 10);
  const minDay = C.hoursToIso(minTs).slice(0, 10);
  const defaultStart = C.hoursToIso(maxTs - 90 * 24).slice(0, 10);
  const state = {
    stateFilter: "All", cityFilter: "All", stationFilter: "All", severities: new Set([0, 1, 2]),
    start: defaultStart, end: maxDay, inspect: null,
  };
  const stateNames = [...new Set(stations.map(s => s.state))].sort();
  let mapRef = null;
  const historyCache = new Map();
  const getHistory = async (sid) => {
    if (!historyCache.has(sid)) historyCache.set(sid, await api.history(sid));
    return historyCache.get(sid);
  };

  function filtered() {
    const startH = C.isoToHours(state.start + " 00:00"), endH = C.isoToHours(state.end + " 23:59");
    const stateIdx = state.stateFilter === "All" ? null : state.stateFilter;
    const cityVal = state.cityFilter;
    const stationIdx = state.stationFilter === "All" ? null : Number(state.stationFilter);
    const rows = [];
    for (let i = 0; i < anomalies.si.length; i++) {
      const si = anomalies.si[i];
      const st = stations[si];
      if (!st) continue;
      if (stateIdx !== null && st.state !== stateIdx) continue;
      if (cityVal !== "All" && st.city !== cityVal) continue;
      if (stationIdx !== null && si !== stationIdx) continue;

      const sev = anomalies.sev[i];
      if (!state.severities.has(sev)) continue;
      const ts = anomalies.ts[i];
      if (ts < startH || ts > endH) continue;
      rows.push(i);
    }
    return rows;
  }

  function draw() {
    if (mapRef) { mapRef.remove(); mapRef = null; }
    const rows = filtered();
    const citySource = state.stateFilter === "All" ? stations : stations.filter(s => s.state === state.stateFilter);
    const cities = [...new Set(citySource.map(s => s.city))].sort();
    if (state.cityFilter !== "All" && !cities.includes(state.cityFilter)) state.cityFilter = "All";
    const stationSource = citySource.filter(s => state.cityFilter === "All" || s.city === state.cityFilter);
    const stationByIdx = stationSource.map(s => ({ idx: stations.indexOf(s), s })).sort((a, b) => a.s.name.localeCompare(b.s.name));

    const nHigh = rows.filter(i => anomalies.sev[i] === 2).length;
    const nEp = rows.filter(i => anomalies.ep[i] === 1).length;
    const affected = new Set(rows.map(i => anomalies.si[i]));

    // map aggregation
    const byStation = new Map();
    for (const i of rows) {
      const si = anomalies.si[i];
      if (!byStation.has(si)) byStation.set(si, { si, count: 0, maxScore: -Infinity, aqiSum: 0, aqiN: 0 });
      const b = byStation.get(si); b.count += 1;
      b.maxScore = Math.max(b.maxScore, anomalies.score[i]);
      if (anomalies.aqi[i] !== null) { b.aqiSum += anomalies.aqi[i]; b.aqiN += 1; }
    }
    const mapPoints = [...byStation.values()].map(b => ({ ...b, ...stations[b.si], meanAqi: b.aqiN ? b.aqiSum / b.aqiN : null }));
    const maxScoreAll = Math.max(...mapPoints.map(p => p.maxScore), 1);

    holder.innerHTML = `
      <section class="card" style="margin-bottom:14px">
        <div class="controls">
          <div class="field"><label for="anState">State</label><select id="anState"><option>All</option>${stateNames.map(s => `<option${s === state.stateFilter ? " selected" : ""}>${C.esc(s)}</option>`).join("")}</select></div>
          <div class="field"><label for="anCity">City</label><select id="anCity"><option>All</option>${cities.map(c => `<option${c === state.cityFilter ? " selected" : ""}>${C.esc(c)}</option>`).join("")}</select></div>
          <div class="field" style="flex:1 1 220px"><label for="anStation">Station</label><select id="anStation"><option value="All">All</option>${stationByIdx.map(({ idx, s }) => `<option value="${idx}"${state.stationFilter === String(idx) ? " selected" : ""}>${C.esc(s.name)} · ${C.esc(s.city)}</option>`).join("")}</select></div>
          <div class="field"><label for="anStart">Start date</label><input id="anStart" type="date" value="${state.start}" min="${minDay}" max="${maxDay}"></div>
          <div class="field"><label for="anEnd">End date</label><input id="anEnd" type="date" value="${state.end}" min="${minDay}" max="${maxDay}"></div>
          <div class="field"><span class="field-label">Severity</span><div class="check-group">${SEV_LABELS.map((s, i) => `<label><input type="checkbox" data-sev="${i}"${state.severities.has(i) ? " checked" : ""}> ${s}</label>`).join("")}</div></div>
          <button class="btn small" type="button" id="anFocus">Focus selected station</button>
        </div>
      </section>

      <div class="grid cols-5" style="margin-bottom:14px">
        <article class="card kpi"><span class="k-label">Flagged / notable readings</span><span class="k-value">${C.num(rows.length, 0)}</span><span class="k-sub">In filtered period</span></article>
        <article class="card kpi"><span class="k-label">Stations affected</span><span class="k-value">${C.num(affected.size, 0)}</span><span class="k-sub">Of ${stations.length} stations</span></article>
        <article class="card kpi"><span class="k-label">High severity</span><span class="k-value">${C.num(nHigh, 0)}</span><span class="k-sub">Score ≥ high threshold</span></article>
        <article class="card kpi"><span class="k-label">Inside sustained episodes</span><span class="k-value">${rows.length ? C.pct(nEp / rows.length, 0) : "n/a"}</span><span class="k-sub">≥ 6 consecutive hours at AQI ≥ 201</span></article>
        <article class="card kpi"><span class="k-label">Isolated unusual readings</span><span class="k-value">${C.num(rows.length - nEp, 0)}</span><span class="k-sub">Outside sustained runs</span></article>
      </div>

      <div class="note small" style="margin-bottom:14px"><strong>Event labels:</strong> <strong>Sustained pollution episode</strong> = the reading falls inside a run of at least 6 consecutive hours at AQI ≥ 201 (CPCB “Poor” or worse). <strong>Isolated unusual reading</strong> = statistical anomaly outside such a run. Isolated anomalies can come from sensor faults, a single bad record or genuine short spikes.</div>

      <section class="section grid sidebar">
        <div class="card">
          <div class="card-title"><h3>Stations with anomalous readings in the filtered period</h3><span class="badge forecast">GAUSSIAN SCORE</span></div>
          <div class="map" id="anMap" role="application" aria-label="Map of stations with anomalous readings"></div>
          <p class="small muted" style="margin:8px 0 0">Marker colour and size show the maximum anomaly score at each station in the filter. Higher score = more unusual compared with that station's 2023–2024 baseline.</p>
        </div>
        <div class="card">
          <div class="card-title"><h3>Anomaly timeline (events per day)</h3><span class="badge observed">OBSERVED</span></div>
          <div class="chart-box tall"><canvas id="anTimeline" aria-label="Stacked bar chart of anomalies per day by severity"></canvas></div>
        </div>
      </section>

      <section class="section">
        <div class="card">
          <div class="card-title"><h3>Event table</h3><button class="btn small" type="button" id="anDownload">⬇ Download anomaly events CSV</button></div>
          <div id="anTable"></div>
          <p class="small muted" style="margin:8px 0 0" id="anTableNote"></p>
        </div>
      </section>

      <section class="section grid sidebar">
        <div class="card">
          <div class="card-title"><h3>Inspect an event against the station baseline</h3></div>
          <div class="controls" style="margin-bottom:10px"><div class="field" style="flex:1 1 320px"><label for="anPick">Pick an event (top 50 ranked by anomaly score)</label><select id="anPick"></select></div></div>
          <div id="anInspect">${rows.length ? C.loadingHtml("Loading event context…") : `<div class="empty">No events match the filters.</div>`}</div>
        </div>
        <div class="stack">
          <div class="card">
            <div class="card-title"><h3>Detector &amp; evaluation</h3></div>
            <p class="small" style="margin-bottom:8px">${C.esc(meta.anomaly_eval?.algorithm || "Gaussian anomaly detection")}</p>
            <div class="grid cols-2">
              <article class="kpi pad-sm"><span class="k-label">Flag rate (contamination)</span><span class="k-value" style="font-size:1.15rem">${C.pct(meta.anomaly_eval?.contamination, 0)}</span><span class="k-sub">2025 calibration</span></article>
              <article class="kpi pad-sm"><span class="k-label">Training rows</span><span class="k-value" style="font-size:1.15rem">${C.num(meta.anomaly_eval?.n_train_samples, 0)}</span><span class="k-sub">2023–2024 only</span></article>
              <article class="kpi pad-sm"><span class="k-label">Heuristic precision</span><span class="k-value" style="font-size:1.15rem">${C.num(meta.anomaly_eval?.heuristic_reference_eval_2026?.precision, 3)}</span><span class="k-sub">2026 reference, not ground truth</span></article>
              <article class="kpi pad-sm"><span class="k-label">Heuristic recall</span><span class="k-value" style="font-size:1.15rem">${C.num(meta.anomaly_eval?.heuristic_reference_eval_2026?.recall, 3)}</span><span class="k-sub">F1 ${C.num(meta.anomaly_eval?.heuristic_reference_eval_2026?.f1, 3)}</span></article>
            </div>
            <details class="accordion" style="margin-top:10px"><summary>Model details &amp; features</summary>
              <p class="small">${C.esc(meta.anomaly_eval?.threshold_calibration || "")}</p>
              <p class="small">${C.esc(meta.anomaly_eval?.seasonality_and_causality || "")}</p>
              <div class="chips">${(meta.anomaly_eval?.features || []).map(f => `<span class="chip">${C.esc(f)}</span>`).join("")}</div>
              <p class="tiny muted" style="margin:8px 0 0">${C.esc(meta.anomaly_eval?.heuristic_reference_eval_2026?.note || "")} Rule: ${C.esc(meta.anomaly_eval?.heuristic_reference_eval_2026?.rule || "")}</p>
            </details>
          </div>
          <div class="card">
            <div class="card-title"><h3>Sustained pollution episodes · ${C.esc((ctx.station(state.stationFilter !== "All" ? stations[Number(state.stationFilter)]?.id : ctx.state.stationId) || {}).name || "selected station")}</h3></div>
            <div id="anEpisodes"></div>
          </div>
        </div>
      </section>

      <section class="section">
        <div class="card">
          <div class="card-title"><h3>Anomaly counts by station and year</h3><span class="badge snapshot">FULL DATASET</span></div>
          <div id="anCounts"></div>
          <p class="tiny muted" style="margin:8px 0 0">Gaussian (normal-distribution) anomaly detection, fitted on 2023–2024 only with 2% flag rate, causal features normalised per station. Counts use the full anomaly table, not the current filters.</p>
        </div>
      </section>`;

    // bind filters
    holder.querySelector("#anState").addEventListener("change", e => { state.stateFilter = e.target.value; state.cityFilter = "All"; state.stationFilter = "All"; state.inspect = null; draw(); });
    holder.querySelector("#anCity").addEventListener("change", e => { state.cityFilter = e.target.value; state.stationFilter = "All"; state.inspect = null; draw(); });
    holder.querySelector("#anStation").addEventListener("change", e => { state.stationFilter = e.target.value; state.inspect = null; draw(); });
    holder.querySelector("#anStart").addEventListener("change", e => { if (e.target.value) { state.start = e.target.value; state.inspect = null; draw(); } });
    holder.querySelector("#anEnd").addEventListener("change", e => { if (e.target.value) { state.end = e.target.value; state.inspect = null; draw(); } });
    holder.querySelectorAll("[data-sev]").forEach(cb => cb.addEventListener("change", () => {
      const v = Number(cb.dataset.sev);
      if (cb.checked) state.severities.add(v); else state.severities.delete(v);
      state.inspect = null; draw();
    }));
    holder.querySelector("#anFocus").addEventListener("click", () => {
      const s = ctx.activeStation();
      state.stateFilter = s.state; state.cityFilter = s.city;
      const idx = stations.indexOf(s); state.stationFilter = String(idx);
      state.severities = new Set([0, 1, 2]);
      state.start = defaultStart; state.end = maxDay; state.inspect = null;
      draw();
    });

    // map
    mapRef = createMap(holder.querySelector("#anMap"), {
      points: mapPoints, center: [22.5, 79.5], zoom: 5,
      colorFn: p => scoreColor(p.maxScore / maxScoreAll),
      radiusFn: p => 5 + Math.min(10, Math.log2(p.count + 1) * 1.8),
      tooltipFn: p => `${p.name.split(" - ")[0]} · ${p.count} events · max score ${p.maxScore.toFixed(1)} · mean AQI ${C.num(p.meanAqi, 0)}`,
      onClick: p => { if (!state.severities.has(anomalies.sev[rows.find(i => anomalies.si[i] === p.si)] ?? 0)) return; },
    });

    // timeline
    const dayMap = new Map();
    for (const i of rows) {
      const day = Math.floor(anomalies.ts[i] / 24);
      if (!dayMap.has(day)) dayMap.set(day, [0, 0, 0]);
      dayMap.get(day)[anomalies.sev[i]] += 1;
    }
    const days = [...dayMap.keys()].sort((a, b) => a - b);
    if (days.length > 180) {
      // aggregate to weeks for readability
    }
    createChart(holder.querySelector("#anTimeline"), {
      type: "bar",
      data: {
        labels: days.map(d => C.fmtDateShort(C.hoursToIso(d * 24))),
        datasets: [
          { label: "low", data: days.map(d => dayMap.get(d)[0]), backgroundColor: "#fbbf24" },
          { label: "moderate", data: days.map(d => dayMap.get(d)[1]), backgroundColor: "#f97316" },
          { label: "high", data: days.map(d => dayMap.get(d)[2]), backgroundColor: "#dc2626" },
        ],
      },
      options: {
        plugins: { legend: { position: "bottom" } },
        scales: { x: { stacked: true, ticks: { maxTicksLimit: 8 } }, y: { stacked: true, beginAtZero: true, title: { display: true, text: "Anomalous readings", color: "#64748b", font: { size: 11 } } } },
      },
    });

    // table top 400 by score
    const sorted = [...rows].sort((a, b) => anomalies.score[b] - anomalies.score[a]);
    const top = sorted.slice(0, 400);
    holder.querySelector("#anTable").innerHTML = C.tableHtml(
      ["Time (IST)", "Station", "City", "State", "AQI", "Category", "3 h change", "Score", "Severity", "Label"],
      top.map(i => {
        const st = stations[anomalies.si[i]];
        return [
          C.esc(C.fmtDateTime(C.hoursToIso(anomalies.ts[i]))), st ? C.esc(st.name) : "–", st ? C.esc(st.city) : "–", st ? C.esc(st.state) : "–",
          C.num(anomalies.aqi[i], 0), C.esc(C.AQI_CATEGORIES[anomalies.cat[i]] || "–"), C.num(anomalies.d3[i], 1),
          C.num(anomalies.score[i], 3), `<span class="badge ${anomalies.sev[i] === 2 ? "danger" : anomalies.sev[i] === 1 ? "forecast" : ""}">${SEV_LABELS[anomalies.sev[i]]}</span>`,
          anomalies.ep[i] ? "Sustained pollution episode" : "Isolated unusual reading",
        ];
      }),
      { numeric: [4, 6, 7], empty: "No anomaly events match the current filters." }
    );
    holder.querySelector("#anTableNote").textContent = `Showing top ${top.length} of ${C.num(rows.length, 0)} filtered anomalous readings, sorted by score. Download the full filtered table below.`;
    holder.querySelector("#anDownload").addEventListener("click", () => {
      const headers = ["station_id", "station_name", "city", "state", "time_ist", "aqi", "aqi_category", "aqi_diff_3h", "score", "severity", "event_label"];
      const out = sorted.map(i => {
        const st = stations[anomalies.si[i]];
        return [st?.id, st?.name, st?.city, st?.state, C.hoursToIso(anomalies.ts[i]), anomalies.aqi[i], C.AQI_CATEGORIES[anomalies.cat[i]], anomalies.d3[i], anomalies.score[i], SEV_LABELS[anomalies.sev[i]], anomalies.ep[i] ? "Sustained pollution episode" : "Isolated unusual reading"];
      });
      C.downloadCsv("atmosyn_anomaly_events.csv", headers, out);
    });

    // inspect
    const pick = holder.querySelector("#anPick");
    const inspectRows = sorted.slice(0, 50);
    pick.innerHTML = inspectRows.map((i, rank) => {
      const st = stations[anomalies.si[i]];
      return `<option value="${i}"${state.inspect === i ? " selected" : ""}>#${rank + 1} · ${C.fmtDateTime(C.hoursToIso(anomalies.ts[i]))} · ${C.esc(st?.name?.split(" - ")[0] || "")} · AQI ${C.num(anomalies.aqi[i], 0)} · score ${C.num(anomalies.score[i], 2)} · ${SEV_LABELS[anomalies.sev[i]]}</option>`;
    }).join("");
    pick.disabled = !inspectRows.length;
    pick.onchange = () => { state.inspect = Number(pick.value); drawInspect(Number(pick.value)); };
    if (inspectRows.length) {
      const chosen = inspectRows.includes(state.inspect) ? state.inspect : inspectRows[0];
      state.inspect = chosen;
      pick.value = String(chosen);
      drawInspect(chosen);
    } else {
      holder.querySelector("#anInspect").innerHTML = `<div class="empty">No events match the filters.</div>`;
    }

    // episodes for selected station
    const focusStation = state.stationFilter !== "All" ? stations[Number(state.stationFilter)] : ctx.activeStation();
    drawEpisodes(focusStation);
    drawCounts();
  }

  async function drawInspect(i) {
    const el = holder.querySelector("#anInspect");
    if (!el) return;
    const st = stations[anomalies.si[i]];
    const evTs = anomalies.ts[i];
    el.innerHTML = C.loadingHtml("Loading event context…");
    try {
      const hist = await getHistory(st.id);
      const base = hist.baseline;
      const aqiVal = anomalies.aqi[i];
      let pct = null;
      if (base && base.n > 0 && aqiVal !== null) {
        const clipped = Math.max(0, Math.min(500, Math.floor(aqiVal)));
        const below = base.hist.slice(0, clipped + 1).reduce((s, x) => s + x, 0);
        pct = (below / base.n) * 100;
      }
      const ctxHour = hist.hourly.ts;
      let chartNote = "", labels = [], vals = [], evLabelIdx = -1;
      if (evTs >= ctxHour[0] && evTs <= ctxHour[ctxHour.length - 1]) {
        const pts = [];
        for (let j = 0; j < ctxHour.length; j++) {
          if (ctxHour[j] >= evTs - 24 && ctxHour[j] <= evTs + 24) pts.push({ ts: ctxHour[j], aqi: hist.hourly.aqi[j] });
        }
        labels = pts.map(p => C.fmtDateShort(C.hoursToIso(p.ts)) + " " + C.fmtHour(C.hoursToIso(p.ts)));
        vals = pts.map(p => p.aqi);
        evLabelIdx = pts.findIndex(p => p.ts === evTs);
        chartNote = "Observed hourly AQI around the event (±24 h).";
      } else {
        const day = Math.floor(evTs / 24);
        const d = hist.daily;
        const pts = [];
        for (let j = 0; j < d.d.length; j++) if (d.d[j] >= day - 10 && d.d[j] <= day + 10) pts.push({ day: d.d[j], aqi: d.aqi[j] });
        labels = pts.map(p => C.fmtDateShort(C.dayToIso(p.day)));
        vals = pts.map(p => p.aqi);
        evLabelIdx = pts.findIndex(p => p.day === day);
        chartNote = "Observed daily mean AQI around the event (±10 days). Hourly detail is only available for the last 14 days of the snapshot, so older events use daily context.";
      }
      el.innerHTML = `
        <div class="grid cols-4" style="margin-bottom:10px">
          <article class="card kpi pad-sm"><span class="k-label">Anomaly score</span><span class="k-value" style="font-size:1.2rem">${C.num(anomalies.score[i], 3)}</span><span class="k-sub">Higher = more unusual</span></article>
          <article class="card kpi pad-sm"><span class="k-label">AQI at event</span><span class="k-value" style="font-size:1.2rem">${C.num(aqiVal, 0)}</span><span class="k-sub">${C.esc(C.AQI_CATEGORIES[anomalies.cat[i]] || "–")}</span></article>
          <article class="card kpi pad-sm"><span class="k-label">3-hour AQI change</span><span class="k-value" style="font-size:1.2rem">${anomalies.d3[i] >= 0 ? "+" : ""}${C.num(anomalies.d3[i], 0)}</span><span class="k-sub">AQI points</span></article>
          <article class="card kpi pad-sm"><span class="k-label">Event label</span><span class="k-value" style="font-size:.95rem">${anomalies.ep[i] ? "Sustained episode" : "Isolated reading"}</span><span class="k-sub">${C.esc(SEV_LABELS[anomalies.sev[i]])} severity · ${C.esc(st.name)}</span></article>
        </div>
        ${base && base.n ? `<p class="small" style="margin-bottom:8px">Baseline period (2023–2024, n = ${C.num(base.n, 0)} observed hours) for this station: mean <strong>${C.num(base.mean, 0)}</strong>, median <strong>${C.num(base.median, 0)}</strong>, 95th percentile <strong>${C.num(base.p95, 0)}</strong>. The event reading is at about the <strong>${pct === null ? "–" : pct.toFixed(1)}th percentile</strong> of the baseline.</p>` : `<p class="small muted">No 2023–2024 baseline observations are available for this station.</p>`}
        <div class="chart-box short"><canvas id="anEventChart" aria-label="Observed AQI around the event chart"></canvas></div>
        <p class="tiny muted" style="margin:6px 0 0">${C.esc(chartNote)} Why this matters: the anomaly score combines level, rate of change, recent variability, PM2.5/PM10 ratio, time of day, month and data gap. Review the surrounding measurements before calling it a pollution event; the data-quality checks flag implausible values separately.</p>`;
      createChart(el.querySelector("#anEventChart"), {
        type: "line",
        data: {
          labels,
          datasets: [{
            label: "Observed AQI", data: vals, borderColor: "#60a5fa", backgroundColor: "rgba(96,165,250,0.12)", fill: true, tension: 0.25,
            pointRadius: vals.map((_, k) => k === evLabelIdx ? 6 : 2),
            pointBackgroundColor: vals.map((_, k) => k === evLabelIdx ? "#dc2626" : "#60a5fa"),
          }],
        },
        options: { plugins: { legend: { display: false }, aqiBands: { enabled: true } }, scales: { y: { title: { display: true, text: "Observed AQI", color: "#64748b", font: { size: 11 } } } } },
      });
    } catch (error) {
      el.innerHTML = `<div class="note warn">Event context is unavailable: ${C.esc(error.message || "history could not load")}</div>`;
    }
  }

  function drawEpisodes(st) {
    const el = holder.querySelector("#anEpisodes");
    if (!el || !st) return;
    const si = stations.indexOf(st);
    const rows = [];
    for (let i = 0; i < episodes.si.length; i++) {
      if (episodes.si[i] !== si) continue;
      rows.push(i);
    }
    rows.sort((a, b) => episodes.start[b] - episodes.start[a]);
    el.innerHTML = C.tableHtml(["Start (IST)", "End (IST)", "Duration (h)", "Peak AQI", "Mean AQI"], rows.slice(0, 50).map(i => [
      C.esc(C.fmtDateTime(C.hoursToIso(episodes.start[i]))), C.esc(C.fmtDateTime(C.hoursToIso(episodes.end[i]))),
      C.num(episodes.dur[i], 0), C.num(episodes.peak[i], 0), C.num(episodes.mean[i], 1),
    ]), { numeric: [2, 3, 4], empty: "No sustained episode (≥ 6 h at AQI ≥ 201) at this station." }) +
      `<p class="tiny muted" style="margin:6px 0 0">${rows.length} sustained episode(s) at ${C.esc(st.name)}. Rule: at least 6 consecutive hours at AQI ≥ 201 (CPCB “Poor” or worse).</p>`;
  }

  function drawCounts() {
    const el = holder.querySelector("#anCounts");
    const counts = new Map();
    for (let i = 0; i < anomalies.si.length; i++) {
      const st = stations[anomalies.si[i]];
      if (!st) continue;
      const year = C.hoursToIso(anomalies.ts[i]).slice(0, 4);
      const key = anomalies.si[i];
      if (!counts.has(key)) counts.set(key, { st, years: new Map(), total: 0 });
      const c = counts.get(key);
      c.years.set(year, (c.years.get(year) || 0) + 1); c.total += 1;
    }
    const rows = [...counts.values()].sort((a, b) => b.total - a.total).slice(0, 25);
    el.innerHTML = C.tableHtml(["Station", "State", "2023", "2024", "2025", "2026", "Total"], rows.map(c => [
      C.esc(c.st.name), C.esc(c.st.state), C.num(c.years.get("2023") || 0, 0), C.num(c.years.get("2024") || 0, 0),
      C.num(c.years.get("2025") || 0, 0), C.num(c.years.get("2026") || 0, 0), C.num(c.total, 0),
    ]), { numeric: [2, 3, 4, 5, 6] });
  }

  registerPlugins();
  draw();
}

function scoreColor(frac) {
  const t = Math.max(0, Math.min(1, frac));
  // light amber -> deep red
  const r = Math.round(251 - t * 80), g = Math.round(191 - t * 160), b = Math.round(36 - t * 10);
  return `rgb(${r},${g},${b})`;
}
