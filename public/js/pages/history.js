// Historical Data - observed station history, patterns, episodes, recurring windows and downloads.
import * as C from "../core.js";
import { api } from "../api.js";
import { createChart, lineDataset, registerPlugins } from "../charts.js";
import { createMap } from "../map.js";

const state = {
  variable: "aqi", agg: "Daily", startDay: null, endDay: null,
  pollutants: ["pm25", "pm10", "no2", "o3"], mapRef: null,
};

export async function render(root, ctx) {
  const station = ctx.activeStation();
  const snapDay = C.isoDayToIndex(ctx.manifest.snapshot_time);
  if (state.startDay === null) { state.startDay = snapDay - 365; state.endDay = snapDay; }
  state.startDay = Math.min(state.startDay, snapDay);
  state.endDay = Math.min(state.endDay, snapDay);
  root.innerHTML = `
    <div class="page-head">
      <div>
        <p class="eyebrow">Nimbora engine · historical analytics</p>
        <h1>Historical Data</h1>
        <p class="subtitle">Observed time series, patterns, high-pollution episodes and recurring windows for <strong>${C.esc(station.name)}</strong> (${C.esc(station.city)}, ${C.esc(station.state)}). All values are measurements, not predictions.</p>
      </div>
      <div class="flex"><a class="btn small" href="#/forecast">Forecast this station →</a></div>
    </div>
    <div id="hiBody">${C.loadingHtml("Loading station history…")}</div>`;

  const body = root.querySelector("#hiBody");
  const load = async () => {
    body.innerHTML = C.loadingHtml("Loading station history…");
    if (state.mapRef) { state.mapRef.remove(); state.mapRef = null; }
    try {
      const [hist, episodes, hp] = await Promise.all([api.history(station.id), api.episodes().catch(() => null), api.highPollution().catch(() => null)]);
      const sIdx = ctx.stations.indexOf(station);
      const d = hist.daily;
      const lastDay = d.d.length ? d.d[d.d.length - 1] : snapDay;
      const startDay = Math.max(0, Math.min(state.startDay, lastDay));
      const endDay = Math.max(startDay, Math.min(state.endDay, lastDay));
      const meta = C.POLLUTANT_META[state.variable];
      const minDate = C.dayToIso(0), maxDate = C.dayToIso(snapDay);

      // ---- trend series -------------------------------------------------------
      const aggSeries = () => {
        if (state.agg === "Hourly") {
          const h = hist.hourly;
          const lo = startDay * 24, hi = (endDay + 1) * 24 - 1;
          const labels = [], vals = [];
          for (let i = 0; i < h.ts.length; i++) {
            if (h.ts[i] >= lo && h.ts[i] <= hi && h[state.variable][i] !== null) {
              labels.push(C.fmtDateShort(C.hoursToIso(h.ts[i])) + " " + C.fmtHour(C.hoursToIso(h.ts[i])));
              vals.push(h[state.variable][i]);
            }
          }
          return { labels, values: vals, note: "Hourly observed values are available for the last 14 days of the snapshot. Missing hours are gaps, not interpolated. Choose Daily, Weekly or Monthly for the full 2023–2026 archive." };
        }
        const buckets = new Map();
        for (let i = 0; i < d.d.length; i++) {
          const day = d.d[i];
          if (day < startDay || day > endDay) continue;
          const val = d[state.variable][i];
          if (val === null) continue;
          let key, label;
          if (state.agg === "Daily") { key = day; label = C.fmtDateShort(C.dayToIso(day)); }
          else if (state.agg === "Weekly") { key = Math.floor(day / 7); label = C.fmtDateShort(C.dayToIso(key * 7)); }
          else { const dt = new Date(C.TS0 + day * 86400000); key = dt.getUTCFullYear() * 12 + dt.getUTCMonth(); label = C.MONTHS[dt.getUTCMonth()] + " " + dt.getUTCFullYear(); }
          if (!buckets.has(key)) buckets.set(key, { label, sum: 0, n: 0 });
          const b = buckets.get(key); b.sum += Number(val); b.n += 1;
        }
        const rows = [...buckets.entries()].sort((a, b) => a[0] - b[0]);
        return { labels: rows.map(r => r[1].label), values: rows.map(r => r[1].sum / r[1].n), note: `${state.agg} mean of observed hourly values. Gaps mean missing observations; no interpolation is applied across long gaps.` };
      };
      const series = aggSeries();

      // coverage stats
      let expectedHours = 0, observedHours = 0, longestGapDays = 0, run = 0, weighted = 0, weightedN = 0;
      const dailyRows = [];
      for (let i = 0; i < d.d.length; i++) {
        const day = d.d[i];
        if (day < startDay || day > endDay) continue;
        expectedHours += 24;
        const n = d.aqi_n[i] || 0;
        observedHours += n;
        if (n > 0) run = 0; else { run += 1; longestGapDays = Math.max(longestGapDays, run); }
        const v = d[state.variable][i];
        if (v !== null && n > 0) { weighted += Number(v) * n; weightedN += n; }
        dailyRows.push(i);
      }
      const rangeMean = weightedN ? weighted / weightedN : null;

      // episode + high-pollution tables
      let epRows = [];
      if (episodes) {
        const lo = startDay * 24, hi = (endDay + 1) * 24 - 1;
        for (let i = 0; i < episodes.si.length; i++) {
          if (episodes.si[i] !== sIdx) continue;
          if (episodes.start[i] > hi || episodes.end[i] < lo) continue;
          epRows.push(i);
        }
        epRows.sort((a, b) => episodes.start[b] - episodes.start[a]);
      }
      const hpRows = [];
      if (hp) {
        for (let i = 0; i < hp.si.length; i++) if (hp.si[i] === sIdx) hpRows.push(i);
      }
      const hpTop = [...hpRows].sort((a, b) => hp.pps[b] - hp.pps[a] || hp.aqi[b] - hp.aqi[a]).slice(0, 12);
      const hpGrid = new Map();
      for (const i of hpRows) hpGrid.set(`${hp.m[i]}-${hp.h[i]}`, hp.pps[i]);

      body.innerHTML = `
        <div class="card pad-sm" style="margin-bottom:14px">
          <div class="controls">
            <div class="field" style="max-width:190px"><label for="hiVar">Variable</label><select id="hiVar">${["aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3"].map(v => `<option value="${v}"${v === state.variable ? " selected" : ""}>${C.esc(C.POLLUTANT_META[v].label)} (${C.esc(C.POLLUTANT_META[v].unit)})</option>`).join("")}</select></div>
            <div class="field" style="max-width:170px"><label for="hiAgg">Trend aggregation</label><select id="hiAgg">${["Daily", "Weekly", "Monthly", "Hourly"].map(a => `<option${a === state.agg ? " selected" : ""}>${a}</option>`).join("")}</select></div>
            <div class="field" style="max-width:180px"><label for="hiStart">Start date</label><input id="hiStart" type="date" value="${C.dayToIso(startDay)}" min="${minDate}" max="${maxDate}"></div>
            <div class="field" style="max-width:180px"><label for="hiEnd">End date</label><input id="hiEnd" type="date" value="${C.dayToIso(endDay)}" min="${minDate}" max="${maxDate}"></div>
            <span class="badge observed">CPCB OBSERVED</span>
            <span class="badge snapshot">Snapshot ${C.esc(C.fmtDateTime(ctx.manifest.snapshot_time))} IST</span>
          </div>
          <p class="tiny muted" style="margin:8px 0 0">Coverage: ${C.num(hist.rows.hourly_total, 0)} hourly slots in the panel, ${C.num(hist.rows.observed_aqi, 0)} observed AQI hours (2023–2026). Daily/weekly/monthly trends use daily means of observed hours across the full archive; hourly detail covers the last 14 days of the snapshot.</p>
        </div>

        <section class="section">
          <div class="section-head"><h2>Trend · ${C.esc(meta.label)}</h2><span class="subtitle">${C.esc(station.name)} · observed values only</span></div>
          <div class="card">
            <div class="chart-box tall"><canvas id="hiTrend" aria-label="Historical trend chart"></canvas></div>
            <p class="small muted" style="margin:8px 0 0">${C.esc(series.note)}</p>
            <div class="grid cols-4" style="margin-top:10px">
              <article class="card kpi pad-sm"><span class="k-label">Hours in range</span><span class="k-value" style="font-size:1.25rem">${C.num(expectedHours, 0)}</span><span class="k-sub">Expected hourly slots</span></article>
              <article class="card kpi pad-sm"><span class="k-label">Observed fraction</span><span class="k-value" style="font-size:1.25rem">${expectedHours ? C.pct(Math.min(1, observedHours / expectedHours), 1) : "–"}</span><span class="k-sub">${C.num(observedHours, 0)} observed AQI-hours</span></article>
              <article class="card kpi pad-sm"><span class="k-label">Longest gap</span><span class="k-value" style="font-size:1.25rem">${longestGapDays ? longestGapDays + " day(s)" : "None"}</span><span class="k-sub">Consecutive days without AQI observations</span></article>
              <article class="card kpi pad-sm"><span class="k-label">Range mean</span><span class="k-value" style="font-size:1.25rem">${C.num(rangeMean, 1)}</span><span class="k-sub">${C.esc(meta.label)} weighted by observed hours</span></article>
            </div>
            <details class="accordion"><summary>Daily summary table (min, max, mean, median, variability, observed hours) · last 31 days in range</summary>
              ${C.tableHtml(["Date", "Min", "Max", "Mean", "Std (variability)", "Observed hours"], dailyRows.slice(-31).reverse().map(i => [
                C.esc(C.dayToIso(d.d[i])), C.num(d.aqi_min[i], 0), C.num(d.aqi_max[i], 0), C.num(d.aqi[i], 1), C.num(d.aqi_std[i], 1), C.num(d.aqi_n[i], 0),
              ]), { numeric: [1, 2, 3, 4, 5], empty: "No daily observations in the selected range." })}
            </details>
          </div>
        </section>

        <section class="section">
          <div class="card">
            <div class="controls" style="margin-bottom:10px">
              <span class="field-label" style="align-self:center">Compare pollutants (daily mean)</span>
              <div class="check-group">${["pm25", "pm10", "no2", "o3", "so2", "co", "nh3"].map(p => `<label><input type="checkbox" data-pol="${p}"${state.pollutants.includes(p) ? " checked" : ""}> ${C.esc(C.POLLUTANT_META[p].label)}</label>`).join("")}</div>
            </div>
            <div class="chart-box"><canvas id="hiPollChart" aria-label="Pollutant comparison chart"></canvas></div>
            <p class="small muted" style="margin:8px 0 0">Units differ by pollutant (PM/NO₂/O₃/SO₂/NH₃ in µg/m³, CO in mg/m³). Compare time patterns, not absolute heights, across units.</p>
          </div>
        </section>

        <section class="section grid cols-2">
          <div class="card">
            <div class="card-title"><h3>Distribution · ${C.esc(meta.label)} (full period)</h3><span class="badge snapshot">2023–2026 HOURLY</span></div>
            <div class="chart-box short"><canvas id="hiDistChart" aria-label="Distribution histogram"></canvas></div>
            <p class="small muted" style="margin:8px 0 0" id="hiDistNote"></p>
          </div>
          <div class="card">
            <div class="card-title"><h3>Pollutant correlation matrix (daily means)</h3><span class="badge observed">PEARSON r</span></div>
            <div id="hiCorr"></div>
            <p class="small muted" style="margin:8px 0 0">Pearson correlation of daily means (full period, minimum 10 days per pair). Correlation describes co-movement; it does not show that one pollutant causes another.</p>
          </div>
        </section>

        <section class="section grid cols-2">
          <div class="card">
            <div class="card-title"><h3>Hour-of-day pattern (AQI)</h3><span class="badge observed">FULL PERIOD HOURLY</span></div>
            <div class="chart-box short"><canvas id="hiHourChart" aria-label="Mean AQI by hour of day chart"></canvas></div>
            <p class="tiny muted" style="margin:6px 0 0">Mean observed AQI by hour of day (IST) over all available hourly observations for this station.</p>
          </div>
          <div class="card">
            <div class="card-title"><h3>Day-of-week pattern (AQI)</h3><span class="badge observed">FULL PERIOD HOURLY</span></div>
            <div class="chart-box short"><canvas id="hiDowChart" aria-label="Mean AQI by weekday chart"></canvas></div>
            <p class="tiny muted" style="margin:6px 0 0">Mean observed AQI by weekday over all available hourly observations for this station.</p>
          </div>
        </section>

        <section class="section">
          <div class="card">
            <div class="card-title"><h3>Monthly summary</h3><span class="badge observed">OBSERVED HOURS ONLY</span></div>
            <div class="table-scroll" style="max-height:320px">
              ${C.tableHtml(["Year", "Month", "Hours", "Mean AQI", "Median AQI", "Max AQI", "Share AQI ≥ 201"], (hist.patterns.monthly || []).slice().reverse().map(m => [
                m.year, C.esc(m.month_name), C.num(m.hours, 0), C.num(m.mean, 1), C.num(m.median, 1), C.num(m.max, 0), C.pct(m.poor_plus_share, 1),
              ]), { numeric: [0, 2, 3, 4, 5, 6] })}
            </div>
            <p class="tiny muted" style="margin:6px 0 0">Monthly statistics use observed hours only; months with sparse coverage should be read with care.</p>
          </div>
        </section>

        <section class="section">
          <div class="card">
            <div class="card-title"><h3>High-pollution episodes · ${C.esc(station.name.split(" - ")[0])}</h3><span class="badge forecast">AQI ≥ 201 FOR ≥ 6 H</span></div>
            ${C.tableHtml(["Start (IST)", "End (IST)", "Duration (h)", "Peak AQI", "Mean AQI"], epRows.slice(0, 50).map(i => [
              C.esc(C.fmtDateTime(C.hoursToIso(episodes.start[i]))), C.esc(C.fmtDateTime(C.hoursToIso(episodes.end[i]))),
              C.num(episodes.dur[i], 0), C.num(episodes.peak[i], 0), C.num(episodes.mean[i], 1),
            ]), { numeric: [2, 3, 4], empty: "No sustained episode (≥ 6 h at AQI ≥ 201) at this station in the selected range." })}
            <p class="tiny muted" style="margin:6px 0 0">Sustained episode rule: at least 6 consecutive hours at AQI ≥ 201 (CPCB “Poor” or worse). ${epRows.length} episode(s) in the selected range; top 50 shown.</p>
          </div>
        </section>

        <section class="section">
          <div class="card">
            <div class="card-title"><h3>Recurring high-pollution time windows · ${C.esc(station.name.split(" - ")[0])}</h3><span class="badge observed">2023–2026</span></div>
            <div class="grid sidebar">
              <div>
                <h4>Share of observed hours with AQI ≥ 201 by month and hour</h4>
                <div id="hiHpHeat"></div>
              </div>
              <div>
                <h4>Top recurring windows</h4>
                ${C.tableHtml(["Window", "Share of hours AQI ≥ 201", "Mean AQI", "Observed hours"], hpTop.map(i => [
                  `${C.MONTHS[hp.m[i] - 1]} ${String(hp.h[i]).padStart(2, "0")}:00–59`, C.pct(hp.pps[i], 1), C.num(hp.aqi[i], 1), C.num(hp.n[i], 0),
                ]), { numeric: [1, 2, 3], empty: "No high-pollution window data for this station." })}
                <p class="tiny muted" style="margin:6px 0 0">Computed only where historical coverage exists; sparse cells should not be over-interpreted.</p>
              </div>
            </div>
          </div>
        </section>

        <section class="section">
          <div class="card">
            <div class="card-title"><h3>Station location</h3><span class="badge snapshot">${station.lat !== null ? Number(station.lat).toFixed(4) + ", " + Number(station.lon).toFixed(4) : "No coordinates"}</span></div>
            <div class="map short" id="hiMap" role="application" aria-label="Station location map"></div>
          </div>
        </section>

        <section class="section">
          <div class="card">
            <div class="card-title"><h3>Download filtered historical data</h3></div>
            <div class="flex">
              <button class="btn small" type="button" id="hiDlDaily">⬇ Download daily history CSV (full range, all variables)</button>
              <button class="btn small" type="button" id="hiDlHourly">⬇ Download hourly history CSV (last 14 days, all variables)</button>
            </div>
            <p class="tiny muted" style="margin:8px 0 0">Daily CSV: ${C.num(dailyRows.length, 0)} daily rows in the selected range with observed daily means, AQI min/max/std and observed hour counts. Hourly CSV: ${C.num(hist.hourly.ts.length, 0)} hourly rows (last 14 days of the snapshot) with observed CPCB pollutants and station weather. Empty cells are missing observations. Column meanings are documented in docs/atmosyn_data_contracts.md.</p>
          </div>
        </section>`;

      // ---- charts ---------------------------------------------------------------
      registerPlugins();
      createChart(body.querySelector("#hiTrend"), {
        type: "line",
        data: { labels: series.labels, datasets: [lineDataset(`${meta.label} (${meta.unit})`, series.values, "#f59e0b", { tension: 0.25, pointRadius: series.values.length < 40 ? 2 : 0, fill: true, fillColor: "rgba(245,158,11,0.1)" })] },
        options: { plugins: { legend: { display: false }, aqiBands: { enabled: state.variable === "aqi" && state.agg !== "Hourly" } }, scales: { y: { title: { display: true, text: `${meta.label} (${meta.unit})`, color: "#64748b", font: { size: 11 } } } } },
      });

      const drawPollChart = () => {
        const cols = state.pollutants.length ? state.pollutants : ["pm25"];
        const seriesByPol = {};
        for (const p of cols) {
          const buckets = new Map();
          for (let i = 0; i < d.d.length; i++) {
            const day = d.d[i];
            if (day < startDay || day > endDay || d[p][i] === null) continue;
            const key = Math.floor(day / 7) * 7;
            if (!buckets.has(key)) buckets.set(key, { sum: 0, n: 0 });
            const b = buckets.get(key); b.sum += Number(d[p][i]); b.n += 1;
          }
          seriesByPol[p] = buckets;
        }
        const keys = [...new Set(cols.flatMap(p => [...seriesByPol[p].keys()]))].sort((a, b) => a - b);
        createChart(body.querySelector("#hiPollChart"), {
          type: "line",
          data: {
            labels: keys.map(k => C.fmtDateShort(C.dayToIso(k))),
            datasets: cols.map((p, i) => lineDataset(C.POLLUTANT_META[p].label, keys.map(k => { const b = seriesByPol[p].get(k); return b ? b.sum / b.n : null; }), ["#2dd4bf", "#60a5fa", "#f59e0b", "#a78bfa", "#f472b6", "#34d399", "#fb7185"][i % 7], { tension: 0.25, pointRadius: 0 })),
          },
          options: { plugins: { legend: { position: "bottom" } }, scales: { x: { ticks: { maxTicksLimit: 8 } }, y: { title: { display: true, text: "Weekly mean (source units)", color: "#64748b", font: { size: 11 } } } } },
        });
      };
      drawPollChart();

      const dist = hist.dist?.[state.variable];
      if (dist) {
        const mids = dist.edges.slice(0, -1).map((e, i) => ((e + dist.edges[i + 1]) / 2).toFixed(dist.edges[dist.edges.length - 1] < 10 ? 1 : 0));
        createChart(body.querySelector("#hiDistChart"), {
          type: "bar",
          data: { labels: mids, datasets: [{ label: "Observed hours", data: dist.counts, backgroundColor: "rgba(96,165,250,0.65)", borderRadius: 2 }] },
          options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { maxTicksLimit: 8 }, title: { display: true, text: `${meta.label} (${meta.unit})`, color: "#64748b", font: { size: 10 } } }, y: { title: { display: true, text: "Observed hours", color: "#64748b", font: { size: 10 } } } } },
        });
        body.querySelector("#hiDistNote").textContent = `n = ${dist.n.toLocaleString("en-IN")} observed hours (full period) · mean ${C.num(dist.mean, 1)} · median ${C.num(dist.median, 1)} · p95 ${C.num(dist.p95, 1)} · max ${C.num(dist.max, 1)}. Histogram uses all observed hourly values for this station.`;
      } else {
        body.querySelector("#hiDistChart").parentElement.innerHTML = `<div class="empty">No distribution data for this variable.</div>`;
      }

      // correlation heatmap
      const corr = hist.corr || { cols: [], matrix: {} };
      const corrEl = body.querySelector("#hiCorr");
      if (corr.cols.length) {
        const head = `<div class="hm-label"></div>${corr.cols.map(c => `<div class="hm-head">${C.esc(C.POLLUTANT_META[c]?.label || c)}</div>`).join("")}`;
        const cells = corr.cols.map(r => `<div class="hm-label">${C.esc(C.POLLUTANT_META[r]?.label || r)}</div>${corr.cols.map(c => {
          const v = corr.matrix[r]?.[c];
          const color = v === null || v === undefined ? "var(--surface-3)" : v >= 0 ? `rgba(220,38,38,${Math.min(0.85, Math.abs(v))})` : `rgba(37,99,235,${Math.min(0.85, Math.abs(v))})`;
          const fg = v !== null && Math.abs(v) > 0.55 ? "#fff" : "var(--text)";
          return `<div class="hm-cell" style="background:${color};color:${fg}" title="${C.esc(r)} vs ${C.esc(c)}: r = ${v ?? "–"}">${v === null || v === undefined ? "" : Number(v).toFixed(2)}</div>`;
        }).join("")}`).join("");
        corrEl.innerHTML = `<div class="heatmap" style="grid-template-columns:64px repeat(${corr.cols.length}, minmax(34px,1fr))">${head}${cells}</div>`;
      } else {
        corrEl.innerHTML = `<div class="empty">Not enough daily observations for a correlation matrix.</div>`;
      }

      // hour / dow patterns
      const hpData = hist.patterns;
      createChart(body.querySelector("#hiHourChart"), {
        type: "bar",
        data: { labels: Array.from({ length: 24 }, (_, i) => `${String(i).padStart(2, "0")}:00`), datasets: [{ label: "Mean AQI", data: hpData.hour.mean, backgroundColor: "rgba(245,158,11,0.65)", borderRadius: 3 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Hour of day (IST)", color: "#64748b", font: { size: 10 } } }, y: { title: { display: true, text: "Mean observed AQI", color: "#64748b", font: { size: 10 } } } } },
      });
      createChart(body.querySelector("#hiDowChart"), {
        type: "bar",
        data: { labels: C.DOW, datasets: [{ label: "Mean AQI", data: hpData.dow.mean, backgroundColor: "rgba(96,165,250,0.65)", borderRadius: 3 }] },
        options: { plugins: { legend: { display: false } }, scales: { y: { title: { display: true, text: "Mean observed AQI", color: "#64748b", font: { size: 10 } } } } },
      });

      // recurring heatmap 12 x 24
      const hmEl = body.querySelector("#hiHpHeat");
      if (hpRows.length) {
        const head = `<div class="hm-label"></div>${Array.from({ length: 24 }, (_, h) => `<div class="hm-head">${h % 3 === 0 ? h : ""}</div>`).join("")}`;
        const cells = C.MONTHS.map((mName, mi) => `<div class="hm-label">${mName}</div>${Array.from({ length: 24 }, (_, h) => {
          const v = hpGrid.get(`${mi + 1}-${h}`);
          const alpha = v === undefined ? 0 : Math.min(0.9, v * 1.15);
          return `<div class="hm-cell" style="background:${v === undefined ? "var(--surface-3)" : `rgba(220,38,38,${alpha})`};color:${alpha > 0.55 ? "#fff" : "var(--text)"}" title="${mName} ${String(h).padStart(2, "0")}:00 IST: ${v === undefined ? "no data" : (v * 100).toFixed(1) + "% of hours at AQI ≥ 201"}">${v === undefined ? "" : Math.round(v * 100)}</div>`;
        }).join("")}`).join("");
        hmEl.innerHTML = `<div class="heatmap" style="grid-template-columns:44px repeat(24, minmax(18px,1fr))">${head}${cells}</div><p class="tiny muted" style="margin:6px 0 0">Cell values: % of observed hours with AQI ≥ 201 (blank = no data). Hour labels every 3 hours (IST).</p>`;
      } else {
        hmEl.innerHTML = `<div class="empty">No recurring high-pollution window data for this station.</div>`;
      }

      // map
      state.mapRef = createMap(body.querySelector("#hiMap"), {
        points: station.lat !== null ? [{ ...station, latest: ctx.latest[station.id] }] : [], center: station.lat !== null ? [station.lat, station.lon] : [22.5, 79.5], zoom: station.lat !== null ? 9 : 5,
        colorFn: p => C.aqiColor(p.latest?.aqi), radiusFn: () => 10,
        tooltipFn: p => `${p.name} · latest observed AQI ${C.num(p.latest?.aqi, 0)}`,
      });

      // bindings
      body.querySelector("#hiVar").addEventListener("change", e => { state.variable = e.target.value; load(); });
      body.querySelector("#hiAgg").addEventListener("change", e => { state.agg = e.target.value; load(); });
      body.querySelector("#hiStart").addEventListener("change", e => { if (e.target.value) { state.startDay = C.isoDayToIndex(e.target.value); load(); } });
      body.querySelector("#hiEnd").addEventListener("change", e => { if (e.target.value) { state.endDay = C.isoDayToIndex(e.target.value); load(); } });
      body.querySelectorAll("[data-pol]").forEach(cb => cb.addEventListener("change", () => {
        const checked = [...body.querySelectorAll("[data-pol]:checked")].map(x => x.dataset.pol);
        if (!checked.length) { cb.checked = true; C.toast("Keep at least one pollutant selected."); return; }
        state.pollutants = checked; drawPollChart();
      }));
      body.querySelector("#hiDlDaily").addEventListener("click", () => {
        const headers = ["station_id", "station_name", "state", "city", "date", "aqi_mean", "aqi_min", "aqi_max", "aqi_std", "aqi_observed_hours", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "at", "rh", "ws", "wd", "rf"];
        C.downloadCsv(`atmosyn_history_daily_${station.id}.csv`, headers, dailyRows.map(i => [
          station.id, station.name, station.state, station.city, C.dayToIso(d.d[i]), d.aqi[i], d.aqi_min[i], d.aqi_max[i], d.aqi_std[i], d.aqi_n[i],
          d.pm25[i], d.pm10[i], d.no2[i], d.so2[i], d.co[i], d.o3[i], d.nh3[i], d.at[i], d.rh[i], d.ws[i], d.wd[i], d.rf[i],
        ]));
      });
      body.querySelector("#hiDlHourly").addEventListener("click", () => {
        const headers = ["station_id", "station_name", "state", "city", "timestamp_ist", "aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "at", "rh", "ws", "wd", "rf"];
        const h = hist.hourly;
        C.downloadCsv(`atmosyn_history_hourly_${station.id}.csv`, headers, h.ts.map((t, i) => [
          station.id, station.name, station.state, station.city, C.hoursToIso(t),
          h.aqi[i], h.pm25[i], h.pm10[i], h.no2[i], h.so2[i], h.co[i], h.o3[i], h.nh3[i], h.at[i], h.rh[i], h.ws[i], h.wd[i], h.rf[i],
        ]));
      });
    } catch (error) {
      console.error(error);
      body.innerHTML = C.errorHtml("Historical data is unavailable", error.message || "The station history file could not be loaded.");
      body.querySelector("[data-retry]")?.addEventListener("click", load);
    }
  };

  await load();
}
