// Air Quality Intelligence - live CPCB monitor AQI with CAMS fallback, Plan My Day, national city map and Station Explorer.
import * as C from "../core.js";
import { api } from "../api.js";
import { createChart, lineDataset, registerPlugins, destroyCharts } from "../charts.js";
import { createMap, addAqiLegend } from "../map.js";
import { fetchLive, airHeroHtml, bestAirWindows, liveAirChart, statusBadge } from "../live.js";

const POLL_KEYS = ["pm25", "pm10", "no2", "so2", "co", "o3", "nh3"];
const POLL_UNITS = { pm25: "µg/m³", pm10: "µg/m³", no2: "µg/m³", so2: "µg/m³", co: "mg/m³", o3: "µg/m³", nh3: "µg/m³" };

export async function render(root, ctx) {
  root.innerHTML = `
    <div class="page-head">
      <div>
        <p class="eyebrow">Nimbora engine · air-quality intelligence</p>
        <h1>Air Quality Intelligence</h1>
        <p class="subtitle">Current AQI from CPCB monitors where fresh station readings are available, with clearly labelled CAMS fallback estimates, at <strong>${C.esc(ctx.liveLabel())}</strong>. The 24-hour outlook is modelled, the Plan My Day cleaner-time finder, the national city map and the Station Explorer for 350 CPCB monitoring stations.</p>
      </div>
      <div class="flex">
        <button class="btn small" type="button" id="airRefresh">Refresh live data</button>
        <a class="btn small" href="#/forecast">XGBoost station forecast →</a>
      </div>
    </div>
    <div id="airLive">${C.loadingHtml("Loading live air quality…")}</div>
    <div id="airCities"></div>
    <div id="airExplorer"></div>
    <section class="section">
      <details class="accordion"><summary>What do the AQI colours mean? (CPCB National AQI)</summary>
        ${C.tableHtml(["Category", "AQI range", "What it means"], C.AQI_CATEGORIES.map((c, i) => [C.categoryPill(c), C.AQI_RANGES[i], C.esc(C.AQI_ADVICE[c])]))}
        <p class="small muted" style="margin:8px 0 0">Categories follow the CPCB National Air Quality Index (India, 0–500 scale). Current AQI prefers measured CPCB station readings. CAMS grid estimates are used only as a labelled fallback when fresh CPCB data is unavailable; forecasts remain modelled values.</p>
      </details>
    </section>`;

  const liveEl = root.querySelector("#airLive");
  const loadLive = async () => {
    liveEl.innerHTML = C.loadingHtml("Loading live air quality…");
    try {
      const { env } = await fetchLive(ctx);
      const air = env.airQuality;
      const cur = env.current || {};
      if (!air) {
        liveEl.innerHTML = `<div class="note warn">${C.esc(env.airQualityError || "Live air-quality data is not available for this location.")} No value is shown instead of a guess.</div>`;
        return;
      }
      const fc = air.forecast || [];
      const bw2 = bestAirWindows(fc, 2);
      const meanFc = fc.length ? fc.reduce((s, r) => s + Number(r.aqi), 0) / fc.length : null;
      const peakRow = fc.length ? fc.reduce((a, b) => Number(b.aqi) > Number(a.aqi) ? b : a) : null;
      const diff = meanFc !== null ? meanFc - air.aqi : null;
      const trend = diff === null ? null : diff > 10 ? "rising" : diff < -10 ? "falling" : "steady";
      const now = air.now || {};
      const weatherLine = `Weather now at this location: ${C.fmtTemp(cur.temperature_2m, ctx.units)} (${C.esc(cur.description || "")}), humidity ${C.num(cur.relative_humidity_2m, 0)}%, wind ${C.num(cur.wind_speed_10m, 1)} km/h ${C.windDir(cur.wind_direction_10m)}, rain now ${C.num(cur.precipitation, 1)} mm.`;

      liveEl.innerHTML = `
        <section class="hero">
          <div class="hero-grid" style="grid-template-columns:1.1fr 1fr 1fr">
            ${airHeroHtml(env)}
            <div class="hero-block">
              <div class="label">Weather at this location now</div>
              <div style="font-size:1.5rem;font-weight:750;margin-top:6px">${C.fmtTemp(cur.temperature_2m, ctx.units)} <span style="font-size:1rem;opacity:.8">· ${C.esc(cur.description || "")}</span></div>
              <div class="meta">Feels like ${C.fmtTemp(cur.apparent_temperature, ctx.units)} · humidity ${C.num(cur.relative_humidity_2m, 0)}%</div>
              <div class="meta">Wind ${C.num(cur.wind_speed_10m, 1)} km/h ${C.windDir(cur.wind_direction_10m)} · rain now ${C.num(cur.precipitation, 1)} mm</div>
              <div class="meta" style="margin-top:8px">${statusBadge(env)}</div>
            </div>
            <div class="hero-block">
              <div class="label">Next 24 h outlook · live CAMS</div>
              <div style="font-size:1.5rem;font-weight:750;margin-top:6px">Mean AQI ${C.num(meanFc, 0)}</div>
              <div class="meta">Expected peak <strong style="color:#fff">${C.num(peakRow?.aqi, 0)}</strong>${peakRow ? ` at ${C.esc(C.fmtHour(peakRow.time))} IST` : ""}</div>
              <div class="meta">Trend vs now: <strong style="color:#fff">${trend ? trend[0].toUpperCase() + trend.slice(1) : "–"}</strong> (${diff === null ? "–" : (diff >= 0 ? "+" : "") + C.num(diff, 0)} AQI)</div>
              ${bw2 ? `<div class="meta">Cleanest 2 h: <strong style="color:#fff">${C.esc(C.fmtHour(bw2.best.start))}–${C.esc(C.fmtHour(bw2.best.end))}</strong> (mean ${C.num(bw2.best.aqi, 0)}, ${C.esc(bw2.best.category)})</div>` : ""}
            </div>
          </div>
        </section>

        <section class="section">
          <div class="section-head"><h2>Pollutants now</h2><span class="subtitle">${air.data_kind === "cpcb_observed" ? "CPCB monitor pollutant metrics" : "CAMS modelled concentrations (fallback)"} · CO in mg/m³, others in µg/m³</span></div>
          <div class="grid cols-6">
            ${POLL_KEYS.map(k => `<article class="card kpi"><span class="k-label">${C.esc(C.POLLUTANT_META[k].label)}</span><span class="k-value">${C.num(now[k], k === "co" ? 2 : 1)}</span><span class="k-sub">${POLL_UNITS[k]}${air.prominent === k ? " · prominent pollutant" : ""}</span></article>`).join("")}
            <article class="card kpi"><span class="k-label">Prominent pollutant</span><span class="k-value" style="font-size:1.2rem">${C.esc((air.prominent || "n/a").toUpperCase())}</span><span class="k-sub">${air.data_kind === "cpcb_observed" ? "Reported with CPCB station AQI" : "CAMS-derived prominent pollutant"}</span></article>
          </div>
        </section>

        <section class="section grid sidebar">
          <div class="card">
            <div class="card-title"><h3>Live AQI · last 24 h and next 24 h</h3><span class="badge forecast">CAMS FORECAST</span></div>
            <div class="chart-box"><canvas id="airChart" aria-label="Live air quality chart"></canvas></div>
            <p class="small caption muted" style="margin:8px 0 0">${C.esc(weatherLine)}</p>
          </div>
          <div class="card" id="planCard"></div>
        </section>`;

      registerPlugins();
      liveAirChart(liveEl.querySelector("#airChart"), env);

      // ---- Plan My Day --------------------------------------------------------
      const plan = { duration: 2, startFrom: 0 };
      const planEl = liveEl.querySelector("#planCard");
      const renderPlan = () => {
        const buffer = plan.startFrom;
        const baseMs = C.isoToHours(air.updated) * 3600000 + C.TS0;
        const minTime = new Date(baseMs + buffer * 3600000).toISOString().slice(0, 16).replace("T", " ");
        const eligible = (air.forecast || []).filter(r => r.time >= minTime).slice(0, 24);
        const bw = bestAirWindows(eligible, plan.duration);
        if (!bw) {
          planEl.innerHTML = `<div class="card-title"><h3>Plan My Day</h3></div><div class="empty">Not enough forecast hours left for this start time. Choose another option.</div>
            <div class="controls" style="margin-top:10px">
              <div class="field"><label for="planDur">Outdoor activity duration</label><select id="planDur">${[1, 2, 3, 4].map(d => `<option value="${d}"${d === plan.duration ? " selected" : ""}>${d} hour${d > 1 ? "s" : ""}</option>`).join("")}</select></div>
              <div class="field"><label for="planStart">Start searching from</label><select id="planStart">${["Now", "After 6 hours", "After 12 hours"].map((s, i) => `<option value="${i}"${i === plan.startFrom ? " selected" : ""}>${s}</option>`).join("")}</select></div>
            </div>`;
          bindPlan();
          return;
        }
        const best = bw.best, worst = bw.worst;
        const color = C.AQI_COLORS[best.category] || C.AQI_COLORS.Unavailable;
        const fg = ["Good", "Satisfactory", "Moderate"].includes(best.category) ? "#0f172a" : "#ffffff";
        planEl.innerHTML = `
          <div class="card-title"><h3>Plan My Day</h3><span class="badge forecast">LIVE FORECAST</span></div>
          <p class="small muted" style="margin:0 0 8px">Pick a cleaner time for outdoor activity in the next 24 hours.</p>
          <div class="controls" style="margin-bottom:10px">
            <div class="field"><label for="planDur">Outdoor activity duration</label><select id="planDur">${[1, 2, 3, 4].map(d => `<option value="${d}"${d === plan.duration ? " selected" : ""}>${d} hour${d > 1 ? "s" : ""}</option>`).join("")}</select></div>
            <div class="field"><label for="planStart">Start searching from</label><select id="planStart">${["Now", "After 6 hours", "After 12 hours"].map((s, i) => `<option value="${i}"${i === plan.startFrom ? " selected" : ""}>${s}</option>`).join("")}</select></div>
          </div>
          <div class="note ok" style="margin-bottom:10px">
            <div class="small muted" style="text-transform:uppercase;letter-spacing:.06em;font-weight:750">Best ${plan.duration}-hour window</div>
            <div style="font-size:1.5rem;font-weight:800;letter-spacing:-.02em;margin:2px 0">${C.esc(C.fmtHour(best.start))}–${C.esc(C.fmtHour(best.end))} <span style="font-size:.85rem;font-weight:600;color:var(--text-2)">· ${C.esc(C.fmtDay(best.start))} IST</span></div>
            <span class="pill-cat" style="background:${color};color:${fg};display:inline-block;padding:2px 10px;border-radius:999px;font-weight:700;font-size:.8rem">${C.esc(best.category)} · mean AQI ${C.num(best.aqi, 0)}</span>
            <p class="small" style="margin:6px 0 0">${C.esc(C.AQI_ADVICE[best.category])}</p>
          </div>
          <div class="grid cols-2" style="margin-bottom:10px">
            <article class="card kpi pad-sm"><span class="k-label">AQI right now</span><span class="k-value" style="font-size:1.25rem">${C.num(air.aqi, 0)}</span><span class="k-sub">${C.esc(air.category)}</span></article>
            <article class="card kpi pad-sm"><span class="k-label">Highest ${plan.duration} h window</span><span class="k-value" style="font-size:1.25rem">${C.num(worst.aqi, 0)}</span><span class="k-sub">${C.esc(C.fmtHour(worst.start))}–${C.esc(C.fmtHour(worst.end))} IST</span></article>
          </div>
          <div class="table-scroll" style="max-height:220px">
            ${C.tableHtml(["Rank", "Start", "End", "Mean AQI", "Peak", "Category"], bw.rows.slice(0, 12).map((w, i) => [
              i + 1, C.esc(C.fmtDay(w.start)) + " " + C.esc(C.fmtHour(w.start)), C.esc(C.fmtHour(w.end)),
              C.num(w.aqi, 0), C.num(w.peak, 0), C.categoryPill(w.category),
            ]), { numeric: [0, 3, 4] })}
          </div>
          <p class="tiny muted" style="margin:8px 0 0">Windows are ranked by mean live forecast AQI. General information, not medical advice. Follow local health advisories, especially with a heart or lung condition. Live forecast: CAMS via Open-Meteo · updated ${C.esc(C.fmtDateTime(air.updated))} IST.</p>`;
        bindPlan();
      };
      const bindPlan = () => {
        planEl.querySelector("#planDur")?.addEventListener("change", e => { plan.duration = Number(e.target.value); renderPlan(); });
        planEl.querySelector("#planStart")?.addEventListener("change", e => { plan.startFrom = Number(e.target.value); renderPlan(); });
      };
      renderPlan();
    } catch (error) {
      console.error(error);
      liveEl.innerHTML = C.errorHtml("Live air quality is unavailable", error.message || "Open-Meteo could not be reached. No guessed values are shown.");
      liveEl.querySelector("[data-retry]")?.addEventListener("click", loadLive);
    }
  };

  // ---- national live city map ------------------------------------------------
  const citiesEl = root.querySelector("#airCities");
  const loadCities = async () => {
    citiesEl.innerHTML = `<section class="section"><div class="section-head"><h2>Air quality across major cities</h2><span class="badge live">LIVE CAMS</span></div><div class="skeleton" style="height:260px"></div></section>`;
    try {
      const data = await api.majorCities();
      const cities = data.cities.filter(c => c.aqi !== null);
      if (!cities.length) { citiesEl.innerHTML = `<section class="section"><div class="note warn">Live city air quality is not available right now.</div></section>`; return; }
      const sorted = [...cities].sort((a, b) => b.aqi - a.aqi);
      citiesEl.innerHTML = `
        <section class="section">
          <div class="section-head"><h2>Air quality across major cities</h2><span class="subtitle">Live CAMS-derived CPCB-style AQI estimates at ${cities.length} Indian cities · updated ${C.esc(C.fmtDateTime(cities[0].updated))} IST</span></div>
          <div class="grid sidebar">
            <div class="card"><div class="map" id="cityMap" role="application" aria-label="Map of live AQI in major Indian cities"></div><div id="cityLegend"></div>
              <p class="small muted" style="margin:8px 0 0">Live modelled AQI for major cities. Click a city to use its coordinates and nearest monitoring station.</p></div>
            <div class="grid" style="grid-template-columns:1fr;align-content:start">
              <div class="card"><div class="card-title"><h3>Most polluted right now</h3></div>
                ${C.tableHtml(["City", "AQI", "Category"], sorted.slice(0, 7).map(c => [C.esc(c.city), C.num(c.aqi, 0), C.categoryPill(c.category)]), { numeric: [1], hidden: true })}
              </div>
              <div class="card"><div class="card-title"><h3>Cleanest right now</h3></div>
                ${C.tableHtml(["City", "AQI", "Category"], [...sorted].reverse().slice(0, 6).map(c => [C.esc(c.city), C.num(c.aqi, 0), C.categoryPill(c.category)]), { numeric: [1] })}
              </div>
            </div>
          </div>
          <p class="small muted" style="margin:8px 0 0">CAMS atmospheric model via Open-Meteo. AQI is calculated from rolling 24 h / 8 h pollutant averages and CPCB minimum-coverage rules. Values are gridded model estimates and can differ from official CPCB monitors.</p>
        </section>`;
      const cityMap = createMap(citiesEl.querySelector("#cityMap"), {
        points: cities.map(c => ({ ...c, lat: c.lat, lon: c.lon })), center: [22.5, 79.5], zoom: 5,
        colorFn: p => C.aqiColor(p.aqi), radiusFn: p => 6 + Math.min(7, Number(p.aqi) / 70),
        tooltipFn: p => `${p.city} · AQI ${C.num(p.aqi, 0)} (${p.category})`,
        popupFn: p => `<strong>${C.esc(p.city)}</strong><br>CPCB AQI ${C.num(p.aqi, 0)} · ${C.esc(p.category)}<br>PM2.5 ${C.num(p.pm25, 1)} µg/m³ · PM10 ${C.num(p.pm10, 1)} µg/m³<br><a href="#" data-city-lat="${p.lat}" data-city-lon="${p.lon}" data-city-name="${C.esc(p.city)}">Use this city for live data</a>`,
      });
      addAqiLegend(citiesEl.querySelector("#cityLegend"));
      citiesEl.querySelectorAll("[data-city-lat]").forEach(a => a.addEventListener("click", async e => {
        e.preventDefault();
        const lat = Number(a.dataset.cityLat), lon = Number(a.dataset.cityLon), name = a.dataset.cityName;
        let nearest = null;
        try { nearest = (await api.nearestStations(lat, lon, 1)).results?.[0]; } catch { /* ignore */ }
        if (nearest) ctx.state.stationId = nearest.id;
        ctx.setPlace({ name, admin1: "", country: "India", latitude: lat, longitude: lon });
        if (ctx.state.stationId) {
          window.history.replaceState(null, "", `${location.pathname}?station=${encodeURIComponent(ctx.state.stationId)}${location.hash}`);
          document.getElementById("stationSelect").value = ctx.state.stationId;
        }
        ctx.updateTopbar();
        ctx.rerender();
      }));
    } catch (error) {
      citiesEl.innerHTML = `<section class="section"><div class="note warn">Live city air quality could not load: ${C.esc(error.message || "unavailable")}. Open the Station Explorer below for the saved CPCB station map.</div></section>`;
    }
  };

  // ---- Station Explorer ------------------------------------------------------
  const explorerEl = root.querySelector("#airExplorer");
  const renderExplorer = async () => {
    explorerEl.innerHTML = `<section class="section"><div class="section-head"><h2>Station Explorer</h2><span class="subtitle">Search, inspect and compare 350 CPCB monitoring stations</span></div>${C.loadingHtml("Loading station explorer…")}</section>`;
    const stations = ctx.stations;
    const latest = ctx.latest;
    const ex = {
      search: "", selected: ctx.state.stationId, variable: "aqi", agg: "Daily",
      startDay: null, endDay: null,
      compare: [],
      nearLat: null, nearLon: null,
    };
    const histCache = new Map();
    const getHistory = async (id) => {
      if (!histCache.has(id)) histCache.set(id, await api.history(id));
      return histCache.get(id);
    };
    const state = ctx.station();
    ex.startDay = C.isoDayToIndex(ctx.manifest.snapshot_time) - 90;
    ex.endDay = C.isoDayToIndex(ctx.manifest.snapshot_time);
    ex.nearLat = state?.lat ?? 28.6139; ex.nearLon = state?.lon ?? 77.209;
    const defaults = [ctx.state.stationId];
    for (const nm of ["Anand Vihar, Delhi - DPCC", "Pusa, Delhi - DPCC", "Worli, Mumbai - MPCB"]) {
      const s = stations.find(x => x.name === nm);
      if (s && !defaults.includes(s.id) && defaults.length < 3) defaults.push(s.id);
    }
    ex.compare = defaults;

    let explorerMap = null;
    let compareChart = null;
    let trendChart = null;

    const draw = () => {
      if (explorerMap) { explorerMap.remove(); explorerMap = null; }
      destroyCharts(explorerEl);
      const st = ctx.station(ex.selected) || state;
      const list = stations
        .filter(s => !ex.search || (s.name + " " + s.city + " " + s.state).toLowerCase().includes(ex.search.toLowerCase()))
        .sort((a, b) => a.state.localeCompare(b.state) || a.name.localeCompare(b.name));
      const snapDay = C.isoDayToIndex(ctx.manifest.snapshot_time);
      const minDate = C.dayToIso(0), maxDate = C.dayToIso(snapDay);
      explorerEl.innerHTML = `
        <section class="section">
          <div class="section-head"><h2>Station Explorer</h2><span class="subtitle">Search, inspect and compare monitoring stations. Station-level data does not describe street-level exposure.</span></div>
          <div class="grid wide-left">
            <div class="stack">
              <div class="card pad-sm">
                <div class="field"><label for="exSearch">Search station by name, city or state</label><input id="exSearch" type="search" value="${C.esc(ex.search)}" placeholder="e.g. Delhi, Mumbai, Pusa…"></div>
                <div class="table-scroll" style="max-height:250px;margin-top:8px">
                  ${C.tableHtml(["Station", "City", "State", "AQI coverage"], list.map(s => [
                    `<button class="btn small" type="button" data-pick="${C.esc(s.id)}" style="${s.id === ex.selected ? "border-color:var(--accent);color:var(--accent)" : ""}">${C.esc(s.name)}</button>`,
                    C.esc(s.city), C.esc(s.state), C.pct(s.covall, 0),
                  ]), { numeric: [3], empty: "No stations match the search." })}
                </div>
                <p class="small muted" style="margin:6px 0 0">${list.length} of ${stations.length} stations shown.</p>
              </div>
              <div class="card">
                <div class="card-title"><h3>Selected station · ${C.esc(st.name)}</h3><span class="badge observed">CPCB NETWORK</span></div>
                <div class="grid cols-4">
                  <article class="kpi"><span class="k-label">Station ID</span><span class="k-value" style="font-size:1.05rem">${C.esc(st.id)}</span><span class="k-sub">${C.esc(st.operator)}</span></article>
                  <article class="kpi"><span class="k-label">Coordinates</span><span class="k-value" style="font-size:1.05rem">${st.lat !== null ? Number(st.lat).toFixed(4) + ", " + Number(st.lon).toFixed(4) : "Unavailable"}</span><span class="k-sub">${C.esc(st.city)}, ${C.esc(st.state)}</span></article>
                  <article class="kpi"><span class="k-label">Latest observed AQI</span><span class="k-value">${C.num(latest[st.id]?.aqi, 0)}</span><span class="k-sub">${C.esc(latest[st.id]?.category || "–")} · ${C.esc(C.fmtDateTime(latest[st.id]?.ts))} IST</span></article>
                  <article class="kpi"><span class="k-label">Freshness (dataset clock)</span><span class="k-value" style="font-size:1.15rem">${C.esc((C.freshnessOf(latest[st.id]?.ts, ctx.manifest.snapshot_time) || "unavailable"))}</span><span class="k-sub">Coverage Jan 2023–Nov 2026: ${C.pct(st.covall, 0)}</span></article>
                </div>
                <div class="controls" style="margin-top:10px">
                  <div class="field"><label for="exVar">Variable</label><select id="exVar">${["aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3"].map(v => `<option value="${v}"${v === ex.variable ? " selected" : ""}>${C.esc(C.POLLUTANT_META[v].label)}</option>`).join("")}</select></div>
                  <div class="field"><label for="exAgg">Aggregation</label><select id="exAgg">${["Daily", "Weekly", "Monthly", "Hourly"].map(a => `<option value="${a}"${a === ex.agg ? " selected" : ""}>${a}</option>`).join("")}</select></div>
                  <div class="field"><label for="exStart">Start date</label><input id="exStart" type="date" value="${C.dayToIso(ex.startDay)}" min="${minDate}" max="${maxDate}"></div>
                  <div class="field"><label for="exEnd">End date</label><input id="exEnd" type="date" value="${C.dayToIso(ex.endDay)}" min="${minDate}" max="${maxDate}"></div>
                </div>
                <div class="chart-box" style="margin-top:10px"><canvas id="exTrendChart" aria-label="Station historical trend chart"></canvas></div>
                <div id="exStats" class="grid cols-4" style="margin-top:10px"></div>
                <p class="tiny muted" style="margin:8px 0 0">Observed values only; gaps are missing observations. Daily/Weekly/Monthly use the full 2023–2026 daily archive. Hourly detail is available for the last 14 days of the snapshot.</p>
                <details class="accordion"><summary>Daily summary table (min, max, mean, variability, observed hours)</summary><div id="exDaily"></div></details>
              </div>
            </div>
            <div class="stack">
              <div class="card"><div class="card-title"><h3>Station map</h3><span class="badge observed">LATEST OBSERVED</span></div>
                <div class="map" id="exMap" role="application" aria-label="Station map"></div><div id="exLegend"></div></div>
              <div class="card">
                <div class="card-title"><h3>Compare stations</h3></div>
                <div class="check-group" id="exCompare" style="max-height:170px;overflow-y:auto;border:1px solid var(--border);border-radius:10px;padding:8px">
                  ${stations.filter(s => s.lat !== null).sort((a, b) => a.state.localeCompare(b.state) || a.name.localeCompare(b.name)).map(s => `<label title="${C.esc(s.name)} · ${C.esc(s.city)}"><input type="checkbox" value="${C.esc(s.id)}"${ex.compare.includes(s.id) ? " checked" : ""}${!ex.compare.includes(s.id) && ex.compare.length >= 4 ? " disabled" : ""}><span>${C.esc(s.name.split(" - ")[0])} <span class="muted tiny">${C.esc(s.city)}</span></span></label>`).join("")}
                </div>
                <div id="exCompareBody" style="margin-top:8px"></div>
              </div>
              <div class="card">
                <div class="card-title"><h3>Nearest monitoring stations</h3></div>
                <div class="controls">
                  <div class="field"><label for="exLat">Latitude</label><input id="exLat" type="number" step="0.0001" value="${Number(ex.nearLat).toFixed(4)}"></div>
                  <div class="field"><label for="exLon">Longitude</label><input id="exLon" type="number" step="0.0001" value="${Number(ex.nearLon).toFixed(4)}"></div>
                  <button class="btn" type="button" id="exNearBtn">Find nearest</button>
                </div>
                <div id="exNearBody" style="margin-top:8px"></div>
                <p class="tiny muted" style="margin:8px 0 0">The nearest monitoring station is not necessarily representative of the air at the chosen point. Stations are sparse; station data cannot establish street-level exposure.</p>
              </div>
            </div>
          </div>
        </section>`;

      // bind controls
      const rerender = () => { draw(); };
      explorerEl.querySelector("#exSearch").addEventListener("input", C.debounce(e => { ex.search = e.target.value.trim(); draw(); }, 250));
      explorerEl.querySelector("#exSearch").focus();
      const searchInput = explorerEl.querySelector("#exSearch");
      searchInput.setSelectionRange(searchInput.value.length, searchInput.value.length);
      explorerEl.querySelectorAll("[data-pick]").forEach(btn => btn.addEventListener("click", () => {
        ex.selected = btn.dataset.pick;
        if (ex.selected !== ctx.state.stationId) ctx.setStation(ex.selected, { rerender: false });
        ex.nearLat = ctx.station()?.lat ?? ex.nearLat; ex.nearLon = ctx.station()?.lon ?? ex.nearLon;
        draw();
      }));
      explorerEl.querySelector("#exVar").addEventListener("change", e => { ex.variable = e.target.value; draw(); });
      explorerEl.querySelector("#exAgg").addEventListener("change", e => { ex.agg = e.target.value; draw(); });
      explorerEl.querySelector("#exStart").addEventListener("change", e => { if (e.target.value) { ex.startDay = C.isoDayToIndex(e.target.value); draw(); } });
      explorerEl.querySelector("#exEnd").addEventListener("change", e => { if (e.target.value) { ex.endDay = C.isoDayToIndex(e.target.value); draw(); } });
      explorerEl.querySelectorAll("#exCompare input").forEach(cb => cb.addEventListener("change", () => {
        const checked = [...explorerEl.querySelectorAll("#exCompare input:checked")].map(x => x.value);
        if (checked.length > 4) { cb.checked = false; C.toast("Select up to 4 stations to compare."); return; }
        ex.compare = checked;
        draw();
      }));
      explorerEl.querySelector("#exNearBtn").addEventListener("click", async () => {
        const lat = Number(explorerEl.querySelector("#exLat").value), lon = Number(explorerEl.querySelector("#exLon").value);
        if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) { C.toast("Enter valid latitude and longitude."); return; }
        ex.nearLat = lat; ex.nearLon = lon;
        await loadNearest();
      });

      // map
      explorerMap = createMap(explorerEl.querySelector("#exMap"), {
        points: stations.filter(s => s.lat !== null).map(s => ({ ...s, latest: latest[s.id] })),
        center: st.lat !== null ? [st.lat, st.lon] : [22.5, 79.5], zoom: st.lat !== null ? 7 : 5,
        colorFn: p => C.aqiColor(p.latest?.aqi), radiusFn: p => p.id === ex.selected ? 8 : 5,
        tooltipFn: p => `${p.name.split(" - ")[0]} · AQI ${C.num(p.latest?.aqi, 0)}`,
        onClick: p => { ex.selected = p.id; if (p.id !== ctx.state.stationId) ctx.setStation(p.id, { rerender: false }); ex.nearLat = p.lat; ex.nearLon = p.lon; draw(); },
      });
      addAqiLegend(explorerEl.querySelector("#exLegend"));

      loadTrend(st.id);
      loadCompare();
      if (explorerEl.querySelector("#exNearBody").innerHTML === "") loadNearest();
    };

    const aggSeries = (hist, variable, agg, startDay, endDay) => {
      if (agg === "Hourly") {
        const h = hist.hourly;
        const lo = startDay * 24, hi = (endDay + 1) * 24 - 1;
        const pts = [];
        for (let i = 0; i < h.ts.length; i++) {
          if (h.ts[i] >= lo && h.ts[i] <= hi && h[variable][i] !== null) pts.push([C.hoursToIso(h.ts[i]), h[variable][i]]);
        }
        return { labels: pts.map(p => C.fmtDateShort(p[0]) + " " + C.fmtHour(p[0])), values: pts.map(p => p[1]), note: "Hourly observed values (last 14 days of the snapshot). Missing hours are gaps, not interpolated." };
      }
      const d = hist.daily;
      const buckets = new Map();
      for (let i = 0; i < d.d.length; i++) {
        const day = d.d[i];
        if (day < startDay || day > endDay) continue;
        const val = d[variable][i];
        if (val === null) continue;
        let key, label;
        if (agg === "Daily") { key = day; label = C.fmtDateShort(C.dayToIso(day)); }
        else if (agg === "Weekly") { key = Math.floor(day / 7); label = "Week of " + C.fmtDateShort(C.dayToIso(key * 7)); }
        else { const ms = C.TS0 + day * 86400000; const dt = new Date(ms); key = dt.getUTCFullYear() * 12 + dt.getUTCMonth(); label = C.MONTHS[dt.getUTCMonth()] + " " + dt.getUTCFullYear(); }
        if (!buckets.has(key)) buckets.set(key, { label, sum: 0, n: 0 });
        const b = buckets.get(key); b.sum += Number(val); b.n += 1;
      }
      const rows = [...buckets.entries()].sort((a, b) => a[0] - b[0]);
      return { labels: rows.map(r => r[1].label), values: rows.map(r => r[1].sum / r[1].n), note: `${agg} mean of observed values.` };
    };

    const loadTrend = async (sid) => {
      const statsEl = explorerEl.querySelector("#exStats");
      const dailyEl = explorerEl.querySelector("#exDaily");
      if (!statsEl) return;
      try {
        const hist = await getHistory(sid);
        const startDay = Math.max(0, Math.min(ex.startDay, ex.endDay));
        const endDay = Math.min(hist.daily.d[hist.daily.d.length - 1] ?? ex.endDay, Math.max(ex.startDay, ex.endDay));
        const series = aggSeries(hist, ex.variable, ex.agg, startDay, endDay);
        const canvas = explorerEl.querySelector("#exTrendChart");
        if (canvas) {
          createChart(canvas, {
            type: "line",
            data: { labels: series.labels, datasets: [lineDataset(`${C.POLLUTANT_META[ex.variable].label} (${C.POLLUTANT_META[ex.variable].unit})`, series.values, "#f59e0b", { tension: 0.25, pointRadius: series.values.length < 40 ? 2 : 0, fill: true, fillColor: "rgba(245,158,11,0.1)" })] },
            options: { plugins: { legend: { display: false }, aqiBands: { enabled: ex.variable === "aqi" } }, scales: { y: { title: { display: true, text: C.POLLUTANT_META[ex.variable].label, color: "#64748b", font: { size: 11 } } } } },
          });
        }
        // stats
        const d = hist.daily;
        let expectedHours = 0, observedHours = 0, longestGapDays = 0, run = 0, weightedSum = 0;
        const rowsDaily = [];
        for (let i = 0; i < d.d.length; i++) {
          const day = d.d[i];
          if (day < startDay || day > endDay) continue;
          expectedHours += 24;
          const n = d.aqi_n[i] || 0;
          observedHours += n;
          if (n > 0) { run = 0; } else { run += 1; longestGapDays = Math.max(longestGapDays, run); }
          const val = d[ex.variable][i];
          if (val !== null && n > 0) weightedSum += Number(val) * n;
          rowsDaily.push({ day, i });
        }
        const mean = observedHours > 0 && ex.variable !== "aqi" ? weightedSum / observedHours : null;
        const stats = [
          ["Hours in range", C.num(expectedHours, 0), "Expected hourly slots"],
          ["Observed fraction", expectedHours ? C.pct(Math.min(1, observedHours / expectedHours), 1) : "–", `${C.num(observedHours, 0)} observed AQI-hours`],
          ["Longest gap", longestGapDays ? `${longestGapDays} day(s)` : "None", "Consecutive days without AQI observations"],
          ["Range mean", ex.variable === "aqi" ? meanFromSeries(series.values) : C.num(mean, 1), `${C.POLLUTANT_META[ex.variable].label} · ${C.POLLUTANT_META[ex.variable].unit}`],
        ];
        statsEl.innerHTML = stats.map(([l, v, s]) => `<article class="card kpi pad-sm"><span class="k-label">${C.esc(l)}</span><span class="k-value" style="font-size:1.2rem">${C.esc(v)}</span><span class="k-sub">${C.esc(s)}</span></article>`).join("");
        const last31 = rowsDaily.slice(-31).reverse();
        dailyEl.innerHTML = C.tableHtml(["Date", "Min", "Max", "Mean", "Std (variability)", "Observed hours"], last31.map(({ day, i }) => [
          C.esc(C.dayToIso(day)), C.num(d.aqi_min[i], 0), C.num(d.aqi_max[i], 0), C.num(d.aqi[i], 1), C.num(d.aqi_std[i], 1), C.num(d.aqi_n[i], 0),
        ]), { numeric: [1, 2, 3, 4, 5], empty: "No daily observations in the selected range." }) + `<p class="tiny muted" style="margin:6px 0 0">${C.esc(series.note)}</p>`;
      } catch (error) {
        statsEl.innerHTML = `<div class="note warn">History unavailable: ${C.esc(error.message || "could not load")}</div>`;
      }
    };

    const loadCompare = async () => {
      const body = explorerEl.querySelector("#exCompareBody");
      if (!body) return;
      const ids = ex.compare.slice(0, 4);
      if (!ids.length) { body.innerHTML = `<div class="empty">Select 2–4 stations to compare.</div>`; return; }
      body.innerHTML = `<div class="skeleton" style="height:80px"></div>`;
      try {
        const snapDay = C.isoDayToIndex(ctx.manifest.snapshot_time);
        const startDay = snapDay - 30;
        const rows = [], series = [];
        for (const id of ids) {
          const s = ctx.station(id); const l = latest[id]; if (!s) continue;
          rows.push([
            C.esc(s.name), C.esc(s.city), C.num(l?.aqi, 1), C.esc(l?.category || "n/a"), C.num(l?.pm25, 1), C.num(l?.pm10, 1),
            C.esc(C.freshnessOf(l?.ts, ctx.manifest.snapshot_time) || "unavailable"), C.pct(l?.coverage_30d, 0),
          ]);
          const hist = await getHistory(id);
          const d = hist.daily;
          const pts = new Map();
          for (let i = 0; i < d.d.length; i++) if (d.d[i] >= startDay && d.d[i] <= snapDay && d.aqi[i] !== null) pts.set(d.d[i], d.aqi[i]);
          series.push({ id, name: s.name.split(" - ")[0], color: [C.aqiColor(l?.aqi), "#60a5fa", "#a78bfa", "#34d399"][series.length % 4], pts });
        }
        const allDays = [...new Set(series.flatMap(s => [...s.pts.keys()]))].sort((a, b) => a - b);
        body.innerHTML = `
          ${C.tableHtml(["Station", "City", "Latest AQI", "Category", "PM2.5", "PM10", "Freshness", "Coverage 30d"], rows, { numeric: [2, 4, 5] })}
          <div class="chart-box short" style="margin-top:10px"><canvas id="exCompareChart" aria-label="Station comparison chart"></canvas></div>
          <p class="tiny muted" style="margin:6px 0 0">Daily mean observed AQI · last 30 days of the dataset. Freshness and coverage are shown so stations with gaps are not over-interpreted.</p>`;
        const labels = allDays.map(d => C.fmtDateShort(C.dayToIso(d)));
        createChart(body.querySelector("#exCompareChart"), {
          type: "line",
          data: { labels, datasets: series.map(s => lineDataset(s.name, allDays.map(d => s.pts.get(d) ?? null), s.color, { tension: 0.3, pointRadius: 0, spanGaps: false })) },
          options: { plugins: { legend: { position: "bottom" }, aqiBands: { enabled: true } }, scales: { y: { title: { display: true, text: "AQI", color: "#64748b", font: { size: 11 } } } } },
        });
      } catch (error) {
        body.innerHTML = `<div class="note warn">Comparison unavailable: ${C.esc(error.message || "could not load")}</div>`;
      }
    };

    const loadNearest = async () => {
      const body = explorerEl.querySelector("#exNearBody");
      if (!body) return;
      body.innerHTML = `<div class="skeleton" style="height:70px"></div>`;
      try {
        const res = await api.nearestStations(ex.nearLat, ex.nearLon, 5);
        const rows = [];
        const forecasts = await Promise.all(res.results.map(s => api.forecast(s.id, "aqi").catch(() => null)));
        res.results.forEach((s, i) => {
          const f24 = forecasts[i]?.horizons_data?.["24"]?.[0] ?? null;
          rows.push([
            `<button class="btn small" type="button" data-near="${C.esc(s.id)}">${C.esc(s.name)}</button>`,
            C.esc(s.city), C.esc(s.state), C.num(s.distance_km, 1), C.num(s.latest?.aqi, 0), C.num(f24, 1),
          ]);
        });
        body.innerHTML = C.tableHtml(["Station", "City", "State", "Distance (km)", "Latest AQI", "Forecast +24 h AQI"], rows, { numeric: [3, 4, 5] });
        body.querySelectorAll("[data-near]").forEach(btn => btn.addEventListener("click", () => {
          ex.selected = btn.dataset.near;
          if (ex.selected !== ctx.state.stationId) ctx.setStation(ex.selected, { rerender: false });
          draw();
        }));
      } catch (error) {
        body.innerHTML = `<div class="note warn">Nearest stations unavailable: ${C.esc(error.message || "could not load")}</div>`;
      }
    };

    draw();
  };

  root.querySelector("#airRefresh")?.addEventListener("click", () => { loadLive(); loadCities(); });
  await loadLive();
  loadCities();
  await renderExplorer();
}

function meanFromSeries(values) {
  const v = values.filter(x => x !== null && Number.isFinite(Number(x)));
  if (!v.length) return "–";
  return C.num(v.reduce((s, x) => s + Number(x), 0) / v.length, 1);
}
