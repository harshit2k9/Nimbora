import * as C from "../core.js";
import { api } from "../api.js";

export async function render(root, ctx) {
  root.innerHTML =
    '<div class="page-head"><div><p class="eyebrow">National monitoring network</p><h1>Station Network</h1><p class="subtitle">Explore station-level CPCB monitor readings, reporting freshness and pollutant coverage. A station reading represents its monitoring site, not every street in the surrounding city.</p></div><a class="btn small" href="#/air">Air quality intelligence →</a></div>' +
    '<div id="stationNetwork">' + C.loadingHtml("Loading live CPCB station observations…") + '</div>';
  const body = root.querySelector("#stationNetwork");
  async function load() {
    body.innerHTML = C.loadingHtml("Fetching the CPCB live station feed…");
    try {
      const data = await api.stationsLive();
      const stations = data.stations || [];
      const state = { query: "", state: "all", status: "all" };
      const states = [...new Set(stations.map(s => s.state).filter(Boolean))].sort();
      function draw() {
        const filtered = stations.filter(s => {
          const latest = s.latest;
          const queryMatch = !state.query || [s.name, s.city, s.state, s.operator, s.id].join(" ").toLowerCase().includes(state.query.toLowerCase());
          const stateMatch = state.state === "all" || s.state === state.state;
          const status = !latest ? "missing" : latest.freshness === "fresh" ? "fresh" : latest.aqi === null ? "missing" : "delayed";
          const statusMatch = state.status === "all" || state.status === status;
          return queryMatch && stateMatch && statusMatch;
        });
        const rows = filtered.map(s => {
          const latest = s.latest;
          const status = !latest ? "No feed record" : latest.freshness === "fresh" ? "Reporting" : latest.aqi === null ? "No reading" : "Delayed";
          const statusBadge = latest?.freshness === "fresh" ? '<span class="badge live">Reporting</span>' : latest?.aqi !== null && latest?.aqi !== undefined ? '<span class="badge forecast">Delayed</span>' : '<span class="badge muted">' + status + '</span>';
          return [
            '<button class="btn small" type="button" data-station="' + C.esc(s.id) + '">' + C.esc(s.name) + '</button>',
            C.esc(s.city), C.esc(s.state),
            latest && latest.aqi !== null ? C.num(latest.aqi, 0) : "–",
            latest?.category ? C.esc(latest.category) : "–",
            latest?.ts ? C.esc(C.fmtDateTime(latest.ts)) + " IST" : "–",
            statusBadge,
          ];
        });
        body.innerHTML =
          '<div class="grid cols-3 section">' +
            '<article class="card kpi"><span class="k-label">Stations in directory</span><span class="k-value">' + stations.length + '</span><span class="k-sub">CPCB-linked station catalogue</span></article>' +
            '<article class="card kpi"><span class="k-label">Fresh CPCB readings</span><span class="k-value">' + (data.live_count ?? 0) + '</span><span class="k-sub">Latest timestamp within 3 hours</span></article>' +
            '<article class="card kpi"><span class="k-label">Stations with an AQI value</span><span class="k-value">' + (data.observed_count ?? 0) + '</span><span class="k-sub">May include delayed observations</span></article>' +
          '</div>' +
          '<section class="section card">' +
            '<div class="section-head"><div><h2>Live station observations</h2><p class="small muted">Feed fetched ' + C.esc(C.fmtDateTime(data.fetched_at)) + ' UTC · ' + C.esc(data.source || "CPCB") + '</p></div><span class="badge observed">CPCB monitor feed</span></div>' +
            '<div class="controls">' +
              '<div class="field"><label for="stationSearch">Search station, city or operator</label><input id="stationSearch" type="search" value="' + C.esc(state.query) + '" placeholder="e.g. Gurugram, Anand Vihar…"></div>' +
              '<div class="field"><label for="stationState">State / UT</label><select id="stationState"><option value="all">All states</option>' + states.map(x => '<option value="' + C.esc(x) + '"' + (state.state === x ? " selected" : "") + '>' + C.esc(x) + '</option>').join("") + '</select></div>' +
              '<div class="field"><label for="stationStatus">Reading status</label><select id="stationStatus"><option value="all">All statuses</option><option value="fresh"' + (state.status === "fresh" ? " selected" : "") + '>Reporting</option><option value="delayed"' + (state.status === "delayed" ? " selected" : "") + '>Delayed</option><option value="missing"' + (state.status === "missing" ? " selected" : "") + '>No reading</option></select></div>' +
            '</div>' +
            '<p class="small muted" id="stationCount">' + filtered.length + ' stations shown.</p>' +
            '<div class="table-scroll" style="max-height:620px">' + C.tableHtml(["Station", "City", "State", "AQI", "Category", "Observed at", "Status"], rows, { numeric: [3] , empty: "No stations match these filters." }) + '</div>' +
            '<p class="tiny muted" style="margin-top:10px">A delayed or missing CPCB reading is not replaced here with a CAMS estimate. Select a station to open its weather, forecast and historical analysis.</p>' +
          '</section>';
        body.querySelector("#stationSearch")?.addEventListener("input", e => {
          state.query = e.target.value;
          const cursor = e.target.selectionStart;
          draw();
          const next = body.querySelector("#stationSearch");
          next?.focus();
          if (next && cursor !== null) next.setSelectionRange(cursor, cursor);
        });
        body.querySelector("#stationState")?.addEventListener("change", e => { state.state = e.target.value; draw(); });
        body.querySelector("#stationStatus")?.addEventListener("change", e => { state.status = e.target.value; draw(); });
        body.querySelectorAll("[data-station]").forEach(button => button.addEventListener("click", () => ctx.setStation(button.dataset.station)));
      }
      draw();
    } catch (error) {
      body.innerHTML = C.errorHtml("CPCB station feed unavailable", error.message || "The live station feed could not be reached. No modelled values are substituted in this view.");
      body.querySelector("[data-retry]")?.addEventListener("click", load);
    }
  }
  await load();
}
