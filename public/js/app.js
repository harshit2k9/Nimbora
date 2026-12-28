// AtmoSyn single-page application shell: routing, shared location state, theme, units.
import { api } from "./api.js";
import * as C from "./core.js";
import { destroyCharts, registerPlugins } from "./charts.js";
import { destroyMaps } from "./map.js";
import * as overview from "./pages/overview.js";
import * as weather from "./pages/weather.js";
import * as air from "./pages/air.js";
import * as analytics from "./pages/analytics.js";
import * as forecast from "./pages/forecast.js";
import * as anomalies from "./pages/anomalies.js";
import * as explain from "./pages/explain.js";
import * as history from "./pages/history.js";
import * as stations from "./pages/stations.js";
import * as sources from "./pages/sources.js";

const PAGES = { overview, weather, air, analytics, forecast, anomalies, explain, history, stations, sources };
const PAGE_TITLES = {
  overview: "Overview", weather: "Weather Intelligence", air: "Air Quality Intelligence",
  analytics: "Environmental Analytics", forecast: "Forecasting", anomalies: "Anomaly Detection",
  explain: "Explainable AI", history: "Historical Data", stations: "Station Network", sources: "Data Sources & Methodology",
};

const state = {
  stations: [], stationById: new Map(), latest: {}, manifest: null,
  stationId: null, place: null, units: "C", theme: "dark", route: "overview",
};

const view = document.getElementById("view");
const stationSelect = document.getElementById("stationSelect");
const placeSearch = document.getElementById("placeSearch");
const suggestions = document.getElementById("placeSuggestions");
const locLabel = document.getElementById("locLabel");
const dataBadge = document.getElementById("dataBadge");
const resetPlaceBtn = document.getElementById("resetPlaceBtn");
const geoBtn = document.getElementById("geoBtn");
const unitToggle = document.getElementById("unitToggle");
const themeToggle = document.getElementById("themeToggle");

const ctx = {
  state, api,
  get manifest() { return state.manifest; },
  get stations() { return state.stations; },
  get latest() { return state.latest; },
  get units() { return state.units; },
  station(id = state.stationId) { return state.stationById.get(id) || null; },
  activeStation() { return ctx.station(); },
  /** Live weather/air target: the searched place when set, otherwise the selected station. */
  liveTarget() {
    if (state.place) return { station: null, lat: state.place.latitude, lon: state.place.longitude, place: state.place };
    const st = ctx.station();
    if (st && st.lat !== null && st.lon !== null) return { station: st.id, lat: null, lon: null, stationObj: st };
    return null;
  },
  /** Display label for the active live location. */
  liveLabel() {
    if (state.place) return `${state.place.name}${state.place.admin1 ? ", " + state.place.admin1 : ""}`;
    const st = ctx.station();
    return st ? `${st.name.split(" - ")[0]} area · ${st.city}, ${st.state}` : "No location";
  },
  setStation, setPlace, clearPlace, updateTopbar, rerender: () => renderRoute(),
};

function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", state.theme === "dark" ? "#0b1220" : "#f4f7fb");
  if (themeToggle) themeToggle.textContent = state.theme === "dark" ? "☀" : "☾";
  if (unitToggle) unitToggle.textContent = state.units === "C" ? "°C / °F" : "°F / °C";
}

function setStation(id, { keepPlace = false, rerender = true } = {}) {
  const st = state.stationById.get(id);
  if (!st) return;
  state.stationId = id;
  if (!keepPlace) state.place = null;
  try { localStorage.setItem("atmosyn_station", id); } catch { /* private mode */ }
  if (stationSelect) stationSelect.value = id;
  syncUrl();
  if (!keepPlace) persistPlace();
  updateTopbar();
  if (rerender) renderRoute();
}

function setPlace(place) {
  state.place = { name: place.name || "Your location", admin1: place.admin1 || "", country: place.country || "", latitude: place.latitude, longitude: place.longitude };
  persistPlace();
  updateTopbar();
}

function clearPlace() {
  state.place = null;
  persistPlace();
  updateTopbar();
}
function persistPlace() {
  try {
    if (state.place) sessionStorage.setItem("atmosyn_place", JSON.stringify(state.place));
    else sessionStorage.removeItem("atmosyn_place");
  } catch { /* ignore */ }
}
function syncUrl() {
  const url = new URL(window.location.href);
  if (state.stationId) url.searchParams.set("station", state.stationId);
  window.history.replaceState(null, "", url.pathname + url.search + url.hash);
}

function populateStationSelect() {
  if (!stationSelect) return;
  const byState = new Map();
  for (const s of state.stations) {
    if (!byState.has(s.state)) byState.set(s.state, []);
    byState.get(s.state).push(s);
  }
  const groups = [...byState.keys()].sort().map(stName => {
    const opts = byState.get(stName).sort((a, b) => a.name.localeCompare(b.name))
      .map(s => `<option value="${C.esc(s.id)}">${C.esc(s.name)} · ${C.esc(s.city)}</option>`).join("");
    return `<optgroup label="${C.esc(stName)}">${opts}</optgroup>`;
  }).join("");
  stationSelect.innerHTML = groups;
  stationSelect.value = state.stationId;
}

function updateTopbar() {
  const st = ctx.station();
  if (locLabel) {
    if (state.place) {
      const near = st ? ` · nearest station: ${st.name.split(" - ")[0]}` : "";
      locLabel.textContent = `${state.place.name}${state.place.admin1 ? ", " + state.place.admin1 : ""}${near}`;
    } else if (st) locLabel.textContent = `${st.name} · ${st.city}, ${st.state}`;
    else locLabel.textContent = "No station selected";
  }
  if (stationSelect && state.stationId) stationSelect.value = state.stationId;
  if (resetPlaceBtn) resetPlaceBtn.hidden = !state.place;
  if (dataBadge) {
    const snapshot = state.manifest?.snapshot_time;
    dataBadge.className = "badge live";
    dataBadge.textContent = "Live weather · CPCB observations · forecasts";
    dataBadge.title = `Weather and CPCB monitor observations are fetched live; CAMS estimates are a labelled fallback and forecast input. XGBoost forecasts are evaluated live. Historical CPCB station records and anomaly analytics remain based on the research snapshot${snapshot ? " from " + C.fmtDateTime(snapshot) + " IST" : ""}.`;
  }
}

// ---- location search (Weatheroni city autocomplete) -------------------------
let placeSuggestionsItems = [];
let placeActiveIndex = -1;
let placeAbort = null;

function closeSuggestions() {
  if (!suggestions) return;
  suggestions.hidden = true;
  placeSearch?.setAttribute("aria-expanded", "false");
  placeActiveIndex = -1;
}
function renderPlaceSuggestions(items) {
  placeSuggestionsItems = items.map(p => p);
  placeActiveIndex = -1;
  if (!suggestions) return;
  if (!items.length) { closeSuggestions(); return; }
  suggestions.innerHTML = items.map((p, i) => `
    <button class="suggestion-option" type="button" role="option" aria-selected="false" data-index="${i}">
      <span aria-hidden="true">⌖</span>
      <span class="suggestion-copy"><strong>${C.esc(p.name)}</strong><small>${C.esc([p.admin1, p.country].filter(Boolean).join(", "))}</small></span>
      <span class="suggestion-arrow">↗</span>
    </button>`).join("");
  suggestions.hidden = false;
  placeSearch.setAttribute("aria-expanded", "true");
  suggestions.querySelectorAll("[data-index]").forEach(btn => btn.addEventListener("click", () => selectPlaceSuggestion(Number(btn.dataset.index))));
}
async function searchPlaces(query) {
  if (placeAbort) placeAbort.abort();
  placeAbort = new AbortController();
  try {
    const data = await api.locations(query);
    if (placeSearch.value.trim() === query) renderPlaceSuggestions(data.results || []);
  } catch (error) {
    if (error.name !== "AbortError") closeSuggestions();
  }
}
async function selectPlaceSuggestion(index) {
  const place = placeSuggestionsItems[index];
  if (!place) return;
  closeSuggestions();
  placeSearch.value = "";
  try { await chooseCoordinates(place.latitude, place.longitude, { name: place.name, admin1: place.admin1, country: place.country }); }
  catch (error) { C.toast(error.message || "Could not load this location."); }
}
async function chooseCoordinates(lat, lon, info = null) {
  let name = info?.name, admin1 = info?.admin1 || "", country = info?.country || "";
  if (!name) {
    try {
      const env = await api.environment({ lat, lon });
      name = env.location?.name || "Your location";
      admin1 = env.location?.admin1 || "";
      country = env.location?.country || "";
    } catch { name = "Your location"; }
  }
  let nearest = null;
  try { nearest = (await api.nearestStations(lat, lon, 1)).results?.[0] || null; } catch { /* station list optional */ }
  if (nearest) state.stationId = nearest.id;
  setPlace({ name, admin1, country, latitude: lat, longitude: lon });
  if (stationSelect && state.stationId) stationSelect.value = state.stationId;
  syncUrl();
  C.toast(`${name}${admin1 ? ", " + admin1 : ""} · live weather and air quality`);
  renderRoute();
}
function useMyLocation() {
  if (!navigator.geolocation) { C.toast("Location is not available in this browser."); return; }
  const original = geoBtn?.textContent;
  if (geoBtn) { geoBtn.disabled = true; geoBtn.textContent = "Locating…"; }
  navigator.geolocation.getCurrentPosition(async pos => {
    try { await chooseCoordinates(pos.coords.latitude, pos.coords.longitude); }
    catch (error) { C.toast(error.message || "Could not use your location."); }
    finally { if (geoBtn) { geoBtn.disabled = false; geoBtn.textContent = original; } }
  }, err => {
    if (geoBtn) { geoBtn.disabled = false; geoBtn.textContent = original; }
    C.toast(err.code === 1 ? "Location permission was denied. Search for a city or pick a station instead." : "Your location is not available right now.");
  }, { enableHighAccuracy: false, timeout: 10000, maximumAge: 300000 });
}

// ---- router -----------------------------------------------------------------
function currentRoute() {
  const hash = window.location.hash.replace(/^#\/?/, "").split("?")[0];
  return PAGES[hash] ? hash : "overview";
}

async function renderRoute() {
  state.route = currentRoute();
  document.querySelectorAll("#mainNav a").forEach(a => {
    const active = a.dataset.route === state.route;
    a.classList.toggle("active", active);
    if (active) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  document.title = `${PAGE_TITLES[state.route]} · AtmoSyn`;
  destroyCharts(view);
  destroyMaps();
  view.innerHTML = C.loadingHtml(`Loading ${PAGE_TITLES[state.route]}…`);
  try {
    await PAGES[state.route].render(view, ctx);
  } catch (error) {
    console.error(error);
    view.innerHTML = C.errorHtml(`${PAGE_TITLES[state.route]} could not load`, error.message || "An unexpected error occurred.");
    view.querySelector("[data-retry]")?.addEventListener("click", () => renderRoute());
  }
}

// ---- boot -------------------------------------------------------------------
async function boot() {
  try { state.theme = localStorage.getItem("atmosyn_theme") || "dark"; } catch { state.theme = "dark"; }
  try { state.units = localStorage.getItem("atmosyn_units") || "C"; } catch { state.units = "C"; }
  applyTheme();

  try {
    const [manifest, stationsData, latestData] = await Promise.all([api.manifest(), api.stations(), api.latest()]);
    state.manifest = manifest;
    state.stations = stationsData.stations;
    state.stationById = new Map(state.stations.map(s => [s.id, s]));
    state.latest = latestData.stations;
  } catch (error) {
    view.innerHTML = C.errorHtml("AtmoSyn data could not load", error.message || "The data files are unavailable.");
    view.querySelector("[data-retry]")?.addEventListener("click", () => window.location.reload());
    return;
  }

  const params = new URLSearchParams(window.location.search);
  let saved = null;
  try { saved = localStorage.getItem("atmosyn_station"); } catch { /* ignore */ }
  const candidates = [params.get("station"), saved, "site_5469", "site_103"];
  const withCoords = state.stations.filter(s => s.lat !== null && s.lon !== null);
  const fallback = state.stations.find(s => s.name.includes("Anand Vihar")) || withCoords[0] || state.stations[0];
  state.stationId = candidates.find(id => id && state.stationById.has(id)) || fallback?.id;

  try {
    const raw = sessionStorage.getItem("atmosyn_place");
    if (raw) {
      const p = JSON.parse(raw);
      if (p && Number.isFinite(Number(p.latitude)) && Number.isFinite(Number(p.longitude))) state.place = p;
    }
  } catch { /* ignore */ }

  populateStationSelect();
  updateTopbar();
  syncUrl();

  stationSelect?.addEventListener("change", () => setStation(stationSelect.value));
  resetPlaceBtn?.addEventListener("click", () => { clearPlace(); renderRoute(); });
  geoBtn?.addEventListener("click", useMyLocation);
  placeSearch?.addEventListener("input", C.debounce(() => {
    const q = placeSearch.value.trim();
    if (q.length < 2) { closeSuggestions(); return; }
    searchPlaces(q);
  }, 220));
  placeSearch?.addEventListener("keydown", e => {
    if (suggestions.hidden) return;
    const options = [...suggestions.querySelectorAll(".suggestion-option")];
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      placeActiveIndex = (placeActiveIndex + (e.key === "ArrowDown" ? 1 : -1) + options.length) % options.length;
      options.forEach((o, i) => { o.classList.toggle("active", i === placeActiveIndex); o.setAttribute("aria-selected", i === placeActiveIndex ? "true" : "false"); });
      options[placeActiveIndex]?.scrollIntoView({ block: "nearest" });
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (placeActiveIndex >= 0) selectPlaceSuggestion(placeActiveIndex);
      else if (placeSuggestionsItems.length) selectPlaceSuggestion(0);
    } else if (e.key === "Escape") closeSuggestions();
  });
  document.addEventListener("click", e => {
    if (!e.target.closest(".loc-search")) closeSuggestions();
  });
  unitToggle?.addEventListener("click", () => {
    state.units = state.units === "C" ? "F" : "C";
    try { localStorage.setItem("atmosyn_units", state.units); } catch { /* ignore */ }
    applyTheme();
    renderRoute();
  });
  themeToggle?.addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("atmosyn_theme", state.theme); } catch { /* ignore */ }
    applyTheme();
    renderRoute();
  });
  window.addEventListener("hashchange", () => {
    window.scrollTo({ top: 0, behavior: "instant" });
    renderRoute();
  });
  registerPlugins();
  renderRoute();
}

boot();
