// Data and API access for AtmoSyn. All live values come from Worker API routes (Open-Meteo),
// and all research/model artefacts come from compact data files built by the Python pipeline.

const memory = new Map();

export async function getJson(url, { signal, cache = true } = {}) {
  if (cache && memory.has(url)) return memory.get(url);
  const response = await fetch(url, { signal, headers: { accept: "application/json" } });
  if (!response.ok) {
    let message = "";
    try { const body = await response.json(); message = body.error || ""; } catch { /* not JSON */ }
    const err = new Error(message || `Request failed (${response.status})`);
    err.status = response.status;
    throw err;
  }
  const data = await response.json();
  if (cache) memory.set(url, data);
  return data;
}

export function clearMemory() { memory.clear(); }

export const api = {
  manifest: () => getJson("/data/manifest.json"),
  stations: () => getJson("/data/stations.json"),
  latest: () => getJson("/data/latest.json"),
  stationsLive: () => getJson("/api/stations/live", { cache: false }),
  forecasts: (target) => getJson(`/data/forecasts_${target}.json`),
  explain: () => getJson("/data/explain.json"),
  metrics: () => getJson("/data/metrics.json"),
  environment: ({ station, lat, lon }) => {
    if (station && (lat === null || lat === undefined)) return getJson(`/api/environment?station=${encodeURIComponent(station)}`);
    return getJson(`/api/environment?latitude=${lat}&longitude=${lon}`);
  },
  weatherByCity: (city) => getJson(`/api/weather?city=${encodeURIComponent(city)}`),
  weatherByCoords: (lat, lon) => getJson(`/api/weather?latitude=${lat}&longitude=${lon}`),
  locations: (q) => getJson(`/api/locations?q=${encodeURIComponent(q)}`),
  nearestStations: (lat, lon, limit = 5) => getJson(`/api/stations/nearest?latitude=${lat}&longitude=${lon}&limit=${limit}`),
  forecast: (station, target) => getJson(`/api/forecast?station=${encodeURIComponent(station)}&target=${target}`),
  history: (station) => getJson(`/api/history?station=${encodeURIComponent(station)}`),
  anomalies: () => getJson("/api/anomalies"),
  episodes: () => getJson("/api/episodes"),
  highPollution: () => getJson("/api/high-pollution"),
  majorCities: () => getJson("/api/major-cities"),
};
