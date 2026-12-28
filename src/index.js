/**
 * AtmoSyn Cloudflare Worker API.
 *
 * Engines:
 *  - Weatheroni: live weather, hourly forecast, 7-day outlook and geocoding via Open-Meteo.
 *  - Nimbora: live CPCB AQI from Open-Meteo CAMS pollutants, live XGBoost forecasts
 *    evaluated at request time (src/live_model.js), anomaly events, historical data and metrics.
 *
 * Data contracts and provenance are documented in docs/atmosyn_architecture.md.
 */

import { buildLiveFeatureRow, currentIstHour, decodeLiveModel, modelFeatureVector, predictLiveModel } from "./live_model.js";

// ---------------------------------------------------------------------------
// CPCB National AQI (India, 0-500) - ported from src/nimbora/utils/aqi.py
// ---------------------------------------------------------------------------
export const AQI_BREAKPOINTS = [0, 51, 101, 201, 301, 401, 501];
export const AQI_CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"];
export const AQI_COLORS = {
  Good: "#2E8B57", Satisfactory: "#9ACD32", Moderate: "#FFD700",
  Poor: "#FF8C00", "Very Poor": "#DC143C", Severe: "#8B0000", Unavailable: "#64748b",
};
export const AQI_ADVICE = {
  Good: "Minimal impact. Normal outdoor activity is fine.",
  Satisfactory: "Minor breathing discomfort for sensitive people.",
  Moderate: "Breathing discomfort for people with lung or heart conditions.",
  Poor: "Breathing discomfort on prolonged exposure for most people.",
  "Very Poor": "Respiratory illness on prolonged exposure. Reduce outdoor exertion.",
  Severe: "Respiratory effects even on short exposure. Avoid outdoor exertion.",
};

const SUB_INDEX = {
  pm25: { conc: [0, 30, 60, 90, 120, 250, 350, 430, 500, 600], aqi: [0, 50, 100, 200, 300, 400, 500] },
  pm10: { conc: [0, 50, 100, 250, 350, 430, 500, 600, 700, 800], aqi: [0, 50, 100, 200, 300, 400, 500] },
  no2: { conc: [0, 40, 80, 180, 280, 400, 800, 1000, 1500, 2000], aqi: [0, 50, 100, 200, 300, 400, 500] },
  so2: { conc: [0, 40, 80, 380, 800, 1600, 2400, 2800, 3200, 4000], aqi: [0, 50, 100, 200, 300, 400, 500] },
  co: { conc: [0, 1, 2, 10, 17, 34, 50, 60, 80, 100], aqi: [0, 50, 100, 200, 300, 400, 500] },
  o3: { conc: [0, 50, 100, 168, 208, 748, 1000, 1200, 1500, 2000], aqi: [0, 50, 100, 200, 300, 400, 500] },
  nh3: { conc: [0, 200, 400, 800, 1200, 1800, 2400, 2800, 3200, 4000], aqi: [0, 50, 100, 200, 300, 400, 500] },
};
export const POLLUTANTS = [
  { key: "pm25", api: "pm2_5", label: "PM2.5", unit: "µg/m³" },
  { key: "pm10", api: "pm10", label: "PM10", unit: "µg/m³" },
  { key: "no2", api: "nitrogen_dioxide", label: "NO₂", unit: "µg/m³" },
  { key: "so2", api: "sulphur_dioxide", label: "SO₂", unit: "µg/m³" },
  { key: "co", api: "carbon_monoxide", label: "CO", unit: "mg/m³" },
  { key: "o3", api: "ozone", label: "O₃", unit: "µg/m³" },
  { key: "nh3", api: "ammonia", label: "NH₃", unit: "µg/m³" },
];
export const POLLUTANT_LABELS = { pm25: "PM2.5", pm10: "PM10", no2: "NO₂", so2: "SO₂", co: "CO", o3: "O₃", nh3: "NH₃" };

export function aqiCategory(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "Unavailable";
  const v = Number(value);
  if (v < 0) return "Unavailable";
  for (let i = 0; i < AQI_CATEGORIES.length; i++) {
    if (v < AQI_BREAKPOINTS[i + 1]) return AQI_CATEGORIES[i];
  }
  return "Severe";
}

export function subIndex(pollutant, concentration) {
  const key = String(pollutant).toLowerCase();
  const bp = SUB_INDEX[key];
  if (!bp) throw new Error(`Unknown pollutant: ${pollutant}`);
  if (concentration === null || concentration === undefined) return null;
  let c = Number(concentration);
  if (!Number.isFinite(c) || c < 0) return null;
  c = Math.min(c, bp.conc[bp.conc.length - 1]);
  for (let i = 0; i < bp.aqi.length - 1; i++) {
    const cLo = bp.conc[i], cHi = bp.conc[i + 1];
    if (c >= cLo && c <= cHi) {
      return Math.round(((bp.aqi[i + 1] - bp.aqi[i]) / (cHi - cLo) * (c - cLo) + bp.aqi[i]) * 10) / 10;
    }
  }
  return 500;
}

export function computeAqi(concentrations) {
  const scores = {};
  for (const [p, c] of Object.entries(concentrations || {})) {
    const s = subIndex(p, c);
    if (s !== null && s !== undefined) scores[p] = s;
  }
  const keys = Object.keys(scores);
  // CPCB overall AQI is valid only with at least three pollutant sub-indices,
  // including at least one particulate-matter pollutant (PM2.5 or PM10).
  const hasParticulate = Object.hasOwn(scores, "pm25") || Object.hasOwn(scores, "pm10");
  if (keys.length < 3 || !hasParticulate) return { aqi: null, prominent: null };
  let prominent = keys[0];
  for (const k of keys) if (scores[k] > scores[prominent]) prominent = k;
  return { aqi: scores[prominent], prominent };
}

/** Trailing rolling mean with a minimum number of valid values (pandas rolling semantics). */
export function rollingMean(values, window, minPeriods) {
  const out = new Array(values.length).fill(null);
  for (let i = 0; i < values.length; i++) {
    let sum = 0, n = 0;
    for (let j = Math.max(0, i - window + 1); j <= i; j++) {
      const v = values[j];
      if (v !== null && v !== undefined && Number.isFinite(v)) { sum += v; n += 1; }
    }
    out[i] = n >= minPeriods ? sum / n : null;
  }
  return out;
}

/** Convert an Open-Meteo air-quality hourly response into CPCB AQI rows. */
export function buildCpcbSeries(hourly) {
  if (!hourly || !Array.isArray(hourly.time) || !hourly.time.length) return [];
  const n = hourly.time.length;
  const raw = {};
  for (const p of POLLUTANTS) {
    const arr = Array.isArray(hourly[p.api]) ? hourly[p.api] : [];
    raw[p.key] = Array.from({ length: n }, (_, i) => {
      const v = arr[i];
      if (v === null || v === undefined) return null;
      const num = Number(v);
      if (!Number.isFinite(num)) return null;
      return p.key === "co" ? num / 1000 : num;
    });
  }
  const averaged = {};
  // CPCB 24-hour pollutants require at least 16 valid hourly values.
  // CO and O3 use 8-hour averages; require at least 6 valid values.
  for (const key of ["pm25", "pm10", "no2", "so2", "nh3"]) averaged[key] = rollingMean(raw[key], 24, 16);
  for (const key of ["co", "o3"]) averaged[key] = rollingMean(raw[key], 8, 6);
  const rows = [];
  for (let i = 0; i < n; i++) {
    const conc = {};
    for (const key of Object.keys(averaged)) conc[key] = averaged[key][i];
    const { aqi, prominent } = computeAqi(conc);
    rows.push({
      time: hourly.time[i], aqi, prominent,
      category: aqi === null ? "Unavailable" : aqiCategory(aqi),
      raw: Object.fromEntries(Object.keys(raw).map(k => [k, raw[k][i]])),
    });
  }
  return rows;
}

/** Live air-quality summary (current, last 24 h history, next 24 h forecast) from raw API data. */
export function summarizeLiveAir(raw) {
  const data = Array.isArray(raw) ? raw[0] : raw;
  if (!data) return null;
  const series = buildCpcbSeries(data.hourly);
  if (!series.length) return null;
  const valid = series.filter(r => r.aqi !== null && Number.isFinite(r.aqi));
  if (!valid.length) return null;
  const curTime = (data.current && data.current.time) || series[series.length - 1].time;
  let nowRow = null;
  for (const r of valid) if (r.time <= curTime) nowRow = r;
  if (!nowRow) nowRow = valid[0];
  const history = valid.filter(r => r.time <= nowRow.time).slice(-25).map(r => ({
    time: r.time, aqi: r.aqi, pm25: r.raw?.pm25 ?? null,
  }));
  const forecast = valid.filter(r => r.time > nowRow.time).slice(0, 24).map(r => ({
    time: r.time, aqi: r.aqi, pm25: r.raw?.pm25 ?? null, category: r.category, prominent: r.prominent,
  }));
  const cur = data.current || {};
  const now = {};
  for (const p of POLLUTANTS) {
    const v = cur[p.api];
    if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
      // Current CO arrives in ug/m3; CPCB and the AtmoSyn UI use mg/m3.
      now[p.key] = p.key === "co" ? Number(v) / 1000 : Number(v);
    } else {
      const fallback = series.find(r => r.time === nowRow.time)?.raw?.[p.key];
      now[p.key] = fallback === null || fallback === undefined ? null : Number(fallback);
    }
  }
  return {
    updated: nowRow.time,
    aqi: nowRow.aqi,
    category: nowRow.category,
    prominent: nowRow.prominent,
    now,
    history,
    forecast,
    source: "CAMS atmospheric model via Open-Meteo, converted to CPCB AQI",
  };
}

// ---------------------------------------------------------------------------
// HTTP helpers and validation
// ---------------------------------------------------------------------------
const json = (data, status = 200, headers = {}) => new Response(JSON.stringify(data), {
  status,
  headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...headers },
}); // eslint-disable-line

const wait = (ms) => new Promise(resolve => setTimeout(resolve, ms));

async function fetchJson(url, { retries = 1, timeoutMs = 12000, headers = {} } = {}) {
  let lastError;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const response = await fetch(url, { signal: controller.signal, headers: { "user-agent": "Mozilla/5.0 (compatible; AtmoSyn/3.1; +https://atmosyn.harshit2k9.workers.dev)", accept: "application/json", ...headers } });
        if (!response.ok) {
          const retryable = response.status === 429 || response.status >= 500;
          if (retryable && attempt < retries) {
            lastError = new Error(`Upstream error ${response.status}`);
            const retryAfter = Number(response.headers.get("retry-after"));
            const delay = Number.isFinite(retryAfter) && retryAfter > 0
              ? Math.min(5000, retryAfter * 1000)
              : 500 * (attempt + 1);
            await wait(delay);
            continue;
          }
          const err = new Error(`Upstream error ${response.status}`);
          err.status = response.status;
          throw err;
        }
        return await response.json();
      } finally { clearTimeout(timer); }
    } catch (error) {
      lastError = error;
      if (attempt >= retries || (error.status && error.status < 500 && error.status !== 429)) break;
      await wait(500 * (attempt + 1));
    }
  }
  throw lastError;
}

export const MAJOR_CITIES = [
  ["Delhi", 28.6139, 77.209], ["Mumbai", 19.076, 72.8777], ["Kolkata", 22.5726, 88.3639],
  ["Chennai", 13.0827, 80.2707], ["Bengaluru", 12.9716, 77.5946], ["Hyderabad", 17.385, 78.4867],
  ["Ahmedabad", 23.0225, 72.5714], ["Pune", 18.5204, 73.8567], ["Jaipur", 26.9124, 75.7873],
  ["Lucknow", 26.8467, 80.9462], ["Kanpur", 26.4499, 80.3319], ["Patna", 25.5941, 85.1376],
  ["Varanasi", 25.3176, 82.9739], ["Agra", 27.1767, 78.0081], ["Gurugram", 28.4595, 77.0266],
  ["Noida", 28.5355, 77.391], ["Chandigarh", 30.7333, 76.7794], ["Bhopal", 23.2599, 77.4126],
  ["Indore", 22.7196, 75.8577], ["Nagpur", 21.1458, 79.0882], ["Surat", 21.1702, 72.8311],
  ["Kochi", 9.9312, 76.2673], ["Visakhapatnam", 17.6868, 83.2185], ["Bhubaneswar", 20.2961, 85.8245],
  ["Guwahati", 26.1445, 91.7362], ["Dehradun", 30.3165, 78.0322], ["Ranchi", 23.3441, 85.3096],
  ["Raipur", 21.2514, 81.6296], ["Amritsar", 31.634, 74.8723], ["Ludhiana", 30.901, 75.8573],
];

export function isValidCity(city) {
  return typeof city === "string" && city.trim().length > 0 && city.trim().length <= 80 && /^[\p{L}\p{M}\d .,'-]+$/u.test(city.trim());
}
export function isValidCoords(lat, lon) {
  return Number.isFinite(lat) && Number.isFinite(lon) && Math.abs(lat) <= 90 && Math.abs(lon) <= 180;
}
export function isValidStationId(id) {
  return typeof id === "string" && /^[A-Za-z0-9_-]{1,40}$/.test(id);
}

/** Simple best-effort per-isolate rate limiter (120 requests / minute / client IP). */
const rateBuckets = new Map();
export function checkRateLimit(key, limit = 120, windowMs = 60000) {
  const now = Date.now();
  let bucket = rateBuckets.get(key);
  if (!bucket || now - bucket.start > windowMs) { bucket = { start: now, count: 0 }; rateBuckets.set(key, bucket); }
  bucket.count += 1;
  if (rateBuckets.size > 5000) {
    for (const [k, b] of rateBuckets) if (now - b.start > windowMs) rateBuckets.delete(k);
  }
  return { allowed: bucket.count <= limit, remaining: Math.max(0, limit - bucket.count), reset: Math.ceil((bucket.start + windowMs - now) / 1000) };
}

// ---------------------------------------------------------------------------
// Weather (Weatheroni engine)
// ---------------------------------------------------------------------------
export function weatherCode(code) {
  if (code === 0) return "Clear sky";
  if ([1, 2].includes(code)) return "Partly cloudy";
  if (code === 3) return "Overcast";
  if ([45, 48].includes(code)) return "Fog";
  if ([51, 53, 55, 56, 57].includes(code)) return "Drizzle";
  if ([61, 63, 65, 66, 67, 80, 81, 82].includes(code)) return "Rain";
  if ([71, 73, 75, 77, 85, 86].includes(code)) return "Snow";
  if ([95, 96, 99].includes(code)) return "Thunderstorm";
  return "Weather conditions";
}

export function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const p1 = lat1 * Math.PI / 180, p2 = lat2 * Math.PI / 180;
  const dphi = p2 - p1;
  const dl = (lon2 - lon1) * Math.PI / 180;
  const a = Math.sin(dphi / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(Math.min(1, Math.max(0, a))));
}

async function getPlaceFromCoordinates(latitude, longitude) {
  try {
    const url = new URL("https://api.bigdatacloud.net/data/reverse-geocode-client");
    url.search = new URLSearchParams({ latitude: String(latitude), longitude: String(longitude), localityLanguage: "en" });
    const data = await fetchJson(url, { retries: 0, timeoutMs: 6000 });
    return {
      name: data.city || data.locality || data.principalSubdivision || "Your location",
      admin1: data.principalSubdivision || "",
      country: data.countryName || "",
      country_code: data.countryCode || "",
      latitude, longitude,
    };
  } catch {
    return { name: "Your location", admin1: "", country: "", country_code: "", latitude, longitude };
  }
}

async function getWeather({ city, latitude, longitude }) {
  let place;
  if (latitude !== null && longitude !== null) {
    place = await getPlaceFromCoordinates(latitude, longitude);
  } else {
    const geoUrl = new URL("https://geocoding-api.open-meteo.com/v1/search");
    geoUrl.search = new URLSearchParams({ name: city, count: "1", language: "en", format: "json" });
    let geo;
    try { geo = await fetchJson(geoUrl); } catch { throw new Error("Location search is temporarily unavailable."); }
    place = geo.results?.[0];
    if (!place) return null;
  }
  const forecastUrl = new URL("https://api.open-meteo.com/v1/forecast");
  forecastUrl.search = new URLSearchParams({
    latitude: String(place.latitude), longitude: String(place.longitude),
    current: "temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,weather_code,cloud_cover,pressure_msl,wind_speed_10m,wind_direction_10m,wind_gusts_10m,visibility,uv_index",
    hourly: "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation_probability,precipitation,weather_code,wind_speed_10m,wind_direction_10m,uv_index,is_day",
    daily: "weather_code,temperature_2m_max,temperature_2m_min,sunrise,sunset,uv_index_max,precipitation_probability_max,precipitation_sum,wind_speed_10m_max",
    timezone: "auto", forecast_days: "7",
  });
  let data;
  try { data = await fetchJson(forecastUrl); } catch { throw new Error("Weather provider is temporarily unavailable."); }
  let air = null, airError = null;
  try {
    const airUrl = new URL("https://air-quality-api.open-meteo.com/v1/air-quality");
    airUrl.search = new URLSearchParams({
      latitude: String(place.latitude), longitude: String(place.longitude),
      current: POLLUTANTS.map(p => p.api).join(",") + ",us_aqi,european_aqi",
      hourly: POLLUTANTS.map(p => p.api).join(","),
      past_days: "1", forecast_days: "2", timezone: "Asia/Kolkata",
    });
    const rawAir = await fetchJson(airUrl);
    air = summarizeLiveAir(rawAir);
    if (air && rawAir.current) {
      air.us_aqi = rawAir.current.us_aqi ?? null;
      air.european_aqi = rawAir.current.european_aqi ?? null;
    }
    if (!air) airError = "Air-quality data is not available for this location.";
  } catch { airError = "Air-quality provider is temporarily unavailable."; }
  return {
    location: {
      name: place.name, admin1: place.admin1 || "", country: place.country || "",
      country_code: place.country_code || "", latitude: place.latitude, longitude: place.longitude,
      timezone: data.timezone, elevation: data.elevation ?? null,
    },
    current: { ...data.current, description: weatherCode(data.current.weather_code) },
    hourly: data.hourly, daily: data.daily,
    airQuality: air, airQualityError: airError,
    units: { temperature: "°C", wind: "km/h", pressure: "hPa", precipitation: "mm", visibility: "m", aqi: "CPCB National AQI" },
    source: "Open-Meteo (forecast, geocoding, CAMS air quality)",
    fetched_at: new Date().toISOString(),
    data_kind: "live",
  };
}

// ---------------------------------------------------------------------------
// Static data helpers (stations, forecasts, gzip assets)
// ---------------------------------------------------------------------------
const assetCache = new Map();
async function loadAssetJson(env, path) {
  if (assetCache.has(path)) return assetCache.get(path);
  const url = new URL(path, "https://assets.local");
  const response = await env.ASSETS.fetch(new Request(url));
  if (!response.ok) throw new Error(`Asset not found: ${path}`);
  const data = await response.json();
  assetCache.set(path, data);
  return data;
}


// ---------------------------------------------------------------------------
// CPCB public live monitor feed (latest station reading; CPCB-hosted RSS JSON)
// ---------------------------------------------------------------------------
const CPCB_LIVE_FEED_URL = "https://airquality.cpcb.gov.in/caaqms/iit_rss_feed_with_coordinates";
const CPCB_FRESHNESS_MS = 3 * 60 * 60 * 1000;
let cpcbFeedCache = null;

export function parseCpcbNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const text = String(value).trim();
  if (!text || ["NA", "N/A", "-", "NULL"].includes(text.toUpperCase())) return null;
  const number = Number(text.replace(/,/g, ""));
  return Number.isFinite(number) && number >= 0 ? number : null;
}

/** CPCB timestamps are IST clock time; ISO timestamps with offsets retain their offset. */
export function parseCpcbTimestamp(value) {
  const raw = String(value ?? "").trim();
  if (!raw || raw.toUpperCase() === "NA") return null;
  const local = raw.match(/^(\d{1,2})[-/](\d{1,2})[-/](\d{4})[ T](\d{1,2}):(\d{2})(?::(\d{2}))?$/);
  if (local) {
    const [, d, m, y, h, min, sec = "0"] = local;
    const ms = Date.UTC(Number(y), Number(m) - 1, Number(d), Number(h), Number(min), Number(sec)) - 330 * 60000;
    return Number.isFinite(ms) ? new Date(ms).toISOString() : null;
  }
  const isoLocal = raw.match(/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?$/);
  if (isoLocal) {
    const [, y, m, d, h, min, sec = "0"] = isoLocal;
    const ms = Date.UTC(Number(y), Number(m) - 1, Number(d), Number(h), Number(min), Number(sec)) - 330 * 60000;
    return Number.isFinite(ms) ? new Date(ms).toISOString() : null;
  }
  const parsed = Date.parse(raw);
  return Number.isFinite(parsed) ? new Date(parsed).toISOString() : null;
}

function cpcbPollutantKey(value) {
  const key = String(value || "").toLowerCase().replace(/[^a-z0-9]/g, "");
  if (key.includes("pm25") || key === "pm2") return "pm25";
  if (key.includes("pm10")) return "pm10";
  if (key.includes("no2") || key.includes("nitrogendioxide")) return "no2";
  if (key.includes("so2") || key.includes("sulphurdioxide") || key.includes("sulfurdioxide")) return "so2";
  if (key === "co" || key.includes("carbonmonoxide")) return "co";
  if (key === "o3" || key.includes("ozone")) return "o3";
  if (key === "nh3" || key.includes("ammonia")) return "nh3";
  return null;
}

/**
 * Normalize the CPCB-hosted public feed. The feed contains the latest hour only;
 * a stale or missing value is retained as status metadata, never relabelled live.
 */
export function normalizeCpcbLiveFeed(payload, nowMs = Date.now()) {
  if (!payload || typeof payload !== "object" || !Array.isArray(payload.country)) {
    throw new Error("CPCB live feed returned an unexpected payload.");
  }
  const rows = [];
  for (const state of payload.country) {
    for (const city of state?.citiesInState || []) {
      for (const station of city?.stationsInCity || []) {
        const rawId = String(station?.siteId || station?.id || "").trim();
        if (!rawId) continue;
        const id = rawId.startsWith("site_") ? rawId : "site_" + rawId;
        const lastUpdate = String(station.lastUpdate || "").trim();
        const observedAt = parseCpcbTimestamp(lastUpdate);
        const ageMs = observedAt ? nowMs - Date.parse(observedAt) : null;
        const aqi = parseCpcbNumber(station.airQualityIndexValue) ??
          parseCpcbNumber(station.airQualityIndex?.value) ??
          parseCpcbNumber(station.airQualityIndex?.Value) ??
          parseCpcbNumber(station.avg);
        const pollutants = {};
        for (const metric of station.pollutants || []) {
          const key = cpcbPollutantKey(metric.indexId || metric.name);
          const value = parseCpcbNumber(metric.avg);
          if (key && value !== null) pollutants[key] = value;
        }
        const fresh = aqi !== null && observedAt !== null &&
          ageMs >= -10 * 60 * 1000 && ageMs <= CPCB_FRESHNESS_MS;
        rows.push({
          id,
          name: String(station.stationName || station.name || id),
          city: String(city.cityId || city.cityName || ""),
          state: String(state.stateId || ""),
          lat: parseCpcbNumber(station.latitude),
          lon: parseCpcbNumber(station.longitude),
          aqi,
          category: aqi === null ? "Unavailable" : aqiCategory(aqi),
          prominent: station.prominentParameter || station.prominent || null,
          pollutants,
          observed_at: observedAt,
          last_update_raw: lastUpdate || null,
          freshness: fresh ? "fresh" : (aqi !== null ? "delayed" : "no_reading"),
          reading_state: aqi === null ? "no_reading" : (fresh ? "reading" : "delayed"),
          source: "CPCB public live station feed",
          data_kind: "cpcb_observed",
        });
      }
    }
  }
  return rows;
}

async function getCpcbLiveFeed() {
  if (cpcbFeedCache && Date.now() - cpcbFeedCache.ts < 120000) return cpcbFeedCache.promise;
  const promise = (async () => {
    const payload = await fetchJson(CPCB_LIVE_FEED_URL, {
      retries: 2, timeoutMs: 15000,
      headers: {
        referer: "https://app.cpcbccr.com/",
        cookie: "ccr_public=A",
      },
    });
    const rows = normalizeCpcbLiveFeed(payload);
    if (!rows.length) throw new Error("CPCB live feed contained no station records.");
    return rows;
  })();
  cpcbFeedCache = { ts: Date.now(), promise };
  try { return await promise; }
  catch (error) { cpcbFeedCache = null; throw error; }
}

export function selectCpcbObservation(rows, { stationId = null, lat = null, lon = null, maxDistanceKm = 50 } = {}) {
  if (stationId) return rows.find(row => row.id === stationId) || null;
  if (!isValidCoords(Number(lat), Number(lon))) return null;
  const candidates = rows.filter(row => Number.isFinite(row.lat) && Number.isFinite(row.lon))
    .map(row => ({ ...row, distance_km: Math.round(haversineKm(Number(lat), Number(lon), row.lat, row.lon) * 100) / 100 }))
    .filter(row => row.distance_km <= maxDistanceKm)
    .sort((a, b) => a.distance_km - b.distance_km);
  return candidates[0] || null;
}

function attachCpcbObservation(weather, observation) {
  weather.cpcbObservation = observation ? {
    station_id: observation.id, station_name: observation.name, city: observation.city, state: observation.state,
    aqi: observation.aqi, category: observation.category, observed_at: observation.observed_at,
    freshness: observation.freshness, reading_state: observation.reading_state,
    distance_km: observation.distance_km ?? 0, source: observation.source,
  } : null;
  if (!observation || observation.freshness !== "fresh" || observation.aqi === null) {
    if (weather.airQuality) {
      weather.airQuality.data_kind = "live_modelled";
      weather.airQuality.source = "CAMS atmospheric model via Open-Meteo";
      weather.airQuality.fallback_reason = observation
        ? "The nearest CPCB reading is delayed or unavailable."
        : "No matching current CPCB station reading was available.";
    }
    return weather;
  }
  const cam = weather.airQuality || {};
  const now = { pm25: null, pm10: null, no2: null, so2: null, co: null, o3: null, nh3: null, ...observation.pollutants };
  weather.airQuality = {
    ...cam,
    aqi: observation.aqi,
    category: observation.category,
    prominent: observation.prominent,
    now,
    updated: observation.observed_at,
    source: observation.source,
    data_kind: "cpcb_observed",
    observation_station: {
      id: observation.id, name: observation.name, city: observation.city,
      state: observation.state, distance_km: observation.distance_km ?? 0,
    },
    forecast_source: cam.forecast?.length ? "Open-Meteo CAMS atmospheric model" : null,
    history_source: cam.history?.length ? "Open-Meteo CAMS atmospheric model" : null,
    forecast: cam.forecast || [],
    history: cam.history || [],
  };
  weather.airQualityError = null;
  weather.source = "Open-Meteo weather + CPCB measured AQI; CAMS used for forecast inputs";
  return weather;
}

export function nearestStations(stations, lat, lon, k = 5) {
  return stations
    .filter(s => s.lat !== null && s.lon !== null)
    .map(s => ({ ...s, distance_km: Math.round(haversineKm(lat, lon, s.lat, s.lon) * 100) / 100 }))
    .sort((a, b) => a.distance_km - b.distance_km)
    .slice(0, k);
}

async function gzipAsset(env, path, cacheKey, ctx) {
  const cache = caches.default;
  const key = new Request(cacheKey);
  const hit = await cache.match(key);
  if (hit) return hit;
  const response = await env.ASSETS.fetch(new Request(new URL(path, "https://assets.local")));
  if (!response.ok) return json({ error: "Data file not found." }, 404);
  // Decompress the pre-compressed JSON asset inside the Worker so every API client
  // (browser, curl, scripts) receives plain JSON. Edge caching still keeps the payload small.
  const compressed = await response.arrayBuffer();
  const stream = new Response(compressed).body.pipeThrough(new DecompressionStream("gzip"));
  const body = await new Response(stream).arrayBuffer();
  const out = new Response(body, {
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "public, max-age=1800, s-maxage=3600",
    },
  });
  const put = cache.put(key, out.clone());
  if (ctx && ctx.waitUntil) ctx.waitUntil(put); else await put;
  return out;
}

// ---------------------------------------------------------------------------
// Live XGBoost inference (saved Nimbora models evaluated at request time)
// ---------------------------------------------------------------------------
const liveModelCache = new Map();
const liveInputCache = new Map();
const round2 = (v) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Math.round(Number(v) * 100) / 100);

async function loadLiveModelAsset(env, target) {
  if (liveModelCache.has(target)) return liveModelCache.get(target);
  const response = await env.ASSETS.fetch(new Request(new URL(`/data/live_models/${target}.bin`, "https://assets.local")));
  if (!response.ok) throw new Error(`Live model asset missing for ${target}`);
  const model = decodeLiveModel(await response.arrayBuffer());
  liveModelCache.set(target, model);
  return model;
}

async function fetchLiveInputs(latitude, longitude) {
  const lat = Number(latitude), lon = Number(longitude);
  const key = `${lat.toFixed(3)},${lon.toFixed(3)}`;
  const hit = liveInputCache.get(key);
  if (hit && Date.now() - hit.ts < 10 * 60 * 1000) return hit.promise;
  const promise = (async () => {
    const airUrl = new URL("https://air-quality-api.open-meteo.com/v1/air-quality");
    airUrl.search = new URLSearchParams({
      latitude: String(lat), longitude: String(lon),
      hourly: POLLUTANTS.map(p => p.api).join(","),
      past_days: "5", forecast_days: "1", timezone: "Asia/Kolkata",
    });
    const weatherUrl = new URL("https://api.open-meteo.com/v1/forecast");
    weatherUrl.search = new URLSearchParams({
      latitude: String(lat), longitude: String(lon),
      hourly: "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation",
      past_days: "5", forecast_days: "1", timezone: "Asia/Kolkata", wind_speed_unit: "kmh",
    });
    const [air, weather] = await Promise.all([fetchJson(airUrl), fetchJson(weatherUrl)]);
    if (!air?.hourly || !weather?.hourly) throw new Error("Live hourly inputs are incomplete");
    return { air, weather };
  })();
  liveInputCache.set(key, { ts: Date.now(), promise });
  try {
    return await promise;
  } catch (error) {
    liveInputCache.delete(key);
    throw error;
  }
}

async function computeLiveForecast(env, station, target) {
  const { air, weather } = await fetchLiveInputs(station.lat, station.lon);
  const row = buildLiveFeatureRow({
    airHourly: air.hourly, weatherHourly: weather.hourly,
    latitude: Number(station.lat), longitude: Number(station.lon),
    originTime: currentIstHour(), cpcbSeries: buildCpcbSeries,
  });
  const model = await loadLiveModelAsset(env, target);
  const preds = predictLiveModel(model, modelFeatureVector(model, row.features));
  const horizons_data = {};
  for (const hm of model.horizons) {
    const p = Number(preds[String(hm.h)]);
    // CPCB-domain validation errors are not a calibrated interval for CAMS inputs.
    // Only report bounds when a separate live-domain calibration is exported.
    const q = Number(hm.live_error_q90);
    let lo = Number.isFinite(q) ? p - q : null;
    let hi = Number.isFinite(q) ? p + q : null;
    if (target === "pm25") {
      if (lo !== null) lo = Math.max(0, lo);
    } else {
      if (lo !== null) lo = Math.max(0, Math.min(lo, 500));
      if (hi !== null) hi = Math.max(0, Math.min(hi, 500));
    }
    horizons_data[String(hm.h)] = [round2(p), round2(lo), round2(hi)];
  }
  return {
    station_id: station.id,
    target,
    mode: "live",
    generated_utc: new Date().toISOString(),
    origin: row.origin.replace("T", " ") + ":00",
    horizons: model.horizons.map(hm => hm.h),
    horizons_data,
    inputs: row.inputs,
    method: "Saved Nimbora XGBoost temporal models evaluated at request time (live inference in the Cloudflare Worker)",
    data_kind: "live_model_forecast",
    inputs_source: "Open-Meteo CAMS hourly pollutants converted to CPCB AQI + Open-Meteo hourly weather, past 5 days up to the current IST hour",
    interval_status: "not_calibrated_for_live_inputs",
    interval_note: "No prediction interval is shown: CPCB-observation validation errors are not calibrated for CAMS model inputs.",
    model_source: "Nimbora temporal XGBoost models trained on CPCB station observations and evaluated on live CAMS/Open-Meteo inputs; transfer performance is not yet independently validated.",
  };
}

// ---------------------------------------------------------------------------
// Worker entry
// ---------------------------------------------------------------------------
async function persistLiveStations(db, stations, fetchedAt) {
  if (!db) return { persisted: false, reason: "D1 binding is not configured" };
  const rows = stations.filter(s => s.latest && s.latest.ts).map(s => ({
    station_id: s.id, observed_at: s.latest.ts, fetched_at: fetchedAt,
    aqi: s.latest.aqi, pm25: s.latest.pm25, pm10: s.latest.pm10,
    prominent: s.latest.prominent, source: s.latest.source,
  }));
  const statements = [];
  for (let i = 0; i < rows.length; i += 12) {
    const chunk = rows.slice(i, i + 12);
    const values = chunk.map(() => "(?, ?, ?, ?, ?, ?, ?, ?)").join(", ");
    const bindings = chunk.flatMap(r => [r.station_id, r.observed_at, r.fetched_at, r.aqi, r.pm25, r.pm10, r.prominent, r.source]);
    statements.push(db.prepare(`INSERT INTO station_live_observations
      (station_id, observed_at, fetched_at, aqi, pm25, pm10, prominent, source)
      VALUES ${values}
      ON CONFLICT(station_id, observed_at) DO UPDATE SET
      fetched_at=excluded.fetched_at, aqi=excluded.aqi, pm25=excluded.pm25,
      pm10=excluded.pm10, prominent=excluded.prominent, source=excluded.source`).bind(...bindings));
  }
  if (statements.length) await db.batch(statements);
  return { persisted: true, rows: rows.length };
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) {
      return env.ASSETS.fetch(request);
    }
    if (request.method !== "GET") {
      return json({ error: "Method not allowed." }, 405, { allow: "GET" });
    }
    const client = request.headers.get("cf-connecting-ip") || "local";
    const limit = checkRateLimit(client);
    if (!limit.allowed) {
      return json({ error: "Too many requests. Please wait a moment and try again." }, 429, {
        "retry-after": String(limit.reset),
        "x-ratelimit-remaining": "0",
      });
    }

    try {
      if (url.pathname === "/api/health") {
        return json({
          status: "ok", service: "AtmoSyn API", version: "3.0.0",
          engines: { weatheroni: "Open-Meteo live weather", nimbora: "CPCB air quality + live XGBoost forecasts" },
          time: new Date().toISOString(),
        });
      }

      if (url.pathname === "/api/locations") {
        const query = (url.searchParams.get("q") || "").trim();
        if (query.length < 2 || query.length > 80) return json({ results: [] });
        if (!isValidCity(query)) return json({ results: [] });
        const cache = caches.default;
        const cacheKey = new Request(new URL("/api/locations?q=" + encodeURIComponent(query.toLowerCase()), url.origin));
        const cached = await cache.match(cacheKey);
        if (cached) return new Response(cached.body, cached);
        try {
          const geoUrl = new URL("https://geocoding-api.open-meteo.com/v1/search");
          geoUrl.search = new URLSearchParams({ name: query, count: "7", language: "en", format: "json" });
          const data = await fetchJson(geoUrl);
          const results = (data.results || []).map(place => ({
            id: place.id, name: place.name, admin1: place.admin1 || "", admin2: place.admin2 || "",
            country: place.country || "", country_code: place.country_code || "",
            latitude: place.latitude, longitude: place.longitude, timezone: place.timezone || "",
          }));
          const output = json({ results }, 200, { "cache-control": "public, max-age=1800, s-maxage=3600" });
          const put = cache.put(cacheKey, output.clone());
          if (ctx && ctx.waitUntil) ctx.waitUntil(put); else await put;
          return output;
        } catch { return json({ error: "Couldn't load location suggestions." }, 502); }
      }

      if (url.pathname === "/api/weather") {
        const city = (url.searchParams.get("city") || "").trim();
        const latRaw = url.searchParams.get("latitude"), lonRaw = url.searchParams.get("longitude");
        const hasCoordinates = latRaw !== null && lonRaw !== null;
        const latitude = hasCoordinates ? Number(latRaw) : null, longitude = hasCoordinates ? Number(lonRaw) : null;
        const validCity = isValidCity(city);
        const validCoordinates = hasCoordinates && isValidCoords(latitude, longitude);
        if (!validCity && !validCoordinates) return json({ error: "Enter a valid city name or location." }, 400);
        const key = validCoordinates ? `coords:${latitude.toFixed(2)},${longitude.toFixed(2)}` : `city:${city.toLowerCase()}`;
        const cache = caches.default;
        const cacheKey = new Request(new URL("/api/weather?key=" + encodeURIComponent(key), url.origin));
        const cached = await cache.match(cacheKey);
        if (cached) return new Response(cached.body, cached);
        try {
          const result = await getWeather({ city, latitude: validCoordinates ? latitude : null, longitude: validCoordinates ? longitude : null });
          if (!result) return json({ error: "We couldn't find that city. Check the spelling and try again." }, 404);
          const output = json(result, 200, { "cache-control": "public, max-age=300, s-maxage=600" });
          const put = cache.put(cacheKey, output.clone());
          if (ctx && ctx.waitUntil) ctx.waitUntil(put); else await put;
          return output;
        } catch (error) { return json({ error: error.message || "Weather service is temporarily unavailable." }, 502); }
      }

      if (url.pathname === "/api/environment") {
        // Current AQI prefers a fresh CPCB monitor observation. CAMS remains a clearly
        // labelled fallback and supplies the gridded forecast when available.
        const stationId = url.searchParams.get("station");
        let lat = url.searchParams.get("latitude") !== null ? Number(url.searchParams.get("latitude")) : null;
        let lon = url.searchParams.get("longitude") !== null ? Number(url.searchParams.get("longitude")) : null;
        let station = null;
        if (stationId) {
          if (!isValidStationId(stationId)) return json({ error: "Invalid station id." }, 400);
          const data = await loadAssetJson(env, "/data/stations.json");
          station = data.stations.find(s => s.id === stationId) || null;
          if (!station) return json({ error: "Station not found." }, 404);
          if (station.lat !== null && station.lon !== null) { lat = station.lat; lon = station.lon; }
        }
        if (!isValidCoords(lat, lon)) return json({ error: "Provide a station id or valid latitude and longitude." }, 400);
        const key = station ? "station:" + station.id : "coords:" + lat.toFixed(3) + "," + lon.toFixed(3);
        const cache = caches.default;
        const cacheKey = new Request(new URL("/api/environment?key=" + encodeURIComponent(key), url.origin));
        const cached = await cache.match(cacheKey);
        if (cached) return new Response(cached.body, cached);
        try {
          const weather = await getWeather({ city: null, latitude: lat, longitude: lon });
          if (!weather) return json({ error: "Location not found." }, 404);
          if (station) weather.location.name = station.name.split(" - ")[0] + " area";
          let cpcbObservation = null;
          try {
            const feed = await getCpcbLiveFeed();
            cpcbObservation = selectCpcbObservation(feed, { stationId: station?.id || null, lat, lon });
          } catch (error) {
            console.warn("CPCB live feed unavailable; using labelled CAMS fallback", error?.message || error);
          }
          attachCpcbObservation(weather, cpcbObservation);
          const out = {
            ...weather,
            station: station ? { id: station.id, name: station.name, city: station.city, state: station.state, operator: station.operator, lat: station.lat, lon: station.lon } : null,
          };
          const output = json(out, 200, { "cache-control": "public, max-age=180, s-maxage=300" });
          const put = cache.put(cacheKey, output.clone());
          if (ctx && ctx.waitUntil) ctx.waitUntil(put); else await put;
          return output;
        } catch (error) { return json({ error: error.message || "Environment service is temporarily unavailable." }, 502); }
      }

      if (url.pathname === "/api/major-cities") {
        const cache = caches.default;
        const cacheKey = new Request(new URL("/api/major-cities", url.origin));
        const cached = await cache.match(cacheKey);
        if (cached) return new Response(cached.body, cached);
        try {
          const airUrl = new URL("https://air-quality-api.open-meteo.com/v1/air-quality");
          airUrl.search = new URLSearchParams({
            latitude: MAJOR_CITIES.map(c => c[1]).join(","),
            longitude: MAJOR_CITIES.map(c => c[2]).join(","),
            hourly: POLLUTANTS.map(p => p.api).join(","),
            past_days: "1", forecast_days: "1", timezone: "Asia/Kolkata",
          });
          const data = await fetchJson(airUrl);
          const rows = Array.isArray(data) ? data : [data];
          const now = currentIstHour();
          const cities = MAJOR_CITIES.map(([name, lat, lon], i) => {
            const series = buildCpcbSeries(rows[i]?.hourly);
            let latest = null;
            for (const point of series) {
              if (point.time <= now && point.aqi !== null) latest = point;
            }
            return {
              city: name, lat, lon,
              aqi: latest?.aqi ?? null,
              prominent: latest?.prominent ?? null,
              category: latest?.category ?? "Unavailable",
              pm25: latest?.raw?.pm25 ?? null,
              pm10: latest?.raw?.pm10 ?? null,
              updated: latest?.time ?? null,
              source: "CAMS atmospheric model via Open-Meteo, CPCB averaging and AQI rules",
              data_kind: "live_modelled",
            };
          });
          const output = json({ count: cities.length, cities, source: "CAMS via Open-Meteo, CPCB AQI",
            fetched_at: new Date().toISOString(), data_kind: "live" }, 200, { "cache-control": "public, max-age=600, s-maxage=900" });
          const put = cache.put(cacheKey, output.clone());
          if (ctx && ctx.waitUntil) ctx.waitUntil(put); else await put;
          return output;
        } catch { return json({ error: "Live city air quality is temporarily unavailable." }, 502); }
      }

      if (url.pathname === "/api/stations/live") {
        // CPCB-only station observations. Offline, delayed and missing readings remain
        // explicit; this endpoint never substitutes CAMS values for a monitor reading.
        try {
          const [directory, feed] = await Promise.all([
            loadAssetJson(env, "/data/stations.json"),
            getCpcbLiveFeed(),
          ]);
          const liveById = new Map(feed.map(row => [row.id, row]));
          const stations = directory.stations.map(station => {
            const observation = liveById.get(station.id) || null;
            if (!observation) return { ...station, latest: null };
            return {
              ...station,
              latest: {
                aqi: observation.aqi,
                category: observation.category,
                prominent: observation.prominent,
                pm25: observation.pollutants.pm25 ?? null,
                pm10: observation.pollutants.pm10 ?? null,
                ts: observation.observed_at,
                source: observation.source,
                data_kind: observation.data_kind,
                freshness: observation.freshness,
                reading_state: observation.reading_state,
              },
            };
          });
          const fetchedAt = new Date().toISOString();
          let persistence = { persisted: false, reason: "D1 binding is not configured" };
          try { persistence = await persistLiveStations(env.ATMOSYN_DB, stations, fetchedAt); }
          catch (error) {
            console.error("D1 CPCB station persistence failed", error && error.stack || error);
            persistence = { persisted: false, reason: "D1 write failed" };
          }
          const observedCount = stations.filter(s => s.latest && s.latest.aqi !== null).length;
          const freshCount = stations.filter(s => s.latest && s.latest.freshness === "fresh").length;
          const output = json({
            count: stations.length, live_count: freshCount, observed_count: observedCount,
            fetched_at: fetchedAt, persistence, data_kind: "cpcb_observed",
            source: "CPCB public live station feed; station monitor observations only",
            stations,
          }, 200, { "cache-control": "public, max-age=180, s-maxage=300" });
          const put = caches.default.put(new Request(new URL("/api/stations/live", url.origin)), output.clone());
          if (ctx && ctx.waitUntil) ctx.waitUntil(put); else await put;
          return output;
        } catch (error) {
          console.error("CPCB live station feed error", error && error.stack || error);
          return json({ error: "CPCB live station observations are temporarily unavailable. CAMS estimates are not substituted in the CPCB station feed." }, 502);
        }
      }

      if (url.pathname === "/api/stations/history") {
        if (!env.ATMOSYN_DB) return json({ error: "Live history storage is not configured yet." }, 503);
        const stationId = url.searchParams.get("station");
        if (!isValidStationId(stationId)) return json({ error: "Provide a valid station id." }, 400);
        const limit = Math.min(Math.max(Number(url.searchParams.get("limit")) || 168, 1), 720);
        const result = await env.ATMOSYN_DB.prepare(
          "SELECT station_id, observed_at, fetched_at, aqi, pm25, pm10, prominent, source FROM station_live_observations WHERE station_id = ? ORDER BY observed_at DESC LIMIT ?"
        ).bind(stationId, limit).all();
        return json({ station_id: stationId, count: result.results?.length || 0,
          observations: (result.results || []).reverse(), data_kind: "cpcb_observed_history" },
          200, { "cache-control": "no-store" });
      }

      if (url.pathname === "/api/stations") {
        const [stations, latest] = await Promise.all([
          loadAssetJson(env, "/data/stations.json"),
          loadAssetJson(env, "/data/latest.json"),
        ]);
        const list = stations.stations.map(s => ({
          ...s, latest: latest.stations[s.id] || null,
        }));
        return json({ count: list.length, snapshot: latest.snapshot, stations: list }, 200, { "cache-control": "public, max-age=600, s-maxage=1800" });
      }

      if (url.pathname === "/api/stations/nearest") {
        const lat = Number(url.searchParams.get("latitude")), lon = Number(url.searchParams.get("longitude"));
        const k = Math.min(Math.max(Number(url.searchParams.get("limit")) || 5, 1), 20);
        if (!isValidCoords(lat, lon)) return json({ error: "Provide valid latitude and longitude." }, 400);
        const [stations, latest] = await Promise.all([
          loadAssetJson(env, "/data/stations.json"),
          loadAssetJson(env, "/data/latest.json"),
        ]);
        const nearest = nearestStations(stations.stations, lat, lon, k).map(s => ({ ...s, latest: latest.stations[s.id] || null }));
        return json({ latitude: lat, longitude: lon, results: nearest }, 200, { "cache-control": "public, max-age=300, s-maxage=900" });
      }

      if (url.pathname === "/api/forecast") {
        // Live forecast: saved XGBoost models evaluated at request time on live Open-Meteo inputs.
        const stationId = url.searchParams.get("station");
        const target = (url.searchParams.get("target") || "aqi").toLowerCase();
        if (!["aqi", "pm25"].includes(target)) return json({ error: "target must be aqi or pm25." }, 400);
        if (!isValidStationId(stationId)) return json({ error: "Provide a valid station id." }, 400);
        const stationsData = await loadAssetJson(env, "/data/stations.json");
        const station = stationsData.stations.find(s => s.id === stationId);
        if (!station) return json({ error: "Station not found." }, 404);
        if (station.lat === null || station.lon === null || !Number.isFinite(Number(station.lat)) || !Number.isFinite(Number(station.lon))) {
          return json({ error: "This station has no coordinates. Live forecast is not available for it. Choose another station." }, 400);
        }
        const cache = caches.default;
        const cacheKey = new Request(new URL(`/api/forecast?live=1&station=${encodeURIComponent(stationId)}&target=${target}`, url.origin));
        const cached = await cache.match(cacheKey);
        if (cached) return new Response(cached.body, cached);
        try {
          const out = await computeLiveForecast(env, station, target);
          const output = json(out, 200, { "cache-control": "public, max-age=300, s-maxage=900" });
          const put = cache.put(cacheKey, output.clone());
          if (ctx && ctx.waitUntil) ctx.waitUntil(put); else await put;
          return output;
        } catch (error) {
          console.error("Live forecast error", stationId, target, error && error.stack || error);
          return json({ error: "Live forecast is temporarily unavailable. Open-Meteo or the live model could not be reached. No guessed values are shown." }, 502);
        }
      }

      if (url.pathname === "/api/forecast/snapshot") {
        // Research snapshot forecast (batch inference from the 30 Nov 2026 feature row). Not used by the live UI.
        const stationId = url.searchParams.get("station");
        const target = (url.searchParams.get("target") || "aqi").toLowerCase();
        if (!["aqi", "pm25"].includes(target)) return json({ error: "target must be aqi or pm25." }, 400);
        if (!isValidStationId(stationId)) return json({ error: "Provide a valid station id." }, 400);
        const data = await loadAssetJson(env, `/data/forecasts_${target}.json`);
        const forecast = data.stations[stationId];
        if (!forecast) return json({ error: "No forecast is available for this station." }, 404);
        return json({
          station_id: stationId, target, mode: "snapshot", generated_utc: data.generated_utc, snapshot: data.snapshot,
          horizons: data.horizons, origin: forecast.origin, horizons_data: forecast.h,
          inputs: forecast.inputs,
          method: "XGBoost temporal model (saved artifacts), batch inference from the latest observed feature row",
          data_kind: "snapshot_model_forecast",
        }, 200, { "cache-control": "public, max-age=600, s-maxage=1800" });
      }

      if (url.pathname === "/api/history") {
        const stationId = url.searchParams.get("station");
        if (!isValidStationId(stationId)) return json({ error: "Provide a valid station id." }, 400);
        return await gzipAsset(env, `/data/history/${stationId}.json.gz`, new URL(`/api/history?station=${stationId}`, url.origin).toString(), ctx);
      }
      if (url.pathname === "/api/anomalies") {
        return await gzipAsset(env, "/data/anomalies.json.gz", new URL("/api/anomalies", url.origin).toString(), ctx);
      }
      if (url.pathname === "/api/episodes") {
        return await gzipAsset(env, "/data/episodes.json.gz", new URL("/api/episodes", url.origin).toString(), ctx);
      }
      if (url.pathname === "/api/high-pollution") {
        return await gzipAsset(env, "/data/high_pollution.json.gz", new URL("/api/high-pollution", url.origin).toString(), ctx);
      }

      return json({ error: "API endpoint not found." }, 404);
    } catch (error) {
      console.error("AtmoSyn API error", url.pathname, error && error.stack || error);
      return json({ error: "The service is temporarily unavailable. Please try again shortly." }, 502);
    }
  },

  async scheduled(controller, env, ctx) {
    const base = (env.ATMOSYN_BASE_URL || "https://atmosyn.harshit2k9.workers.dev").replace(/\/$/, "");
    const task = fetch(`${base}/api/stations/live`, {
      headers: { "user-agent": "AtmoSyn scheduled live-data collector" },
    }).then(async response => {
      if (!response.ok) throw new Error(`Scheduled live collection failed: HTTP ${response.status}`);
      const payload = await response.json();
      console.log("AtmoSyn scheduled live collection", {
        fetched_at: payload.fetched_at, live_count: payload.live_count, persistence: payload.persistence,
      });
    });
    ctx.waitUntil(task);
  },
};
