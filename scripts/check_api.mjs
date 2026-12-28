// Integration checks for a running AtmoSyn Worker (local `npm run dev` or deployed URL).
// Usage: ATMOSYN_URL=http://127.0.0.1:8787 node scripts/check_api.mjs
const BASE = (process.env.ATMOSYN_URL || "http://127.0.0.1:8787").replace(/\/$/, "");
let passed = 0, failed = 0;
const check = (name, cond, detail = "") => {
  if (cond) { passed += 1; console.log(`  ok   ${name}`); }
  else { failed += 1; console.error(`  FAIL ${name}${detail ? " — " + detail : ""}`); }
};
const get = async (path, opts = {}) => {
  const response = await fetch(BASE + path, opts);
  const text = await response.text();
  let json = null;
  try { json = JSON.parse(text); } catch { /* not json */ }
  return { response, json, text };
};

const health = await get("/api/health");
check("health 200", health.response.status === 200 && health.json?.status === "ok");

const index = await get("/");
check("index.html served", index.response.status === 200 && index.text.includes("AtmoSyn"));

const manifest = await get("/data/manifest.json");
check("manifest names AtmoSyn", manifest.json?.name === "AtmoSyn" && manifest.json?.counts?.stations === 350);
check("model validation passed", manifest.json?.model_validation?.status === "ok");

const locations = await get("/api/locations?q=Delhi");
check("locations returns suggestions", Array.isArray(locations.json?.results) && locations.json.results.length > 0);

const weather = await get("/api/weather?city=Delhi");
check("weather has current + hourly + daily", weather.response.status === 200 && weather.json?.current?.temperature_2m !== undefined && weather.json?.hourly?.time?.length > 0 && weather.json?.daily?.time?.length === 7);
check("weather includes live CPCB air quality", weather.json?.airQuality?.aqi > 0 && weather.json.airQuality.forecast.length > 0);
check("CO concentration in mg/m3", weather.json?.airQuality?.now?.co === null || weather.json.airQuality.now.co < 100);

const env = await get("/api/environment?station=site_5469");
check("environment for station (live APIs)", env.response.status === 200 && env.json?.station?.id === "site_5469" && env.json?.airQuality?.aqi > 0);
check("environment has last 24 h AQI history", env.json?.airQuality?.history?.length >= 10);

const envCoords = await get("/api/environment?latitude=28.6139&longitude=77.209");
check("environment for coordinates", envCoords.response.status === 200 && envCoords.json?.current?.weather_code !== undefined);

const nearest = await get("/api/stations/nearest?latitude=28.6139&longitude=77.209&limit=3");
check("nearest stations sorted", nearest.response.status === 200 && nearest.json?.results?.length === 3 && nearest.json.results[0].distance_km <= nearest.json.results[1].distance_km);

const stations = await get("/api/stations");
check("stations endpoint lists 350 with latest observed archive", stations.json?.count === 350 && stations.json.stations[0].latest?.aqi !== undefined);

const liveStations = await get("/api/stations/live");
check("national station map uses live CAMS estimates", liveStations.response.status === 200 && liveStations.json?.count === 350 && liveStations.json?.live_count > 0);
check("live station map never substitutes archived observations", liveStations.json?.stations?.every(s => s.latest === null || s.latest.data_kind === "live_modelled"));

const fcAqi = await get("/api/forecast?station=site_5469&target=aqi");
const fcPm = await get("/api/forecast?station=site_5469&target=pm25");
check("AQI forecast has 5 horizons", fcAqi.response.status === 200 && ["1", "3", "6", "12", "24"].every(h => Array.isArray(fcAqi.json?.horizons_data?.[h])));
check("AQI forecast does not publish uncalibrated CAMS intervals", fcAqi.json?.interval_status === "not_calibrated_for_live_inputs" && Object.values(fcAqi.json.horizons_data).every(([, lo, hi]) => lo === null && hi === null));
check("PM2.5 forecast has 5 horizons", fcPm.response.status === 200 && ["1", "3", "6", "12", "24"].every(h => Array.isArray(fcPm.json?.horizons_data?.[h])));
check("PM2.5 forecast does not publish uncalibrated CAMS intervals", fcPm.json?.interval_status === "not_calibrated_for_live_inputs" && Object.values(fcPm.json.horizons_data).every(([, lo, hi]) => lo === null && hi === null));
check("forecast is live model inference", fcAqi.json?.mode === "live" && fcAqi.json?.data_kind === "live_model_forecast" && fcAqi.json?.method?.includes("request time"));
const istNow = new Date(Date.now() + 5.5 * 3600 * 1000).toISOString().slice(0, 13).replace("T", " ") + ":00:00";
const originMs = Date.parse(String(fcAqi.json?.origin || "").replace(" ", "T") + "Z");
const nowMs = Date.parse(istNow.replace(" ", "T") + "Z");
check("live forecast origin is current IST hour", Number.isFinite(originMs) && Math.abs(originMs - nowMs) <= 3600000, `origin=${fcAqi.json?.origin} now=${istNow}`);
check("live forecast inputs are live CAMS/weather", fcAqi.json?.inputs?.latitude !== undefined && fcAqi.json?.inputs?.aqi_last_obs > 0 && String(fcAqi.json?.inputs_source || "").includes("Open-Meteo"));
check("live forecast differs from snapshot forecast", fcAqi.json?.origin !== manifest.json?.snapshot_time);

// snapshot endpoint (research batch export) still matches the static saved-model export exactly
const staticFc = await get("/data/forecasts_aqi.json");
const snapFc = await get("/api/forecast/snapshot?station=site_5469&target=aqi");
const s = staticFc.json.stations.site_5469;
check("snapshot endpoint equals saved-model export", snapFc.response.status === 200 && snapFc.json?.mode === "snapshot" && JSON.stringify(s.h) === JSON.stringify(snapFc.json.horizons_data));

const noCoord = await get("/api/forecast?station=site_1541&target=aqi");
check("station without coordinates returns clear 400", noCoord.response.status === 400 && String(noCoord.json?.error || "").includes("coordinates"));

const history = await get("/api/history?station=site_5469");
check("history gzip decompressed", history.response.status === 200 && history.json?.daily?.d?.length > 1000 && history.json?.hourly?.ts?.length > 100);
check("history has patterns, baseline, correlations", history.json?.patterns?.hour?.mean?.length === 24 && history.json?.baseline?.n > 0 && history.json?.corr?.cols?.length === 8);

const anomalies = await get("/api/anomalies");
check("anomalies gzip decompressed", anomalies.response.status === 200 && anomalies.json?.ts?.length > 100000 && anomalies.json?.si?.length === anomalies.json?.ts?.length);
const episodes = await get("/api/episodes");
check("episodes gzip decompressed", episodes.response.status === 200 && episodes.json?.start?.length > 1000);
const hp = await get("/api/high-pollution");
check("high pollution windows decompressed", hp.response.status === 200 && hp.json?.si?.length > 50000);

const cities = await get("/api/major-cities");
check("major cities live AQI", cities.response.status === 200 && cities.json?.cities?.length === 30 && cities.json.cities.some(c => c.aqi > 0));

const bad = [
  ["/api/weather", 400], ["/api/weather?city=%3Cscript%3E", 400], ["/api/forecast?station=site_5469&target=bad", 400], ["/api/forecast?station=../x&target=aqi", 400], ["/api/forecast?station=site_0000&target=aqi", 404],
  ["/api/history?station=../x", 400], ["/api/stations/nearest?latitude=999&longitude=77", 400], ["/api/unknown", 404],
];
for (const [path, expected] of bad) {
  const r = await get(path);
  check(`invalid request ${path} -> ${expected}`, r.response.status === expected, `got ${r.response.status}`);
}

console.log(`\nAPI checks: ${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
