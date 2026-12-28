/**
 * Live XGBoost inference for the AtmoSyn Worker.
 *
 * - decodeLiveModel: reads the compact ASM1 binary exported by scripts/export_live_models.py
 * - predictLiveModel: evaluates the exact saved trees (up to best_iteration) on a feature vector
 * - buildLiveFeatureRow: builds the 62 causal features from live Open-Meteo hourly air-quality
 *   (CAMS pollutants converted to CPCB AQI) and weather data, using the same formulas as
 *   src/nimbora/features/build_features.py.
 */

function isNum(v) {
  return v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v));
}

function num(v) {
  return isNum(v) ? Number(v) : NaN;
}

function ffill(values, limit) {
  const out = new Array(values.length);
  let last = NaN, gap = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (Number.isFinite(v)) { last = v; gap = 0; out[i] = v; }
    else { gap += 1; out[i] = (Number.isFinite(last) && gap <= limit) ? last : NaN; }
  }
  return out;
}

function rollStat(arr, end, window, minSamples, kind) {
  const start = Math.max(0, end - window + 1);
  let count = 0, sum = 0, min = Infinity, max = -Infinity;
  let sq = 0;
  const vals = kind === "std" ? [] : null;
  for (let i = start; i <= end; i++) {
    const v = arr[i];
    if (Number.isFinite(v)) {
      count += 1;
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
      if (vals) vals.push(v);
    }
  }
  if (count < minSamples) return NaN;
  if (kind === "mean") return sum / count;
  if (kind === "sum") return sum;
  if (kind === "min") return min;
  if (kind === "max") return max;
  if (kind === "std") {
    if (count < 2) return NaN;
    const mean = sum / count;
    for (const v of vals) sq += (v - mean) * (v - mean);
    return Math.sqrt(sq / (count - 1));
  }
  return NaN;
}

function obsFrac(raw, end, window) {
  const start = Math.max(0, end - window + 1);
  let valid = 0;
  for (let i = start; i <= end; i++) if (Number.isFinite(raw[i])) valid += 1;
  if (valid < Math.ceil(window * 0.5)) return NaN;
  return valid / (end - start + 1);
}

function lag(arr, end, k) {
  const i = end - k;
  return i >= 0 ? arr[i] : NaN;
}

function diffAt(arr, end, k) {
  const i = end - k;
  if (i < 0) return NaN;
  return arr[end] - arr[i];
}

function pad2(n) { return String(n).padStart(2, "0"); }

/** "2026-12-28T09:00" (IST local time) -> calendar features. */
export function calendarFeatures(originTime) {
  const m = /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):/.exec(String(originTime));
  if (!m) return {};
  const year = Number(m[1]), month = Number(m[2]), day = Number(m[3]), hour = Number(m[4]);
  const ms = Date.UTC(year, month - 1, day, hour, 0, 0);
  const d = new Date(ms);
  const dow = (d.getUTCDay() + 6) % 7; // Monday = 0
  const doy = Math.floor((Date.UTC(year, month - 1, day) - Date.UTC(year, 0, 1)) / 86400000) + 1;
  const twoPi = Math.PI * 2;
  return {
    hour_sin: Math.sin(twoPi * hour / 24), hour_cos: Math.cos(twoPi * hour / 24),
    dow_sin: Math.sin(twoPi * dow / 7), dow_cos: Math.cos(twoPi * dow / 7),
    month_sin: Math.sin(twoPi * (month - 1) / 12), month_cos: Math.cos(twoPi * (month - 1) / 12),
    doy_sin: Math.sin(twoPi * doy / 365.25), doy_cos: Math.cos(twoPi * doy / 365.25),
    is_weekend: dow >= 5 ? 1 : 0,
  };
}

/** Current hour in IST as "YYYY-MM-DDTHH:00". */
export function currentIstHour(nowMs = Date.now()) {
  const ist = new Date(nowMs + 5.5 * 3600 * 1000);
  return `${ist.getUTCFullYear()}-${pad2(ist.getUTCMonth() + 1)}-${pad2(ist.getUTCDate())}T${pad2(ist.getUTCHours())}:00`;
}

/**
 * Build one causal feature row at the current IST hour from live Open-Meteo hourly data.
 *
 * @param {object} p
 * @param {object} p.airHourly  raw Open-Meteo air-quality `hourly` object (all 7 pollutants)
 * @param {object} p.weatherHourly raw Open-Meteo forecast `hourly` (temperature_2m, relative_humidity_2m, wind_speed_10m [km/h], wind_direction_10m, precipitation)
 * @param {number} p.latitude
 * @param {number} p.longitude
 * @param {string} p.originTime target IST hour "YYYY-MM-DDTHH:00"
 * @param {function} p.cpcbSeries function(hourly) -> [{time, aqi, raw}] (Worker buildCpcbSeries)
 * @returns {{origin:string, features:object, inputs:object, hoursUsed:number}}
 */
export function buildLiveFeatureRow({ airHourly, weatherHourly, latitude, longitude, originTime, cpcbSeries }) {
  if (!airHourly || !Array.isArray(airHourly.time) || !airHourly.time.length) throw new Error("Air-quality hourly data is missing.");
  if (!weatherHourly || !Array.isArray(weatherHourly.time) || !weatherHourly.time.length) throw new Error("Weather hourly data is missing.");
  if (typeof cpcbSeries !== "function") throw new Error("cpcbSeries function is required.");

  const rows = cpcbSeries(airHourly);
  if (!rows.length) throw new Error("Air-quality series could not be built.");

  const wIndex = new Map();
  for (let i = 0; i < weatherHourly.time.length; i++) wIndex.set(weatherHourly.time[i], i);
  const wArr = (key) => weatherHourly[key] || [];

  // Origin: latest valid AQI hour at or before originTime (current IST hour).
  let originIdx = -1;
  for (let i = rows.length - 1; i >= 0; i--) {
    if (String(rows[i].time) > originTime) continue;
    if (rows[i].aqi !== null && Number.isFinite(rows[i].aqi) && wIndex.has(rows[i].time)) { originIdx = i; break; }
  }
  if (originIdx < 0) throw new Error("No live hourly data is available for this location yet.");
  const origin = rows[originIdx].time;

  const n = originIdx + 1;
  const aqiRaw = new Array(n), pm25Raw = new Array(n), pm10Raw = new Array(n), no2Raw = new Array(n);
  const so2Raw = new Array(n), coRaw = new Array(n), o3Raw = new Array(n), nh3Raw = new Array(n);
  const atRaw = new Array(n), rhRaw = new Array(n), wsRaw = new Array(n), wdRaw = new Array(n), rfRaw = new Array(n);
  const missingRaw = new Array(n);
  for (let i = 0; i < n; i++) {
    const r = rows[i];
    aqiRaw[i] = r.aqi !== null && Number.isFinite(r.aqi) ? r.aqi : NaN;
    const raw = r.raw || {};
    pm25Raw[i] = num(raw.pm25); pm10Raw[i] = num(raw.pm10); no2Raw[i] = num(raw.no2);
    so2Raw[i] = num(raw.so2); coRaw[i] = num(raw.co); o3Raw[i] = num(raw.o3); nh3Raw[i] = num(raw.nh3);
    const wi = wIndex.get(r.time);
    if (wi === undefined) {
      atRaw[i] = rhRaw[i] = wsRaw[i] = wdRaw[i] = rfRaw[i] = NaN;
      missingRaw[i] = 1;
    } else {
      const at = num(wArr("temperature_2m")[wi]);
      const rh = num(wArr("relative_humidity_2m")[wi]);
      const wsKmh = num(wArr("wind_speed_10m")[wi]);
      const wd = num(wArr("wind_direction_10m")[wi]);
      const rf = num(wArr("precipitation")[wi]);
      atRaw[i] = at; rhRaw[i] = rh;
      wsRaw[i] = Number.isFinite(wsKmh) ? wsKmh / 3.6 : NaN; // km/h -> m/s (training unit)
      wdRaw[i] = wd; rfRaw[i] = rf;
      let miss = 0;
      if (!Number.isFinite(at)) miss += 1;
      if (!Number.isFinite(rh)) miss += 1;
      if (!Number.isFinite(wsKmh)) miss += 1;
      if (!Number.isFinite(wd)) miss += 1;
      if (!Number.isFinite(rf)) miss += 1;
      missingRaw[i] = miss / 5;
    }
  }

  const aqiF = ffill(aqiRaw, 6);
  const pm25F = ffill(pm25Raw, 3), pm10F = ffill(pm10Raw, 3), no2F = ffill(no2Raw, 3);
  const so2F = ffill(so2Raw, 3), coF = ffill(coRaw, 3), o3F = ffill(o3Raw, 3), nh3F = ffill(nh3Raw, 3);
  const atF = ffill(atRaw, 3), rhF = ffill(rhRaw, 3), wsF = ffill(wsRaw, 3), wdF = ffill(wdRaw, 3), rfF = ffill(rfRaw, 3);

  const e = originIdx;
  const f = {};
  for (const k of [1, 2, 3, 6, 12, 24]) f[`aqi_lag_${k}`] = lag(aqiF, e, k);
  for (const k of [1, 3, 6, 24]) f[`aqi_diff_${k}`] = diffAt(aqiF, e, k);
  f.aqi_roll_mean_6 = rollStat(aqiF, e, 6, 3, "mean");
  f.aqi_roll_mean_12 = rollStat(aqiF, e, 12, 6, "mean");
  f.aqi_roll_mean_24 = rollStat(aqiF, e, 24, 12, "mean");
  f.aqi_roll_mean_72 = rollStat(aqiF, e, 72, 36, "mean");
  f.aqi_roll_std_24 = rollStat(aqiF, e, 24, 12, "std");
  f.aqi_roll_min_24 = rollStat(aqiF, e, 24, 12, "min");
  f.aqi_roll_max_24 = rollStat(aqiF, e, 24, 12, "max");
  f.aqi_age_h = Number.isFinite(aqiRaw[e]) ? 0 : NaN;
  f.aqi_obs_frac_24 = obsFrac(aqiRaw, e, 24);
  f.aqi_obs_frac_72 = obsFrac(aqiRaw, e, 72);

  f.pm25_cur = pm25F[e];
  f.pm25_lag_1 = lag(pm25F, e, 1); f.pm25_lag_3 = lag(pm25F, e, 3); f.pm25_lag_24 = lag(pm25F, e, 24);
  f.pm25_roll_mean_24 = rollStat(pm25F, e, 24, 12, "mean");
  f.pm25_roll_mean_72 = rollStat(pm25F, e, 72, 36, "mean");
  f.pm25_obs_frac_24 = obsFrac(pm25Raw, e, 24);
  f.pm10_cur = pm10F[e]; f.pm10_lag_1 = lag(pm10F, e, 1); f.pm10_lag_24 = lag(pm10F, e, 24);
  f.pm10_roll_mean_24 = rollStat(pm10F, e, 24, 12, "mean");
  f.pm25_pm10_ratio = (Number.isFinite(pm10F[e]) && pm10F[e] > 0 && Number.isFinite(pm25F[e]))
    ? Math.min(3, Math.max(0, pm25F[e] / pm10F[e])) : NaN;
  f.no2_cur = no2F[e]; f.no2_lag_1 = lag(no2F, e, 1); f.no2_roll_mean_24 = rollStat(no2F, e, 24, 12, "mean");
  f.o3_cur = o3F[e]; f.o3_roll_mean_24 = rollStat(o3F, e, 24, 12, "mean");
  f.so2_cur = so2F[e]; f.co_cur = coF[e]; f.nh3_cur = nh3F[e];

  const wd = wdF[e];
  const wdRad = Number.isFinite(wd) ? wd * Math.PI / 180 : NaN;
  f.at_cur = atF[e]; f.rh_cur = rhF[e]; f.ws_cur = wsF[e];
  f.wd_sin = Number.isFinite(wdRad) ? Math.sin(wdRad) : NaN;
  f.wd_cos = Number.isFinite(wdRad) ? Math.cos(wdRad) : NaN;
  f.rf_cur = rfF[e];
  f.at_roll_mean_24 = rollStat(atF, e, 24, 12, "mean");
  f.rh_roll_mean_24 = rollStat(rhF, e, 24, 12, "mean");
  f.ws_roll_mean_24 = rollStat(wsF, e, 24, 12, "mean");
  f.rf_roll_sum_6 = rollStat(rfF, e, 6, 3, "sum");
  f.weather_missing_frac_24 = rollStat(missingRaw, e, 24, 12, "mean");

  Object.assign(f, calendarFeatures(origin));
  f.latitude = Number(latitude);
  f.longitude = Number(longitude);

  // Friendly inputs for the UI (same keys as the research snapshot export).
  const inputs = {
    ts: origin.replace("T", " ") + ":00",
    aqi_last_obs: Number.isFinite(aqiF[e]) ? Math.round(aqiF[e] * 10) / 10 : null,
    aqi_age_h: 0,
    pm25: Number.isFinite(pm25F[e]) ? Math.round(pm25F[e] * 10) / 10 : null,
    pm10: Number.isFinite(pm10F[e]) ? Math.round(pm10F[e] * 10) / 10 : null,
    no2: Number.isFinite(no2F[e]) ? Math.round(no2F[e] * 10) / 10 : null,
    so2: Number.isFinite(so2F[e]) ? Math.round(so2F[e] * 10) / 10 : null,
    co: Number.isFinite(coF[e]) ? Math.round(coF[e] * 100) / 100 : null,
    o3: Number.isFinite(o3F[e]) ? Math.round(o3F[e] * 10) / 10 : null,
    nh3: Number.isFinite(nh3F[e]) ? Math.round(nh3F[e] * 10) / 10 : null,
    at: Number.isFinite(atF[e]) ? Math.round(atF[e] * 10) / 10 : null,
    rh: Number.isFinite(rhF[e]) ? Math.round(rhF[e] * 10) / 10 : null,
    ws: Number.isFinite(wsF[e]) ? Math.round(wsF[e] * 100) / 100 : null,
    wd: Number.isFinite(wdF[e]) ? Math.round(wdF[e]) : null,
    rf: Number.isFinite(rfF[e]) ? Math.round(rfF[e] * 100) / 100 : null,
    pm25_pm10_ratio: Number.isFinite(f.pm25_pm10_ratio) ? Math.round(f.pm25_pm10_ratio * 1000) / 1000 : null,
    aqi_roll_mean_24: Number.isFinite(f.aqi_roll_mean_24) ? Math.round(f.aqi_roll_mean_24 * 10) / 10 : null,
    latitude: f.latitude,
    longitude: f.longitude,
  };
  return { origin, features: f, inputs, hoursUsed: n };
}

// ---------------------------------------------------------------------------
// Compact ASM1 model decoding and exact tree evaluation
// ---------------------------------------------------------------------------
const decodedCache = new Map();

export function decodeLiveModel(buffer) {
  const bytes = buffer instanceof ArrayBuffer ? new Uint8Array(buffer) : new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]) !== "ASM1") throw new Error("Unsupported live model format.");
  const metaLen = view.getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + metaLen)).replace(/\0+$/, ""));
  let off = 8 + metaLen;
  const raw = {};
  for (const [k, nbytes] of Object.entries(meta.arraySizes)) {
    raw[k] = bytes.subarray(off, off + nbytes);
    off += nbytes;
  }
  const i32 = (b) => new Int32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const u32 = (b) => new Uint32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const f32 = (b) => new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  const model = {
    meta,
    treeRoot: i32(raw.treeRoot),
    treeInternalStart: u32(raw.treeInternalStart),
    left: i32(raw.left),
    right: i32(raw.right),
    feat: raw.feat,
    thr: f32(raw.thr),
    leaf: f32(raw.leaf),
    horizons: meta.horizons,
    features: meta.features,
  };
  return model;
}

export function getCachedLiveModel(cacheKey, loader) {
  if (decodedCache.has(cacheKey)) return decodedCache.get(cacheKey);
  const model = loader();
  decodedCache.set(cacheKey, model);
  return model;
}

export function clearLiveModelCache() { decodedCache.clear(); }

/**
 * Evaluate all horizons of a decoded model on one feature vector (float32).
 * Returns {"1": pred, "3": pred, ...}.
 */
export function predictLiveModel(model, featureVector) {
  const x = featureVector;
  const { treeRoot, left, right, feat, thr, leaf } = model;
  const out = {};
  for (const hm of model.horizons) {
    let sum = hm.base_score;
    for (let t = hm.tree_start; t < hm.tree_end; t++) {
      let node = treeRoot[t];
      while (node >= 0) {
        const f = feat[node];
        const v = x[f & 127];
        const goLeft = v !== v ? (f & 128) !== 0 : v < thr[node];
        node = goLeft ? left[node] : right[node];
      }
      sum += leaf[-node - 1];
    }
    out[String(hm.h)] = sum;
  }
  return out;
}

/** Build the model feature vector (float32) from a feature-name map. */
export function modelFeatureVector(model, featureMap) {
  const vec = new Float32Array(model.features.length);
  for (let i = 0; i < model.features.length; i++) {
    const v = featureMap[model.features[i]];
    vec[i] = (v === null || v === undefined || !Number.isFinite(Number(v))) ? NaN : Math.fround(Number(v));
  }
  return vec;
}

export { isNum };
