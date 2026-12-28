// Shared helpers for live Weatheroni + Nimbora data views.
import * as C from "./core.js";
import { api } from "./api.js";
import { createChart, lineDataset, noLegend, registerPlugins } from "./charts.js";

export async function fetchLive(ctx) {
  const target = ctx.liveTarget();
  if (!target) throw new Error("The selected station has no coordinates. Pick another station or search for a city.");
  const env = await api.environment({ station: target.station, lat: target.lat, lon: target.lon });
  return { env, target };
}

export function uvNote(uv) {
  if (uv === null || uv === undefined) return "UV data unavailable";
  if (uv < 3) return "Low exposure";
  if (uv < 6) return "Moderate exposure";
  if (uv < 8) return "High exposure";
  if (uv < 11) return "Very high exposure";
  return "Extreme exposure";
}
export function uvLevelClass(uv) {
  if (uv === null || uv === undefined) return "";
  if (uv < 3) return "good";
  if (uv < 6) return "warn";
  return "danger";
}

export function indexOfTime(times, currentTime) {
  if (!Array.isArray(times) || !times.length) return 0;
  let idx = times.indexOf(currentTime);
  if (idx < 0) {
    idx = 0;
    for (let i = 0; i < times.length; i++) if (times[i] <= currentTime) idx = i;
  }
  return idx;
}

export function hourlySlice(env, count = 24) {
  const h = env.hourly || {};
  const times = h.time || [];
  const start = indexOfTime(times, env.current?.time);
  const out = [];
  for (let i = start; i < Math.min(times.length, start + count); i++) {
    out.push({
      time: times[i], temp: h.temperature_2m?.[i], feels: h.apparent_temperature?.[i],
      humidity: h.relative_humidity_2m?.[i], rainProb: h.precipitation_probability?.[i],
      precip: h.precipitation?.[i], code: h.weather_code?.[i], isDay: h.is_day?.[i],
      wind: h.wind_speed_10m?.[i], windDir: h.wind_direction_10m?.[i], uv: h.uv_index?.[i],
    });
  }
  return out;
}

export function hourlyStripHtml(env, units) {
  return hourlySlice(env, 24).map(h => `
    <div class="hour-cell">
      <div class="h-time">${C.esc(C.fmtHour(h.time))}</div>
      <div class="h-icon" aria-hidden="true">${C.weatherSymbol(h.code, h.isDay)}</div>
      <div class="h-temp">${C.fmtTemp(h.temp, units)}</div>
      <div class="h-rain">${h.rainProb !== null && h.rainProb !== undefined ? C.num(h.rainProb, 0) + "% rain" : "&nbsp;"}</div>
    </div>`).join("");
}

export function dailySlice(env) {
  const d = env.daily || {};
  return (d.time || []).map((time, i) => ({
    time, code: d.weather_code?.[i], tmax: d.temperature_2m_max?.[i], tmin: d.temperature_2m_min?.[i],
    sunrise: d.sunrise?.[i], sunset: d.sunset?.[i], uvMax: d.uv_index_max?.[i],
    rainProb: d.precipitation_probability_max?.[i], rainSum: d.precipitation_sum?.[i],
    windMax: d.wind_speed_10m_max?.[i],
  }));
}

export function dailyStripHtml(env, units) {
  return dailySlice(env).map((d, i) => `
    <div class="day-cell">
      <div class="d-name">${i === 0 ? "Today" : C.esc(C.fmtDay(d.time))}</div>
      <div class="d-icon" aria-hidden="true">${C.weatherSymbol(d.code, 1)}</div>
      <div class="d-temp">${C.fmtTemp(d.tmax, units)} <span class="muted">/ ${C.fmtTemp(d.tmin, units)}</span></div>
      <div class="d-sub">${d.rainProb !== null && d.rainProb !== undefined ? C.num(d.rainProb, 0) + "% rain" : "–"}</div>
    </div>`).join("");
}

export function airHeroHtml(env, { compact = false } = {}) {
  const air = env.airQuality;
  if (!air) {
    return `<div class="hero-block"><div class="label">Air quality · live</div><p class="meta" style="margin-top:10px">${C.esc(env.airQualityError || "Air-quality data is not available for this location.")}</p><p class="meta">No value is shown instead of a guess.</p></div>`;
  }
  const color = C.AQI_COLORS[air.category] || C.AQI_COLORS.Unavailable;
  const fg = ["Good", "Satisfactory", "Moderate"].includes(air.category) ? "#0f172a" : "#ffffff";
  const measured = air.data_kind === "cpcb_observed";
  const sourceLabel = measured ? "CPCB monitor · measured" : "CAMS model · estimated";
  const stationLabel = air.observation_station?.name ? ` · ${air.observation_station.name}` : "";
  const big = compact ? "2.6rem" : "3.6rem";
  return `
    <div class="hero-block">
      <div class="label">Air quality · ${sourceLabel}</div>
      <div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap">
        <div class="big-number" style="font-size:${big}">${C.num(air.aqi, 0)}</div>
        <span class="pill-cat" style="background:${color};color:${fg}">${C.esc(air.category)}</span>
      </div>
      <div class="meta">${measured ? "Measured CPCB AQI" : "CAMS-derived AQI"} · prominent pollutant: ${C.esc((air.prominent || "n/a").toUpperCase())}</div>
      <div class="meta" style="margin-top:4px;color:#e2e8f0">${C.esc(C.AQI_ADVICE[air.category] || "")}</div>
      <div class="meta" style="margin-top:8px;font-size:0.78rem">Updated ${C.esc(C.fmtDateTime(air.updated))} IST${measured ? C.esc(stationLabel) : " · modelled at this location"}</div>
    </div>`;
}

export function weatherHeroHtml(env, units) {
  const cur = env.current || {};
  const loc = env.location || {};
  const color = C.aqiColor(env.airQuality?.aqi);
  return `
    <div class="hero-block">
      <div class="label">Weather · live Open-Meteo</div>
      <div style="display:flex;align-items:center;gap:14px;margin-top:4px">
        <div class="weather-symbol-lg" aria-hidden="true">${C.weatherSymbol(cur.weather_code, cur.is_day)}</div>
        <div>
          <div class="big-number">${C.num(C.tempValue(cur.temperature_2m, units), 0)}<span class="unit">°${units}</span></div>
          <div class="meta"><strong style="color:#fff">${C.esc(cur.description || "–")}</strong> · feels like ${C.fmtTemp(cur.apparent_temperature, units)}</div>
        </div>
      </div>
      <div class="meta" style="margin-top:8px">${C.esc(loc.name || "")}${loc.admin1 ? ", " + C.esc(loc.admin1) : ""} · ${C.esc(loc.timezone || "")}</div>
      <div class="meta" style="font-size:0.78rem">Humidity ${C.num(cur.relative_humidity_2m, 0)}% · Wind ${C.num(cur.wind_speed_10m, 1)} km/h ${C.windDir(cur.wind_direction_10m)} · Pressure ${C.num(cur.pressure_msl, 0)} hPa</div>
    </div>`;
}

export function statusBadge(env) {
  return `<span class="badge live">LIVE API</span> <span class="badge snapshot">Fetched ${C.esc(C.fmtDateTime(env.fetched_at))}</span>`;
}

export function bestAirWindows(forecast, duration = 2) {
  const rows = [];
  const f = (forecast || []).filter(r => r.aqi !== null && Number.isFinite(Number(r.aqi)));
  for (let i = 0; i <= f.length - duration; i++) {
    const win = f.slice(i, i + duration);
    const mean = win.reduce((s, r) => s + Number(r.aqi), 0) / win.length;
    const endMs = (C.isoToHours(win[win.length - 1].time) + 1) * 3600000 + C.TS0;
    rows.push({
      start: win[0].time, end: new Date(endMs).toISOString().slice(0, 16).replace("T", " "),
      aqi: mean, category: C.aqiCategory(mean), peak: Math.max(...win.map(r => Number(r.aqi))), duration,
    });
  }
  if (!rows.length) return null;
  const sorted = [...rows].sort((a, b) => a.aqi - b.aqi);
  const worst = [...rows].sort((a, b) => b.aqi - a.aqi)[0];
  return { best: sorted[0], worst, rows: sorted };
}

export function liveAirChart(canvas, env) {
  const air = env.airQuality;
  if (!canvas || !air) return;
  registerPlugins();
  const labels = [...air.history.map(r => r.time), ...air.forecast.map(r => r.time)];
  const hist = [...air.history.map(r => r.aqi), ...air.forecast.map(() => null)];
  const fc = [...air.history.map(() => null), ...air.forecast.map(r => r.aqi)];
  createChart(canvas, {
    type: "line",
    data: {
      labels: labels.map(t => C.fmtHour(t)),
      datasets: [
        lineDataset("Last 24 h (live)", hist, "#60a5fa", { fill: true, fillColor: "rgba(96,165,250,0.12)", tension: 0.35, pointRadius: 2 }),
        lineDataset("Next 24 h (CAMS forecast)", fc, "#2dd4bf", { dash: [6, 4], tension: 0.35, pointRadius: 2 }),
      ],
    },
    options: {
      plugins: { legend: { position: "bottom" }, aqiBands: { enabled: true } },
      scales: { y: { beginAtZero: false, suggestedMin: 0, suggestedMax: 150, title: { display: true, text: "CPCB AQI", color: chartText(), font: { size: 11 } } } },
    },
  });
}
function chartText() { return getComputedStyle(document.documentElement).getPropertyValue("--muted").trim() || "#64748b"; }
