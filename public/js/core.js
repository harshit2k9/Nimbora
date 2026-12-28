// Shared helpers for AtmoSyn pages.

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
export const AQI_RANGES = ["0–50", "51–100", "101–200", "201–300", "301–400", "401–500"];
export const POLLUTANT_META = {
  aqi: { label: "AQI (CPCB)", unit: "index" },
  pm25: { label: "PM2.5", unit: "µg/m³" },
  pm10: { label: "PM10", unit: "µg/m³" },
  no2: { label: "NO₂", unit: "µg/m³" },
  so2: { label: "SO₂", unit: "µg/m³" },
  co: { label: "CO", unit: "mg/m³" },
  o3: { label: "O₃", unit: "µg/m³" },
  nh3: { label: "NH₃", unit: "µg/m³" },
  at: { label: "Temperature", unit: "°C" },
  rh: { label: "Humidity", unit: "%" },
  ws: { label: "Wind speed", unit: "m/s" },
  wd: { label: "Wind direction", unit: "°" },
  rf: { label: "Rainfall", unit: "mm" },
};
export const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
export const TS0 = Date.UTC(2023, 0, 1); // dataset hourly axis origin (IST wall-clock)
export const HORIZONS = [1, 3, 6, 12, 24];

export function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}
export function num(v, digits = 0) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "–";
  return Number(v).toLocaleString("en-IN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
export function pct(v, digits = 0) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "–";
  return `${(Number(v) * 100).toFixed(digits)}%`;
}
export function aqiCategory(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value)) || Number(value) < 0) return "Unavailable";
  const v = Number(value);
  for (let i = 0; i < AQI_CATEGORIES.length; i++) if (v < AQI_BREAKPOINTS[i + 1]) return AQI_CATEGORIES[i];
  return "Severe";
}
export function aqiColor(value) {
  return AQI_COLORS[aqiCategory(value)] || AQI_COLORS.Unavailable;
}
export function categoryPill(cat) {
  const color = AQI_COLORS[cat] || AQI_COLORS.Unavailable;
  const fg = ["Good", "Satisfactory", "Moderate"].includes(cat) ? "#0f172a" : "#ffffff";
  return `<span class="badge aqi" style="background:${color};color:${fg}">${esc(cat)}</span>`;
}
export function weatherSymbol(code, isDay = 1) {
  if (code === 0) return isDay ? "☀️" : "🌙";
  if ([1, 2].includes(code)) return isDay ? "🌤️" : "☁️";
  if (code === 3) return "☁️";
  if ([45, 48].includes(code)) return "🌫️";
  if ([51, 53, 55, 56, 57].includes(code)) return "🌦️";
  if ([61, 63, 65, 66, 67, 80, 81, 82].includes(code)) return "🌧️";
  if ([71, 73, 75, 77, 85, 86].includes(code)) return "❄️";
  if ([95, 96, 99].includes(code)) return "⛈️";
  return "🌡️";
}
export function windDir(deg) {
  if (deg === null || deg === undefined || Number.isNaN(Number(deg))) return "–";
  return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(Number(deg) / 45) % 8];
}

// Dataset timestamps are IST wall-clock (no offset). Format them without host timezone shifts.
function asUtcMs(value) {
  if (value === null || value === undefined) return NaN;
  if (typeof value === "number") return value;
  const text = String(value).trim();
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(text) && /([zZ]|[+-]\d{2}:?\d{2})$/.test(text)) return Date.parse(text);
  return Date.parse(text.replace(" ", "T") + "Z");
}
export function hoursToIso(hours) {
  return new Date(TS0 + Number(hours) * 3600000).toISOString().slice(0, 16).replace("T", " ");
}
export function isoToHours(text) {
  return Math.round((asUtcMs(text) - TS0) / 3600000);
}
export function dayToIso(dayIndex) {
  return new Date(TS0 + Number(dayIndex) * 86400000).toISOString().slice(0, 10);
}
export function isoDayToIndex(dateText) {
  const [y, m, d] = String(dateText).slice(0, 10).split("-").map(Number);
  return Math.round((Date.UTC(y, m - 1, d) - TS0) / 86400000);
}
const pad = (n) => String(n).padStart(2, "0");
export function fmtDateTime(value) {
  const ms = typeof value === "number" ? value : asUtcMs(value);
  if (!Number.isFinite(ms)) return "–";
  const d = new Date(ms);
  return `${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}
export function fmtDateShort(value) {
  const ms = typeof value === "number" ? value : asUtcMs(value);
  if (!Number.isFinite(ms)) return "–";
  const d = new Date(ms);
  return `${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]}`;
}
export function fmtHour(value) {
  const ms = typeof value === "number" ? value : asUtcMs(value);
  if (!Number.isFinite(ms)) return "–";
  const d = new Date(ms);
  return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}
export function fmtDay(value) {
  const ms = typeof value === "number" ? value : asUtcMs(value);
  if (!Number.isFinite(ms)) return "–";
  return `${DOW[(new Date(ms).getUTCDay() + 6) % 7]} ${pad(new Date(ms).getUTCDate())} ${MONTHS[new Date(ms).getUTCMonth()]}`;
}
export function hoursBetween(later, earlier) {
  return (asUtcMs(later) - asUtcMs(earlier)) / 3600000;
}
export function freshnessOf(origin, snapshot) {
  if (!origin || !snapshot) return "unavailable";
  const h = Math.max(0, hoursBetween(snapshot, origin));
  if (h <= 3) return "current";
  if (h <= 12) return "delayed";
  return "stale";
}
export function tempValue(celsius, unit) {
  if (celsius === null || celsius === undefined || Number.isNaN(Number(celsius))) return null;
  return unit === "F" ? Number(celsius) * 9 / 5 + 32 : Number(celsius);
}
export function fmtTemp(celsius, unit, digits = 0) {
  const v = tempValue(celsius, unit);
  return v === null ? "–" : `${v.toFixed(digits)}°${unit}`;
}
export function degToCompass(deg) { return windDir(deg); }
export function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

export function pearson(pairs) {
  const pts = pairs.filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  const n = pts.length;
  if (n < 3) return { r: null, n, slope: null, intercept: null };
  let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
  for (const [x, y] of pts) { sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; }
  const cov = n * sxy - sx * sy;
  const varx = n * sxx - sx * sx, vary = n * syy - sy * sy;
  const r = varx > 0 && vary > 0 ? cov / Math.sqrt(varx * vary) : null;
  const slope = varx > 0 ? cov / varx : null;
  const intercept = slope !== null ? (sy - slope * sx) / n : null;
  return { r, n, slope, intercept };
}

export function downloadCsv(filename, headers, rows) {
  const cell = (v) => {
    if (v === null || v === undefined) return "";
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const csv = [headers.map(cell).join(","), ...rows.map(r => r.map(cell).join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; document.body.appendChild(a); a.click();
  a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function debounce(fn, ms = 250) {
  let timer;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), ms); };
}

export function toast(message) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = message;
  el.hidden = false;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.hidden = true; }, 4200);
}

export function loadingHtml(text = "Loading…") {
  return `<div class="loading-state"><div class="spinner" aria-hidden="true"></div><p>${esc(text)}</p></div>`;
}
export function errorHtml(title, message) {
  return `<div class="error-state"><h3>${esc(title)}</h3><p>${esc(message)}</p><button class="btn" type="button" data-retry>Try again</button></div>`;
}
export function tableHtml(headers, rows, { numeric = [], wrap = [], maxHeight = null, empty = "No rows" } = {}) {
  if (!rows || !rows.length) return `<div class="empty">${esc(empty)}</div>`;
  const head = headers.map((h, i) => `<th class="${numeric.includes(i) ? "num" : ""}">${esc(h)}</th>`).join("");
  const body = rows.map(r => `<tr>${r.map((c, i) => `<td class="${numeric.includes(i) ? "num" : ""}${wrap.includes(i) ? " wrap" : ""}">${c ?? "–"}</td>`).join("")}</tr>`).join("");
  return `<div class="table-wrap${maxHeight ? " table-scroll" : ""}"${maxHeight ? ` style="max-height:${maxHeight}px"` : ""}><table class="data"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}
export function dataKindBadge(kind) {
  const map = {
    live: `<span class="badge live">LIVE</span>`,
    observed: `<span class="badge observed">OBSERVED</span>`,
    forecast: `<span class="badge forecast">MODEL FORECAST</span>`,
    predicted: `<span class="badge forecast">LIVE FORECAST (CAMS)</span>`,
    snapshot: `<span class="badge snapshot">SNAPSHOT</span>`,
  };
  return map[kind] || "";
}
export function aqiBandPlugin() {
  return {
    id: "aqiBands",
    beforeDatasetsDraw(chart, _args, opts) {
      if (!opts || !opts.enabled) return;
      const { ctx, chartArea, scales } = chart;
      if (!chartArea || !scales.y) return;
      const y = scales.y;
      ctx.save();
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillStyle = "rgba(120,130,145,0.85)";
      for (let i = 1; i < AQI_BREAKPOINTS.length - 1; i++) {
        const v = AQI_BREAKPOINTS[i];
        const py = y.getPixelForValue(v);
        if (py < chartArea.top || py > chartArea.bottom) continue;
        ctx.strokeStyle = "rgba(120,130,145,0.35)";
        ctx.beginPath(); ctx.moveTo(chartArea.left, py); ctx.lineTo(chartArea.right, py); ctx.stroke();
        ctx.fillText(AQI_CATEGORIES[i], chartArea.left + 4, py - 3);
      }
      ctx.restore();
    },
  };
}
