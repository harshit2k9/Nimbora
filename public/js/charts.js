// Chart.js helpers with AtmoSyn theme-aware defaults.
import { AQI_BREAKPOINTS, AQI_CATEGORIES } from "./core.js";

const charts = new WeakMap();

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export function chartTheme() {
  return {
    text: cssVar("--text-2", "#334155"),
    muted: cssVar("--muted", "#64748b"),
    border: cssVar("--border", "#d9e2ec"),
    surface: cssVar("--surface", "#ffffff"),
    accent: cssVar("--accent", "#0f766e"),
    sky: cssVar("--sky", "#2563eb"),
  };
}

/** Create (or replace) a chart on a canvas element. */
export function createChart(canvas, config) {
  if (!canvas || !window.Chart) return null;
  const existing = window.Chart.getChart(canvas);
  if (existing) existing.destroy();
  const theme = chartTheme();
  const base = {
    responsive: true,
    maintainAspectRatio: false,
    animation: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 350 },
    interaction: { mode: "nearest", intersect: false },
    plugins: {
      legend: {
        labels: { color: theme.text, boxWidth: 12, boxHeight: 12, usePointStyle: true, pointStyle: "rectRounded", font: { size: 11 } },
      },
      tooltip: {
        backgroundColor: theme.surface, titleColor: theme.text, bodyColor: theme.text,
        borderColor: theme.border, borderWidth: 1, padding: 10, cornerRadius: 8, displayColors: true,
      },
    },
    scales: {
      x: {
        ticks: { color: theme.muted, maxRotation: 0, autoSkip: true, maxTicksLimit: 9, font: { size: 10 } },
        grid: { color: theme.border, drawTicks: false },
        border: { color: theme.border },
      },
      y: {
        ticks: { color: theme.muted, font: { size: 10 } },
        grid: { color: theme.border, drawTicks: false },
        border: { color: theme.border },
      },
    },
  };
  const merged = mergeDeep(base, config);
  const chart = new window.Chart(canvas, merged);
  charts.set(canvas, chart);
  return chart;
}

function mergeDeep(target, source) {
  if (Array.isArray(source)) return source.slice();
  if (source && typeof source === "object" && !(source instanceof Date)) {
    const out = { ...target };
    for (const [k, v] of Object.entries(source)) {
      if (v && typeof v === "object" && !Array.isArray(v) && target && typeof target[k] === "object" && !Array.isArray(target[k])) {
        out[k] = mergeDeep(target[k] || {}, v);
      } else out[k] = v;
    }
    return out;
  }
  return source === undefined ? target : source;
}

export function destroyCharts(root = document) {
  root.querySelectorAll("canvas").forEach(canvas => {
    const chart = window.Chart && window.Chart.getChart(canvas);
    if (chart) chart.destroy();
  });
}

/** Plugin that draws CPCB AQI category guide lines on a chart. */
export const aqiBandsPlugin = {
  id: "aqiBands",
  beforeDatasetsDraw(chart, _args, opts) {
    if (!opts || !opts.enabled) return;
    const { ctx, chartArea, scales } = chart;
    if (!chartArea || !scales.y) return;
    let minVal = scales.y.min, maxVal = scales.y.max;
    if (!Number.isFinite(minVal)) minVal = 0;
    ctx.save();
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.font = "10px system-ui, sans-serif";
    for (let i = 1; i < AQI_BREAKPOINTS.length - 1; i++) {
      const v = AQI_BREAKPOINTS[i];
      if (Number.isFinite(maxVal) && v > maxVal) continue;
      const py = scales.y.getPixelForValue(v);
      if (py < chartArea.top || py > chartArea.bottom) continue;
      ctx.strokeStyle = "rgba(130,140,155,0.35)";
      ctx.beginPath(); ctx.moveTo(chartArea.left, py); ctx.lineTo(chartArea.right, py); ctx.stroke();
      ctx.fillStyle = "rgba(130,140,155,0.9)";
      ctx.fillText(AQI_CATEGORIES[i], chartArea.left + 4, py - 3);
    }
    ctx.restore();
  },
};

/** Register plugin once when Chart.js is available. */
export function registerPlugins() {
  if (window.Chart && !window.Chart.registry.plugins.get("aqiBands")) window.Chart.register(aqiBandsPlugin);
}

export function lineDataset(label, data, color, opts = {}) {
  return {
    label, data, borderColor: color, backgroundColor: opts.fillColor || "transparent",
    borderWidth: opts.width || 2, fill: opts.fill ?? false, tension: opts.tension ?? 0.25,
    pointRadius: opts.pointRadius ?? 0, pointHoverRadius: 4, pointBackgroundColor: color,
    borderDash: opts.dash || [], spanGaps: false, yAxisID: opts.yAxisID || "y",
    order: opts.order ?? 1,
  };
}

/** Add an uncertainty band (lower/upper arrays) as two datasets before/after the main line. */
export function bandDatasets(label, lower, upper, color = "rgba(42,111,151,0.18)") {
  return [
    { label: `${label} upper`, data: upper, borderColor: "transparent", backgroundColor: "transparent", pointRadius: 0, fill: false, spanGaps: false, order: 4 },
    { label, data: lower, borderColor: "transparent", backgroundColor: color, pointRadius: 0, fill: "-1", spanGaps: false, order: 4 },
  ];
}

export function noLegend() { return { legend: { display: false } }; }
