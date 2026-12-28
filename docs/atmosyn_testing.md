# AtmoSyn testing

## Automated checks

| Check | Command | Scope | Result |
|---|---|---|---|
| Worker unit tests | `npm test` | `node --check src/index.js` + 10 tests: CPCB categories, sub-index, `computeAqi`, rolling mean, CPCB series (CO mg/m³ and averaging windows), `summarizeLiveAir`, input validation, weather codes/haversine, nearest stations, rate limiter | 10/10 pass |
| API integration checks | start Worker (`npm run dev`), then `ATMOSYN_URL=http://127.0.0.1:8787 node scripts/check_api.mjs` | 30 checks: health, index, manifest, model validation, locations, weather, live CPCB air, CO mg/m³, environment by station/coords, nearest, stations, AQI/PM2.5 forecasts, API equals exported model forecast, history/anomalies/episodes/high-pollution decompression, major cities, 400/404 validation | 30/30 pass |
| Python pipeline tests | `PYTHONPATH=src pytest -q` | Data validation, features, leakage, prediction, anomaly (22 tests) | 22/22 pass |
| Model migration validation | part of `scripts/export_atmosyn_data.py` | Exported forecasts vs original Nimbora implementation | pass; max diff AQI 0.00495, PM2.5 0.00494 |
| JS syntax check | `node --check public/js/*.js public/js/pages/*.js` | All frontend modules | pass |

## Browser checks performed (headless Chromium, Wrangler local)

- All eight routes render with no console errors: Overview, Weather, Air Quality, Analytics, Forecasting, Anomalies, Explainable AI, History.
- Charts and maps initialise (Chart.js canvases, Leaflet maps with 335 station markers); gzip-backed history/anomalies/episodes/high-pollution data render.
- Location interactions: station select changes live environment and updates URL; city search ("Mumbai") shows suggestion, selects nearest station (`site_5104`, Kurla), loads live weather + AQI; reset place restores station; geolocation denial shows a toast and restores the button.
- Theme toggle light/dark works; °C/°F toggle updates weather values, charts and tables; state persists.
- Weather: Weather page shows current metrics, sun/UV, 24 h strip/charts and 7-day table.
- Air Quality: Station Explorer search filters 350 stations (Delhi 37, Mumbai 16), station pick updates live panel, compare table/chart with 2+ stations, nearest-station finder; Plan My Day duration change re-renders the planner.
- Forecasting: AQI ↔ PM2.5 target and 1/3/6/12/24 h horizon changes update heading, table, chart and importance chart; Safer-Time Planner renders; CSV download click.
- Anomalies: state and severity filters update table/note; event picker updates baseline inspection chart; CSV download click.
- Historical Data: variable change (AQI → PM2.5), aggregation change (Daily → Weekly), date filters, 288-cell high-pollution heatmap, 64-cell correlation matrix, CSV download clicks.
- Explainable AI: target/horizon change updates gain importance and station forecast; model metrics and gain importance display; no SHAP is claimed.

Bugs found during browser checks and fixed:

1. `anomalies.js` used `Math.max(...array)` on 196,336 timestamps → "Maximum call stack size exceeded". Replaced with a loop.
2. `sevLabels` was scoped inside `draw()` but used by event inspection → "sevLabels is not defined". Moved to module scope (`SEV_LABELS`).
3. `forecast.js` cached the target label at render time, so section/importance titles did not update after switching AQI ↔ PM2.5. Recomputed from the active target inside `load()`.
4. Worker unit test expected current CO in µg/m³ while the API deliberately returns mg/m³ for CPCB/UI consistency; expectation corrected to 1.2 mg/m³.

## Not verified / limitations of testing

- Cloudflare production deployment and its live URL were not verified because owner-side `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` secrets are not available in this environment. The workflow verifies the URL after deploy once secrets are added.
- Real mobile device testing was not done; responsive CSS and a narrow headless viewport were checked.
- Live external APIs depend on Open-Meteo availability; CI API checks need outbound network access to Open-Meteo.
- CSV downloads were triggered successfully in the browser; saved file contents were not inspected after download.
- Original Streamlit app was not modified or re-tested; its existing deployment is untouched.
