# AtmoSyn testing

## Automated checks

| Check | Command | Scope | Result |
|---|---|---|---|
| Worker unit tests | `npm test` | `node --check src/index.js src/live_model.js` + 14 tests: 10 Worker tests (CPCB categories, sub-index, `computeAqi`, rolling mean, CPCB series, `summarizeLiveAir`, validation, weather codes/haversine, nearest stations, rate limiter) + 4 live model tests (feature parity with Python, ASM1 tree predictions vs XGBoost, end-to-end live feature row, calendar/IST hour) | 14/14 pass |
| API integration checks | start Worker (`npm run dev`), then `ATMOSYN_URL=http://127.0.0.1:8787 node scripts/check_api.mjs` | 37 checks: health, index, manifest, locations, weather, live CPCB air, CO mg/m³, environment, nearest, stations, live AQI/PM2.5 forecasts (mode live, bounds, current IST origin, live inputs, differs from snapshot), snapshot endpoint equals export, no-coordinate station 400, history/anomalies/episodes/high-pollution decompression, major cities, 400/404 validation | 37/37 pass |
| Python pipeline tests | `PYTHONPATH=src pytest -q` | Data validation, features, leakage, prediction, anomaly (22 tests) | 22/22 pass |
| Model migration validation | `scripts/export_atmosyn_data.py` + `scripts/export_live_models.py` + `tests/node/live_model.test.mjs` | Snapshot export vs original Nimbora; compact trees vs XGBoost predictions; live feature builder vs Python `build_station_features` | pass; snapshot max diff AQI 0.00495 / PM2.5 0.00494; live predictions match XGBoost; feature parity exact |
| JS syntax check | `node --check public/js/*.js public/js/pages/*.js` | All frontend modules | pass |

## Browser checks performed (headless Chromium, Wrangler local)

- All eight routes render with no console errors: Overview, Weather, Air Quality, Analytics, Forecasting, Anomalies, Explainable AI, History.
- Charts and maps initialise (Chart.js canvases, Leaflet maps with 335 station markers); gzip-backed history/anomalies/episodes/high-pollution data render.
- Location interactions: station select changes live environment and updates URL; city search ("Mumbai") shows suggestion, selects nearest station (`site_5104`, Kurla), loads live weather + AQI; reset place restores station; geolocation denial shows a toast and restores the button.
- Theme toggle light/dark works; °C/°F toggle updates weather values, charts and tables; state persists.
- Weather: Weather page shows current metrics, sun/UV, 24 h strip/charts and 7-day table.
- Air Quality: Station Explorer search filters 350 stations (Delhi 37, Mumbai 16), station pick updates live panel, compare table/chart with 2+ stations, nearest-station finder; Plan My Day duration change re-renders the planner.
- Forecasting: live XGBoost forecast renders with live inputs at the current IST hour (edge cached), AQI ↔ PM2.5 target and 1/3/6/12/24 h horizon changes update heading, table, chart and importance chart; Safer-Time Planner renders with live freshness; CSV download click.
- Anomalies: state and severity filters update table/note; event picker updates baseline inspection chart; CSV download click.
- Historical Data: variable change (AQI → PM2.5), aggregation change (Daily → Weekly), date filters, 288-cell high-pollution heatmap, 64-cell correlation matrix, CSV download clicks.
- Explainable AI: target/horizon change updates gain importance and station forecast; model metrics and gain importance display; no SHAP is claimed.

Bugs found during browser checks and fixed:

1. `anomalies.js` used `Math.max(...array)` on 196,336 timestamps → "Maximum call stack size exceeded". Replaced with a loop.
2. `sevLabels` was scoped inside `draw()` but used by event inspection → "sevLabels is not defined". Moved to module scope (`SEV_LABELS`).
3. `forecast.js` cached the target label at render time, so section/importance titles did not update after switching AQI ↔ PM2.5. Recomputed from the active target inside `load()`.
4. Worker unit test expected current CO in µg/m³ while the API deliberately returns mg/m³ for CPCB/UI consistency; expectation corrected to 1.2 mg/m³.
5. Snapshotted forecast labels and origin were replaced by live inference; during that change `isLiveFc` was used outside its function scope in `forecast.js`, caught by browser check and fixed.
6. Live model binary arrays were misaligned for Float32Array view; `feat` moved last and decode made alignment-safe.

## Not verified / limitations of testing

- Cloudflare production deployment and its live URL were not verified because owner-side `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` secrets are not available in this environment. The workflow verifies the URL after deploy once secrets are added. Local Worker timing: first live AQI forecast (upstream fetch + asset/model load) ~0.8 s wall, cached response ~40 ms; pure Node prediction CPU ~7.5 ms AQI / 2.4 ms PM2.5.
- Real mobile device testing was not done; responsive CSS and a narrow headless viewport were checked.
- Live external APIs depend on Open-Meteo availability; CI API checks need outbound network access to Open-Meteo.
- CSV downloads were triggered successfully in the browser; saved file contents were not inspected after download.
- Original Streamlit app was not modified or re-tested; its existing deployment is untouched.
