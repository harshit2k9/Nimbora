# AtmoSyn architecture

## Product shape

AtmoSyn is one product with two integrated intelligence engines:

- **Weatheroni engine** — weather intelligence. Live current weather, 24 h hourly outlook, 7-day forecast, city search/geocoding and browser geolocation, from Open-Meteo.
- **Nimbora engine** — air-quality and environmental intelligence. Live CAMS air quality converted to CPCB AQI, live 24 h air outlook, saved-model AQI/PM2.5 forecasts, anomaly detection, explanation and historical analytics.

The public product is a single Cloudflare Worker (`src/index.js`, Worker name `atmosyn`) that serves API routes under `/api/*` and static files from `public/`. The frontend is a vanilla ES-module single-page application with vendored Chart.js and Leaflet. The original Nimbora Streamlit app (`app/`, `deploy/`) is kept intact as the research interface; it is not embedded and AtmoSyn does not depend on it at runtime.

## Component diagram

```
Browser (AtmoSyn SPA, public/)
  |-- GET /api/*, /data/* ----------------------------> Cloudflare Worker (src/index.js)
  |                                                       |-- live: Open-Meteo weather + geocoding
  |                                                       |-- live: Open-Meteo air quality (CAMS)
  |                                                       |-- static assets: public/data/* (via ASSETS binding)
  |                                                       |-- gzip assets decompressed in Worker (DecompressionStream)
  |                                                       `-- caches.default for live responses
  |
  `-- OpenStreetMap tiles (Leaflet), Chart.js local

Python research pipeline (src/nimbora/, scripts/)
  |-- data ingestion -> panel -> causal features (62)
  |-- train XGBoost (AQI, PM2.5; horizons 1/3/6/12/24) + Gaussian anomaly model
  `-- scripts/export_atmosyn_data.py
        |-- batch inference from saved models -> public/data/forecasts_*.json
        |-- gain importance -> explain.json; metrics -> metrics.json
        `-- anomalies/episodes/high-pollution/history -> public/data/*.json.gz
```

## ML inference strategy

Cloudflare Workers cannot run the Python XGBoost runtime. Options considered: ONNX conversion, Workers AI, a separate inference service, and batch inference at build/refresh time.

**Chosen:** batch inference with the saved Python models at build/refresh time, written to compact JSON in `public/data/` and served by the Worker `/api/forecast` route. Reasons: zero extra infrastructure or cost, model outputs match the original Nimbora implementation exactly (validated max difference 0.00495 AQI / 0.00494 PM2.5), low latency and simple reproducibility. Trade-off: model forecasts use the snapshot feature row (30 Nov 2026, 23:00 IST) until the export is refreshed. Live weather and CAMS air quality remain live on every request.

## Data flow and contracts

1. **Live requests** (`/api/weather`, `/api/environment`, `/api/major-cities`, `/api/locations`) call Open-Meteo with timeouts, one retry on upstream errors, and Cloudflare edge caching. No live failure is replaced with mock data; the client shows an error state.
2. **Static data** (`/api/stations`, `/api/forecast`, `/api/history`, `/api/anomalies`, `/api/episodes`, `/api/high-pollution`) reads assets from the `ASSETS` binding. Gzip files are decompressed inside the Worker so every client receives plain JSON.
3. **Station/location identity**: URL query `?station=site_1234` or searched place coordinates; state is shared across all eight pages and saved in URL/localStorage/sessionStorage.
4. **Time**: all station timestamps are IST (`Asia/Kolkata`); UTC is used for API build times (`generated_utc`, `fetched_at`). Display formats are IST.
5. **Units**: temperature °C or °F (display toggle); wind km/h; pressure hPa; precipitation mm; PM2.5/PM10/NO₂/SO₂/O₃/NH₃ µg/m³; CO mg/m³ (API µg/m³ is divided by 1000 for CPCB AQI); AQI is CPCB 0–500.

See [atmosyn_data_sources.md](atmosyn_data_sources.md) for full contracts and `public/data/manifest.json` for the generated file manifest.

## Reliability

- Request validation for city names, coordinates, station ids and targets (400 errors).
- 404 for unknown stations/endpoints; 502 for upstream failure with a safe message.
- Best-effort per-IP rate limit (120 requests/minute per isolate; 429 with `retry-after`).
- Edge caching for live routes (5–30 minutes depending on route); static data assets have long-lived cache headers.
- Structured error responses `{ "error": "..." }`; Worker errors are logged with `console.error` and observable through Cloudflare observability (`wrangler.jsonc`).
- Frontend loading, empty and error states with retry buttons; live failures never show fake values.

## Frontend design system

- CSS variables for light and dark themes (`data-theme` on `<html>`, saved in localStorage).
- Responsive layout: sidebar grids collapse to one column on narrow screens; charts and tables scroll safely; navigation wraps or scrolls.
- Accessible controls: labels, focus-visible outlines, aria labels on charts/maps, skip link, keyboard-operable map markers/buttons.
- Data-kind badges: Live API, Live CAMS, Observed snapshot, Model forecast, Full dataset, Derived.
- Shared state (station/place) persists across pages; selected station updates live environment, forecasts, history, anomalies and explanations together.

## Deployment topology

- Cloudflare Worker `atmosyn` serves `/api/*` first (`run_worker_first`) and static assets from `public/` with SPA fallback.
- GitHub Actions runs Node tests, Python tests and deploys `main` with `cloudflare/wrangler-action@v3` using repository secrets `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`, then verifies the deployment URL.
- No paid add-ons are required: Workers free plan and free Open-Meteo APIs are sufficient for normal use. No database, R2 or Cron Trigger is required for the current snapshot architecture.
