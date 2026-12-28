# AtmoSyn API reference

Base URL: your deployed Worker URL (for example `https://atmosyn.<account>.workers.dev`) or `http://127.0.0.1:8787` in local development.

All API responses are JSON (`application/json; charset=utf-8`) with `cache-control: no-store` unless noted. Errors return `{ "error": "message" }` with status 400 (bad input), 404 (not found), 429 (rate limited) or 502 (upstream/data failure). All timestamps are IST for data values; build/fetch times are UTC ISO strings.

## Live endpoints (Open-Meteo)

### `GET /api/health`
Health check.

```json
{ "status": "ok", "service": "AtmoSyn API", "version": "3.0.0", "engines": { "weatheroni": "Open-Meteo live weather", "nimbora": "CPCB air quality + saved-model XGBoost forecasts" }, "time": "..." }
```

### `GET /api/locations?q=<text>`
City/place suggestions from Open-Meteo geocoding. `q` must be 2–80 characters; invalid or short queries return `{ "results": [] }`. Cached at the edge for 30–60 min.

Response: `{ "results": [{ "id", "name", "admin1", "admin2", "country", "country_code", "latitude", "longitude", "timezone" }] }`.

### `GET /api/weather?city=<name>` or `GET /api/weather?latitude=<lat>&longitude=<lon>`
Live weather plus live CPCB-converted air quality at the location. Exactly one of `city` or valid coordinates is required (400 otherwise; unknown city 404; upstream failure 502). Edge cache 5–10 min.

Response highlights: `location`, `current` (temperature, apparent temperature, humidity, wind, gusts, pressure, clouds, precipitation, UV, visibility, is_day), `hourly`, `daily` (7 days with sunrise/sunset, UV max, rain sum/probability, max wind), and `airQuality` (live CAMS summary: `aqi`, `category`, `prominent`, `now`, `history`, `forecast`, `updated`, `source`).

### `GET /api/environment?station=<id>` or `GET /api/environment?latitude=<lat>&longitude=<lon>`
Unified live environment for a CPCB station or coordinates: the same weather/live-air payload as `/api/weather` plus a `station` object (`id`, `name`, `city`, `state`, `operator`, `lat`, `lon`). A station without coordinates returns 400. Edge cache 5–10 min.

### `GET /api/major-cities`
Live CAMS AQI for 30 major Indian cities. Edge cache 10–15 min.

Response: `{ "count": 30, "cities": [{ "city", "lat", "lon", "aqi", "prominent", "category", "pm25", "pm10", "updated" }], "source", "fetched_at", "data_kind": "live" }`.

## Snapshot and model-data endpoints

### `GET /api/stations`
All 350 CPCB stations with the latest observed snapshot state.

Response: `{ "count": 350, "snapshot": "2026-11-30 23:00:00", "stations": [{ "id", "name", "city", "state", "operator", "lat", "lon", "latest": { "aqi", "category", "ts", ... } }] }`.

### `GET /api/stations/nearest?latitude=<lat>&longitude=<lon>&limit=<n>`
Nearest stations with coordinates, sorted by haversine distance. `limit` is clamped to 1–20 (default 5). Invalid coordinates return 400.

### `GET /api/forecast?station=<id>&target=aqi|pm25`
**Live** forecast: the saved XGBoost temporal models are evaluated in the Worker at request time on live Open-Meteo inputs. `target` defaults to `aqi`; anything other than `aqi` or `pm25` is 400. Unknown station is 404. A station without coordinates returns 400 with a clear message. Upstream or model failure returns 502; no guessed values are returned. Edge cache 5–10 minutes.

Response:
```json
{
  "station_id": "site_5469",
  "target": "aqi",
  "mode": "live",
  "generated_utc": "...",
  "origin": "2026-12-28 10:00:00",
  "horizons": [1, 3, 6, 12, 24],
  "horizons_data": { "1": [175.6, 171.59, 179.61], "3": [174.07, 164.37, 183.77], "6": [169.58, 152.5, 186.66], "12": [164.61, 136.14, 193.09], "24": [170.3, 123.66, 216.93] },
  "inputs": { "ts": "2026-12-28 10:00:00", "aqi_last_obs": 178.7, "pm25": 76.4, "at": 22.4, "rh": 78, "ws": 1.17, "wd": 54, "rf": 0 },
  "method": "Saved Nimbora XGBoost temporal models evaluated at request time (live inference in the Cloudflare Worker)",
  "data_kind": "live_model_forecast",
  "inputs_source": "Open-Meteo CAMS hourly pollutants converted to CPCB AQI + Open-Meteo hourly weather, past 5 days up to the current IST hour",
  "model_source": "Nimbora temporal XGBoost models (exp_temporal), best_iteration trees, 90% range from 2025 validation errors"
}
```
`horizons_data[h]` is `[predicted, lower_90, upper_90]`. `origin` is the current IST hour (or the latest valid hour in the live inputs). `inputs.aqi_last_obs` is the live input AQI derived from CAMS pollutants, not an official CPCB reading.

### `GET /api/forecast/snapshot?station=<id>&target=aqi|pm25`
Research snapshot forecast (batch inference from the 30 Nov 2026 feature row). Same shape as above with `"mode": "snapshot"` and `"data_kind": "snapshot_model_forecast"`. Used for validation/comparison, not by the live UI.

### `GET /api/history?station=<id>`
Per-station historical archive as plain JSON (the gzip asset is decompressed in the Worker). Invalid station id is 400. Contents: `daily` history 2023–2026, `hourly` detail for the last 14 days of the snapshot, full-period hourly patterns, distributions, correlations and baseline summaries.

### `GET /api/anomalies`
Full Gaussian anomaly events table (gzip asset decompressed by the Worker): columnar arrays with time, station index, pollutant/AQI values, anomaly score and severity.

### `GET /api/episodes`
Sustained pollution episodes (≥ 6 consecutive hours at AQI ≥ 201): start/end, duration, peak AQI, mean AQI, station.

### `GET /api/high-pollution`
Aggregated high-pollution windows for the heatmap.

### Static files
`GET /data/manifest.json`, `/data/stations.json`, `/data/latest.json`, `/data/forecasts_aqi.json`, `/data/forecasts_pm25.json`, `/data/explain.json`, `/data/metrics.json` and `/data/history/<id>.json.gz` are served as static assets. The application pages use the `/api/*` routes and `/data/*` JSON files.

## Limits and headers
- Best-effort rate limit: 120 requests per minute per client IP per Worker isolate; 429 includes `retry-after`.
- Live endpoints use Cloudflare edge cache (`caches.default`) keyed by normalized location; `cache-control` values: locations 30–60 min, weather/environment 5–10 min, live forecast 5–10 min (`s-maxage=900`), major cities 10–15 min, stations 10–30 min. Live forecast raw upstream inputs are also reused inside a Worker isolate for 10 minutes.
- The Worker never returns placeholder values when an upstream source fails.

## Examples

```bash
curl "http://127.0.0.1:8787/api/health"
curl "http://127.0.0.1:8787/api/environment?station=site_5469"
curl "http://127.0.0.1:8787/api/forecast?station=site_5469&target=pm25"
curl "http://127.0.0.1:8787/api/stations/nearest?latitude=28.6139&longitude=77.2090&limit=5"
```


## Persisted live station history

### `GET /api/stations/history?station=<id>&limit=<n>`

Reads timestamped CAMS-derived station estimates collected by the Worker and stored in Cloudflare D1. `limit` defaults to 168 and is clamped to 1–720 observations. A 503 response means the D1 binding has not been configured. These are gridded model estimates, not official CPCB monitor readings.

## Live national station map

### `GET /api/stations/live`

Returns the station directory with a live CAMS-derived CPCB-style AQI estimate for every station with coordinates. The Worker requests hourly CAMS pollutant series in coordinate batches, applies the rolling-average and minimum-coverage rules, and caches the assembled response briefly at the edge.

- `latest.aqi`, `latest.category`, `latest.prominent`, `latest.pm25`, `latest.pm10`, `latest.ts`
- `live_count` is the number of stations with enough current hourly pollutant coverage to calculate an overall AQI.
- Missing live values remain `null`; the endpoint never falls back to the static CPCB archive.
- These are CAMS grid estimates at station coordinates, not measurements from the CPCB instruments. The 2023–2026 CPCB archive remains available separately for historical analysis.
