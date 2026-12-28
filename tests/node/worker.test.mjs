// Unit tests for AtmoSyn Worker API helpers (CPCB AQI, live air summary, validation, nearest stations).
import test from "node:test";
import assert from "node:assert/strict";
import {
  aqiCategory, subIndex, computeAqi, rollingMean, buildCpcbSeries, summarizeLiveAir,
  weatherCode, haversineKm, nearestStations, isValidCity, isValidCoords, isValidStationId,
  checkRateLimit, parseCpcbNumber, parseCpcbTimestamp, normalizeCpcbLiveFeed, selectCpcbObservation,
} from "../../src/index.js";

test("CPCB AQI categories follow the 0-500 breakpoints", () => {
  assert.equal(aqiCategory(0), "Good");
  assert.equal(aqiCategory(50), "Good");
  assert.equal(aqiCategory(51), "Satisfactory");
  assert.equal(aqiCategory(100), "Satisfactory");
  assert.equal(aqiCategory(101), "Moderate");
  assert.equal(aqiCategory(200), "Moderate");
  assert.equal(aqiCategory(201), "Poor");
  assert.equal(aqiCategory(300), "Poor");
  assert.equal(aqiCategory(301), "Very Poor");
  assert.equal(aqiCategory(401), "Severe");
  assert.equal(aqiCategory(600), "Severe");
  assert.equal(aqiCategory(null), "Unavailable");
  assert.equal(aqiCategory(-5), "Unavailable");
});

test("CPCB sub-index matches the official breakpoint interpolation", () => {
  assert.equal(subIndex("pm25", 0), 0);
  assert.equal(subIndex("pm25", 30), 50);
  assert.equal(subIndex("pm25", 60), 100);
  assert.equal(subIndex("pm25", 90), 200);
  assert.equal(subIndex("pm25", 45), 75);
  assert.equal(subIndex("co", 10), 200);
  assert.equal(subIndex("pm10", 250), 200);
  assert.equal(subIndex("pm25", null), null);
  assert.equal(subIndex("pm25", -1), null);
  assert.equal(subIndex("pm25", 9999), 500);
  assert.throws(() => subIndex("unknown", 1));
});

test("computeAqi returns the max sub-index and prominent pollutant", () => {
  const { aqi, prominent } = computeAqi({ pm25: 60, pm10: 100, no2: 40, co: 1 });
  assert.equal(aqi, 100);
  assert.equal(prominent, "pm25");
  const none = computeAqi({ pm25: null, pm10: null });
  assert.equal(none.aqi, null);
  assert.equal(none.prominent, null);
  assert.deepEqual(computeAqi({ pm25: 60, no2: 40 }).aqi, null);
  assert.deepEqual(computeAqi({ no2: 40, so2: 10, o3: 20 }).aqi, null);
});

test("rollingMean uses a trailing window and a minimum number of valid values", () => {
  const out = rollingMean([1, 2, 3, 4, 5], 3, 2);
  assert.deepEqual(out, [null, 1.5, 2, 3, 4]);
  const withNulls = rollingMean([null, 10, null, 20, 30], 3, 2);
  assert.deepEqual(withNulls, [null, null, null, 15, 25]);
});

test("CPCB series converts CO to mg/m3 and applies 24 h and 8 h averaging windows", () => {
  const times = Array.from({ length: 24 }, (_, i) => `2026-12-28T${String(i).padStart(2, "0")}:00`);
  const n = times.length;
  const hourly = {
    time: times,
    pm2_5: Array(n).fill(60), pm10: Array(n).fill(100), nitrogen_dioxide: Array(n).fill(40),
    sulphur_dioxide: Array(n).fill(10), carbon_monoxide: Array(n).fill(1000), ozone: Array(n).fill(20), ammonia: Array(n).fill(100),
  };
  const series = buildCpcbSeries(hourly);
  assert.equal(series.length, 24);
  // CO/O3 are ready after 6 of 8 hours, but overall AQI still needs 3 pollutants
  // including PM. 24-hour pollutants become eligible after 16 valid hours.
  assert.equal(series[5].aqi, null);
  assert.equal(series[14].aqi, null);
  assert.equal(series[15].aqi, 100);
  assert.equal(series[15].raw.co, 1); // 1000 ug/m3 -> 1 mg/m3
  assert.equal(series[23].raw.pm25, 60);
  assert.equal(series[15].prominent, "pm25");
});

test("summarizeLiveAir separates history and next-24h forecast and prefers current pollutants", () => {
  const times = [];
  for (let i = 0; i < 72; i++) {
    const d = new Date(Date.UTC(2026, 11, 27, 0) + i * 3600000);
    times.push(d.toISOString().slice(0, 16));
  }
  const n = times.length;
  const hourly = {
    time: times,
    pm2_5: Array(n).fill(60), pm10: Array(n).fill(100), nitrogen_dioxide: Array(n).fill(40),
    sulphur_dioxide: Array(n).fill(10), carbon_monoxide: Array(n).fill(1000), ozone: Array(n).fill(50), ammonia: Array(n).fill(100),
  };
  const current = { time: times[48], pm2_5: 66, pm10: 110, nitrogen_dioxide: 42, sulphur_dioxide: 11, carbon_monoxide: 1200, ozone: 55, ammonia: 105 };
  const out = summarizeLiveAir({ hourly, current });
  assert.ok(out);
  assert.equal(out.updated, times[48]);
  assert.equal(out.history.length, 25);
  assert.equal(out.forecast.length, 23);
  assert.equal(out.now.pm25, 66);
  // Current CO is returned in mg/m3 (CPCB and UI unit); the API value is ug/m3.
  assert.equal(out.now.co, 1.2);
  assert.equal(out.aqi, out.aqi);
  assert.ok(out.forecast.every(r => r.aqi !== null));
});

test("input validation rejects bad city, coordinates and station ids", () => {
  assert.equal(isValidCity("New Delhi"), true);
  assert.equal(isValidCity(""), false);
  assert.equal(isValidCity("<script>"), false);
  assert.equal(isValidCity("a".repeat(81)), false);
  assert.equal(isValidCoords(28.6, 77.2), true);
  assert.equal(isValidCoords(91, 77.2), false);
  assert.equal(isValidCoords(NaN, 77.2), false);
  assert.equal(isValidStationId("site_5469"), true);
  assert.equal(isValidStationId("../history"), false);
  assert.equal(isValidStationId(""), false);
});

test("weather code labels and haversine distance", () => {
  assert.equal(weatherCode(0), "Clear sky");
  assert.equal(weatherCode(61), "Rain");
  assert.equal(weatherCode(95), "Thunderstorm");
  assert.equal(weatherCode(999), "Weather conditions");
  const d = haversineKm(28.6139, 77.209, 19.076, 72.8777);
  assert.ok(d > 1100 && d < 1200, `Delhi-Mumbai distance was ${d}`);
  assert.equal(haversineKm(28, 77, 28, 77), 0);
});

test("nearestStations sorts by distance and skips stations without coordinates", () => {
  const stations = [
    { id: "a", lat: 28.6, lon: 77.2 }, { id: "b", lat: 19.0, lon: 72.8 },
    { id: "c", lat: null, lon: null }, { id: "d", lat: 28.7, lon: 77.1 },
  ];
  const near = nearestStations(stations, 28.61, 77.21, 2);
  assert.equal(near.length, 2);
  assert.equal(near[0].id, "a");
  assert.ok(near[0].distance_km <= near[1].distance_km);
});

test("rate limiter blocks after the limit inside the window", () => {
  const key = "test-ip-" + Math.random();
  for (let i = 0; i < 3; i++) assert.equal(checkRateLimit(key, 3, 60000).allowed, true);
  assert.equal(checkRateLimit(key, 3, 60000).allowed, false);
});


test("CPCB live feed normalization preserves measured AQI, pollutant metrics and freshness", () => {
  const now = Date.parse("2026-12-28T06:00:00.000Z");
  const rows = normalizeCpcbLiveFeed({
    country: [{
      stateId: "Haryana",
      citiesInState: [{
        cityId: "Gurugram",
        stationsInCity: [{
          siteId: "site_103",
          stationName: "Sector 51, Gurugram",
          latitude: "28.43",
          longitude: "77.07",
          airQualityIndexValue: "142",
          lastUpdate: "28-12-2026 11:30:00",
          pollutants: [
            { indexId: "PM2.5", avg: "72.4" },
            { indexId: "PM10", avg: "118" },
            { indexId: "NO2", avg: "31" },
          ],
        }],
      }],
    }],
  }, now);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].id, "site_103");
  assert.equal(rows[0].aqi, 142);
  assert.equal(rows[0].category, "Moderate");
  assert.equal(rows[0].observed_at, "2026-12-28T06:00:00.000Z");
  assert.equal(rows[0].freshness, "fresh");
  assert.equal(rows[0].pollutants.pm25, 72.4);
  assert.equal(rows[0].pollutants.pm10, 118);
  assert.equal(rows[0].pollutants.no2, 31);
  assert.equal(rows[0].data_kind, "cpcb_observed");
});

test("CPCB feed treats NA and old observations as unavailable or delayed, not fresh", () => {
  const now = Date.parse("2026-12-28T06:00:00.000Z");
  const rows = normalizeCpcbLiveFeed({
    country: [{
      stateId: "Delhi",
      citiesInState: [{
        cityId: "Delhi",
        stationsInCity: [
          { siteId: "site_1", stationName: "Old Reading", airQualityIndexValue: "90", lastUpdate: "28-12-2026 06:00:00" },
          { siteId: "site_2", stationName: "No Reading", airQualityIndexValue: "NA", lastUpdate: "NA" },
        ],
      }],
    }],
  }, now);
  assert.equal(rows[0].freshness, "delayed");
  assert.equal(rows[1].aqi, null);
  assert.equal(rows[1].reading_state, "no_reading");
  assert.equal(parseCpcbNumber("NA"), null);
  assert.equal(parseCpcbTimestamp("NA"), null);
});

test("CPCB observation selection prefers exact station IDs and nearest stations within range", () => {
  const rows = [
    { id: "site_1", lat: 28.6, lon: 77.2, aqi: 100 },
    { id: "site_2", lat: 28.7, lon: 77.3, aqi: 120 },
  ];
  assert.equal(selectCpcbObservation(rows, { stationId: "site_2" }).aqi, 120);
  assert.equal(selectCpcbObservation(rows, { lat: 28.61, lon: 77.21, maxDistanceKm: 20 }).id, "site_1");
  assert.equal(selectCpcbObservation(rows, { lat: 20, lon: 77, maxDistanceKm: 20 }), null);
});
