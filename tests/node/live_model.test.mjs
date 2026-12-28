import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildCpcbSeries } from "../../src/index.js";
import { buildLiveFeatureRow, calendarFeatures, currentIstHour, decodeLiveModel, modelFeatureVector, predictLiveModel } from "../../src/live_model.js";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const fixture = (name) => JSON.parse(fs.readFileSync(path.join(ROOT, "tests/node/fixtures", name), "utf8"));
const modelBuffer = (target) => {
  const b = fs.readFileSync(path.join(ROOT, "public/data/live_models", `${target}.bin`));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const close = (a, b, tol = 2e-3, rel = 2e-4) => {
  if (Number.isNaN(a) && Number.isNaN(b)) return true;
  return Math.abs(a - b) <= Math.max(tol, Math.abs(b) * rel);
};

test("live feature builder matches Python Nimbora feature engineering on the synthetic panel", () => {
  const fx = fixture("live_feature_fixture.json");
  const row = buildLiveFeatureRow({
    airHourly: fx.airHourly, weatherHourly: fx.weatherHourly,
    latitude: fx.latitude, longitude: fx.longitude, originTime: fx.originTime, cpcbSeries: buildCpcbSeries,
  });
  assert.equal(row.origin, fx.originTime);
  assert.equal(row.hoursUsed, fx.originIndex + 1);
  const diffs = [];
  for (const [name, expected] of Object.entries(fx.expectedFeatures)) {
    const actual = row.features[name];
    if (expected === null) {
      assert.ok(!Number.isFinite(actual), `${name}: expected missing, got ${actual}`);
    } else {
      assert.ok(Number.isFinite(actual), `${name}: expected ${expected}, got ${actual}`);
      if (!close(actual, expected)) diffs.push({ name, actual, expected, diff: Math.abs(actual - expected) });
    }
  }
  assert.deepEqual(diffs, []);
  assert.equal(Object.keys(fx.expectedFeatures).length, 62);
});

test("decoded binary XGBoost models reproduce the original Python Nimbora predictions", () => {
  const fx = fixture("live_model_fixtures.json");
  for (const target of ["aqi", "pm25"]) {
    const model = decodeLiveModel(modelBuffer(target));
    const row = fx.targets[target];
    const vec = modelFeatureVector(model, row.feature_row);
    const preds = predictLiveModel(model, vec);
    for (const h of fx.horizons) {
      const actual = preds[String(h)];
      const expected = row.expected[String(h)];
      assert.ok(close(actual, expected, 2e-3, 1e-5), `${target} +${h}h: ${actual} vs ${expected}`);
    }
  }
});

test("live feature row feeds the decoded model end to end", () => {
  const fx = fixture("live_feature_fixture.json");
  const row = buildLiveFeatureRow({
    airHourly: fx.airHourly, weatherHourly: fx.weatherHourly,
    latitude: fx.latitude, longitude: fx.longitude, originTime: fx.originTime, cpcbSeries: buildCpcbSeries,
  });
  for (const target of ["aqi", "pm25"]) {
    const model = decodeLiveModel(modelBuffer(target));
    const preds = predictLiveModel(model, modelFeatureVector(model, row.features));
    for (const h of ["1", "3", "6", "12", "24"]) {
      assert.ok(Number.isFinite(preds[h]), `${target} +${h}h must be finite`);
    }
  }
});

test("calendar features and current IST hour are deterministic", () => {
  const cal = calendarFeatures("2026-12-28T09:00");
  assert.ok(Math.abs(cal.hour_sin - Math.sin(2 * Math.PI * 9 / 24)) < 1e-12);
  assert.equal(cal.is_weekend, 0); // 28 Dec 2026 is a Monday
  assert.ok(Math.abs(cal.dow_sin) < 1e-12);
  assert.match(currentIstHour(Date.UTC(2026, 11, 28, 4, 0)), /^2026-12-28T09:00$/);
});
