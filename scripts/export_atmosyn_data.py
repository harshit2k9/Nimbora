"""Export compact web data for the AtmoSyn Cloudflare Worker application.

The Python research pipeline stays the source of truth for the trained models.
This script runs the saved XGBoost models (batch inference at build / refresh
time) and writes small static data files under ``public/data/`` that the Worker
API and the browser app serve:

* stations.json, latest.json - station directory and latest observed CPCB state
* forecasts_aqi.json, forecasts_pm25.json - XGBoost forecasts at 1/3/6/12/24 h
* explain.json - built-in XGBoost gain importance per target and horizon
* metrics.json - evaluation metrics, per-station errors, residual sample
* anomalies.json.gz, episodes.json.gz, high_pollution.json.gz - event tables
* history/<station_id>.json.gz - daily history (2023-2026), hourly detail (last
  14 days), full-period hourly pattern summaries, correlations and baseline
* manifest.json - build time, snapshot time and data contracts

Usage:
    python scripts/export_atmosyn_data.py
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nimbora.features.build_features import HUMAN_READABLE  # noqa: E402
from nimbora.models.predict import NimboraForecaster, latest_feature_row, xgb_feature_importance  # noqa: E402
from nimbora.utils.aqi import CATEGORY_NAMES, aqi_category  # noqa: E402
from nimbora.utils.config import load_config, resolve  # noqa: E402

OUT = ROOT / "public" / "data"
TS0 = datetime(2023, 1, 1, 0, 0, 0)
HORIZONS = [1, 3, 6, 12, 24]
PANEL_COLS = ["aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "at", "rh", "ws", "wd", "rf"]
HIST_COLS = ["aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3", "at", "rh", "ws", "wd", "rf"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def clean(obj):
    """Make an object JSON-safe (NaN/inf -> None, numpy -> Python, dates -> ISO)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat(sep=" ") if isinstance(obj, datetime) else obj.isoformat()
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"  {path.relative_to(OUT)}: {path.stat().st_size / 1024:.0f} KB")


def write_gz(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(clean(data), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=9) as f:
        f.write(raw)
    print(f"  {path.relative_to(OUT)}: {len(raw) / 1024:.0f} KB raw -> {path.stat().st_size / 1024:.0f} KB gz")


def hours_since(ts) -> int:
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    return int((ts - TS0).total_seconds() // 3600)


def rnd(v, nd=1):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd)


def corr_matrix(daily: pl.DataFrame, cols: list[str]) -> dict:
    pdf = pd.DataFrame({c: daily[c].to_numpy() for c in cols})
    cm = pdf.corr(min_periods=10)
    return {c: [rnd(cm.loc[c, d], 3) for d in cols] for c in cols}


def export_station_history(panel_lf, stations: list[dict], snapshot: datetime) -> None:
    """Per-station compact history: daily full range, recent hourly, patterns, stats."""
    out_dir = OUT / "history"
    out_dir.mkdir(parents=True, exist_ok=True)
    recent_start = snapshot - timedelta(days=14)
    base_start, base_end = datetime(2023, 1, 1), datetime(2024, 12, 31, 23, 59, 59)
    pol_cols = ["aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3"]
    total = 0
    for i, st in enumerate(stations):
        sid = st["id"]
        df = panel_lf.filter(pl.col("station_id") == sid).select(["ts"] + PANEL_COLS).collect().sort("ts")
        if df.height == 0:
            continue
        df = df.with_columns([pl.col(c).cast(pl.Float64) for c in PANEL_COLS])

        # ---- daily aggregates (full range) -------------------------------------
        daily = (
            df.with_columns(pl.col("ts").dt.date().alias("d"))
            .group_by("d")
            .agg([
                pl.col("aqi").mean().round(1).alias("aqi"),
                pl.col("aqi").min().floor().alias("aqi_min"),
                pl.col("aqi").max().ceil().alias("aqi_max"),
                pl.col("aqi").std().round(1).alias("aqi_std"),
                pl.col("aqi").count().alias("aqi_n"),
                *[pl.col(c).mean().round(1).alias(c) for c in PANEL_COLS if c != "aqi"],
            ])
            .sort("d")
        )
        d0 = date(2023, 1, 1)
        daily_obj = {
            "d": [(r["d"] - d0).days for r in daily.select("d").to_dicts()],
            "aqi": [rnd(v) for v in daily["aqi"].to_list()],
            "aqi_min": [rnd(v, 0) for v in daily["aqi_min"].to_list()],
            "aqi_max": [rnd(v, 0) for v in daily["aqi_max"].to_list()],
            "aqi_std": [rnd(v) for v in daily["aqi_std"].to_list()],
            "aqi_n": [int(v) for v in daily["aqi_n"].to_list()],
            **{c: [rnd(v) for v in daily[c].to_list()] for c in PANEL_COLS if c != "aqi"},
        }

        # ---- recent hourly detail (last 14 days) --------------------------------
        rec = df.filter(pl.col("ts") >= recent_start)
        hourly_obj = {
            "ts": [hours_since(t) for t in rec["ts"].to_list()],
            **{c: [rnd(v) for v in rec[c].to_list()] for c in PANEL_COLS},
        }

        # ---- full-period hourly patterns (AQI) ----------------------------------
        aqi_df = df.filter(pl.col("aqi").is_not_null())
        hours = pd.DataFrame({
            "hour": aqi_df["ts"].dt.hour().to_numpy(),
            "dow": aqi_df["ts"].dt.weekday().to_numpy() - 1,  # 0 = Monday
            "year": aqi_df["ts"].dt.year().to_numpy(),
            "month": aqi_df["ts"].dt.month().to_numpy(),
            "aqi": aqi_df["aqi"].to_numpy(),
        })
        hg = hours.groupby("hour")["aqi"].agg(["mean", "median", "count"]).reindex(range(24))
        dg = hours.groupby("dow")["aqi"].agg(["mean", "median", "count"]).reindex(range(7))
        mg = hours.groupby(["year", "month"])["aqi"].agg(
            hours="size", mean="mean", median="median", maximum="max",
            poor_plus_share=lambda s: float((s >= 201).mean()),
        ).reset_index()
        patterns = {
            "hour": {"mean": [rnd(v) for v in hg["mean"]], "median": [rnd(v) for v in hg["median"]],
                     "count": [int(v) if pd.notna(v) else 0 for v in hg["count"]]},
            "dow": {"mean": [rnd(v) for v in dg["mean"]], "median": [rnd(v) for v in dg["median"]],
                    "count": [int(v) if pd.notna(v) else 0 for v in dg["count"]]},
            "monthly": [
                {"year": int(r.year), "month": int(r.month), "month_name": MONTHS[int(r.month) - 1],
                 "hours": int(r.hours), "mean": rnd(r.mean), "median": rnd(r.median),
                 "max": rnd(r.maximum), "poor_plus_share": rnd(r.poor_plus_share, 3)}
                for r in mg.itertuples()
            ],
        }

        # ---- hourly distributions and summary stats (full period) --------------
        dist = {}
        for c in HIST_COLS:
            vals = df[c].drop_nulls().to_numpy()
            if len(vals) == 0:
                dist[c] = None
                continue
            counts, edges = np.histogram(vals, bins=40)
            dist[c] = {
                "n": int(len(vals)), "mean": rnd(vals.mean()), "median": rnd(np.median(vals)),
                "p95": rnd(np.quantile(vals, 0.95)), "max": rnd(vals.max()), "min": rnd(vals.min()),
                "edges": [rnd(e) for e in edges], "counts": [int(x) for x in counts],
            }

        # ---- daily-mean correlation matrix ---------------------------------------
        corr = corr_matrix(daily.select(pol_cols).drop_nulls(), pol_cols) if daily.height > 10 else {}

        # ---- 2023-2024 baseline histogram and stats (for anomaly inspection) ----
        base = aqi_df.filter((pl.col("ts") >= base_start) & (pl.col("ts") <= base_end))["aqi"].to_numpy()
        if len(base):
            clipped = np.clip(np.floor(base), 0, 500).astype(int)
            bcounts = np.bincount(clipped, minlength=501).tolist()
            baseline = {
                "n": int(len(base)), "mean": rnd(base.mean()), "median": rnd(np.median(base)),
                "p95": rnd(np.quantile(base, 0.95)), "hist": bcounts,
            }
        else:
            baseline = {"n": 0, "mean": None, "median": None, "p95": None, "hist": [0] * 501}

        payload = {
            "station_id": sid,
            "ts0": TS0.isoformat(),
            "daily": daily_obj,
            "hourly": hourly_obj,
            "hourly_window": {"start": hours_since(recent_start), "end": hours_since(snapshot), "days": 14},
            "patterns": patterns,
            "dist": dist,
            "corr": {"cols": pol_cols, "matrix": corr},
            "baseline": baseline,
            "rows": {"hourly_total": int(df.height), "observed_aqi": int(aqi_df.height)},
        }
        path = out_dir / f"{sid}.json.gz"
        raw = json.dumps(clean(payload), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        with gzip.open(path, "wb", compresslevel=9) as f:
            f.write(raw)
        total += path.stat().st_size
        if (i + 1) % 50 == 0:
            print(f"  history: {i + 1}/{len(stations)} stations, {total / 1048576:.1f} MB")
    print(f"  history total: {total / 1048576:.1f} MB in {len(list(out_dir.glob('*.json.gz')))} files")


def main() -> None:
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "history").mkdir(parents=True, exist_ok=True)
    proc = resolve(cfg["data"]["processed_dir"])
    raw = resolve(cfg["data"]["raw_dir"])
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])

    # ---- stations -------------------------------------------------------------
    st_df = pl.read_csv(raw / "stations.csv")
    stations = []
    sid_index = {}
    for r in st_df.to_dicts():
        name = r["Station Name"]
        operator = name.split(" - ")[-1] if " - " in name else "CPCB network"
        item = {
            "id": r["Station ID"], "name": name, "city": r["City"], "state": r["State"],
            "lat": rnd(r.get("latitude"), 4), "lon": rnd(r.get("longitude"), 4),
            "covall": rnd(r.get("covall"), 3), "operator": operator,
        }
        sid_index[item["id"]] = len(stations)
        stations.append(item)
    write_json(OUT / "stations.json", {"count": len(stations), "stations": stations})

    # ---- latest observed state ------------------------------------------------
    state = pl.read_parquet(proc / "app_latest_state.parquet")
    snapshot = state["latest_ts"].max()
    latest = {}
    for r in state.to_dicts():
        latest[r["station_id"]] = {
            "ts": r["latest_ts"], "aqi": rnd(r["latest_aqi"]), "category": r["category"],
            "mean_aqi_30d": rnd(r["mean_aqi_30d"]), "coverage_30d": rnd(r["coverage_30d"], 3),
            "mean_pm25_30d": rnd(r["mean_pm25_30d"]), "max_aqi_30d": rnd(r["max_aqi_30d"]),
            "min_aqi_30d": rnd(r["min_aqi_30d"]),
            "pm25": rnd(r["pm25"]), "pm10": rnd(r["pm10"]), "no2": rnd(r["no2"]), "so2": rnd(r["so2"]),
            "co": rnd(r["co"]), "o3": rnd(r["o3"]), "nh3": rnd(r["nh3"]),
            "temperature_c": rnd(r["temperature_c"]), "humidity_pct": rnd(r["humidity_pct"]),
            "wind_speed_ms": rnd(r["wind_speed_ms"]), "wind_direction_deg": rnd(r["wind_direction_deg"]),
            "rainfall_mm": rnd(r["rainfall_mm"]),
        }
    write_json(OUT / "latest.json", {"snapshot": snapshot, "stations": latest})

    # ---- forecasts from the saved XGBoost models ------------------------------
    print("Building XGBoost forecasts from saved models ...")
    feats_lf = pl.scan_parquet(proc / "features.parquet")
    recent_start = snapshot - timedelta(days=7)
    rec = (
        feats_lf.filter((pl.col("ts") >= recent_start) & pl.col("aqi_obs").is_not_null())
        .collect()
        .sort("ts")
    )
    latest_rows = {}
    for sid in latest.keys():
        part = rec.filter(pl.col("station_id") == sid)
        if part.height:
            latest_rows[sid] = part.row(part.height - 1, named=True)

    fc_models = {t: NimboraForecaster(cfg, target=t) for t in ("aqi", "pm25")}
    forecasts = {t: {"target": t, "generated_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                     "snapshot": snapshot, "horizons": HORIZONS, "stations": {}} for t in ("aqi", "pm25")}
    missing_rows = []
    for sid in latest.keys():
        row = latest_rows.get(sid)
        if row is None:
            try:
                row, _ = latest_feature_row(cfg, sid)
                latest_rows[sid] = row
            except Exception:  # noqa: BLE001
                missing_rows.append(sid)
                continue
        inputs = {
            "ts": row.get("ts"), "aqi_last_obs": rnd(row.get("aqi_last_obs")), "aqi_age_h": rnd(row.get("aqi_age_h")),
            "pm25": rnd(row.get("pm25_cur")), "pm10": rnd(row.get("pm10_cur")), "no2": rnd(row.get("no2_cur")),
            "so2": rnd(row.get("so2_cur")), "co": rnd(row.get("co_cur")), "o3": rnd(row.get("o3_cur")),
            "nh3": rnd(row.get("nh3_cur")), "at": rnd(row.get("at_cur")), "rh": rnd(row.get("rh_cur")),
            "ws": rnd(row.get("ws_cur")), "wd": rnd(row.get("wd_cur")), "rf": rnd(row.get("rf_cur")),
        }
        for t in ("aqi", "pm25"):
            traj = fc_models[t].forecast_trajectory(row).to_dicts()
            h = {}
            for tr in traj:
                h[str(tr["horizon_h"])] = [rnd(tr["predicted"], 2), rnd(tr["lower"], 2), rnd(tr["upper"], 2)]
            forecasts[t]["stations"][sid] = {"origin": row.get("ts"), "h": h, "inputs": inputs}
    write_json(OUT / "forecasts_aqi.json", forecasts["aqi"])
    write_json(OUT / "forecasts_pm25.json", forecasts["pm25"])

    # ---- model validation against the original Nimbora implementation --------
    print("Validating exported forecasts against original Nimbora implementation ...")
    import polars as _pl  # noqa: F401
    validation = {"checked_stations": [], "max_abs_diff_aqi": 0.0, "max_abs_diff_pm25": 0.0, "status": "ok"}
    sample_ids = list(latest.keys())[:8]
    allclose = True
    for sid in sample_ids:
        row, _ = latest_feature_row(cfg, sid)
        for t in ("aqi", "pm25"):
            traj = fc_models[t].forecast_trajectory(row).to_dicts()
            stored = forecasts[t]["stations"].get(sid, {}).get("h", {})
            for tr in traj:
                orig = float(tr["predicted"])
                exp = stored.get(str(tr["horizon_h"]), [None])[0]
                diff = abs(orig - float(exp)) if exp is not None else float("inf")
                validation[f"max_abs_diff_{t}"] = max(validation[f"max_abs_diff_{t}"], diff)
                if diff > 0.02:
                    allclose = False
        validation["checked_stations"].append(sid)
    validation["status"] = "ok" if allclose else "mismatch"
    validation["tolerance"] = 0.02
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "atmosyn_model_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(f"  validation: {validation['status']} (max diff AQI {validation['max_abs_diff_aqi']}, PM2.5 {validation['max_abs_diff_pm25']})")
    if not allclose:
        raise SystemExit("Forecast export does not match the original Nimbora implementation")

    # ---- feature importance / explainability ----------------------------------
    explain = {
        "method": "XGBoost gain importance",
        "note": "Built-in tree gain importance. No SHAP or other post-hoc explanation library is used in Nimbora; values are not SHAP values.",
        "targets": {},
    }
    for t in ("aqi", "pm25"):
        explain["targets"][t] = {}
        for h in HORIZONS:
            imp = xgb_feature_importance(fc_models[t], h).to_dicts()
            explain["targets"][t][str(h)] = [
                {"feature": r["feature"], "label": r["label"], "gain": rnd(r["gain"], 2), "share": rnd(r["share"], 5)}
                for r in imp
            ]
    explain["model_info"] = {}
    for t in ("aqi", "pm25"):
        meta = json.loads((resolve(cfg["paths"]["models_dir"]) / "forecasting" / t / "exp_temporal" / "metadata.json").read_text())
        info = {}
        for h in HORIZONS:
            hi = meta["horizons"][str(h)]
            info[str(h)] = {k: hi.get(k) for k in ("best_iteration", "error_q90", "trained_utc", "n_train_rows", "n_test_rows") if k in hi}
            if "val_metrics" in hi:
                info[str(h)]["val_metrics"] = {k: {m: v.get(m) for m in ("mae", "rmse", "r2")} for k, v in hi["val_metrics"].items()}
        explain["model_info"][t] = {"base_dir": f"models/forecasting/{t}/exp_temporal", "features": meta["features"],
                                    "horizons": info, "algorithm": "XGBoost regressor, one model per horizon"}
    write_json(OUT / "explain.json", explain)

    # ---- evaluation metrics ---------------------------------------------------
    print("Exporting evaluation metrics ...")
    metrics = {"generated_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z"}
    for name in ("temporal_metrics", "pm25_metrics", "interval_metrics", "pm25_interval_metrics", "dm_tests",
                 "geographic_metrics", "geographic_interval_metrics", "ablation_metrics", "robustness_metrics",
                 "episode_analysis", "hyperparameter_search", "training_summary", "anomaly_eval"):
        p = metrics_dir / f"{name}.csv"
        pj = metrics_dir / f"{name}.json"
        if p.exists():
            metrics[name] = pl.read_csv(p).to_dicts()
        elif pj.exists():
            metrics[name] = json.loads(pj.read_text(encoding="utf-8"))
    dq = resolve(cfg["paths"]["data_quality_dir"]) / "data_quality_report.json"
    if dq.exists():
        metrics["data_quality"] = json.loads(dq.read_text(encoding="utf-8"))
    metrics["per_station"] = {}
    for h in HORIZONS:
        p = proc / "eval" / f"per_station_h{h}.parquet"
        if p.exists():
            df = pl.read_parquet(p)
            metrics["per_station"][str(h)] = [
                {"station_id": r["station_id"], "n": int(r["n"]), "mae": rnd(r["mae"], 2), "rmse": rnd(r["rmse"], 2),
                 "bias": rnd(r["bias"], 2)} for r in df.to_dicts()
            ]
    tp = proc / "eval" / "test_predictions_h6.parquet"
    if tp.exists():
        sample = pl.read_parquet(tp).select(["y", "pred", "lo", "hi"]).sample(fraction=0.004, seed=42)
        metrics["residuals_h6"] = [{"y": rnd(r["y"], 1), "pred": rnd(r["pred"], 1), "lo": rnd(r["lo"], 1), "hi": rnd(r["hi"], 1)}
                                   for r in sample.to_dicts()]
    src_meta = raw / "source_metadata.json"
    if src_meta.exists():
        metrics["source_metadata"] = json.loads(src_meta.read_text(encoding="utf-8"))
    write_json(OUT / "metrics.json", metrics)

    # ---- anomaly events, episodes, high-pollution windows ---------------------
    print("Exporting anomaly events, episodes and high-pollution windows ...")
    an = pl.read_parquet(proc / "app_anomaly_events.parquet")
    sev_map = {"low": 0, "moderate": 1, "high": 2}
    cat_map = {c: i for i, c in enumerate(CATEGORY_NAMES)}
    anomalies = {
        "columns": ["ts", "si", "aqi", "d3", "score", "sev", "ep", "cat"],
        "severity": ["low", "moderate", "high"],
        "categories": CATEGORY_NAMES,
        "ts": [hours_since(t) for t in an["ts"].to_list()],
        "si": [sid_index.get(s, -1) for s in an["station_id"].to_list()],
        "aqi": [rnd(v, 1) for v in an["aqi_filled"].to_list()],
        "d3": [rnd(v, 1) for v in an["aqi_diff_3"].to_list()],
        "score": [rnd(v, 3) for v in an["score"].to_list()],
        "sev": [sev_map.get(s, 0) for s in an["severity"].to_list()],
        "ep": [1 if v else 0 for v in an["in_sustained_episode"].to_list()],
        "cat": [cat_map.get(c, -1) for c in an["aqi_category"].to_list()],
    }
    write_gz(OUT / "anomalies.json.gz", anomalies)

    eps = pl.read_parquet(proc / "pollution_episodes.parquet")
    episodes = {
        "si": [sid_index.get(s, -1) for s in eps["station_id"].to_list()],
        "start": [hours_since(t) for t in eps["start"].to_list()],
        "end": [hours_since(t) for t in eps["end"].to_list()],
        "dur": [int(v) for v in eps["duration_h"].to_list()],
        "peak": [rnd(v, 0) for v in eps["peak_aqi"].to_list()],
        "mean": [rnd(v, 1) for v in eps["mean_aqi"].to_list()],
    }
    write_gz(OUT / "episodes.json.gz", episodes)

    hp = (
        pl.scan_csv(proc / "app_high_pollution_windows.csv")
        .select(["station_id", "month", "hour", "n_obs", "mean_aqi", "poor_plus_share"])
        .group_by(["station_id", "month", "hour"])
        .agg(pl.col("poor_plus_share").mean().alias("pps"), pl.col("mean_aqi").mean().alias("aqi"), pl.col("n_obs").sum().alias("n"))
        .collect()
    )
    hp_obj = {
        "si": [sid_index.get(s, -1) for s in hp["station_id"].to_list()],
        "m": [int(v) for v in hp["month"].to_list()],
        "h": [int(v) for v in hp["hour"].to_list()],
        "pps": [rnd(v, 3) for v in hp["pps"].to_list()],
        "aqi": [rnd(v, 1) for v in hp["aqi"].to_list()],
        "n": [int(v) for v in hp["n"].to_list()],
    }
    write_gz(OUT / "high_pollution.json.gz", hp_obj)

    # ---- per-station history --------------------------------------------------
    print("Exporting per-station history ...")
    panel_lf = pl.scan_parquet(resolve(cfg["data"]["interim_dir"]) / "hourly_panel.parquet")
    export_station_history(panel_lf, stations, snapshot)

    # ---- manifest -------------------------------------------------------------
    manifest = {
        "name": "AtmoSyn",
        "generated_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "snapshot_time": snapshot,
        "dataset_clock": snapshot,
        "engines": {"weather": "Weatheroni (Open-Meteo live API)", "air_quality": "Nimbora (CPCB + CAMS + XGBoost)"},
        "counts": {"stations": len(stations), "anomaly_events": an.height, "episodes": eps.height,
                   "forecast_stations_aqi": len(forecasts["aqi"]["stations"]),
                   "forecast_stations_pm25": len(forecasts["pm25"]["stations"]),
                   "missing_forecast_rows": missing_rows},
        "model_validation": validation,
        "contracts": {
            "timezone": "IST (UTC+05:30) for CPCB research data; location timezone for live Open-Meteo data",
            "units": {"aqi": "CPCB National AQI 0-500", "pm25": "ug/m3", "pm10": "ug/m3", "no2": "ug/m3",
                      "so2": "ug/m3", "co": "mg/m3", "o3": "ug/m3", "nh3": "ug/m3",
                      "at": "degC", "rh": "%", "ws": "m/s", "wd": "degrees", "rf": "mm"},
            "forecast_method": "XGBoost temporal models (h=1,3,6,12,24), batch inference from the latest observed feature row; 90% error band = +/- validation q90 absolute error",
            "live_forecast": "Open-Meteo forecast API and CAMS air-quality API (CPCB AQI recomputed from CAMS pollutants)",
        },
    }
    write_json(OUT / "manifest.json", manifest)
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"\nData export ready: {total / 1048576:.1f} MB in {sum(1 for p in OUT.rglob('*') if p.is_file())} files")


if __name__ == "__main__":
    main()
