"""Model loading and forecasting for the Nimbora application."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from nimbora.features.build_features import FEATURE_COLUMNS, HUMAN_READABLE, build_station_features
from nimbora.utils.aqi import aqi_category
from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.predict")


class NimboraForecaster:
    """Loads saved XGBoost forecast models (one per horizon) and error bands."""

    def __init__(self, cfg: dict | None = None, target: str = "aqi", experiment: str = "temporal"):
        self.cfg = cfg or load_config()
        self.target = target
        self.experiment = experiment
        self.base_dir = resolve(self.cfg["paths"]["models_dir"]) / "forecasting" / target / f"exp_{experiment}"
        meta_path = self.base_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Model metadata not found: {meta_path}. Run the training pipeline first.")
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.features: list[str] = self.metadata["features"]
        self.models: dict[int, xgb.XGBRegressor] = {}
        self.qlo: dict[int, xgb.XGBRegressor] = {}
        self.qhi: dict[int, xgb.XGBRegressor] = {}
        self.info: dict[int, dict] = {}
        for h_str, info in self.metadata["horizons"].items():
            h = int(h_str)
            m = xgb.XGBRegressor()
            m.load_model(str(self.base_dir / f"xgb_h{h}.json"))
            self.models[h] = m
            self.info[h] = info
            qlo_path = self.base_dir / f"xgb_qlo_h{h}.json"
            qhi_path = self.base_dir / f"xgb_qhi_h{h}.json"
            if qlo_path.exists() and qhi_path.exists():
                a = xgb.XGBRegressor(); a.load_model(str(qlo_path)); self.qlo[h] = a
                b = xgb.XGBRegressor(); b.load_model(str(qhi_path)); self.qhi[h] = b
        self.horizons = sorted(self.models)

    def _predict(self, model: xgb.XGBRegressor, X: np.ndarray, best_iteration: int | None) -> np.ndarray:
        if best_iteration is not None:
            return model.predict(X, iteration_range=(0, best_iteration + 1))
        return model.predict(X)

    def predict_frame(self, X: np.ndarray) -> pl.DataFrame:
        """Predict all horizons from a feature matrix (same column order as self.features)."""
        X = np.asarray(X, dtype=np.float32)
        out: dict[str, np.ndarray] = {}
        for h in self.horizons:
            info = self.info[h]
            pred = self._predict(self.models[h], X, info.get("best_iteration"))
            # 90% error band: plus/minus the 90th percentile of absolute validation errors (2025).
            Q = info.get("split_q")
            if Q is None:
                lo = np.full_like(pred, np.nan); hi = np.full_like(pred, np.nan)
            else:
                lo, hi = pred - Q, pred + Q
            out[f"pred_h{h}"] = pred
            out[f"lo_h{h}"] = lo
            out[f"hi_h{h}"] = hi
        return pl.DataFrame(out)

    def forecast_trajectory(self, feature_row: dict) -> pl.DataFrame:
        """Forecast trajectory from one feature row (latest available origin)."""
        X = np.array([[float(feature_row.get(c, np.nan) if feature_row.get(c) is not None else np.nan)
                       for c in self.features]], dtype=np.float32)
        preds = self.predict_frame(X).row(0, named=True)
        origin = feature_row["ts"]
        if isinstance(origin, str):
            origin = datetime.fromisoformat(origin)
        rows = []
        for h in self.horizons:
            ts = origin + timedelta(hours=h)
            p = float(preds[f"pred_h{h}"])
            lo, hi = float(preds[f"lo_h{h}"]), float(preds[f"hi_h{h}"])
            # Keep intervals inside the valid physical range: PM2.5 >= 0; AQI on the CPCB 0-500 scale.
            if self.target == "pm25":
                lo = max(0.0, lo)
            elif self.target == "aqi":
                lo = max(0.0, min(lo, 500.0))
                hi = max(0.0, min(hi, 500.0))
            rows.append({
                "ts": ts, "horizon_h": h, "target": self.target,
                "predicted": p, "lower": lo, "upper": hi,
                "category": aqi_category(p),
            })
        return pl.DataFrame(rows)


def latest_feature_row(cfg: dict | None, station_id: str, origin: str | None = None) -> tuple[dict, str]:
    """Return the feature row for a station at the latest valid origin (or a given time).

    Data are read from the processed feature matrix produced by the training pipeline.
    """
    cfg = cfg or load_config()
    processed = resolve(cfg["data"]["processed_dir"])
    path = processed / "features.parquet"
    if not path.exists():
        # Slim deployment bundle: recent feature rows only (no 1.2 GB full matrix needed).
        path = processed / "app_features_recent.parquet"
        if not path.exists():
            raise FileNotFoundError("Neither features.parquet nor app_features_recent.parquet was found. "
                                    "Run the pipeline or build the app bundle (scripts/build_app_bundle.py).")
    lf = pl.scan_parquet(path).filter(pl.col("station_id") == station_id)
    if origin:
        dt = datetime.fromisoformat(origin)
        lf = lf.filter(pl.col("ts") == dt)
    else:
        lf = lf.filter(pl.col("aqi_obs").is_not_null()).sort("ts", descending=True).head(1)
    df = lf.collect()
    if df.height == 0:
        raise ValueError("No feature row found for the given station/time.")
    row = df.row(0, named=True)
    return row, str(row["ts"])


def forecast_for_station(cfg: dict | None, station_id: str, origin: str | None = None,
                         target: str = "aqi") -> tuple[pl.DataFrame, dict]:
    """Convenience wrapper used by the app and tests."""
    cfg = cfg or load_config()
    row, origin_ts = latest_feature_row(cfg, station_id, origin)
    model = NimboraForecaster(cfg, target=target)
    traj = model.forecast_trajectory(row)
    return traj, row


def xgb_feature_importance(forecaster: "NimboraForecaster", horizon: int) -> pl.DataFrame:
    """Built-in XGBoost feature importance (total gain) for one horizon model.

    Feature importance is a standard tree-ensemble output; no post-hoc
    explanation library is used.
    """
    model = forecaster.models[horizon]
    best_iteration = forecaster.info[horizon].get("best_iteration")
    booster = model.get_booster()
    if best_iteration is not None:
        booster = booster[: int(best_iteration) + 1]
    gain = booster.get_score(importance_type="gain")
    total = sum(gain.values()) or 1.0
    rows = []
    for k, v in gain.items():
        try:
            idx = int(str(k).lstrip("f"))
            name = forecaster.features[idx]
        except (ValueError, IndexError):
            name = str(k)
        rows.append({"feature": name, "label": HUMAN_READABLE.get(name, name),
                     "gain": float(v), "share": float(v) / total})
    if not rows:
        return pl.DataFrame(schema={"feature": pl.Utf8, "label": pl.Utf8, "gain": pl.Float64, "share": pl.Float64})
    return pl.DataFrame(rows).sort("gain", descending=True)
