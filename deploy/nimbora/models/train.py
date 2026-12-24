"""Training and evaluation pipeline for Nimbora.

Experiments
-----------
* temporal   : chronological split (train 2023-2024, val 2025, test 2026) on all stations;
               baselines (persistence, seasonal naive, climatology), Linear Regression,
               Random Forest, XGBoost point + CQR quantile models.
* geographic : unseen-station and unseen-city holdouts, tested on 2026.
* ablation   : feature-group ablations at horizons 6 and 24.
* pm25       : PM2.5 concentration forecasting (XGBoost + split conformal).
* robustness : artificial masking of origin AQI history at 0/25/50/75%.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nimbora.features.build_features import FEATURE_COLUMNS, FEATURE_GROUPS, build_station_features
from nimbora.models.evaluate import (
    conformal_quantile, diebold_mariano, interval_metrics, regression_metrics,
    stratified_error_analysis,
)
from nimbora.utils.aqi import aqi_category_array
from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.train")

XGB_BASE = dict(
    tree_method="hist", max_bin=128, n_jobs=2, random_state=42,
    early_stopping_rounds=30,
)

# Candidate configurations for validation-based hyperparameter selection (horizon 6).
XGB_GRID = [
    {"name": "A", "max_depth": 6, "learning_rate": 0.06, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    {"name": "B", "max_depth": 8, "learning_rate": 0.05, "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 1.0},
    {"name": "C", "max_depth": 7, "learning_rate": 0.06, "min_child_weight": 40, "subsample": 0.7, "colsample_bytree": 0.7, "reg_lambda": 2.0},
]


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _split_windows(cfg: dict, horizon: int) -> dict[str, tuple[datetime, datetime]]:
    t = cfg["training"]
    h = timedelta(hours=horizon)
    return {
        "train": (_dt(t["train_start"]), _dt(t["train_end"]) - h),
        "val": (_dt(t["val_start"]), _dt(t["val_end"]) - h),
        "test": (_dt(t["test_start"]), _dt(t["test_end"])),
    }


def load_split(cfg: dict, target: str, horizon: int, split: str, stride: int,
               station_ids: list[str] | None = None, extra_cols: list[str] | None = None,
               feature_cols: list[str] | None = None) -> pl.DataFrame:
    """Load origins/targets for one split with chronological embargo (t + h <= split end)."""
    feature_cols = feature_cols or FEATURE_COLUMNS
    start, end = _split_windows(cfg, horizon)[split]
    lf = pl.scan_parquet(resolve(cfg["data"]["processed_dir"]) / "features.parquet")
    lf = lf.filter((pl.col("ts") >= start) & (pl.col("ts") <= end))
    if stride > 1:
        lf = lf.filter((pl.col("ts").dt.hour() % stride) == 0)
    if station_ids is not None:
        lf = lf.filter(pl.col("station_id").is_in(station_ids))
    lf = lf.filter(pl.col("y_" + target + "_h" + str(horizon)).is_not_null())
    cols = ["station_id", "ts", "aqi_obs", "aqi_last_obs", "pm25_obs",
            "y_" + target + "_h" + str(horizon)] + feature_cols
    if target == "aqi":
        cols.append(f"aqi_sn_h{horizon}")
    for c in (extra_cols or []):
        if c not in cols:
            cols.append(c)
    return lf.select(cols).collect()


def _to_xy(df: pl.DataFrame, feature_cols: list[str], target_col: str):
    X = df.select(feature_cols).to_numpy().astype(np.float32)
    y = df[target_col].to_numpy().astype(np.float32)
    return X, y


def _systematic_subsample(n: int, max_rows: int) -> np.ndarray:
    if n <= max_rows:
        return np.arange(n)
    idx = np.linspace(0, n - 1, max_rows).astype(np.int64)
    return np.unique(idx)


def fit_xgb(X_tr, y_tr, X_val, y_val, params: dict, n_estimators: int = 900,
            quantile: float | None = None, fixed_rounds: int = 0):
    """Fit an XGBoost regressor with early stopping on the validation subsample."""
    kw = dict(XGB_BASE)
    kw.update({k: params[k] for k in ["max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda"] if k in params})
    if fixed_rounds:
        kw.pop("early_stopping_rounds", None)
        kw.update(n_estimators=fixed_rounds)
    else:
        kw.update(n_estimators=n_estimators)
    if quantile is not None:
        kw.update(objective="reg:quantileerror", quantile_alpha=quantile)
    else:
        kw.update(objective="reg:squarederror", eval_metric="mae")
    model = xgb.XGBRegressor(**kw)
    fit_kw = {}
    if not fixed_rounds:
        fit_kw["eval_set"] = [(X_val, y_val)]
        fit_kw["verbose"] = False
    model.fit(X_tr, y_tr, **fit_kw)
    best_iter = int(getattr(model, "best_iteration", fixed_rounds - 1 if fixed_rounds else n_estimators - 1))
    return model, best_iter


def predict_xgb(model, X, best_iteration: int | None, chunk: int = 800000) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), chunk):
        part = X[i:i + chunk]
        if best_iteration is not None:
            out[i:i + chunk] = model.predict(part, iteration_range=(0, best_iteration + 1))
        else:
            out[i:i + chunk] = model.predict(part)
    return out


# ---------------------------------------------------------------------------------
# Climatology baseline (fit on training data only, hierarchical fallback)
# ---------------------------------------------------------------------------------
class Climatology:
    def __init__(self, stations: pl.DataFrame):
        self.state_map = {r["Station ID"]: r["State"] for r in stations.select("Station ID", "State").to_dicts()}

    def fit(self, df: pl.DataFrame, horizon: int):
        d = df.select(["station_id", "ts", "aqi_obs"]).with_columns(
            (pl.col("ts") + timedelta(hours=horizon)).dt.hour().alias("h"),
            (pl.col("ts") + timedelta(hours=horizon)).dt.month().alias("m"),
        )
        self.t_station = d.group_by("station_id", "m", "h").agg(pl.col("aqi_obs").mean().alias("clim"))
        d2 = d.with_columns(pl.col("station_id").replace_strict(self.state_map, default="Unknown").alias("state"))
        self.t_state = d2.group_by("state", "m", "h").agg(pl.col("aqi_obs").mean().alias("clim_state"))
        self.t_global = d.group_by("m", "h").agg(pl.col("aqi_obs").mean().alias("clim_global"))
        return self

    def predict(self, df: pl.DataFrame, horizon: int) -> np.ndarray:
        d = df.select(["station_id", "ts"]).with_columns(
            (pl.col("ts") + timedelta(hours=horizon)).dt.hour().alias("h"),
            (pl.col("ts") + timedelta(hours=horizon)).dt.month().alias("m"),
            pl.col("station_id").replace_strict(self.state_map, default="Unknown").alias("state"),
        )
        d = d.join(self.t_station, on=["station_id", "m", "h"], how="left") \
             .join(self.t_state, on=["state", "m", "h"], how="left") \
             .join(self.t_global, on=["m", "h"], how="left")
        val = d.select(pl.coalesce("clim", "clim_state", "clim_global").fill_null(100.0)).to_series()
        return val.to_numpy().astype(np.float32)


def _baseline_predictions(df: pl.DataFrame, horizon: int, clim: Climatology) -> dict[str, np.ndarray]:
    persist = df["aqi_last_obs"].to_numpy().astype(np.float32)
    sn = df[f"aqi_sn_h{horizon}"].to_numpy().astype(np.float32)
    sn = np.where(np.isfinite(sn), sn, persist)
    return {
        "persistence": persist,
        "seasonal_naive": sn,
        "climatology": clim.predict(df, horizon),
    }


# ---------------------------------------------------------------------------------
# Temporal experiment
# ---------------------------------------------------------------------------------
def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _append_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(path)


def tune_xgb(cfg: dict) -> dict:
    """Small validation-based grid search at horizon 6 (train 2023-24, validate 2025)."""
    out_dir = resolve(cfg["paths"]["metrics_dir"])
    out_path = out_dir / "hyperparameter_search.csv"
    if out_path.exists():
        df = pl.read_csv(out_path)
        best = df.sort("val_mae").row(0, named=True)
        return {"selected": best["config"], "params": next(g for g in XGB_GRID if g["name"] == best["config"]), "table": df.to_dicts()}
    log.info("Running XGBoost hyperparameter search (horizon 6) ...")
    tr = load_split(cfg, "aqi", 6, "train", stride=8)
    va = load_split(cfg, "aqi", 6, "val", stride=8)
    Xtr, ytr = _to_xy(tr, FEATURE_COLUMNS, "y_aqi_h6")
    Xva, yva = _to_xy(va, FEATURE_COLUMNS, "y_aqi_h6")
    idx_v = _systematic_subsample(len(Xva), 250000)
    rows = []
    for g in XGB_GRID:
        t0 = time.time()
        m, bi = fit_xgb(Xtr, ytr, Xva[idx_v], yva[idx_v], g, n_estimators=600)
        p = predict_xgb(m, Xva, bi)
        met = regression_metrics(yva, p)
        rows.append({"config": g["name"], "max_depth": g["max_depth"], "learning_rate": g["learning_rate"],
                     "min_child_weight": g["min_child_weight"], "subsample": g["subsample"],
                     "colsample_bytree": g["colsample_bytree"], "val_mae": met["mae"], "val_rmse": met["rmse"],
                     "best_iteration": bi, "fit_seconds": round(time.time() - t0, 1)})
        log.info("Config %s: val MAE %.2f (iter %s, %.0fs)", g["name"], met["mae"], bi, time.time() - t0)
    _append_csv(rows, out_path)
    best = sorted(rows, key=lambda r: r["val_mae"])[0]
    params = next(g for g in XGB_GRID if g["name"] == best["config"])
    return {"selected": best["config"], "params": params, "table": rows}


def run_temporal(cfg: dict | None = None, horizons: list[int] | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    horizons = horizons or cfg["features"]["horizons"]
    models_dir = resolve(cfg["paths"]["models_dir"]) / "forecasting" / "aqi" / "exp_temporal"
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    eval_dir = resolve(cfg["data"]["processed_dir"]) / "eval"
    for d in (models_dir, metrics_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)
    stations = pl.read_csv(resolve(cfg["data"]["raw_dir"]) / "stations.csv")
    alpha = float(cfg["training"]["uncertainty"]["alpha"])
    tuning = None
    for h in horizons:
        meta_path = models_dir / "metadata.json"
        if meta_path.exists() and not force:
            existing = json.loads(meta_path.read_text())
            if str(h) in existing.get("horizons", {}):
                log.info("Horizon %d already trained; skipping (use force to retrain)", h)
                continue
        if tuning is None:
            tuning = tune_xgb(cfg)
        xgb_params = tuning["params"]
        t0 = time.time()
        log.info("=== Temporal experiment: horizon %d (XGB config %s) ===", h, tuning["selected"])

        # ---- train / early-stopping matrices --------------------------------------
        tr = load_split(cfg, "aqi", h, "train", stride=int(cfg["training"]["train_origin_stride"]))
        va_es = load_split(cfg, "aqi", h, "val", stride=8)
        target_col = f"y_aqi_h{h}"
        Xtr, ytr = _to_xy(tr, FEATURE_COLUMNS, target_col)
        n_train = int(len(Xtr))
        Xes, yes = _to_xy(va_es, FEATURE_COLUMNS, target_col)
        idx_es = _systematic_subsample(len(Xes), 300000)
        log.info("Train rows %d | early-stopping rows %d | load+fit start", len(Xtr), len(idx_es))

        # XGBoost point model
        xgb_model, best_iter = fit_xgb(Xtr, ytr, Xes[idx_es], yes[idx_es], xgb_params, n_estimators=int(cfg["training"]["xgb"]["n_estimators"]))
        xgb_model.save_model(str(models_dir / f"xgb_h{h}.json"))
        log.info("XGB point trained: best_iteration=%d (%.0fs)", best_iter, time.time() - t0)

        # Quantile models (fixed rounds, bounded subsample) for CQR
        idx_q = _systematic_subsample(len(Xtr), 250000)
        q_rounds = int(min(best_iter + 1, 200))
        q_params = dict(xgb_params); q_params["learning_rate"] = 0.08
        qlo_model, q_lo_iter = fit_xgb(Xtr[idx_q], ytr[idx_q], Xes[:1], yes[:1], q_params,
                                       quantile=0.05, fixed_rounds=q_rounds)
        qhi_model, q_hi_iter = fit_xgb(Xtr[idx_q], ytr[idx_q], Xes[:1], yes[:1], q_params,
                                       quantile=0.95, fixed_rounds=q_rounds)
        qlo_model.save_model(str(models_dir / f"xgb_qlo_h{h}.json"))
        qhi_model.save_model(str(models_dir / f"xgb_qhi_h{h}.json"))
        log.info("Quantile models trained (%d rounds, %.0fs)", q_rounds, time.time() - t0)

        # Random Forest (systematic subsample)
        idx_rf = _systematic_subsample(len(Xtr), int(cfg["training"]["rf_train_rows"]))
        rf_params = cfg["training"]["rf"]
        rf = RandomForestRegressor(n_estimators=int(rf_params["n_estimators"]), max_depth=rf_params["max_depth"],
                                   min_samples_leaf=rf_params["min_samples_leaf"], max_features=rf_params["max_features"],
                                   n_jobs=2, random_state=42)
        rf.fit(Xtr[idx_rf], ytr[idx_rf])
        joblib.dump(rf, models_dir / f"rf_h{h}.joblib", compress=3)
        log.info("Random Forest trained on %d rows (%.0fs)", len(idx_rf), time.time() - t0)

        # Linear Regression pipeline (median imputation + scaling fitted on training rows only)
        lr = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ])
        idx_lr = _systematic_subsample(len(Xtr), int(cfg["training"]["lr_train_rows"]))
        lr.fit(Xtr[idx_lr], ytr[idx_lr])
        joblib.dump(lr, models_dir / f"lr_h{h}.joblib", compress=3)
        log.info("Linear Regression trained (%.0fs)", time.time() - t0)
        del Xtr, ytr, tr, va_es, Xes, yes

        # ---- validation: conformal calibration + model selection check --------------
        va = load_split(cfg, "aqi", h, "val", stride=int(cfg["training"]["val_origin_stride"]))
        Xva, yva = _to_xy(va, FEATURE_COLUMNS, target_col)
        tr_clim = load_split(cfg, "aqi", h, "train", stride=8)
        clim = Climatology(stations).fit(tr_clim, h)
        del tr_clim

        p_val = {
            "persistence": _baseline_predictions(va, h, clim)["persistence"],
            "seasonal_naive": _baseline_predictions(va, h, clim)["seasonal_naive"],
            "climatology": clim.predict(va, h),
            "linear_regression": lr.predict(Xva).astype(np.float32),
            "random_forest": rf.predict(Xva).astype(np.float32),
            "xgboost": predict_xgb(xgb_model, Xva, best_iter),
        }
        q_lo_val = predict_xgb(qlo_model, Xva, q_lo_iter)
        q_hi_val = predict_xgb(qhi_model, Xva, q_hi_iter)
        scores = np.maximum(q_lo_val - yva, yva - q_hi_val)
        Q_cqr = conformal_quantile(scores, alpha)
        abs_res = np.abs(yva - p_val["xgboost"])
        Q_split = conformal_quantile(abs_res, alpha)
        val_metrics = [dict(target="aqi", horizon=h, model=m, split="val", **regression_metrics(yva, p)) for m, p in p_val.items()]
        val_mae_map = {m: regression_metrics(yva, p) for m, p in p_val.items()}
        log.info("Val MAE h=%d: %s", h, {m: round(v["mae"], 2) for m, v in val_mae_map.items()})
        del Xva, yva, va, p_val, q_lo_val, q_hi_val

        # ---- test evaluation --------------------------------------------------------
        te = load_split(cfg, "aqi", h, "test", stride=int(cfg["training"]["test_origin_stride"]),
                        extra_cols=["aqi_age_h"])
        age_h = te["aqi_age_h"].to_numpy().astype(np.float32)
        Xte, yte = _to_xy(te, FEATURE_COLUMNS, target_col)
        base = _baseline_predictions(te, h, clim)
        p_test = {
            "persistence": base["persistence"],
            "seasonal_naive": base["seasonal_naive"],
            "climatology": base["climatology"],
            "linear_regression": lr.predict(Xte).astype(np.float32),
            "random_forest": rf.predict(Xte).astype(np.float32),
            "xgboost": predict_xgb(xgb_model, Xte, best_iter),
        }
        q_lo_te = predict_xgb(qlo_model, Xte, q_lo_iter)
        q_hi_te = predict_xgb(qhi_model, Xte, q_hi_iter)
        lo_cqr, hi_cqr = q_lo_te - Q_cqr, q_hi_te + Q_cqr
        lo_split, hi_split = p_test["xgboost"] - Q_split, p_test["xgboost"] + Q_split

        test_metrics = [dict(target="aqi", horizon=h, model=m, split="test", **regression_metrics(yte, p)) for m, p in p_test.items()]
        # interval metrics
        int_metrics = []
        for name, lo, hi in [("cqr", lo_cqr, hi_cqr), ("split_conformal", lo_split, hi_split)]:
            mm = interval_metrics(yte, lo, hi, alpha)
            int_metrics.append({"target": "aqi", "horizon": h, "method": name, **mm})

        # Diebold-Mariano comparisons on the test set
        dm_rows = []
        pairs = [("xgboost", "persistence"), ("xgboost", "linear_regression"), ("xgboost", "random_forest"),
                 ("xgboost", "climatology"), ("xgboost", "seasonal_naive"),
                 ("random_forest", "persistence"), ("linear_regression", "persistence")]
        for a, b in pairs:
            for loss in ["absolute", "squared"]:
                res = diebold_mariano(yte, p_test[a], p_test[b], loss=loss, h=h)
                dm_rows.append({"horizon": h, "model_a": a, "model_b": b, "loss": loss, **res})

        # per-station metrics for XGBoost on test
        meta = te.select(["station_id", "ts", "aqi_obs", "aqi_last_obs", "aqi_sn_h" + str(h)]).with_columns(
            pl.Series("y", yte), pl.Series("pred", p_test["xgboost"]), pl.Series("persist", p_test["persistence"])
        )
        per_station = (
            meta.select(pl.col("station_id"),
                        (pl.col("pred") - pl.col("y")).abs().alias("ae"),
                        ((pl.col("pred") - pl.col("y")) ** 2).alias("se"),
                        (pl.col("y") - pl.col("pred")).alias("err"))
            .group_by("station_id").agg(
                pl.len().alias("n"), pl.col("ae").mean().round(3).alias("mae"),
                pl.col("se").mean().sqrt().round(3).alias("rmse"),
                pl.col("err").mean().round(3).alias("bias"))
            .with_columns(pl.lit(h).alias("horizon"))
            .sort("station_id")
        )
        per_station.write_parquet(eval_dir / f"per_station_h{h}.parquet")

        # Save test predictions for horizons 6 and 24 (stride 2) for figures and error analysis
        if h in (6, 24):
            pd = te.select(["station_id", "ts", "aqi_obs", "aqi_last_obs"]).with_columns(
                pl.Series("y", yte), pl.Series("pred", p_test["xgboost"]),
                pl.Series("pred_rf", p_test["random_forest"]), pl.Series("pred_lr", p_test["linear_regression"]),
                pl.Series("persist", p_test["persistence"]),
                pl.Series("lo", lo_cqr), pl.Series("hi", hi_cqr),
            )
            pd.gather_every(2).write_parquet(eval_dir / f"test_predictions_h{h}.parquet")

        # Stratified error analysis (h = 1, 6, 24): category, rapid rise, staleness, season
        strat_rows = []
        if h in (1, 6, 24):
            persist = np.asarray(p_test["persistence"], dtype=np.float32)
            origin_lvl = np.where(np.isfinite(te["aqi_obs"].to_numpy().astype(np.float32)),
                                  te["aqi_obs"].to_numpy().astype(np.float32),
                                  te["aqi_last_obs"].to_numpy().astype(np.float32))
            cats = aqi_category_array(yte)
            rise = np.where((yte - origin_lvl) >= 50, "rapid_rise_ge50", "other")
            age_bucket = np.where(age_h <= 0, "0h", np.where(age_h <= 3, "1-3h", np.where(age_h <= 6, "4-6h", ">6h")))
            month = te["ts"].dt.month().to_numpy()
            season = np.where(np.isin(month, [12, 1, 2]), "winter",
                              np.where(np.isin(month, [3, 4, 5]), "pre_monsoon",
                                       np.where(np.isin(month, [6, 7, 8, 9]), "monsoon", "post_monsoon")))
            groupings = [
                ("target_category", cats, ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]),
                ("rapid_rise", rise, ["rapid_rise_ge50", "other"]),
                ("input_staleness", age_bucket, ["0h", "1-3h", "4-6h", ">6h"]),
                ("season", season, ["winter", "pre_monsoon", "monsoon", "post_monsoon"]),
            ]
            for gname, strata, order in groupings:
                for r in stratified_error_analysis(yte, p_test["xgboost"], persist, origin_lvl, strata, order=order):
                    r.update({"horizon": h, "group": gname})
                    strat_rows.append(r)
        log.info("Test MAE h=%d: %s", h, {m: round(regression_metrics(yte, p)["mae"], 2) for m, p in p_test.items()})
        log.info("Interval h=%d: %s", h, int_metrics)

        # ---- metadata ---------------------------------------------------------------
        if meta_path.exists():
            meta_obj = json.loads(meta_path.read_text())
        else:
            meta_obj = {"target": "aqi", "experiment": "temporal", "features": FEATURE_COLUMNS,
                        "horizons": {}, "splits": cfg["training"], "aqi_standard": cfg["aqi"]["standard"]}
        meta_obj["horizons"][str(h)] = {
            "best_iteration": best_iter,
            "xgb_params": xgb_params,
            "rf_params": cfg["training"]["rf"],
            "n_train_rows": n_train,
            "n_test_rows": int(len(yte)),
            "conformal": {"alpha": alpha, "cqr_q": Q_cqr, "best_iteration_q": q_lo_iter, "q_rounds": q_rounds},
            "split_q": Q_split,
            "val_metrics": {m: v for m, v in val_mae_map.items()},
            "train_seconds": round(time.time() - t0, 1),
            "trained_utc": datetime.utcnow().isoformat(),
        }
        _save_json(meta_path, meta_obj)

        # append metrics CSVs
        def upsert(csv_name: str, rows: list[dict], key_cols: list[str]):
            p = metrics_dir / csv_name
            new = pl.DataFrame(rows)
            if p.exists():
                old = pl.read_csv(p)
                # drop rows matching keys to avoid duplicates on re-run
                keys = new.select(key_cols).unique()
                old = old.join(keys, on=key_cols, how="anti")
                new = pl.concat([old, new], how="diagonal_relaxed")
            new.write_csv(p)

        upsert("temporal_metrics.csv", val_metrics + test_metrics, ["target", "horizon", "model", "split"])
        upsert("interval_metrics.csv", int_metrics, ["target", "horizon", "method"])
        upsert("dm_tests.csv", dm_rows, ["horizon", "model_a", "model_b", "loss"])
        if strat_rows:
            upsert("episode_analysis.csv", strat_rows, ["horizon", "group", "stratum"])
        log.info("Horizon %d complete in %.0fs", h, time.time() - t0)
    return {"status": "ok"}


# ---------------------------------------------------------------------------------
# Geographic holdouts (unseen stations / unseen cities), tested on 2026
# ---------------------------------------------------------------------------------
def _make_holdouts(cfg: dict, stations: pl.DataFrame) -> dict[str, set[str]]:
    rng = np.random.default_rng(int(cfg["project"]["random_seed"]))
    frac = float(cfg["training"]["group_holdout_fraction"])
    # unseen stations (stratified-ish: sort by station id for determinism)
    ids = sorted(stations["Station ID"].to_list())
    perm = rng.permutation(len(ids))
    n_hold = int(round(len(ids) * frac))
    hold_st = {ids[i] for i in perm[:n_hold]}
    # unseen cities: hold out cities (never split a city across sets)
    cities = sorted(stations["City"].unique().to_list())
    cperm = rng.permutation(len(cities))
    n_c = max(1, int(round(len(cities) * frac)))
    hold_cities = {cities[i] for i in cperm[:n_c]}
    hold_city_st = set(stations.filter(pl.col("City").is_in(list(hold_cities)))["Station ID"].to_list())
    return {"unseen_station": hold_st, "unseen_city": hold_city_st, "holdout_cities": hold_cities}


def run_geographic(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    stations = pl.read_csv(resolve(cfg["data"]["raw_dir"]) / "stations.csv")
    hold = _make_holdouts(cfg, stations)
    alpha = float(cfg["training"]["uncertainty"]["alpha"])
    # hyperparameters selected in temporal tuning
    tuning_file = metrics_dir / "hyperparameter_search.csv"
    if tuning_file.exists():
        best = pl.read_csv(tuning_file).sort("val_mae").row(0, named=True)
        params = next(g for g in XGB_GRID if g["name"] == best["config"])
    else:
        params = XGB_GRID[0]
    rows, int_rows, dm_rows = [], [], []
    for setting in ["unseen_station", "unseen_city"]:
        hold_ids = sorted(hold[setting])
        seen_ids = sorted(set(stations["Station ID"].to_list()) - set(hold_ids))
        models_dir = resolve(cfg["paths"]["models_dir"]) / "forecasting" / "aqi" / f"exp_{setting}"
        models_dir.mkdir(parents=True, exist_ok=True)
        meta_path = models_dir / "metadata.json"
        meta_obj = json.loads(meta_path.read_text()) if meta_path.exists() else {
            "target": "aqi", "experiment": setting, "features": FEATURE_COLUMNS, "horizons": {},
            "holdout_stations": hold_ids, "holdout_cities": sorted(hold.get("holdout_cities", [])),
            "seen_stations": len(seen_ids),
        }
        for h in cfg["features"]["horizons"]:
            if not force and str(h) in meta_obj.get("horizons", {}):
                log.info("%s horizon %d already trained; skipping", setting, h)
                continue
            t0 = time.time()
            target_col = f"y_aqi_h{h}"
            log.info("=== Geographic experiment (%s): horizon %d ===", setting, h)
            # train on seen stations/cities; validation on seen stations 2025
            tr = load_split(cfg, "aqi", h, "train", stride=8, station_ids=seen_ids)
            va = load_split(cfg, "aqi", h, "val", stride=4, station_ids=seen_ids)
            Xtr, ytr = _to_xy(tr, FEATURE_COLUMNS, target_col)
            Xva, yva = _to_xy(va, FEATURE_COLUMNS, target_col)
            idx_es = _systematic_subsample(len(Xva), 250000)
            n_train_g = int(len(Xtr))
            model, bi = fit_xgb(Xtr, ytr, Xva[idx_es], yva[idx_es], params, n_estimators=500)
            model.save_model(str(models_dir / f"xgb_h{h}.json"))
            del Xtr, ytr, tr, va, Xva, yva

            # calibration on seen-station validation (2025) for split conformal intervals
            va2 = load_split(cfg, "aqi", h, "val", stride=8, station_ids=seen_ids)
            Xc, yc = _to_xy(va2, FEATURE_COLUMNS, target_col)
            Q_split = conformal_quantile(np.abs(yc - predict_xgb(model, Xc, bi)), alpha)
            del va2, Xc, yc

            # test on 2026 rows of held-out stations only
            te = load_split(cfg, "aqi", h, "test", stride=1, station_ids=hold_ids)
            Xte, yte = _to_xy(te, FEATURE_COLUMNS, target_col)
            pred = predict_xgb(model, Xte, bi)
            clim = Climatology(stations).fit(load_split(cfg, "aqi", h, "train", stride=8, station_ids=seen_ids), h)
            base = _baseline_predictions(te, h, clim)
            preds = {"xgboost": pred, **base}
            for m, p in preds.items():
                rows.append({"setting": setting, "target": "aqi", "horizon": h, "model": m, "split": "test",
                             **regression_metrics(yte, p)})
            im = interval_metrics(yte, pred - Q_split, pred + Q_split, alpha)
            int_rows.append({"setting": setting, "horizon": h, "method": "split_conformal", **im})
            for b in ["persistence", "climatology", "seasonal_naive"]:
                dm = diebold_mariano(yte, pred, base[b], loss="absolute", h=h)
                dm_rows.append({"setting": setting, "horizon": h, "model_a": "xgboost", "model_b": b, "loss": "absolute", **dm})
            log.info("%s h=%d test MAE: %s; coverage %.3f", setting, h,
                     {m: round(regression_metrics(yte, p)["mae"], 2) for m, p in preds.items()}, im["coverage"])
            meta_obj["horizons"][str(h)] = {"best_iteration": bi, "split_q": Q_split,
                                            "n_train_rows": n_train_g, "n_test_rows": int(len(yte)),
                                            "trained_utc": datetime.utcnow().isoformat()}
            _save_json(meta_path, meta_obj)
            log.info("%s h=%d done in %.0fs", setting, h, time.time() - t0)
    for name, rws, keys in [("geographic_metrics.csv", rows, ["setting", "horizon", "model", "split"]),
                            ("geographic_interval_metrics.csv", int_rows, ["setting", "horizon", "method"]),
                            ("geographic_dm_tests.csv", dm_rows, ["setting", "horizon", "model_a", "model_b", "loss"])]:
        p = metrics_dir / name
        new = pl.DataFrame(rws)
        if p.exists():
            old = pl.read_csv(p)
            old = old.join(new.select(keys).unique(), on=keys, how="anti")
            new = pl.concat([old, new], how="diagonal_relaxed")
        new.write_csv(p)
    _save_json(metrics_dir / "holdouts.json", {"unseen_station": sorted(hold["unseen_station"]),
                                               "unseen_city": sorted(hold["unseen_city"]),
                                               "holdout_cities": sorted(hold["holdout_cities"])})
    return {"status": "ok"}


# ---------------------------------------------------------------------------------
# Feature-group ablation (horizons 6 and 24)
# ---------------------------------------------------------------------------------
ABLATION_VARIANTS = {
    "full": FEATURE_COLUMNS,
    "minus_weather": [c for c in FEATURE_COLUMNS if c not in FEATURE_GROUPS["weather"]],
    "minus_pollutants": [c for c in FEATURE_COLUMNS if c not in FEATURE_GROUPS["pollutants"]],
    "minus_static": [c for c in FEATURE_COLUMNS if c not in FEATURE_GROUPS["static"]],
    "lags_calendar_static": [c for c in FEATURE_COLUMNS
                             if c in FEATURE_GROUPS["calendar"] + FEATURE_GROUPS["static"]
                             or (c.startswith("aqi_lag_") or c == "aqi_age_h")],
    "aqi_only": [c for c in FEATURE_COLUMNS if c in FEATURE_GROUPS["aqi"] + FEATURE_GROUPS["calendar"] + FEATURE_GROUPS["static"]],
}


def run_ablation(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    out_csv = metrics_dir / "ablation_metrics.csv"
    if out_csv.exists() and not force:
        log.info("Ablation already complete; skipping")
        return {"status": "skipped"}
    rows = []
    for h in [6, 24]:
        tr = load_split(cfg, "aqi", h, "train", stride=int(cfg["training"]["ablation_train_stride"]))
        va = load_split(cfg, "aqi", h, "val", stride=8)
        te = load_split(cfg, "aqi", h, "test", stride=2)
        target_col = f"y_aqi_h{h}"
        for name, cols in ABLATION_VARIANTS.items():
            t0 = time.time()
            Xtr, ytr = _to_xy(tr, cols, target_col)
            Xva, yva = _to_xy(va, cols, target_col)
            Xte, yte = _to_xy(te, cols, target_col)
            idx_es = _systematic_subsample(len(Xva), 200000)
            m, bi = fit_xgb(Xtr, ytr, Xva[idx_es], yva[idx_es], XGB_GRID[0], n_estimators=250)
            r_va = regression_metrics(yva, predict_xgb(m, Xva, bi))
            r_te = regression_metrics(yte, predict_xgb(m, Xte, bi))
            rows.append({"variant": name, "n_features": len(cols), "horizon": h,
                         "val_mae": r_va["mae"], "val_rmse": r_va["rmse"], "test_mae": r_te["mae"],
                         "test_rmse": r_te["rmse"], "test_r2": r_te["r2"], "best_iteration": bi,
                         "fit_seconds": round(time.time() - t0, 1)})
            log.info("Ablation %s h=%d: val MAE %.2f test MAE %.2f (%.0fs)", name, h, r_va["mae"], r_te["mae"], time.time() - t0)
    _append_csv(rows, out_csv)
    return {"status": "ok"}


# ---------------------------------------------------------------------------------
# PM2.5 concentration forecasting (XGBoost + split conformal)
# ---------------------------------------------------------------------------------
def run_pm25(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    models_dir = resolve(cfg["paths"]["models_dir"]) / "forecasting" / "pm25" / "exp_temporal"
    models_dir.mkdir(parents=True, exist_ok=True)
    meta_path = models_dir / "metadata.json"
    meta_obj = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "target": "pm25", "experiment": "temporal", "features": FEATURE_COLUMNS, "horizons": {},
        "unit": "ug/m3", "note": "PM2.5 concentration forecasting uses XGBoost with split-conformal symmetric intervals."
    }
    alpha = float(cfg["training"]["uncertainty"]["alpha"])
    tuning_file = metrics_dir / "hyperparameter_search.csv"
    params = XGB_GRID[0]
    if tuning_file.exists():
        best = pl.read_csv(tuning_file).sort("val_mae").row(0, named=True)
        params = next(g for g in XGB_GRID if g["name"] == best["config"])
    rows, int_rows = [], []
    for h in cfg["features"]["horizons"]:
        if not force and str(h) in meta_obj.get("horizons", {}):
            log.info("PM2.5 horizon %d already trained; skipping", h)
            continue
        t0 = time.time()
        target_col = f"y_pm25_h{h}"
        log.info("=== PM2.5 experiment: horizon %d ===", h)
        tr = load_split(cfg, "pm25", h, "train", stride=8)
        va = load_split(cfg, "pm25", h, "val", stride=4)
        Xtr, ytr = _to_xy(tr, FEATURE_COLUMNS, target_col)
        Xva, yva = _to_xy(va, FEATURE_COLUMNS, target_col)
        idx_es = _systematic_subsample(len(Xva), 250000)
        model, bi = fit_xgb(Xtr, ytr, Xva[idx_es], yva[idx_es], params, n_estimators=450)
        model.save_model(str(models_dir / f"xgb_h{h}.json"))
        pred_va = predict_xgb(model, Xva, bi)
        Q_split = conformal_quantile(np.abs(yva - pred_va), alpha)
        del Xtr, ytr, tr, va, Xva, yva
        te = load_split(cfg, "pm25", h, "test", stride=2)
        Xte, yte = _to_xy(te, FEATURE_COLUMNS, target_col)
        pred = predict_xgb(model, Xte, bi)
        base = te["pm25_obs"].to_numpy().astype(np.float32)
        base = np.where(np.isfinite(base), base, np.nan)
        rows.append({"target": "pm25", "horizon": h, "model": "xgboost", "split": "test", **regression_metrics(yte, pred)})
        rows.append({"target": "pm25", "horizon": h, "model": "persistence", "split": "test", **regression_metrics(yte, base)})
        im = interval_metrics(yte, pred - Q_split, pred + Q_split, alpha)
        int_rows.append({"target": "pm25", "horizon": h, "method": "split_conformal", **im})
        log.info("PM2.5 h=%d test MAE %.2f (persistence %.2f), coverage %.3f (%.0fs)", h,
                 rows[-2]["mae"], rows[-1]["mae"], im["coverage"], time.time() - t0)
        meta_obj["horizons"][str(h)] = {"best_iteration": bi, "split_q": Q_split,
                                        "trained_utc": datetime.utcnow().isoformat(), "unit": "ug/m3"}
        _save_json(meta_path, meta_obj)
    for name, rws, keys in [("pm25_metrics.csv", rows, ["target", "horizon", "model", "split"]),
                            ("pm25_interval_metrics.csv", int_rows, ["target", "horizon", "method"])]:
        p = metrics_dir / name
        new = pl.DataFrame(rws)
        if p.exists():
            old = pl.read_csv(p)
            old = old.join(new.select(keys).unique(), on=keys, how="anti")
            new = pl.concat([old, new], how="diagonal_relaxed")
        new.write_csv(p)
    return {"status": "ok"}


# ---------------------------------------------------------------------------------
# Missing-data robustness: mask origin AQI history and re-score
# ---------------------------------------------------------------------------------
def run_robustness(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    out_csv = metrics_dir / "robustness_metrics.csv"
    if out_csv.exists() and not force:
        log.info("Robustness experiment already complete; skipping")
        return {"status": "skipped"}
    import xgboost as xgb
    stations = pl.read_csv(resolve(cfg["data"]["raw_dir"]) / "stations.csv")
    ids = sorted(stations["Station ID"].to_list())
    n_sub = int(cfg["training"]["missingness_stations"])
    step = max(1, len(ids) // n_sub)
    subset = ids[::step][:n_sub]
    panel = pl.scan_parquet(resolve(cfg["data"]["interim_dir"]) / "hourly_panel.parquet")
    models_dir = resolve(cfg["paths"]["models_dir"]) / "forecasting" / "aqi" / "exp_temporal"
    meta = json.loads((models_dir / "metadata.json").read_text())
    horizons = [6, 24]
    models = {}
    for h in horizons:
        m = xgb.XGBRegressor(); m.load_model(str(models_dir / f"xgb_h{h}.json"))
        models[h] = (m, meta["horizons"][str(h)]["best_iteration"])
    rng = np.random.default_rng(42)
    test_start = _dt(cfg["training"]["test_start"])
    warm_start = test_start - timedelta(hours=96)
    rows = []
    for rate in cfg["training"]["missingness_rates"]:
        t0 = time.time()
        acc = {h: {"y": [], "pred": [], "persist": []} for h in horizons}
        for sid in subset:
            df = panel.filter((pl.col("station_id") == sid) & (pl.col("ts") >= warm_start)).collect()
            if df.height == 0:
                continue
            aqi_true = df["aqi"].to_numpy().copy()
            aqi_masked = aqi_true.copy()
            if rate > 0:
                mask = rng.random(len(aqi_masked)) < rate
                aqi_masked[mask] = np.nan
            df_masked = df.with_columns(pl.Series("aqi", aqi_masked.astype(np.float32)))
            f = build_station_features(df_masked, cfg, aqi_for_targets=pl.Series(aqi_true.astype(np.float32)))
            f = f.filter(pl.col("ts") >= test_start)
            for h in horizons:
                col = f"y_aqi_h{h}"
                test_rows = f.filter(pl.col(col).is_not_null())
                if test_rows.height == 0:
                    continue
                X = test_rows.select(FEATURE_COLUMNS).to_numpy().astype(np.float32)
                m, bi = models[h]
                pred = m.predict(X, iteration_range=(0, bi + 1))
                y = test_rows[col].to_numpy().astype(np.float32)
                ps = test_rows["aqi_last_obs"].to_numpy().astype(np.float32)
                acc[h]["y"].append(y); acc[h]["pred"].append(pred); acc[h]["persist"].append(ps)
        for h in horizons:
            y = np.concatenate(acc[h]["y"]); pred = np.concatenate(acc[h]["pred"]); ps = np.concatenate(acc[h]["persist"])
            mm = regression_metrics(y, pred)
            mp = regression_metrics(y, ps)
            rows.append({"masking_rate": rate, "horizon": h, "n": mm["n"], "n_stations": len(subset),
                         "mae_xgb": mm["mae"], "rmse_xgb": mm["rmse"], "r2_xgb": mm["r2"],
                         "mae_persistence": mp["mae"], "rmse_persistence": mp["rmse"]})
            log.info("Robustness rate=%.2f h=%d: XGB MAE %.2f | persistence MAE %.2f (%.0fs)",
                     rate, h, mm["mae"], mp["mae"], time.time() - t0)
    _append_csv(rows, out_csv)
    return {"status": "ok"}


def write_training_summary(cfg: dict, tuning: dict) -> None:
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    summary = {
        "generated_utc": datetime.utcnow().isoformat(),
        "xgb_selected_config": tuning.get("selected") if isinstance(tuning, dict) else None,
        "xgb_selected_params": tuning.get("params") if isinstance(tuning, dict) else None,
        "splits": cfg["training"],
        "horizons": cfg["features"]["horizons"],
        "targets": cfg["features"]["targets"],
        "features": FEATURE_COLUMNS,
        "feature_groups": FEATURE_GROUPS,
    }
    _save_json(metrics_dir / "training_summary.json", summary)


def run_all_training(cfg: dict | None = None, stages: list[str] | None = None, force: bool = False) -> None:
    cfg = cfg or load_config()
    stages = stages or ["temporal", "geographic", "ablation", "pm25", "robustness"]
    if "temporal" in stages:
        run_temporal(cfg, force=force)
    tuning = {}
    tf = resolve(cfg["paths"]["metrics_dir"]) / "hyperparameter_search.csv"
    if tf.exists():
        best = pl.read_csv(tf).sort("val_mae").row(0, named=True)
        tuning = {"selected": best["config"], "params": next(g for g in XGB_GRID if g["name"] == best["config"])}
    write_training_summary(cfg, tuning)
    if "geographic" in stages:
        run_geographic(cfg, force=force)
    if "ablation" in stages:
        run_ablation(cfg, force=force)
    if "pm25" in stages:
        run_pm25(cfg, force=force)
    if "robustness" in stages:
        run_robustness(cfg, force=force)


if __name__ == "__main__":
    run_all_training()
