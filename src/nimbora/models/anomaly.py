"""Pollution Spike Intelligence: anomaly scoring and episode analysis.

Gaussian (normal-distribution) anomaly detection on causal pollution features
(the anomaly-detection algorithm from Coursera's Machine Learning Specialization):
* continuous features are normalised per station with the 2023-2024 median and IQR,
* a multivariate Gaussian mean and covariance are fitted on 2023-2024 only,
* the anomaly score is the negative log-likelihood under that Gaussian,
* score thresholds are calibrated on 2025 held-out scores,
* sustained pollution episodes (>= 6 consecutive hours at AQI >= 201, CPCB 'Poor' or worse),
* evaluation against a rule-based heuristic reference (not ground truth).
"""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
import polars as pl

from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.anomaly")

ANOMALY_FEATURES = [
    "aqi_val", "aqi_diff_1", "aqi_diff_3", "aqi_roll_mean_24", "aqi_roll_std_24",
    "pm25_pm10_ratio", "hour_sin", "hour_cos", "month_sin", "month_cos", "aqi_gap_h",
]


class GaussianAnomalyDetector:
    """Multivariate Gaussian anomaly detector (density-estimation method).

    Fits a mean vector and covariance matrix by maximum likelihood, then scores
    each row by its negative log-likelihood: higher score = less likely = more
    unusual. A small ridge term keeps the covariance invertible.
    """

    def __init__(self, regularization: float = 0.05):
        self.regularization = float(regularization)

    def fit(self, X: np.ndarray) -> "GaussianAnomalyDetector":
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        self.mean_ = np.nanmean(X, axis=0)
        X = np.where(np.isfinite(X), X, self.mean_)
        cov = np.cov(X, rowvar=False)
        cov = np.atleast_2d(cov) + self.regularization * np.eye(X.shape[1])
        self.cov_ = cov
        self.inv_cov_ = np.linalg.pinv(cov)
        sign, logdet = np.linalg.slogdet(cov)
        self.logdet_ = float(logdet if sign > 0 else 0.0)
        self.n_features_ = X.shape[1]
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Negative log-likelihood for each row (higher = more anomalous)."""
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, self.mean_)
        diff = X - self.mean_
        maha = np.einsum("ij,jk,ik->i", diff, self.inv_cov_, diff)
        const = self.n_features_ * np.log(2.0 * np.pi)
        return 0.5 * (maha + self.logdet_ + const)


def anomaly_features_station(df: pl.DataFrame, cfg: dict | None = None) -> pl.DataFrame:
    """Causal anomaly features for one station's sorted hourly panel."""
    df = df.sort("ts")
    num_cols = [c for c in df.columns if df.schema[c].is_float()]
    if num_cols:
        df = df.with_columns([pl.col(c).fill_nan(None) for c in num_cols])
    aqi_v = pl.col("aqi").cast(pl.Float64).forward_fill(limit=3)
    idx = pl.int_range(0, pl.len(), dtype=pl.Int32)
    pm25 = pl.col("pm25").cast(pl.Float64).forward_fill(limit=3)
    pm10 = pl.col("pm10").cast(pl.Float64).forward_fill(limit=3)
    hour = pl.col("ts").dt.hour().cast(pl.Float64)
    month = pl.col("ts").dt.month().cast(pl.Float64)
    out = df.select(
        pl.col("station_id"), pl.col("ts"), pl.col("aqi").alias("_aqi_raw"),
        aqi_v.alias("aqi_val"),
        (aqi_v - aqi_v.shift(1)).alias("aqi_diff_1"),
        (aqi_v - aqi_v.shift(3)).alias("aqi_diff_3"),
        aqi_v.rolling_mean(window_size=24, min_samples=12).alias("aqi_roll_mean_24"),
        aqi_v.rolling_std(window_size=24, min_samples=12).alias("aqi_roll_std_24"),
        pl.when(pm10 > 0).then(pm25 / pm10).otherwise(None).clip(0, 3).alias("pm25_pm10_ratio"),
        (2 * np.pi * hour / 24).sin().alias("hour_sin"),
        (2 * np.pi * hour / 24).cos().alias("hour_cos"),
        (2 * np.pi * (month - 1) / 12).sin().alias("month_sin"),
        (2 * np.pi * (month - 1) / 12).cos().alias("month_cos"),
    ).with_columns(
        pl.when(pl.col("aqi_val").is_null()).then(None)
        .otherwise(pl.min_horizontal(idx - pl.when(pl.col("_aqi_raw").is_not_null()).then(idx).otherwise(None).forward_fill(), pl.lit(24)))
        .cast(pl.Float64).alias("aqi_gap_h")
    ).drop("_aqi_raw")
    return out


def run_anomaly(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    acfg = cfg["anomaly"]
    models_dir = resolve(cfg["paths"]["models_dir"]) / "anomaly"
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    out_dir = resolve(cfg["data"]["processed_dir"])
    for d in (models_dir, metrics_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)
    meta_path = models_dir / "metadata.json"
    scores_path = out_dir / "anomaly_scores.parquet"
    episodes_path = out_dir / "pollution_episodes.parquet"
    if meta_path.exists() and scores_path.exists() and episodes_path.exists() and not force:
        log.info("Anomaly outputs exist; skipping")
        return {"status": "skipped"}
    panel_path = resolve(cfg["data"]["interim_dir"]) / "hourly_panel.parquet"
    stations = pl.read_csv(resolve(cfg["data"]["raw_dir"]) / "stations.csv")
    ids = stations["Station ID"].to_list()
    train_start = datetime.fromisoformat(acfg["train_start"])
    train_end = datetime.fromisoformat(acfg["train_end"])
    rng = np.random.default_rng(42)
    reg = float(acfg.get("covariance_regularization", 0.05))

    # ---- pass 1: build anomaly features for training period only ---------------
    log.info("Building anomaly feature sample for training ...")
    val_start = datetime.fromisoformat(cfg["training"]["val_start"])
    val_end = datetime.fromisoformat(cfg["training"]["val_end"])
    cont_feats = [c for c in ANOMALY_FEATURES if c not in ("hour_sin", "hour_cos", "month_sin", "month_cos")]

    # Per-station robust normalization from the 2023-2024 baseline so that an anomaly means
    # "unusual for this station", not "high relative to the national median". Calendar features stay raw.
    # 2025 rows are normalized with the same statistics and kept only for threshold calibration.
    station_stats: dict[str, dict[str, list[float]]] = {}
    st_p995: dict[str, float] = {}
    train_parts = []
    calib_arrays = []
    for sid in ids:
        df = pl.scan_parquet(panel_path).filter((pl.col("station_id") == sid) &
                                                (pl.col("ts") >= datetime(2022, 12, 29)) &
                                                (pl.col("ts") <= val_end)).collect()
        if df.height == 0:
            continue
        f_all = anomaly_features_station(df, cfg).filter(pl.col("aqi_val").is_not_null())
        f_tr = f_all.filter((pl.col("ts") >= train_start) & (pl.col("ts") <= train_end))
        sdict: dict[str, list[float]] = {}
        exprs = []
        for c in cont_feats:
            v = f_tr[c].drop_nulls().to_numpy()
            if len(v):
                med = float(np.median(v))
                q25, q75 = np.percentile(v, [25, 75])
                iqr = float(q75 - q25)
                std = float(np.std(v))
                scale = iqr if iqr > 1e-6 else (std if std > 1e-6 else 1.0)
            else:
                med, scale = 0.0, 1.0
            sdict[c] = [med, scale]
            exprs.append(((pl.col(c).cast(pl.Float64) - med) / scale).alias(c))
        station_stats[sid] = sdict
        raw_tr_v = f_tr["aqi_val"].drop_nulls().to_numpy()
        st_p995[sid] = float(np.quantile(raw_tr_v, 0.995)) if len(raw_tr_v) else 120.0
        f_norm = f_all.with_columns(exprs)
        train_parts.append(f_norm.filter((pl.col("ts") >= train_start) & (pl.col("ts") <= train_end)))
        f_va = f_norm.filter((pl.col("ts") >= val_start) & (pl.col("ts") <= val_end))
        if f_va.height:
            calib_arrays.append(f_va.select(ANOMALY_FEATURES).to_numpy().astype(np.float32))
    train_all = pl.concat(train_parts).drop_nulls(subset=ANOMALY_FEATURES)
    if train_all.height > int(acfg["max_samples"]):
        idx = rng.choice(train_all.height, size=int(acfg["max_samples"]), replace=False)
        train_sample = train_all[np.sort(idx)]
    else:
        train_sample = train_all
    Xtr = train_sample.select(ANOMALY_FEATURES).to_numpy().astype(np.float32)
    gauss = GaussianAnomalyDetector(regularization=reg).fit(Xtr)

    # Thresholds are calibrated on 2025 held-out scores (different period from the 2023-2024 fit).
    Xc = np.concatenate(calib_arrays, axis=0) if calib_arrays else Xtr
    calib_scores = np.empty(len(Xc), dtype=np.float32)
    for i in range(0, len(Xc), 500000):
        calib_scores[i:i + 500000] = gauss.score_samples(Xc[i:i + 500000])
    thr_flag = float(np.quantile(calib_scores, 1 - float(acfg["contamination"])))
    thr_mod = float(np.quantile(calib_scores, float(acfg["severity_moderate_percentile"]) / 100.0))
    thr_high = float(np.quantile(calib_scores, float(acfg["severity_high_percentile"]) / 100.0))
    log.info("Gaussian anomaly detector fitted on %d rows; thresholds from 2025 scores (%d rows): flag=%.4f moderate=%.4f high=%.4f",
             len(Xtr), len(Xc), thr_flag, thr_mod, thr_high)

    # ---- pass 2: score every station/hour -----------------------------------------
    log.info("Scoring all stations ...")
    parts = []
    for sid in ids:
        df = pl.scan_parquet(panel_path).filter(pl.col("station_id") == sid).collect()
        if df.height == 0:
            continue
        f = anomaly_features_station(df, cfg)
        sdict = station_stats.get(sid, {})
        norm_exprs = [((pl.col(c).cast(pl.Float64) - sdict[c][0]) / sdict[c][1]).alias(c) for c in cont_feats if c in sdict]
        g = f.with_columns(norm_exprs) if norm_exprs else f
        X = g.select(ANOMALY_FEATURES).to_numpy().astype(np.float32)
        valid = np.isfinite(f["aqi_val"].to_numpy())
        score = np.full(len(X), np.nan, dtype=np.float32)
        if valid.any():
            score[valid] = gauss.score_samples(X[valid]).astype(np.float32)
        out = f.select(["station_id", "ts"]).with_columns(
            pl.Series("aqi", df["aqi"].to_numpy().astype(np.float32)),
            pl.Series("aqi_filled", f["aqi_val"].to_numpy().astype(np.float32)),
            pl.Series("aqi_diff_3", f["aqi_diff_3"].to_numpy().astype(np.float32)),
            pl.Series("score", score),
        ).with_columns(
            pl.col("score").fill_nan(None).alias("_sc"),
        ).with_columns(
            (pl.col("_sc") >= thr_flag).fill_null(False).alias("flag"),
            pl.when(pl.col("_sc") >= thr_high).then(pl.lit("high"))
            .when(pl.col("_sc") >= thr_mod).then(pl.lit("moderate"))
            .when(pl.col("_sc") >= thr_flag).then(pl.lit("low"))
            .otherwise(pl.lit("normal")).alias("severity"),
        ).drop("_sc")
        pf = out_dir / f"_anom_{sid}.parquet"
        out.write_parquet(pf)
        parts.append(pl.scan_parquet(pf))
    lf = pl.concat(parts)
    lf.sink_parquet(str(scores_path))
    for pf in out_dir.glob("_anom_*.parquet"):
        pf.unlink()
    log.info("Anomaly scores written -> %s", scores_path)

    # ---- sustained pollution episodes (AQI >= threshold for >= min hours) --------
    thr_ep = float(acfg["episode_aqi_threshold"])
    min_h = int(acfg["episode_min_hours"])
    ep_rows = []
    for sid in ids:
        df = pl.scan_parquet(panel_path).filter(pl.col("station_id") == sid).select("ts", "aqi").collect().sort("ts")
        if df.height == 0:
            continue
        aqi = df["aqi"].to_numpy().astype(np.float32)
        ts = df["ts"].to_list()
        high = np.isfinite(aqi) & (aqi >= thr_ep)
        i = 0
        n = len(aqi)
        while i < n:
            if high[i]:
                j = i
                while j + 1 < n and high[j + 1]:
                    j += 1
                length = j - i + 1
                if length >= min_h:
                    vals = aqi[i:j + 1]
                    ep_rows.append({"station_id": sid, "start": ts[i], "end": ts[j], "duration_h": int(length),
                                    "peak_aqi": float(np.nanmax(vals)), "mean_aqi": float(np.nanmean(vals))})
                i = j + 1
            else:
                i += 1
    episodes = pl.DataFrame(ep_rows) if ep_rows else pl.DataFrame(schema={
        "station_id": pl.Utf8, "start": pl.Datetime("us"), "end": pl.Datetime("us"),
        "duration_h": pl.Int64, "peak_aqi": pl.Float32, "mean_aqi": pl.Float32})
    if episodes.height:
        episodes = episodes.join(stations.select(pl.col("Station ID").alias("station_id"), "Station Name", "State", "City",
                                                 "latitude", "longitude"), on="station_id", how="left")
        episodes = episodes.sort(["start", "station_id"])
    episodes.write_parquet(episodes_path)
    log.info("Sustained episodes found: %d", episodes.height)

    # ---- evaluation vs heuristic reference on the 2026 test period ----------------
    test_start = datetime.fromisoformat(cfg["training"]["test_start"])
    test_end = datetime.fromisoformat(cfg["training"]["test_end"])
    tp = fp = fn = 0
    n_eval = 0
    for sid in ids:
        df = pl.scan_parquet(scores_path).filter((pl.col("station_id") == sid) &
                                                 (pl.col("ts") >= test_start) & (pl.col("ts") <= test_end)).collect()
        if df.height == 0:
            continue
        aqi = df["aqi_filled"].to_numpy()
        d3 = df["aqi_diff_3"].to_numpy()
        flag = df["flag"].to_numpy()
        p995 = st_p995.get(sid, np.inf)
        reference = (np.isfinite(aqi)) & (((np.isfinite(d3)) & (d3 >= 60) & (aqi >= 150)) | (aqi >= p995))
        valid = np.isfinite(df["score"].to_numpy())
        reference = reference & valid
        flag_v = flag & valid
        tp += int((flag_v & reference).sum()); fp += int((flag_v & ~reference).sum()); fn += int((~flag_v & reference).sum())
        n_eval += int(valid.sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # anomaly counts by station / year for reporting
    by_station = (
        pl.scan_parquet(scores_path).filter(pl.col("flag"))
        .with_columns(pl.col("ts").dt.year().alias("year"))
        .group_by("station_id", "year").agg(pl.len().alias("n_flagged"), pl.col("score").max().round(4).alias("max_score"))
    )
    by_station.sink_parquet(str(metrics_dir / "anomaly_counts_by_station.parquet"))

    summary = {
        "model": "Gaussian anomaly detection",
        "algorithm": "Multivariate Gaussian (normal) density estimation on 11 causal features; score = negative log-likelihood",
        "course_reference": "Coursera Machine Learning Specialization, Course 3 (Unsupervised Learning) - Anomaly Detection",
        "features": ANOMALY_FEATURES,
        "contamination": float(acfg["contamination"]),
        "covariance_regularization": reg,
        "train_period": [acfg["train_start"], acfg["train_end"]],
        "n_train_samples": int(len(Xtr)),
        "thresholds": {"flag": thr_flag, "moderate": thr_mod, "high": thr_high},
        "threshold_calibration": "2025 held-out scores from the Gaussian fitted on 2023-2024 (98th / 98th / 99.5th percentiles); continuous features are normalized per station using 2023-2024 median and IQR",
        "seasonality_and_causality": "Features use only observations at or before each timestamp (forward-fill limit 3h). Continuous features are normalized per station with median and IQR (or standard deviation when IQR is zero) from the 2023-2024 baseline, so a high score means unusual for that station.",
        "episode_rule": {"aqi_threshold": thr_ep, "min_hours": min_h,
                         "n_episodes": int(episodes.height)},
        "heuristic_reference_eval_2026": {
            "note": "Rule-based heuristic reference, not ground-truth incident labels.",
            "rule": "AQI change over 3h >= 60 with AQI >= 150, or AQI >= station training-period 99.5th percentile",
            "evaluated_rows": int(n_eval), "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        },
    }
    (metrics_dir / "anomaly_eval.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    old_joblib = models_dir / "isolation_forest.joblib"
    if old_joblib.exists():
        old_joblib.unlink()
    joblib.dump({"model": gauss, "station_stats": station_stats, "cont_features": cont_feats,
                 "features": ANOMALY_FEATURES},
                models_dir / "gaussian_anomaly.joblib", compress=3)
    (models_dir / "metadata.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("Anomaly evaluation (heuristic): precision %.3f recall %.3f F1 %.3f", precision, recall, f1)
    return summary


if __name__ == "__main__":
    run_anomaly()
