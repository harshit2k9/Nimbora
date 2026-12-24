"""Evaluation metrics, prediction-interval scores and Diebold-Mariano tests."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE, RMSE, R2 and MAPE (only when mathematically safe) on finite pairs."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "mape": None}
    yt, yp = y_true[m], y_pred[m]
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else None
    # MAPE is reported only when every true value is strictly positive (AQI >= 1)
    if np.all(yt > 1):
        mape = float(np.mean(np.abs(err) / yt) * 100.0)
    else:
        mape = None
    return {"n": n, "mae": round(mae, 4), "rmse": round(rmse, 4),
            "r2": None if r2 is None else round(r2, 4),
            "mape": None if mape is None else round(mape, 4)}


def interval_metrics(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10) -> dict:
    """Empirical coverage (PICP), mean width (MPIW) and Winkler score."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "coverage": None, "mean_width": None, "winkler": None}
    y, lo, hi = y[m], lo[m], hi[m]
    covered = (y >= lo) & (y <= hi)
    width = hi - lo
    winkler = width + (2.0 / alpha) * np.maximum(lo - y, 0) + (2.0 / alpha) * np.maximum(y - hi, 0)
    return {"n": n, "coverage": round(float(covered.mean()), 4),
            "mean_width": round(float(width.mean()), 3),
            "winkler": round(float(winkler.mean()), 3)}


def diebold_mariano(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                    loss: str = "absolute", h: int = 1) -> dict:
    """Diebold-Mariano test (HLN small-sample correction, Newey-West variance).

    Positive statistic means model A has larger loss than model B (B is better).
    """
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(pred_a, dtype=np.float64)
    b = np.asarray(pred_b, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y, a, b = y[m], a[m], b[m]
    n = len(y)
    if n < 10:
        return {"n": n, "dm_stat": None, "p_value": None}
    ea, eb = a - y, b - y
    if loss == "squared":
        d = ea ** 2 - eb ** 2
    else:
        d = np.abs(ea) - np.abs(eb)
    mean_d = float(d.mean())
    # Newey-West long-run variance with lag h-1
    dc = d - mean_d
    gamma0 = float(np.dot(dc, dc) / n)
    var = gamma0
    for lag in range(1, h):
        g = float(np.dot(dc[lag:], dc[:-lag]) / n)
        var += 2.0 * (1.0 - lag / h) * g
    var = max(var, 1e-12)
    dm = mean_d / math.sqrt(var / n)
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat = dm * hln
    p = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))
    return {"n": int(n), "dm_stat": round(float(dm_stat), 3), "p_value": float(p)}


def error_band_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Upper 1-alpha quantile of validation absolute errors with the (n+1) correction."""
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return float("nan")
    k = int(math.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(s)[k - 1])


def stratified_error_analysis(y_true: np.ndarray, y_pred: np.ndarray, y_base: np.ndarray,
                              origin_aqi: np.ndarray, strata: np.ndarray,
                              order: list[str] | None = None) -> list[dict]:
    """Error by stratum for a model and a baseline (persistence)."""
    y = np.asarray(y_true, dtype=np.float64)
    rows = []
    keys = order or sorted(set(strata.tolist()))
    for key in keys:
        m = (strata == key) & np.isfinite(y) & np.isfinite(y_pred)
        n = int(m.sum())
        if n == 0:
            continue
        e_m = np.abs(y_pred[m] - y[m])
        e_b = np.abs(y_base[m] - y[m]) if np.isfinite(y_base[m]).all() else np.full(n, np.nan)
        rows.append({
            "stratum": key, "n": n,
            "mae_model": round(float(e_m.mean()), 3),
            "rmse_model": round(float(np.sqrt(np.mean((y_pred[m] - y[m]) ** 2))), 3),
            "mae_persistence": round(float(np.nanmean(e_b)), 3) if np.isfinite(e_b).any() else None,
            "bias": round(float(np.mean(y_pred[m] - y[m])), 3),
        })
    return rows
