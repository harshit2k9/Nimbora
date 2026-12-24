"""Global and local explainability (SHAP) for the Nimbora forecasting models."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import shap
import xgboost as xgb

from nimbora.features.build_features import FEATURE_COLUMNS, HUMAN_READABLE
from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.explain")


def run_explain(cfg: dict | None = None, horizons: list[int] | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    horizons = horizons or [6, 24]
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    figures_dir = resolve(cfg["paths"]["figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir = resolve(cfg["paths"]["models_dir"]) / "forecasting" / "aqi" / "exp_temporal"
    meta = json.loads((models_dir / "metadata.json").read_text())
    stations = pl.read_csv(resolve(cfg["data"]["raw_dir"]) / "stations.csv")
    rng = np.random.default_rng(42)
    test_start = datetime.fromisoformat(cfg["training"]["test_start"])
    test_end = datetime.fromisoformat(cfg["training"]["test_end"])
    prefix = metrics_dir / "shap_global"
    summary = {}
    for h in horizons:
        out_csv = metrics_dir / f"shap_global_h{h}.csv"
        if out_csv.exists() and not force:
            log.info("SHAP horizon %d exists; skipping", h)
            continue
        target_col = f"y_aqi_h{h}"
        lf = (pl.scan_parquet(resolve(cfg["data"]["processed_dir"]) / "features.parquet")
              .filter((pl.col("ts") >= test_start) & (pl.col("ts") <= test_end))
              .filter(pl.col(target_col).is_not_null()))
        n_rows = lf.select(pl.len()).collect().item()
        k = min(12000, n_rows)
        idx = np.sort(rng.choice(n_rows, size=k, replace=False))
        cols = ["station_id", "ts", target_col] + FEATURE_COLUMNS
        df = lf.select(cols).collect()
        sample = df[np.sort(idx)]
        X = sample.select(FEATURE_COLUMNS).to_numpy().astype(np.float32)
        model = xgb.XGBRegressor(); model.load_model(str(models_dir / f"xgb_h{h}.json"))
        best_iter = meta["horizons"][str(h)]["best_iteration"]
        explainer = shap.TreeExplainer(model)
        # shap on a model trained with iteration_range is equivalent to using all trees;
        # keep the full-tree explainer (sum of SHAP equals the full booster output)
        sv = explainer.shap_values(X)
        sv = np.asarray(sv, dtype=np.float32)
        mean_abs = np.abs(sv).mean(axis=0)
        imp = sorted([{"feature": f, "label": HUMAN_READABLE.get(f, f), "mean_abs_shap": round(float(v), 4)}
                      for f, v in zip(FEATURE_COLUMNS, mean_abs)], key=lambda r: -r["mean_abs_shap"])
        pl.DataFrame(imp).write_csv(out_csv)
        np.save(metrics_dir / f"shap_sample_values_h{h}.npy", sv)  # sample attributions (bounded size)
        summary[str(h)] = {"n_sample": k, "top10": imp[:10]}
        log.info("SHAP h=%d top features: %s", h, [r["feature"] for r in imp[:6]])

        # global beeswarm-like bar figure
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            top = imp[:15][::-1]
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.barh([t["label"] for t in top], [t["mean_abs_shap"] for t in top], color="#2a6f97")
            ax.set_xlabel("Mean |SHAP value| (AQI points)")
            ax.set_title(f"Global feature importance, horizon {h} h (2026 test sample)")
            plt.tight_layout()
            plt.savefig(figures_dir / f"shap_global_h{h}.png", dpi=150)
            plt.close(fig)
        except Exception as exc:  # noqa: BLE001
            log.warning("Figure generation failed: %s", exc)

        # local example: highest-AQI observed test row in Delhi (fallback: worst row overall)
        delhi_ids = stations.filter(pl.col("City") == "Delhi")["Station ID"].to_list()
        ex_df = df.filter(pl.col("station_id").is_in(delhi_ids)).sort(target_col, descending=True).head(1)
        if ex_df.height == 0:
            ex_df = df.sort(target_col, descending=True).head(1)
        row = ex_df.row(0, named=True)
        x_row = np.array([[float(row[c]) if row[c] is not None else np.nan for c in FEATURE_COLUMNS]], dtype=np.float32)
        sv_row = explainer.shap_values(x_row).reshape(-1)
        base = float(np.ravel(explainer.expected_value)[0])
        contrib = sorted([{"feature": f, "label": HUMAN_READABLE.get(f, f),
                           "value": None if row[f] is None or (isinstance(row[f], float) and not np.isfinite(row[f])) else round(float(row[f]), 3),
                           "shap": round(float(v), 3)} for f, v in zip(FEATURE_COLUMNS, sv_row)],
                         key=lambda r: -abs(r["shap"]))
        local = {
            "horizon_h": h, "station_id": row["station_id"], "ts": str(row["ts"]),
            "observed_target": float(row[target_col]) if row[target_col] is not None else None,
            "base_value": round(base, 3), "sum_shap": round(float(np.sum(sv_row)), 3),
            "top_positive": [c for c in contrib if c["shap"] > 0][:6],
            "top_negative": [c for c in contrib if c["shap"] < 0][::-1][:6],
            "note": "SHAP values describe model behaviour (association), not physical causation.",
            "model_rounds_used_in_explainer": int(model.get_booster().num_boosted_rounds()),
            "best_iteration": best_iter,
        }
        (metrics_dir / f"local_explanation_h{h}.json").write_text(json.dumps(local, indent=2), encoding="utf-8")
        # local figure
        try:
            import matplotlib.pyplot as plt
            top_c = sorted(contrib, key=lambda r: abs(r["shap"]), reverse=True)[:10][::-1]
            fig, ax = plt.subplots(figsize=(7, 4.5))
            colors = ["#d62728" if c["shap"] > 0 else "#1f77b4" for c in top_c]
            ax.barh([c["label"] for c in top_c], [c["shap"] for c in top_c], color=colors)
            ax.set_xlabel("SHAP contribution to predicted AQI")
            ax.set_title(f"Local explanation: {row['station_id']} at {row['ts']} (+{h} h)")
            plt.tight_layout()
            plt.savefig(figures_dir / f"shap_local_h{h}.png", dpi=150)
            plt.close(fig)
        except Exception as exc:  # noqa: BLE001
            log.warning("Local figure failed: %s", exc)
    (metrics_dir / "shap_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_explain()
