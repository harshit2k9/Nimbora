"""Build a slim, self-contained deployment bundle for free hosting (Streamlit Community Cloud).

The bundle in ``deploy/`` contains only what the Streamlit app reads at runtime:

* app code, public UI (live Open-Meteo layer) and the ``nimbora`` package
* saved XGBoost point forecast models (AQI and PM2.5, one per horizon)
* compact app data tables, recent feature rows (last 9 days, replaces the 1.2 GB full matrix),
  yearly slim history files (rounded values, no repeated station metadata) and small evaluation outputs
* small metrics and data-quality reports used by the Model Performance / About pages
* Streamlit theme/navigation config (``.streamlit/config.toml``)

It does NOT contain the raw bulk data, the full feature matrix, the Gaussian anomaly joblib,
Random Forest / Linear Regression models, quantile models, or the anomaly parquet.

Usage:
    python scripts/build_app_bundle.py            # build deploy/
    cd deploy && streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"

HIST_COLS = ["station_id", "ts", "aqi", "pm25", "pm10", "no2", "so2", "co", "o3", "nh3",
             "at", "rh", "ws", "wd", "rf"]
APP_PRED_COLS = ["station_id", "ts", "y", "pred", "lo", "hi", "persist"]
RUNTIME_REQUIREMENTS = """# Nimbora app runtime dependencies (free hosting)
pandas>=2.2,<3
numpy>=2.0,<3
pyarrow>=18
polars>=1.25
scikit-learn>=1.5
xgboost>=2.1
plotly>=5.24
streamlit>=1.40
PyYAML>=6.0
requests>=2.32
"""

SPACE_README = """# Nimbora - India air-quality intelligence (app bundle)

This folder is a slim, self-contained bundle for deploying the Nimbora Streamlit app.
It contains the public live app (Open-Meteo air-quality data, no key), the saved XGBoost
forecast models, compact app tables and metrics. It does not contain the training
pipeline, the 1.2 GB feature matrix or the raw bulk data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Deploy free

**Streamlit Community Cloud** is the free host for this bundle:

1. Push this repository to GitHub.
2. Sign in at https://share.streamlit.io with GitHub.
3. Create an app from the repository with branch `main` and main file
   `deploy/app/streamlit_app.py`. If you copy only this folder into a new repository, the main
   file is `app/streamlit_app.py`.
4. Pick Python 3.12 and deploy. No secrets are needed.

All files here are under 50 MB, so no Git LFS is needed. Full steps are in
`docs/deployment.md` of the main repository.

The public pages show live modelled air quality (CAMS via Open-Meteo) and fall back to the
saved CPCB snapshot (latest AQI 30 November 2026, 23:00 IST) when the internet is unavailable.
Research models use only algorithms from the Coursera Machine Learning Specialization:
Linear Regression, Random Forest and XGBoost for forecasting, and Gaussian anomaly detection.
Forecast models were trained on 2023-2024, validated on 2025, and tested on 2026.
Station-level data do not describe street-level or personal exposure.
"""


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _write_history() -> None:
    out = DEPLOY / "data" / "interim"
    out.mkdir(parents=True, exist_ok=True)
    src = ROOT / "data" / "interim" / "hourly_panel.parquet"
    lf = pl.scan_parquet(src).select(HIST_COLS)
    for year in (2023, 2024, 2025, 2026):
        start = datetime(year, 1, 1)
        end = datetime(year + 1, 1, 1)
        part = (
            lf.filter((pl.col("ts") >= start) & (pl.col("ts") < end))
            .with_columns([
                *(pl.col(c).cast(pl.Float32).round(1) for c in HIST_COLS if c not in ("station_id", "ts", "wd")),
                (pl.col("wd").cast(pl.Float32).round(0)).alias("wd"),
            ])
        )
        dst = out / f"hourly_panel_{year}.parquet"
        part.sink_parquet(str(dst), compression="zstd", statistics=False)
        print(f"  history {year}: {dst.stat().st_size / 1048576:.1f} MB")


def _write_recent_features() -> None:
    from nimbora.features.build_features import FEATURE_COLUMNS

    state = pl.read_parquet(ROOT / "data" / "processed" / "app_latest_state.parquet")
    snapshot = state["latest_ts"].max()
    start = snapshot - timedelta(days=9)
    cols = ["station_id", "ts", "aqi_obs"] + list(FEATURE_COLUMNS)
    df = (
        pl.scan_parquet(ROOT / "data" / "processed" / "features.parquet")
        .filter(pl.col("ts") >= start)
        .select(cols)
        .collect()
        .with_columns([pl.col(c).cast(pl.Float32) for c in cols if c not in ("station_id", "ts")])
    )
    dst = DEPLOY / "data" / "processed" / "app_features_recent.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(dst, compression="zstd")
    print(f"  recent features: {df.height:,} rows, {dst.stat().st_size / 1048576:.1f} MB (from {start})")


def _write_app_tables() -> None:
    proc = ROOT / "data" / "processed"
    dst = DEPLOY / "data" / "processed"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["app_latest_state.parquet", "app_anomaly_events.parquet", "pollution_episodes.parquet"]:
        _copy(proc / name, dst / name)

    hp = (
        pl.scan_csv(proc / "app_high_pollution_windows.csv")
        .select(["station_id", "year", "month", "hour", "n_obs", "mean_aqi", "poor_plus_share"])
        .collect()
    )
    hp.write_parquet(dst / "app_high_pollution_windows.parquet", compression="zstd")
    print(f"  high-pollution windows: {hp.height:,} rows")

    ev = dst / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    for h in (1, 3, 6, 12, 24):
        _copy(proc / "eval" / f"per_station_h{h}.parquet", ev / f"per_station_h{h}.parquet")
    tp_path = proc / "eval" / "test_predictions_h6.parquet"
    tp = pl.scan_parquet(tp_path)
    have = set(tp.collect_schema().names())
    keep = [c for c in APP_PRED_COLS if c in have]
    tp.select(keep).sink_parquet(str(ev / "test_predictions_h6.parquet"), compression="zstd")
    print(f"  test predictions sample file: {len(keep)} columns, {(ev / 'test_predictions_h6.parquet').stat().st_size / 1048576:.1f} MB")


def _copy_models() -> None:
    specs = [
        ("aqi", "exp_temporal", ["metadata.json"]),
        ("pm25", "exp_temporal", ["metadata.json"]),
    ]
    for target, exp, _ in specs:
        src = ROOT / "models" / "forecasting" / target / exp
        dst = DEPLOY / "models" / "forecasting" / target / exp
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*.json")):
            # Only the point XGBoost models are used at runtime (no quantile / CQR models).
            if f.name == "metadata.json" or re.fullmatch(r"xgb_h\d+\.json", f.name):
                _copy(f, dst / f.name)


def main() -> None:
    if DEPLOY.exists():
        shutil.rmtree(DEPLOY)
    (DEPLOY / "data" / "raw").mkdir(parents=True, exist_ok=True)

    # app code and package copies
    shutil.copytree(ROOT / "app", DEPLOY / "app",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "src" / "nimbora", DEPLOY / "nimbora",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "config", DEPLOY / "config",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if (ROOT / ".streamlit").exists():
        shutil.copytree(ROOT / ".streamlit", DEPLOY / ".streamlit",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    for name in ["stations.csv", "source_metadata.json"]:
        _copy(ROOT / "data" / "raw" / name, DEPLOY / "data" / "raw" / name)

    print("Building slim history files ...")
    _write_history()
    print("Building real-time feature rows ...")
    _write_recent_features()
    print("Building app tables ...")
    _write_app_tables()
    print("Copying models ...")
    _copy_models()

    for p in sorted((ROOT / "reports" / "metrics").glob("*")):
        if p.suffix.lower() in (".csv", ".json") and not p.name.startswith(("shap_", "local_explanation_")):
            _copy(p, DEPLOY / "reports" / "metrics" / p.name)
    _copy(ROOT / "reports" / "data_quality" / "data_quality_report.json",
          DEPLOY / "reports" / "data_quality" / "data_quality_report.json")

    (DEPLOY / "requirements.txt").write_text(RUNTIME_REQUIREMENTS, encoding="utf-8")
    (DEPLOY / "README.md").write_text(SPACE_README, encoding="utf-8")

    total = sum(p.stat().st_size for p in DEPLOY.rglob("*") if p.is_file())
    n_files = sum(1 for p in DEPLOY.rglob("*") if p.is_file())
    biggest = sorted(
        ((p.stat().st_size, p.relative_to(DEPLOY)) for p in DEPLOY.rglob("*") if p.is_file()),
        reverse=True,
    )[:5]
    print(f"\nBundle ready: {DEPLOY}")
    print(f"Total: {n_files} files, {total / 1048576:.1f} MB")
    print("Largest files:")
    for size, rel in biggest:
        print(f"  {size / 1048576:6.1f} MB  {rel}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    main()
