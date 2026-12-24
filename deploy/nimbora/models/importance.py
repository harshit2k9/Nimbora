"""Global feature importance from XGBoost gain for the saved AQI forecast models."""
from __future__ import annotations

from nimbora.models.predict import NimboraForecaster, xgb_feature_importance
from nimbora.utils.config import load_config, resolve
from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.importance")

HORIZONS = (6, 24)


def run_importance(cfg: dict | None = None, horizons: tuple[int, ...] = HORIZONS) -> dict:
    """Write feature_importance_h{h}.csv (gain importance) for each horizon."""
    cfg = cfg or load_config()
    metrics_dir = resolve(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    forecaster = NimboraForecaster(cfg, target="aqi")
    for h in horizons:
        df = xgb_feature_importance(forecaster, h)
        out = metrics_dir / f"feature_importance_h{h}.csv"
        df.write_csv(out)
        log.info("Feature importance h=%d written: %s (%d features)", h, out, df.height)
    return {"status": "ok"}
