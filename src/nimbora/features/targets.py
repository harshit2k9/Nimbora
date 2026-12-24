"""Target definitions for multi-horizon forecasting."""
from __future__ import annotations


def target_columns(horizons: list[int], target: str = "aqi") -> list[str]:
    """Names of target columns for the given horizons and target variable."""
    prefix = "y_aqi" if target == "aqi" else "y_pm25"
    return [f"{prefix}_h{h}" for h in horizons]


def all_target_columns(horizons: list[int]) -> list[str]:
    return target_columns(horizons, "aqi") + target_columns(horizons, "pm25")
