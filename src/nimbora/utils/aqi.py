"""CPCB National Air Quality Index helpers (India, 0-500 scale).

References
----------
CPCB (2014) National Air Quality Index, Central Pollution Control Board, India.
Breakpoints follow the CPCB National AQI sub-index tables for 24-hour averages
of PM2.5, PM10, NO2, SO2, CO, O3 and NH3. The application primarily displays the
source-provided CPCB hourly AQI; the sub-index functions below allow the AQI to
be recomputed from pollutant concentrations when needed.
"""
from __future__ import annotations

import numpy as np

CATEGORY_BREAKPOINTS = [0, 51, 101, 201, 301, 401, 501]
CATEGORY_NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CATEGORY_COLORS = {
    "Good": "#2E8B57",          # green
    "Satisfactory": "#9ACD32",  # light green
    "Moderate": "#FFD700",      # yellow
    "Poor": "#FF8C00",          # orange
    "Very Poor": "#DC143C",     # red
    "Severe": "#8B0000",        # maroon
}
CATEGORY_ICONS = {
    "Good": "●", "Satisfactory": "◉", "Moderate": "▲",
    "Poor": "◆", "Very Poor": "■", "Severe": "✖",
}
CATEGORY_ADVICE = {
    "Good": "Minimal impact. Normal outdoor activity is fine.",
    "Satisfactory": "Minor breathing discomfort for sensitive people.",
    "Moderate": "Breathing discomfort for people with lung or heart conditions.",
    "Poor": "Breathing discomfort on prolonged exposure for most people.",
    "Very Poor": "Respiratory illness on prolonged exposure. Reduce outdoor exertion.",
    "Severe": "Respiratory effects even on short exposure. Avoid outdoor exertion.",
}

# CPCB sub-index breakpoint tables.
# PM2.5, PM10, NO2, SO2, O3, NH3 in ug/m3 (24h average; O3 8h); CO in mg/m3.
_BP = {
    "pm25": {
        "conc": [0, 30, 60, 90, 120, 250, 350, 430, 500, 600],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "pm10": {
        "conc": [0, 50, 100, 250, 350, 430, 500, 600, 700, 800],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "no2": {
        "conc": [0, 40, 80, 180, 280, 400, 800, 1000, 1500, 2000],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "so2": {
        "conc": [0, 40, 80, 380, 800, 1600, 2400, 2800, 3200, 4000],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "co": {
        "conc": [0, 1, 2, 10, 17, 34, 50, 60, 80, 100],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "o3": {
        "conc": [0, 50, 100, 168, 208, 748, 1000, 1200, 1500, 2000],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
    "nh3": {
        "conc": [0, 200, 400, 800, 1200, 1800, 2400, 2800, 3200, 4000],
        "aqi": [0, 50, 100, 200, 300, 400, 500],
    },
}


def aqi_category(value: float | None) -> str:
    """Return the CPCB AQI category name for a value (0-500 scale)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Unavailable"
    v = float(value)
    if v < 0:
        return "Unavailable"
    for i, upper in enumerate(CATEGORY_BREAKPOINTS[1:]):
        if v < upper:
            return CATEGORY_NAMES[i]
    return "Severe"


def aqi_category_array(values: np.ndarray) -> np.ndarray:
    """Vectorised category labels for a numpy array."""
    vals = np.asarray(values, dtype=float)
    cats = np.full(vals.shape, "Unavailable", dtype=object)
    edges = CATEGORY_BREAKPOINTS
    for i, name in enumerate(CATEGORY_NAMES):
        mask = (vals >= edges[i]) & (vals < edges[i + 1])
        cats[mask] = name
    return cats


def sub_index(pollutant: str, concentration: float | None) -> float | None:
    """Compute a CPCB pollutant sub-index (0-500) from a concentration.

    Returns None when the concentration is missing or negative.
    """
    key = pollutant.lower()
    if key not in _BP:
        raise ValueError(f"Unknown pollutant: {pollutant}")
    if concentration is None:
        return None
    c = float(concentration)
    if np.isnan(c) or c < 0:
        return None
    conc = _BP[key]["conc"]
    aqi_bp = _BP[key]["aqi"]
    c = min(c, conc[-1])
    for i in range(len(aqi_bp) - 1):
        c_lo, c_hi = conc[i], conc[i + 1]
        if c_lo <= c <= c_hi:
            return round((aqi_bp[i + 1] - aqi_bp[i]) / (c_hi - c_lo) * (c - c_lo) + aqi_bp[i], 1)
    # Above the highest breakpoint: linear extrapolation capped at 500
    return 500.0


def compute_aqi(concentrations: dict[str, float | None]) -> tuple[float | None, str | None]:
    """Compute overall CPCB AQI as the maximum available sub-index.

    Parameters
    ----------
    concentrations : mapping of pollutant name to concentration in official units
        (pm25, pm10, no2, so2, co, o3, nh3).

    Returns
    -------
    (aqi, prominent_pollutant) or (None, None) if fewer than three pollutant
    sub-indices are valid or neither PM2.5 nor PM10 is available.
    """
    scores: dict[str, float] = {}
    for p, c in concentrations.items():
        if c is None:
            continue
        s = sub_index(p, c)
        if s is not None:
            scores[p] = s
    # CPCB overall AQI requires at least three pollutant sub-indices,
    # including at least one particulate pollutant (PM2.5 or PM10).
    if len(scores) < 3 or not ({"pm25", "pm10"} & scores.keys()):
        return None, None
    prominent = max(scores, key=lambda k: scores[k])
    return scores[prominent], prominent
