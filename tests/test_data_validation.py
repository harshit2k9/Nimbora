"""Tests for data validation and AQI helpers."""
import numpy as np
import polars as pl
import pytest

from nimbora.data.validate import validate_schema, _missingness
from nimbora.geospatial.stations import freshness_label, haversine_km, nearest_stations
from nimbora.utils.aqi import aqi_category, aqi_category_array, compute_aqi, sub_index


def test_validate_schema_reports_missing_columns():
    df = pl.DataFrame({"station_id": ["s1"], "ts": [1]})
    problems = validate_schema(df, {"station_id", "ts", "aqi"}, "t")
    assert problems and "aqi" in problems[0]


def test_validate_schema_ok():
    df = pl.DataFrame({"station_id": ["s1"], "ts": [1], "aqi": [100]})
    assert validate_schema(df, {"station_id", "ts", "aqi"}, "t") == []


def test_missingness():
    df = pl.DataFrame({"a": [1.0, None, None, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
    assert _missingness(df.lazy(), ["a", "b"]) == {"a": 0.5, "b": 0.0}


def test_aqi_categories_cpcb():
    assert aqi_category(0) == "Good"
    assert aqi_category(50) == "Good"
    assert aqi_category(51) == "Satisfactory"
    assert aqi_category(100) == "Satisfactory"
    assert aqi_category(101) == "Moderate"
    assert aqi_category(200) == "Moderate"
    assert aqi_category(201) == "Poor"
    assert aqi_category(300) == "Poor"
    assert aqi_category(301) == "Very Poor"
    assert aqi_category(400) == "Very Poor"
    assert aqi_category(401) == "Severe"
    assert aqi_category(500) == "Severe"
    assert aqi_category(None) == "Unavailable"
    assert aqi_category(float("nan")) == "Unavailable"


def test_aqi_category_array():
    out = aqi_category_array(np.array([10, 75, 150, 250, 350, 450]))
    assert list(out) == ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def test_sub_index_pm25_breakpoints():
    assert sub_index("pm25", 0) == 0
    assert sub_index("pm25", 30) == 50
    assert sub_index("pm25", 60) == 100
    assert sub_index("pm25", 90) == 200
    assert sub_index("pm25", 120) == 300
    assert sub_index("pm25", 250) == 400
    assert sub_index("pm25", None) is None
    assert sub_index("pm25", -5) is None


def test_compute_aqi_prominent_pollutant():
    aqi, pollutant = compute_aqi({"pm25": 90, "pm10": 100, "no2": 80})
    assert aqi == 200 and pollutant == "pm25"
    # CPCB overall AQI requires at least three pollutants with valid sub-indices.
    # Two available pollutants are insufficient, even when one has a high sub-index.
    assert compute_aqi({"pm25": None, "pm10": 250, "no2": 80}) == (None, None)
    assert compute_aqi({"pm25": None}) == (None, None)


def test_freshness_labels():
    assert freshness_label(1) == "current"
    assert freshness_label(3) == "current"
    assert freshness_label(5) == "delayed"
    assert freshness_label(12) == "delayed"
    assert freshness_label(20) == "stale"
    assert freshness_label(None) == "unavailable"


def test_haversine_and_nearest():
    d = haversine_km(28.6139, 77.2090, 28.6139, 77.2090)
    assert d == pytest.approx(0.0, abs=1e-6)
    stations = pl.DataFrame({
        "Station Name": ["A", "B", "C"],
        "latitude": [28.61, 19.07, 13.08],
        "longitude": [77.21, 72.88, 80.27],
    })
    near = nearest_stations(stations, 28.6, 77.2, k=2)
    assert near["Station Name"][0] == "A"
    assert near["distance_km"][0] < 5
