"""CPCB AQI eligibility and pollutant sub-index requirements."""
from nimbora.utils.aqi import compute_aqi


def test_overall_aqi_requires_three_pollutants_and_particulate():
    assert compute_aqi({"pm25": 60, "no2": 40}) == (None, None)
    assert compute_aqi({"no2": 40, "so2": 20, "o3": 50}) == (None, None)
    value, prominent = compute_aqi({"pm25": 60, "no2": 40, "so2": 20})
    assert value == 100.0
    assert prominent == "pm25"


def test_overall_aqi_uses_highest_valid_subindex():
    value, prominent = compute_aqi({"pm10": 100, "pm25": 30, "no2": 180})
    assert value == 200.0
    assert prominent == "no2"
