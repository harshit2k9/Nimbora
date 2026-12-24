# AQI standard notes

Nimbora uses the **CPCB National Air Quality Index (India, 0-500 scale)** for every displayed
and modelled AQI value.

## Categories and breakpoints

| Category | AQI range | Icon |
|---|---|---|
| Good | 0 - 50 | ● |
| Satisfactory | 51 - 100 | ◉ |
| Moderate | 101 - 200 | ▲ |
| Poor | 201 - 300 | ◆ |
| Very Poor | 301 - 400 | ■ |
| Severe | 401 - 500 | ✖ |

## Source of AQI values

- Observed hourly AQI is taken **as published by CPCB** in the CPCB AQI Repository
  (mirrored in the Vonter/india-cpcb-aqi dataset). It is not recalculated.
- The modelled target is this source-provided CPCB hourly AQI. Values computed with other
  standards (for example US EPA AQI) are never mixed with it.
- `src/nimbora/utils/aqi.py` contains a CPCB sub-index implementation (`sub_index`,
  `compute_aqi`) for reference and for cases where only pollutant concentrations are available.
  The sub-index tables follow the CPCB National AQI documentation for 24-hour averages of
  PM2.5, PM10, NO2, SO2, CO, O3 and NH3. The overall AQI is the maximum available sub-index and
  the pollutant that produces it is reported as the "prominent pollutant".
- The application shows a clear difference between **measured** AQI (observation timestamp)
  and **model-predicted** AQI (forecast timestamp and model version).

## Units used in the data

| Variable | Unit |
|---|---|
| PM2.5, PM10, NO, NO2, NH3, SO2, O3 | µg/m³ |
| NOx | ppb |
| CO | mg/m³ |
| Temperature | °C |
| Relative humidity | % |
| Wind speed | m/s |
| Wind direction | degrees (0-360, circular) |
| Rainfall | mm |
| Barometric pressure | mmHg |

## Interpretation rules

- AQI categories are a communication aid, not a diagnosis.
- Same-hour AQI is reported per station and must not be described as street-level exposure.
- The category of a predicted AQI is computed from the predicted value with the breakpoints above.
