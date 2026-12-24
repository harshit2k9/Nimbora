# Limitations and future work

## Data limitations

- **Spatial resolution:** observations come from fixed CPCB monitoring stations. Station-level
  values describe a monitor's surroundings, not street-level or personal exposure. The nearest
  station is not necessarily representative of a person's location.
- **Missing data:** station series have gaps. Causal fills are limited (6 h for AQI, 3 h for
  pollutants/weather) and missingness is exposed through data-age features, but long outages reduce
  forecast quality.
- **Coverage-based station selection:** stations must have >= 50% AQI coverage in each year and
  >= 60% overall. Stations with poorer coverage or shorter histories (including many newly
  commissioned monitors) are excluded, so results describe well-covered stations of the CPCB
  network, not every monitor in India.
- **Coordinates:** 15 of 350 stations lack coordinates in the public location files and cannot be
  shown on the map; they remain in the modelling dataset.
- **Single network:** all stations follow CPCB methods and instrument types. Geographic holdouts
  test transfer to unseen stations and cities, but not to other networks, countries or standards.
- **Temporal scope:** 2023 - Nov 2026 only. Earlier years, policy changes and future emission
  patterns are outside the assessment.

## Methodological limitations

- **Origin subsampling:** fitting uses every 4th hour (temporal), every 8th hour (geographic
  holdouts, PM2.5) or every 16th hour (ablations) for computational feasibility. Evaluation uses
  denser or full origin sets, but very short-lived extremes between sampled origins may be
  under-represented in training.
- **Residual autocorrelation:** Diebold-Mariano tests use a Newey-West correction with lag h - 1;
  with millions of paired rows, statistical significance can coexist with small practical
  differences, so MAE gaps are reported alongside p-values.
- **Error range:** the 90% error range uses 2025 validation errors and assumes future errors
  have a similar spread. Coverage can deviate when the test year has different pollution regimes.
  Coverage is reported empirically for this test year.
- **Climatology baseline for unseen stations:** climatology falls back to state and national
  month-hour averages when a station is unseen; this is a weak baseline for new stations.
- **Anomaly evaluation:** no ground-truth incident labels exist. Evaluation uses a rule-based
  heuristic reference; precision and recall measure agreement with that rule, not incident
  detection accuracy. Observed agreement on 2026 for Gaussian anomaly detection is precision
  0.140, recall 0.374 (F1 0.203). Isolated anomalies may be sensor faults or genuine short spikes.
- **Live data:** live public values come from the CAMS atmospheric model via Open-Meteo at station
  coordinates, converted with CPCB formulas. They are modelled estimates, not official CPCB
  monitor readings, and may differ from the local monitor.
- **Feature importance:** XGBoost gain importance shows how the model uses inputs. It does not
  prove that a pollutant or weather variable caused the predicted AQI.
- **Point forecasts at 5 horizons:** the application trajectory interpolates between horizons 1,
  3, 6, 12 and 24 h for display and for safer-time window ranking; intermediate hours are not
  separately trained models.

## Future work

- Train models for all 24 hourly horizons and add recursive or sequence models (for example
  temporal fusion or gradient-boosted trees with multi-output heads).
- Add spatial features from neighbouring stations with careful leakage control and evaluate
  graph-based models for unseen-station transfer.
- Add satellite and land-use covariates (for example aerosol optical depth, road density) to
  improve stations with sparse in-situ measurements.
- Recalibrate the 90% error range on held-out cities for geographic transfer; on unseen cities,
  coverage can fall below the nominal 0.90 at +6 h.
- Evaluate anomaly detection with expert-reviewed incident logs where available.
- Add official live CPCB station ingestion with an API key and compare live forecasts against
  this reproducible offline snapshot.
