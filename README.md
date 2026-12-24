# Nimbora

**Nimbora** is an all-India air-quality intelligence platform: a live public air-quality app, a reproducible research pipeline, saved forecasting and anomaly-detection models, a research paper, and developer tools. The public app shows **live air quality and a 24-hour outlook** for the chosen city and monitoring area (Open-Meteo CAMS data, free, no API key). The research pipeline forecasts the CPCB National AQI (and PM2.5) at 1, 3, 6, 12 and 24 hours ahead for 350 well-covered monitoring stations across India, using only algorithms from the **Coursera Machine Learning Specialization**: Linear Regression, Random Forest and XGBoost for forecasting, and Gaussian (normal-distribution) anomaly detection for unusual readings.

> Research and demonstration project by **Harshit Kumar**. Forecasts are statistical estimates from public data and must not be used as the only basis for health or policy decisions.

## What is in this repository

| Part | Where | What it does |
|---|---|---|
| Data pipeline | `src/nimbora/data/` | Downloads public CPCB-derived data, selects stations by a coverage rule, validates and builds an hourly IST panel |
| Features | `src/nimbora/features/` | Builds 62 leakage-safe causal features per station-hour |
| Models | `src/nimbora/models/` | Linear Regression, Random Forest and XGBoost (one model per horizon), simple baselines, a 90% error range, and Gaussian anomaly detection - all from the Coursera ML Specialization |
| Feature importance | `src/nimbora/models/importance.py` | Built-in XGBoost gain importance for the +6 h and +24 h models |
| App | `app/` | Public Streamlit app with a top bar linking every feature: live air quality, 24-hour outlook, planner, forecasts, stations, spikes, history, performance and about |
| Notebook | `notebooks/Nimbora_Complete_Analysis.ipynb` | End-to-end walkthrough: data → models → evaluation → figures |
| Research paper | `paper/` | IEEE-style LaTeX source, PDF and Markdown version |
| Reports | `reports/` | Metrics tables (CSV/JSON), data-quality report, model card, figures |
| Docs | `docs/` | Methodology, data dictionary, architecture, limitations, project report, viva questions |

## Dataset snapshot

- **Source:** Vonter/india-cpcb-aqi mirror of CPCB 15-minute station measurements and official hourly AQI (ODbL 1.0); station coordinates from the xKDR Forum India Air Quality Database (CC-BY 4.0).
- **Period:** 1 January 2023 – 30 November 2026 (IST), 34,320 hourly slots per station.
- **Stations:** 350 stations in 25 states/UTs and 180 cities, selected by requiring ≥50% hourly AQI coverage in each year 2023–2026 and ≥60% overall. 335 have coordinates and appear on maps.
- **Target:** official CPCB hourly AQI as published (never recomputed); secondary target observed PM2.5 in µg/m³.
- **Live public data needs no API key.** The public pages call the free Open-Meteo air-quality API (CAMS modelled pollutant concentrations at station coordinates) and convert them to CPCB AQI. If the internet is unavailable, the app shows the latest saved CPCB snapshot (30 November 2026, 23:00 IST). The research pages always use the saved snapshot.

Raw downloads are not committed. `python -m nimbora.cli acquire` fetches them again; URLs, sizes, access date and SHA-256 checksums are recorded in `data/raw/source_metadata.json`.

## Modelling summary

- **Splits:** chronological — train 2023–2024, validation 2025, test 2026-01-01 to 2026-11-30 — with an *h*-hour embargo so no target crosses a split boundary. Test uses every hour with an observed target.
- **Geographic holdouts:** 70 unseen stations and 36 stations in 20 unseen cities (seed 42), tested on 2026.
- **Horizons:** 1, 3, 6, 12 and 24 hours; one direct XGBoost model per horizon (Coursera ML Specialization, Course 2).
- **Baselines:** persistence, seasonal naive (24 h) and station × month × hour climatology (benchmarks, not ML models), plus Linear Regression (Course 1) and Random Forest (Course 2).
- **Error range:** 90% range = prediction ± the 90th percentile of absolute errors on the 2025 validation year. Evaluated by coverage, width and Winkler score.
- **Anomaly detection:** Gaussian (normal-distribution) anomaly detection (Course 3) on 11 causal features (per-station normalisation), fitted on 2023–2024, thresholds calibrated on 2025 held-out scores, with sustained-episode logic (≥6 consecutive hours at AQI ≥ 201) and a heuristic reference evaluation.
- **Feature importance:** built-in XGBoost gain importance. No external explanation library is used by the app.

All numbers are in `reports/metrics/` and in the paper (`paper/Nimbora_Research_Paper.pdf`). Headline test results are summarised in `reports/model_card.md`.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Run the dashboard:

```bash
streamlit run app/streamlit_app.py
```

Recommended window size is a desktop browser (the map and charts use full width). The app reads `data/processed/app_*.parquet`, `models/` and `reports/metrics/`; it never trains models.

## Free deployment (slim app bundle)

The folder `deploy/` is a self-contained bundle for free hosting: public app code (incl. live data), runtime `nimbora` package, saved XGBoost point models, compact app tables, last-9-day feature rows (no 1.2 GB `features.parquet` needed), yearly slim history files and `.streamlit/config.toml`. It has 84 files and is about 258 MB; the largest file is 43.4 MB.

- **Streamlit Community Cloud (free):** on `harshit2k9/Nimbora`, branch `main`, main file `deploy/app/streamlit_app.py` (Python 3.12). Merge the update into `main` and Streamlit Cloud rebuilds the live app automatically; no secrets are needed.
- **Freebuff Sites** cannot run this bundle: it hosts static files and JavaScript/WASM only, not a Python server.
- **Hugging Face Spaces** is not free for Streamlit now: new Streamlit Spaces run as Docker Spaces and need a paid PRO plan.

Full steps, bundle contents and the rebuild command (`python scripts/build_app_bundle.py`) are in [docs/deployment.md](docs/deployment.md).

## Reproducing the pipeline

```bash
python -m nimbora.cli all          # acquire → validate → panel → features → train → anomaly → importance
python -m nimbora.app_assets       # build the app's latest-state, anomaly-event and high-pollution tables
python -m pytest -q                # unit tests (validation, features, leakage, prediction, anomaly)
python scripts/build_notebook.py   # regenerate the notebook (then execute with Jupyter)
python scripts/make_paper_figures.py && python scripts/build_paper.py
python scripts/build_app_bundle.py # rebuild the slim deploy/ bundle for free hosting
```

Individual stages: `acquire`, `validate`, `panel`, `features`, `train`, `anomaly`, `importance`. For `train`, `--stages temporal,geographic,ablation,pm25,robustness` selects subsets and `--force` retrains.

Requirements: Python 3.12, about 6 GB of free disk space for intermediate data, and a machine with 8 GB+ RAM for feature building and training. Training all models takes about one hour on a 2-core machine; every stage writes intermediate artefacts so it can be resumed.

## Repository layout

```
app/                 Streamlit app (entry point + pages/ + components/)
config/              config.yaml (all settings) and AQI standard notes
data/                raw / interim / processed / eval artefacts (gitignored)
docs/                methodology, data dictionary, architecture, limitations, deployment, project report, viva questions
deploy/              slim self-contained app bundle for free hosting (built by scripts/build_app_bundle.py)
models/              saved XGBoost, RF, LR and Gaussian anomaly artefacts + metadata
notebooks/           end-to-end analysis notebook
paper/               LaTeX source, PDF and Markdown version of the research paper
reports/             metrics (CSV/JSON), data quality, figures, model card
scripts/             notebook/paper/figure builders
src/nimbora/         installable Python package (pipeline code)
tests/               pytest unit tests
```

## Public app (made for everyone)

The public home page has no sidebar clutter. A visitor picks a city and monitoring area, then sees:

1. **Right now** — live AQI, CPCB category, health advice, pollutant levels and the time of the update.
2. **Next 24 hours** — live hourly AQI chart, average, expected peak, trend and the cleanest 2-hour window.
3. **Across major cities** — live AQI map and the most polluted and cleanest cities right now.
4. **Plan my day** — pick an activity duration and see the cleanest hours in the next 24 hours.

A **top bar** on every page gives all users direct access to every feature: Home, Plan my day,
Forecast, Stations, Spikes, History, Planner, Performance and About. The selected city and
monitoring area stay active when you move between pages from the top bar, and **Use my location**
on every page with a station selector asks the browser for location access and selects the nearest
monitoring centre. The research pages use the saved CPCB dataset snapshot.

Every displayed number carries a unit, a timestamp, the station, and a label that distinguishes live modelled values, observed values and predictions.

## Documentation

- [Methodology](docs/methodology.md)
- [Data dictionary](docs/data_dictionary.md)
- [Architecture](docs/architecture.md)
- [Limitations](docs/limitations.md)
- [Model card](reports/model_card.md)
- [Project report](docs/project_report.md)
- [Viva questions](docs/viva_questions.md)
- [Data notes](data/README.md)
- [Research paper (PDF)](paper/Nimbora_Research_Paper.pdf)

## Licence

Code and documentation: MIT (see `LICENSE`). Source data remain under their original licences: CPCB-derived data via Vonter/india-cpcb-aqi under ODbL 1.0, and station coordinates from xKDR Forum under CC-BY 4.0. Attribution is given in `docs/data_dictionary.md` and in the app's About page.
