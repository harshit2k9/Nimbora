# Nimbora

**Nimbora** is an all-India air-quality intelligence platform: a reproducible research pipeline, a set of saved forecasting and anomaly-detection models, a research paper, and an interactive dashboard. It forecasts the CPCB National AQI (and PM2.5) at 1, 3, 6, 12 and 24 hours ahead for 350 well-covered monitoring stations across India, with 90% prediction intervals, spike intelligence and explanations.

> Research and demonstration project by **Harshit Kumar**. Forecasts are statistical estimates from public data and must not be used as the only basis for health or policy decisions.

## What is in this repository

| Part | Where | What it does |
|---|---|---|
| Data pipeline | `src/nimbora/data/` | Downloads public CPCB-derived data, selects stations by a coverage rule, validates and builds an hourly IST panel |
| Features | `src/nimbora/features/` | Builds 62 leakage-safe causal features per station-hour |
| Models | `src/nimbora/models/` | Trains XGBoost (one model per horizon), Linear Regression, Random Forest, baselines, conformal intervals and the Isolation Forest |
| Explainability | `src/nimbora/explainability/` | Global and local SHAP explanations |
| App | `app/` | Streamlit dashboard (8 pages) that reads saved artefacts only |
| Notebook | `notebooks/Nimbora_Complete_Analysis.ipynb` | End-to-end walkthrough: data → models → evaluation → figures |
| Research paper | `paper/` | IEEE-style LaTeX source, PDF and Markdown version |
| Reports | `reports/` | Metrics tables (CSV/JSON), data-quality report, model card, figures |
| Docs | `docs/` | Methodology, data dictionary, architecture, limitations, project report, viva questions |

## Dataset snapshot

- **Source:** Vonter/india-cpcb-aqi mirror of CPCB 15-minute station measurements and official hourly AQI (ODbL 1.0); station coordinates from the xKDR Forum India Air Quality Database (CC-BY 4.0).
- **Period:** 1 January 2023 – 30 November 2026 (IST), 34,320 hourly slots per station.
- **Stations:** 350 stations in 25 states/UTs and 180 cities, selected by requiring ≥50% hourly AQI coverage in each year 2023–2026 and ≥60% overall. 335 have coordinates and appear on maps.
- **Target:** official CPCB hourly AQI as published (never recomputed); secondary target observed PM2.5 in µg/m³.
- **No live API key is needed.** The app runs against the saved snapshot; freshness labels are relative to the dataset's latest timestamp (30 November 2026, 23:00 IST).

Raw downloads are not committed. `python -m nimbora.cli acquire` fetches them again; URLs, sizes, access date and SHA-256 checksums are recorded in `data/raw/source_metadata.json`.

## Modelling summary

- **Splits:** chronological — train 2023–2024, validation 2025, test 2026-01-01 to 2026-11-30 — with an *h*-hour embargo so no target crosses a split boundary. Test uses every hour with an observed target.
- **Geographic holdouts:** 70 unseen stations and 36 stations in 20 unseen cities (seed 42), tested on 2026.
- **Horizons:** 1, 3, 6, 12 and 24 hours; one direct XGBoost model per horizon plus two quantile models for intervals.
- **Baselines:** persistence, seasonal naive (24 h), station × month × hour climatology with state → national fallback, Linear Regression, Random Forest.
- **Uncertainty:** 90% conformalized quantile regression (CQR) and split conformal intervals, evaluated by coverage, width and Winkler score (split conformal is sharper at short horizons; CQR has the lower Winkler score at +12 and +24 h).
- **Anomaly detection:** Isolation Forest on 11 causal features (per-station normalisation), fitted on 2023–2024, thresholds calibrated on 2025 held-out scores, with sustained-episode logic (≥6 consecutive hours at AQI ≥ 201) and a heuristic reference evaluation.
- **Explainability:** SHAP for +6 h and +24 h models, global and local.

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

The folder `deploy/` is a self-contained bundle for free hosting: app code, runtime `nimbora` package, saved XGBoost models, compact app tables, last-9-day feature rows (no 1.2 GB `features.parquet` needed) and yearly slim history files. It has 94 files and about 299 MB; the largest file is 43 MB.

- **Streamlit Community Cloud (free):** merge PR #1, then create an app from `harshit2k9/Nimbora`, branch `main`, main file `deploy/app/streamlit_app.py` (Python 3.12).
- **Freebuff Sites** cannot run this bundle: it hosts static files and JavaScript/WASM only, not a Python server.
- **Hugging Face Spaces** is not free for Streamlit now: new Streamlit Spaces run as Docker Spaces and need a paid PRO plan.

Full steps, bundle contents and the rebuild command (`python scripts/build_app_bundle.py`) are in [docs/deployment.md](docs/deployment.md).

## Reproducing the pipeline

```bash
python -m nimbora.cli all          # acquire → validate → panel → features → train → anomaly → explain
python -m nimbora.app_assets       # build the app's latest-state, anomaly-event and high-pollution tables
python -m pytest -q                # unit tests (validation, features, leakage, prediction, anomaly)
python scripts/build_notebook.py   # regenerate the notebook (then execute with Jupyter)
python scripts/make_paper_figures.py && python scripts/build_paper.py
python scripts/build_app_bundle.py # rebuild the slim deploy/ bundle for free hosting
```

Individual stages: `acquire`, `validate`, `panel`, `features`, `train`, `anomaly`, `explain`. For `train`, `--stages temporal,geographic,ablation,pm25,robustness` selects subsets and `--force` retrains.

Requirements: Python 3.12, about 6 GB of free disk space for intermediate data, and a machine with 8 GB+ RAM for feature building and training. Training all models takes about one hour on a 2-core machine; every stage writes intermediate artefacts so it can be resumed.

## Repository layout

```
app/                 Streamlit app (entry point + pages/ + components/)
config/              config.yaml (all settings) and AQI standard notes
data/                raw / interim / processed / eval artefacts (gitignored)
docs/                methodology, data dictionary, architecture, limitations, deployment, project report, viva questions
deploy/              slim self-contained app bundle for free hosting (built by scripts/build_app_bundle.py)
models/              saved XGBoost, RF, LR and Isolation Forest artefacts + metadata
notebooks/           end-to-end analysis notebook
paper/               LaTeX source, PDF and Markdown version of the research paper
reports/             metrics (CSV/JSON), data quality, figures, model card
scripts/             notebook/paper/figure builders
src/nimbora/         installable Python package (pipeline code)
tests/               pytest unit tests
```

## Dashboard pages

1. **Overview** — national map with real station coordinates, latest AQI status, short-term forecast and recent anomaly alerts.
2. **Forecast** — station and horizon selection, forecast trajectory with 90% intervals and local feature attribution.
3. **Station Explorer** — per-station history, pollution category breakdown and station-level accuracy.
4. **Spike Intelligence** — Isolation Forest anomaly scores, sustained episodes and data-quality flags.
5. **Historical Analysis** — seasonal, diurnal and multi-year patterns with observation counts.
6. **Safer Time Planner** — lower-pollution hours and days ahead for a selected station, derived from saved forecasts and historical patterns.
7. **Model Performance** — test metrics, intervals, ablations, geographic holdouts, robustness and error analysis.
8. **About & Data Sources** — sources, licences, coverage rules, limitations and disclaimer.

Every displayed number carries a unit, a timestamp, the station, and a label that distinguishes observed values from predictions.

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
