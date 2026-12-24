# Nimbora

**India-wide air-quality forecasting and anomaly intelligence.**

Nimbora combines a reproducible research pipeline with a public Streamlit application. The research pipeline forecasts CPCB National AQI and PM2.5 at 1, 3, 6, 12 and 24 hours ahead for 350 monitoring stations across India. The public app presents live air-quality information and a 24-hour outlook using Open-Meteo CAMS data.

> Research and demonstration project by Harshit Kumar. Forecasts are statistical estimates, not medical advice or the sole basis for health or policy decisions.

## At a glance

- **Research scope:** 350 stations across 25 states/UTs and 180 cities.
- **Historical period:** 1 January 2023 – 30 November 2026 (IST).
- **Forecast horizons:** 1, 3, 6, 12 and 24 hours.
- **Forecast models:** Linear Regression, Random Forest and XGBoost.
- **Anomaly detection:** Gaussian anomaly detection with station-wise normalization and validation-calibrated thresholds.
- **Evaluation:** chronological holdout, geographic holdouts, baselines, feature ablations and robustness checks.
- **Public app:** live air quality, hourly outlook, station views, history and planning tools.

The model card and metrics contain the reported evaluation results. See [Model Card](reports/model_card.md) and [Research Paper](paper/Nimbora_Research_Paper.pdf).

## Architecture

```text
Public CPCB-derived data
        |
        v
 Acquisition -> Validation -> Hourly panel
        |                       |
        +-----------------------+
                                v
                       Causal features
                                |
                                v
                   Train / evaluate models
                                |
                    +-----------+-----------+
                    |                       |
                    v                       v
             Forecast models          Anomaly model
                    |                       |
                    +-----------+-----------+
                                v
                      Saved artifacts
                                |
                                v
                     Streamlit research app

Open-Meteo CAMS ----------------> Public live-data app
```

## Repository map

| Path | Purpose |
|---|---|
| `src/nimbora/data/` | Data acquisition, validation and panel construction |
| `src/nimbora/features/` | Station-hour feature engineering |
| `src/nimbora/models/` | Forecasting, evaluation, prediction and anomaly detection |
| `app/` | Streamlit application |
| `deploy/` | Slim deployment bundle |
| `config/` | Pipeline and model configuration |
| `tests/` | Automated tests |
| `notebooks/` | End-to-end analysis |
| `reports/` | Metrics, data-quality report and model card |
| `paper/` | Research paper source and rendered paper |
| `docs/` | Methodology, architecture, data dictionary and limitations |
| `scripts/` | Notebook, paper and deployment-bundle utilities |

## Quick start

Use Python 3.12, as required by the project metadata.

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Run the application:

```bash
streamlit run app/streamlit_app.py
```

The application expects the generated application data, model artifacts and metrics described in [Deployment](docs/deployment.md). Installing dependencies alone does not download or train the research artifacts.

## Reproduce the research pipeline

```bash
python -m nimbora.cli acquire
python -m nimbora.cli validate
python -m nimbora.cli panel
python -m nimbora.cli features
python -m nimbora.cli train
python -m nimbora.cli anomaly
python -m nimbora.cli importance
```

Or run the complete pipeline:

```bash
python -m nimbora.cli all
```

Run tests:

```bash
python -m pytest -q
```

Build the deployment bundle:

```bash
python scripts/build_app_bundle.py
```

The full pipeline requires substantial disk space and memory. The repository documentation estimates approximately 6 GB of free disk space and 8 GB or more RAM. Downloaded datasets and generated artifacts are not all committed; consult [Data Notes](data/README.md) and [Deployment](docs/deployment.md) before running the complete workflow.

## Methodology and evaluation

The project documents:

- Chronological train/validation/test splits with horizon-aware embargoes.
- Geographic holdouts for stations and cities not seen during training.
- Persistence, seasonal-naive and climatology baselines.
- Forecast error ranges calibrated on validation data.
- Feature ablations and missing-history robustness checks.
- Anomaly scoring calibrated on held-out validation data.

The anomaly reference evaluation uses heuristic labels; it should not be interpreted as ground-truth clinical or regulatory event detection. Read [Limitations](docs/limitations.md) before interpreting results.

## Data sources and limitations

The research dataset is based on the Vonter `india-cpcb-aqi` mirror of CPCB measurements and official hourly AQI, with station coordinates from the xKDR Forum India Air Quality Database. Source datasets retain their own licenses and attribution requirements; see [Data Dictionary](docs/data_dictionary.md).

The public app uses Open-Meteo CAMS modelled pollutant concentrations for its live view. Modelled live estimates and observed CPCB measurements are different data products and should not be treated as interchangeable.

Nimbora is a research and demonstration project. Forecasts can be wrong, station coverage varies, and model performance may change across locations and time periods. Do not use the app as the only basis for health, emergency or policy decisions.

## Documentation

- [Methodology](docs/methodology.md)
- [Data Dictionary](docs/data_dictionary.md)
- [Architecture](docs/architecture.md)
- [Limitations](docs/limitations.md)
- [Model Card](reports/model_card.md)
- [Deployment Guide](docs/deployment.md)
- [Project Report](docs/project_report.md)
- [Viva Questions](docs/viva_questions.md)
- [Research Paper](paper/Nimbora_Research_Paper.pdf)

## License

Code and documentation are licensed under MIT; see [LICENSE](LICENSE). Third-party datasets remain subject to their original licenses and attribution requirements.
