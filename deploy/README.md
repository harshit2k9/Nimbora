# Nimbora - India air-quality intelligence (app bundle)

This folder is a slim, self-contained bundle for deploying the Nimbora Streamlit app.
It contains the saved forecast models, compact app tables and metrics, but not the
training pipeline, the 1.2 GB feature matrix or the raw bulk data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Deploy free

**Streamlit Community Cloud** is the free host for this bundle:

1. Push this repository to GitHub.
2. Sign in at https://share.streamlit.io with GitHub.
3. Create an app from the repository with branch `main` and main file
   `deploy/app/streamlit_app.py`. If you copy only this folder into a new repository, the main
   file is `app/streamlit_app.py`.
4. Pick Python 3.12 and deploy. No secrets are needed.

All files here are under 50 MB, so no Git LFS is needed. Full steps are in
`docs/deployment.md` of the main repository.

The app runs on an offline dataset snapshot (latest AQI 30 November 2026, 23:00 IST).
Forecast models were trained on 2023-2024, validated on 2025, and tested on 2026.
Station-level data do not describe street-level or personal exposure.
