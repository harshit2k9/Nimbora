---
title: Nimbora
emoji: 🌤️
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.40.0
app_file: app/streamlit_app.py
pinned: false
---

# Nimbora - India air-quality intelligence (app bundle)

This folder is a slim, self-contained deployment bundle for the Nimbora Streamlit app.
It contains the saved forecast models, compact app data tables and metrics, but not the
training pipeline, the 1.2 GB feature matrix or the raw bulk data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Deploy free

- **Hugging Face Spaces:** create a new Space (SDK: Streamlit, free CPU), upload the contents
  of this folder to the Space repository, and the Space starts automatically.
- **Streamlit Community Cloud:** push this folder to a public GitHub repository and choose
  `app/streamlit_app.py` as the main file. All files here are under 50 MB, so no Git LFS is needed.

The app runs on an offline dataset snapshot (latest AQI 30 November 2026, 23:00 IST).
Forecast models were trained on 2023-2024, validated on 2025, and tested on 2026.
Station-level data do not describe street-level or personal exposure.
