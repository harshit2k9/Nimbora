"""Local explanation helpers for the Forecast page."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from nimbora.features.build_features import HUMAN_READABLE


def local_explanation(forecaster, feature_row: dict, horizon: int) -> pd.DataFrame:
    """SHAP attribution for one forecast row at a given horizon (cached by Streamlit)."""
    from nimbora.models.predict import local_attribution
    model = forecaster.models[horizon]
    best_iter = forecaster.info[horizon].get("best_iteration")
    x = np.array([[float(feature_row.get(c)) if feature_row.get(c) is not None else np.nan for c in forecaster.features]],
                 dtype=np.float32)
    attributions, base, pred = local_attribution(model, x, forecaster.features, best_iter)
    rows = []
    for f, v in attributions.items():
        val = feature_row.get(f)
        rows.append({"feature": f, "label": HUMAN_READABLE.get(f, f),
                     "value": None if val is None else round(float(val), 3),
                     "shap": round(float(v), 3)})
    df = pd.DataFrame(rows).sort_values("shap", key=lambda s: s.abs(), ascending=False)
    return df, base, pred


def render_local_explanation(df: pd.DataFrame, base: float, pred: float, horizon: int) -> None:
    st.markdown(f"**Local explanation (SHAP) for the +{horizon} h forecast**")
    top = df.head(12).iloc[::-1]
    st.bar_chart(top.set_index("label")["shap"], horizontal=True)
    pos = df[df["shap"] > 0].head(5)
    neg = df[df["shap"] < 0].head(5)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Strongest positive contributors**")
        for _, r in pos.iterrows():
            st.write(f"- {r['label']} ({r['value']}): +{r['shap']:.2f} AQI points")
    with c2:
        st.markdown("**Strongest negative contributors**")
        for _, r in neg.iterrows():
            st.write(f"- {r['label']} ({r['value']}): {r['shap']:.2f} AQI points")
    st.caption(f"Baseline model output {base:.1f}; prediction {pred:.1f}. SHAP values show how the model "
               "uses inputs. They describe association, not physical causation.")
