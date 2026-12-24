"""Small UI helpers for metrics, badges and banners."""
from __future__ import annotations

import streamlit as st

from nimbora.utils.aqi import CATEGORY_ICONS, CATEGORY_ADVICE


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def badge(label: str) -> str:
    colors = {
        "current": "#1b7f3b", "delayed": "#b26a00", "stale": "#b3261e", "unavailable": "#5f6368",
        "Good": "#1b7f3b", "Satisfactory": "#5a8f1e", "Moderate": "#b26a00",
        "Poor": "#c45000", "Very Poor": "#b3261e", "Severe": "#7a0b0b",
        "high": "#b3261e", "moderate": "#c45000", "low": "#8a6d00", "normal": "#1b7f3b",
    }
    icon = CATEGORY_ICONS.get(label, "●")
    color = colors.get(label.lower(), colors.get(label, "#1f3b57"))
    return (f"<span style='background:{color};color:white;padding:2px 10px;border-radius:12px;"
            f"font-size:0.85rem;font-weight:600'>{icon} {label}</span>")


def category_advice(category: str) -> str:
    return CATEGORY_ADVICE.get(category, "No health advice is available for this category.")


def disclaimer(text: str) -> None:
    st.info(text, icon="ℹ️")
