"""Compare the original SVG figures of completed research network analyses."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from chronotome_ui.figure_preview import render_svg
from chronotome_ui.state import guided_handoff


_PREVIEW_KEY = "regional-network-previews"
_PREVIEW_LIMIT = 8
_GLOBAL_LABELS = {
    "Global_All": "Global · All publications",
    "Global_MCP": "Global · Multi-country publications (MCP)",
    "Global_SCP": "Global · Single-country domestic production (SCP)",
}


def _regional_previews(dataset_signature) -> dict:
    stored = st.session_state.get(_PREVIEW_KEY)
    if stored is None or stored["dataset_signature"] != dataset_signature:
        stored = {"dataset_signature": dataset_signature, "previews": {}}
        st.session_state[_PREVIEW_KEY] = stored
    return stored["previews"]


def remember_regional_network(dataset_signature, signature, label: str, svg: bytes | None) -> None:
    """Keep recent comparable figures, without retaining results or rerunning them."""
    previews = _regional_previews(dataset_signature)
    previews.pop(signature, None)
    if svg:
        previews[signature] = (label, svg)
    while len(previews) > _PREVIEW_LIMIT:
        previews.pop(next(iter(previews)))


def _global_previews() -> dict:
    """Reuse global maps only when they were built from the current handoff."""
    _, dataset_signature, _ = guided_handoff("Institutional analysis")
    if dataset_signature is None:
        return {}
    previews = {}
    cache = st.session_state.get("institutional-analysis-cache", {})
    for scope, label in _GLOBAL_LABELS.items():
        entry = cache.get(scope)
        if not entry or entry.get("dataset_signature") != dataset_signature:
            continue
        exports = entry.get("result", {}).get("exports", {})
        svg = next((
            content for path, content in exports.items()
            if path.startswith("Plots/Collaboration_Network_Top_") and path.endswith(f"_{scope}.svg")
        ), None)
        if svg:
            previews[("global", scope)] = (label, svg)
    return previews


def render_research_network_comparison(dataset_signature) -> None:
    st.header("Compare research networks")
    previews = {**_global_previews(), **_regional_previews(dataset_signature)}
    if len(previews) < 2:
        st.info("Generate two regional or global collaboration maps to see them side by side.")
        return

    options = list(previews)
    label_counts = Counter(label for label, _ in previews.values())
    labels = {
        key: f"{label} · Map {position}" if label_counts[label] > 1 else label
        for position, (key, (label, _)) in enumerate(previews.items(), start=1)
    }
    controls = st.columns(2)
    first = controls[0].selectbox(
        "First network", options, format_func=labels.__getitem__,
        key="research-networks-compare-first",
    )
    second = controls[1].selectbox(
        "Second network", options, index=1, format_func=labels.__getitem__,
        key="research-networks-compare-second",
    )
    if first == second:
        st.info("Choose two different research networks.")
        return
    figures = st.columns(2)
    for column, option in zip(figures, (first, second)):
        with column:
            render_svg(previews[option][1])
