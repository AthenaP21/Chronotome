"""Citation count selection shared by the guided and batch workflows."""

import streamlit as st

from chronotome_core.citation_sources import SOURCE_LABELS


def render_citation_source(key: str, providers: tuple[str, ...], *, default: str = "primary") -> str:
    """Offer only databases with recorded counts, without changing primary records."""
    if not providers:
        return "primary"
    choices = ("primary", *providers, "maximum", "comparison")
    selected = st.selectbox(
        "Citation source", choices, index=choices.index(default) if default in choices else 0,
        format_func=SOURCE_LABELS.__getitem__, key=key,
        help="Choose the citation count to use for each paper. Counts from different databases are never added.",
    )
    if selected == "comparison":
        st.caption("Compare citations and MNCS by source. Other reports use the primary record’s citation count.")
    elif selected == "maximum":
        st.caption("Each paper uses its highest recorded citation count across all sources.")
    elif selected in providers:
        st.caption(f"Papers without a count from {selected} remain in the corpus but not in citation averages.")
    return selected
