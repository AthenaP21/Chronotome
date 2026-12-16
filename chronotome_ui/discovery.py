"""On-demand discovery reports for the current resolved collection."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.state import capability_blocker, guided_handoff, page_label, workflow_blocker


_TEXT = ("Processed_Text", "Lexical_Segments", "Combined_Raw_Text")
_TOPICS = ("Dominant_Topic", "NMF_Dominant_Topic", "Topic_Distribution", "NMF_Relative_Weights")


def discovery_data(papers: pd.DataFrame, state) -> pd.DataFrame:
    """Align optional thematic evidence by publication, never by row position or title."""
    frame = pd.DataFrame({name: papers[name] for name in papers
                          if name not in ("Cited References Raw", "Cited Reference Count")}, copy=False)
    if "Chronotome_ID" not in frame or not frame["Chronotome_ID"].is_unique:
        return frame
    ids = frame["Chronotome_ID"]
    for stage, columns in (("thematic_preprocessing_results", _TEXT), ("final_topic_model_results", _TOPICS)):
        result = state.get(stage) or {}
        source = result.get("data")
        if source is None or "Chronotome_ID" not in source or len(ids) != len(source):
            continue
        index = pd.Index(source["Chronotome_ID"])
        if not index.is_unique or index.hasnans:
            continue
        positions = index.get_indexer(ids)
        if (positions < 0).any():
            continue
        for column in columns:
            if column in source:
                frame[column] = source[column].array.take(positions)
        if "Lexical_Segments" in columns and "Lexical_Segments" in source:
            frame.attrs["ngram_mode"] = source.attrs.get(
                "ngram_mode", result.get("lexical_settings", {}).get("ngram_mode", "source_adjacent"),
            )
            for name in ("concept_priority", "concept_endings"):
                if name in source.attrs:
                    frame.attrs[name] = source.attrs[name]
    return frame


def render_discovery():
    papers, _, source = guided_handoff("Research discovery")
    st.title("Research discovery")
    if papers is None:
        st.info(f"Complete {source} first.")
        return
    ingestion = st.session_state.get("ingestion_results") or {}
    linked = ingestion.get("linked_tables", {})
    from .database_sensitivity import render_database_sensitivity
    from .diversity import render_diversity
    from .lineages import render_lineages
    from .partnerships import render_partnerships
    from .radar import render_radar

    st.caption(f"{len(papers):,} publications from {source}. Run each report separately.")
    data = discovery_data(papers, st.session_state)
    missing_institutions = capability_blocker("Institutional analysis")
    st.header("1. Research partnerships")
    if missing_institutions:
        st.info(missing_institutions)
    else:
        render_partnerships(data, key="discovery-partners")

    st.divider()
    st.header("2. Database sensitivity")
    st.caption("Compare publication counts, rankings and collaboration links across databases and the combined corpus.")
    render_database_sensitivity(papers, ingestion=ingestion, key="discovery-databases")

    st.divider()
    st.header("3. Emerging research radar")
    st.caption("Find periods when a term, concept, topic, author, institution, country or journal accounted for an unusually large share of papers.")
    if "Lexical_Segments" not in data or data.attrs.get("ngram_mode") == "filtered_tokens":
        st.caption("For concept mapping in radar and lineages, run Thematic analysis with “Adjacent in the source”.")
    render_radar(data, key="discovery-radar")

    st.divider()
    st.header("4. Research lineages")
    st.caption("Trace how groups of related terms, concepts or keywords persist, split or merge between periods.")
    render_lineages(data, key="discovery-lineages")

    st.divider()
    st.header("5. Knowledge diversity")
    st.caption("Measure how widely publications are distributed across categories within one classification system.")
    render_diversity(papers, linked_tables=linked, key="discovery-diversity")

    st.divider()
    st.markdown("#### Where next?")
    if not missing_institutions:
        st.caption("To inspect the network backbone, open a map and turn on Explore this network.")
    destinations = ("Institutional analysis", "Regional analysis", "Thematic analysis")
    for col, destination in zip(st.columns(len(destinations)), destinations):
        if col.button(page_label(destination), disabled=bool(workflow_blocker(destination)),
                      key=f"discovery-to-{destination}", width="stretch"):
            navigate_to_page(destination)
