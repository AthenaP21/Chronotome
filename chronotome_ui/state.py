"""Session-state lifecycle helpers for bounded-memory analytical handoffs."""

from __future__ import annotations

import gc
import hashlib
from collections.abc import Mapping

import pandas as pd
import streamlit as st


_PAGE_LABELS = {
    "Geographic analysis": "Countries & collaboration",
    "Advanced analyses": "Citation & source analyses",
    "Institutional analysis": "Institutional networks",
    "Regional analysis": "Regional networks",
}


def page_label(page: str) -> str:
    """Keep button text independent of stored page IDs and readiness keys."""
    return _PAGE_LABELS.get(page, page)


def readiness_for_display(report) -> pd.DataFrame:
    """Use sidebar names without changing the keys used to enable analyses."""
    table = pd.DataFrame(report)
    return table.assign(Analysis=table["Analysis"].map(page_label))


_STAGE_OUTPUTS = {
    "ingestion": ("ingestion_results", "processed_data", "ingestion_result_signature",
                  "Data ingestion", None),
    "entity": ("entity_resolution_results", "article_summary", "entity_resolution_signature",
               "Entity resolution", None),
    "affiliations": ("entity_resolution_results", "affiliations", "entity_resolution_signature",
                     "Entity resolution", "Country_Standardized"),
    "corpus": ("corpus_bibliometrics_results", "data", "corpus_bibliometrics_signature",
               "Corpus & production", "MNCS"),
    "geographic": ("geographic_analysis_results", "data", "geographic_analysis_signature",
                   "Geographic analysis", None),
    "thematic": ("thematic_preprocessing_results", "data", "thematic_preprocessing_signature",
                 "Thematic analysis", "Processed_Text"),
}

_CLEAN_HANDOFFS = ("geographic", "corpus", "entity")
_HANDOFFS = {
    "Entity resolution": (("ingestion",), "Data ingestion"),
    "Corpus & production": (("entity",), "Entity resolution"),
    "Geographic analysis": (("corpus",), "Corpus & production"),
    "Advanced analyses": (("geographic",), "Geographic analysis"),
    "Thematic analysis": (_CLEAN_HANDOFFS, "Entity resolution"),
    "VOS term mapping": (("thematic",), "Thematic analysis"),
    "Institutional analysis": (_CLEAN_HANDOFFS, "Entity resolution"),
    "Regional analysis": (("affiliations",), "Entity resolution"),
    "Research discovery": (("entity",), "Entity resolution"),
}


def guided_handoff(page: str, state: Mapping | None = None) -> tuple[pd.DataFrame | None, object, str]:
    """Return the current completed input, its identity, and its source label without copying it."""
    state = st.session_state if state is None else state
    sources, prerequisite = _HANDOFFS[page]
    if page == "Advanced analyses" and capability_blocker("Geographic analysis", state):
        # A corpus without geographic metadata may still support citation or source reports.
        sources, prerequisite = ("corpus",), "Corpus & production"
    for source in sources:
        result_key, data_key, signature_key, label, required_column = _STAGE_OUTPUTS[source]
        result = state.get(result_key)
        data = result.get(data_key) if isinstance(result, Mapping) else None
        if not isinstance(data, pd.DataFrame) or data.empty:
            continue
        if required_column and required_column not in data:
            continue
        return data, (source, state.get(signature_key), id(data)), page_label(label)
    return None, None, prerequisite


def capability_blocker(page: str, state: Mapping | None = None) -> str | None:
    """Explain a data limitation separately from a missing workflow step."""
    state = st.session_state if state is None else state
    resolved = state.get("entity_resolution_results") or {}
    if "limitations" in resolved:
        return resolved["limitations"].get(page)
    return (state.get("ingestion_results") or {}).get("limitations", {}).get(page)


def workflow_blocker(page: str, state: Mapping | None = None) -> str | None:
    """Name the prerequisite to complete before opening a guided analysis."""
    if page not in _HANDOFFS:
        return None
    if capability_blocker(page, state):
        return "Data ingestion"
    data, _, prerequisite = guided_handoff(page, state)
    return prerequisite if data is None else None


def upload_signature(files):
    """Use content to distinguish replacement uploads with the same name."""
    return tuple((item.name, hashlib.sha256(item.getvalue()).hexdigest()) for item in files)


_GROUPS = {
    "entity": (
        "entity_resolution_results", "entity_resolution_signature", "entity_cleaning_decisions",
        "entity_cleaning_lookup", "entity_cleaning_preview", "entity_resolution_notice",
        "entity_joint_committed_names",
    ),
    "corpus": (
        "corpus_bibliometrics_results", "corpus_bibliometrics_signature",
    ),
    "geographic": (
        "geographic_analysis_results", "geographic_analysis_signature",
        "geographic_case_result", "geographic_case_token",
    ),
    "advanced": (
        "advanced_component_results", "advanced_components_signature", "_advanced_current_figures",
    ),
    "thematic": (
        "thematic_preprocessing_results", "thematic_preprocessing_signature",
        "topic_evaluation_results", "topic_evaluation_signature",
        "final_topic_model_results", "advanced_thematic_results",
        "advanced_thematic_signature", "thematic_model_dataset_signature", "automatic_topic_model_signature",
        "_thematic_term_variant_review", "_thematic_fit_id", "_topic_agreement_counts", "_topic_pair_counts",
    ),
    "term_mapping": ("term_mapping_results", "term_mapping_signature", "term_mapping_preview", "concept_review_preview"),
    "institutional": (
        "institutional-analysis-cache", "institutional-analysis-results",
        "institutional-active-signature",
        "institutional-community-cache", "institutional-view",
    ),
    "institutional_topics": ("institutional-topic-cache",),
    "regional": ("regional-analysis-result", "regional-network-previews"),
    "full": (
        "full_workflow_results", "full_workflow_signature",
    ),
}

_AFTER_GEOGRAPHY = ("advanced", "thematic", "term_mapping", "institutional", "institutional_topics")
_AFTER_CORPUS = ("geographic", *_AFTER_GEOGRAPHY)
_AFTER_ENTITY = ("corpus", *_AFTER_CORPUS, "regional")
_DEPENDENTS = {
    "ingestion": ("entity", *_AFTER_ENTITY, "full"),
    "entity_review": _AFTER_ENTITY,
    "corpus": _AFTER_CORPUS,
    "geographic": _AFTER_GEOGRAPHY,
    "thematic": ("term_mapping", "institutional_topics"),
}


def clear_discovery_state() -> None:
    """Release reports and evidence derived from an earlier corpus or topic fit."""
    for key in list(st.session_state):
        if key.startswith("discovery-"):
            st.session_state.pop(key, None)


def clear_downstream_state(after_stage: str) -> None:
    """Drop stale results after a newly completed upstream stage."""
    dependents = _DEPENDENTS.get(after_stage)
    if dependents is None:
        return
    clear_discovery_state()
    for group in dependents:
        for key in _GROUPS[group]:
            st.session_state.pop(key, None)
    gc.collect()
