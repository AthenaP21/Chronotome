"""Vocabulary choices shared by guided and batch thematic analysis."""

import streamlit as st

from chronotome_core.vocabulary import DEFAULT_SOURCES, VOCABULARY_SOURCES, vocabulary_frame


_STANDARD = "Titles, abstracts and keywords"
_CUSTOM = "Custom combination"
_PRESETS = {
    _STANDARD: DEFAULT_SOURCES,
    "Author terminology": ("Author Keywords",),
    "Database-indexed terminology": ("Keywords Plus", "Scopus Indexed Keywords"),
    "Controlled vocabularies": ("MeSH", "Fields of Research", "SDGs"),
    "OpenAlex-generated terminology": ("OpenAlex Keywords", "OpenAlex Topics", "Primary OpenAlex Topic"),
    "Titles and abstracts": ("Title", "Abstract"),
}


def _label(field):
    return "WoS Keywords Plus" if field == "Keywords Plus" else field


def render_vocabulary_sources(prefix, available=VOCABULARY_SOURCES):
    """Return None for standard settings, a tuple for custom settings, or () if invalid."""
    mode = st.selectbox("Vocabulary source", [*_PRESETS, _CUSTOM], key=f"{prefix}-vocabulary")
    if mode == _CUSTOM:
        selected = tuple(st.multiselect(
            "Fields to include", available, key=f"{prefix}-vocabulary-fields",
            format_func=_label, placeholder="Choose one or more sources",
        ))
        if not selected:
            st.warning("Choose at least one field for the thematic analysis.")
            return ()
    else:
        selected = tuple(field for field in _PRESETS[mode] if field in available)
        if not selected:
            st.warning("This dataset has no terms from that source. Choose another source.")
            return ()
        st.caption("Included fields: " + " · ".join(map(_label, selected)))
    return None if mode == _STANDARD else selected


def thematic_context_data(preprocessing):
    """Keep concordances within the selected vocabulary, including on the VOS page."""
    data = preprocessing["data"]
    fields = preprocessing.get("lexical_settings", {}).get("text_fields")
    if not fields or (set(fields) <= set(DEFAULT_SOURCES)
                      and set(fields) == set(VOCABULARY_SOURCES).intersection(data.columns)):
        return data
    if "term_context_data" not in preprocessing:
        linked = st.session_state.get("ingestion_results", {}).get("linked_tables")
        context = vocabulary_frame(data, linked, fields)
        for field in ("Lexical_Segments", "Processed_Text"):
            context[field] = data[field]
        preprocessing["term_context_data"] = context
    return preprocessing["term_context_data"]
