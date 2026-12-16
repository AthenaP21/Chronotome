"""Inputs and compact downloads for the two longitudinal discovery reports."""

from io import BytesIO
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import streamlit as st

from chronotome_core.discovery_terms import ENTITY_FIELDS, VOCABULARY_ENTITIES
from chronotome_core.export import dataframe_csv
from chronotome_core.lineages import MATCHING_MODES, MATCHING_PRESETS, resolve_matching


ENTITY_LABELS = {
    "terms": "Lexical analysis · words and n-grams", "concepts": "Concept mapping · non-overlapping phrases",
    "keywords": "Author and indexed keywords",
    "authors": "Authors", "institutions": "Institutions", "countries": "Countries",
    "journals": "Journals and sources", "lda": "LDA topics", "nmf": "NMF topics",
}


def parse_periods(text):
    """Read comma-separated inclusive ranges or individual publication years."""
    periods = []
    for pair in text.split(","):
        match = re.fullmatch(r"\s*(\d{1,4})\s*(?:[-–]\s*(\d{1,4}))?\s*", pair)
        if not match:
            raise ValueError("Separate periods with commas, e.g. 2010–2014, 2015–2019, 2020–2024.")
        periods.append((int(match[1]), int(match[2] or match[1])))
    return tuple(periods)


def lineage_matching(key):
    """Collect the same matching settings for guided and batch lineages."""
    mode = st.radio("Matching mode", MATCHING_MODES, format_func=str.capitalize, horizontal=True,
                    key=key + "-matching-mode",
                    help="Primary links pair themes one to one. Secondary links show splits or mergers "
                         "and must connect to a theme with a primary link between the same periods.")
    settings = {"matching_mode": mode}
    if mode == "custom":
        a, b = st.columns(2)
        primary, secondary = MATCHING_PRESETS["standard"]
        settings["primary_threshold"] = a.number_input(
            "Primary minimum similarity", .001, 1., primary, step=.01, format="%.3f", key=key + "-primary")
        settings["secondary_threshold"] = b.number_input(
            "Secondary minimum similarity", .001, 1., secondary, step=.01, format="%.3f", key=key + "-secondary")
        resolve_matching(**settings)
    else:
        primary, secondary = MATCHING_PRESETS[mode]
        note = " Inspect the shared terms before interpreting weaker links." if mode == "exploratory" else ""
        st.caption(f"Minimum similarity: {primary:.2f} for primary links, {secondary:.2f} for secondary links.{note}")
    return settings


def concept_length(column, key):
    length = column.selectbox("Maximum words per concept", (2, 3, 4), index=1, key=key + "-concept-length")
    st.caption("All years use one vocabulary. Protected phrases take priority, then the longest matching "
               "phrases. Each concept counts once per paper. Individual words count only outside phrases.")
    return length


def discovery_units(data, key, *, words_only=False):
    def available(column):
        if column not in data:
            return False
        if column in ("Institutions_Extracted", "Countries_Extracted"):
            return any(isinstance(v, (tuple, list, set)) and len(v) for v in data[column].array)
        return data[column].notna().any()

    choices = [name for name, fields in ENTITY_FIELDS.items()
               if (not words_only or name in VOCABULARY_ENTITIES)
               and (name != "concepts" or data.attrs.get("ngram_mode") != "filtered_tokens")
               and any(map(available, fields))]
    if not choices:
        st.info("No usable text or keywords." if words_only else "No dated research metadata to explore.")
        return None, None
    left, right = st.columns(2)
    entity = left.selectbox("Track", choices, format_func=ENTITY_LABELS.__getitem__, key=key + "-entity")
    ngram = 1
    if entity == "concepts":
        ngram = concept_length(right, key)
    elif entity == "terms":
        ngram = right.selectbox("Words per term", (1, 2, 3, 4), key=key + "-ngram")
        if "Lexical_Segments" in data or "Processed_Text" in data:
            st.caption("Source: cleaned text from Thematic analysis.")
        else:
            st.caption("Source: adjacent words in titles and abstracts, excluding English stopwords.")
    return entity, ngram


def report_zip(result, name, svg):
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as files:
        settings = dict(result["metadata"])
        if "warnings" in result:
            settings["notes"] = result["warnings"]
        files.writestr("settings.json", json.dumps(settings, indent=2))
        for field, frame in result.items():
            if isinstance(frame, pd.DataFrame):
                files.writestr(field + ".csv", dataframe_csv(frame))
        if svg:
            files.writestr(name + ".svg", svg)
    return archive.getvalue()
