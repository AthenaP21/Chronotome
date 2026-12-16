"""Shared choices for concept maps and overlapping lexical maps."""

import streamlit as st

from chronotome_core.map_term_sources import canonical_label


def describe_map_units(source: str) -> None:
    if source == "concepts":
        st.caption(
            "Count a retained phrase such as “artificial intelligence” as one concept. "
            "Its words can still appear on the map when used separately."
        )
    elif source == "lexical":
        st.caption(
            "Count overlapping words and phrases retained in Thematic analysis. "
            "One mention of “artificial intelligence” can contribute to all three terms."
        )


def concept_options(prefix: str) -> dict:
    maximum = st.selectbox("Maximum words per concept", (2, 3, 4), index=1, key=f"{prefix}-concept-length")
    raw = st.text_area(
        "Phrases to split (optional)", height=80, key=f"{prefix}-split-phrases",
        help="Enter one normalized phrase per line. Its words and shorter phrases can count separately. "
             "This affects only the map, not the lexical frequency tables.",
        placeholder="artificial intelligence",
    )
    phrases = {canonical_label(line) for line in raw.splitlines() if line.strip()}
    return {"ngram_range": (1, maximum), "split_phrases": tuple(sorted(phrases))}
