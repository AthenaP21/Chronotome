"""Shared vocabulary controls for guided and batch thematic analysis."""

from __future__ import annotations

import streamlit as st

from chronotome_core.lexical_stats import normalize_thesaurus, phrase_words
from chronotome_core.runner import DEFAULT_CONFIG


_ADJACENCY = {
    "source_adjacent": "Adjacent in the source",
    "filtered_tokens": "Adjacent after filtering",
}
_RANKING = {
    "term_frequency": "Occurrences (term frequency)",
    "document_frequency": "Papers (document frequency)",
}
_QUERY_MODES = {
    "exact_phrase": "Whole words and exact phrases",
    "constituent_words": "Individual words, even outside a query phrase",
    "wildcard": "Whole words and phrases with wildcards",
}


def parse_thesaurus_text(text: str, *, validate=normalize_thesaurus) -> dict[str, str]:
    """Read editable `label -> replacement` rows or pasted tab-separated rows."""
    rules = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if "\t" in line:
            parts = line.split("\t")
        else:
            parts = line.split("->")
        if len(parts) != 2 or not parts[0].strip():
            raise ValueError(f"Thesaurus line {number}: enter a label followed by -> and its replacement.")
        label, replacement = (" ".join(part.casefold().split()) for part in parts)
        if (label, replacement) == ("label", "replace by") and not rules:
            continue
        if label == replacement:
            raise ValueError(f"Thesaurus line {number}: the replacement is the same as the label.")
        if label in rules and replacement != rules[label]:
            raise ValueError(f"Thesaurus line {number}: “{label}” already has a different rule.")
        rules[label] = replacement
    validate(rules)
    return rules


def render_lexical_controls(
    prefix: str, *, query_enabled: bool, allow_comparison: bool = True,
) -> tuple[dict, str | None]:
    """Return stage kwargs; an invalid pasted thesaurus must prevent generation."""
    left, right = st.columns(2)
    mode = left.selectbox(
        "Which words form a phrase?", list(_ADJACENCY), format_func=_ADJACENCY.__getitem__,
        index=list(_ADJACENCY).index(DEFAULT_CONFIG["thematic_ngram_mode"]),
        key=f"{prefix}-adjacency",
        help="Adjacent in the source: removing ‘for’ from ‘network for intrusion detection’ does not "
             "create ‘network intrusion’. Adjacent after filtering: it can. Neither mode joins "
             "different sentences, fields or keyword entries.",
    )
    rank = right.selectbox(
        "Rank tables and size words by", list(_RANKING), format_func=_RANKING.__getitem__,
        index=list(_RANKING).index(DEFAULT_CONFIG["thematic_ranking"]),
        key=f"{prefix}-rank",
        help="A term repeated eight times in one paper has eight occurrences but appears in one paper. "
             "Both counts and the percentage of corpus papers are always reported.",
    )
    query_mode = "off"
    compare = False
    if query_enabled:
        query_mode = st.selectbox(
            "How should the search vocabulary be excluded?", list(_QUERY_MODES),
            format_func=_QUERY_MODES.__getitem__, key=f"{prefix}-query-mode",
            index=list(_QUERY_MODES).index(DEFAULT_CONFIG["thematic_query_mode"]),
            help="Exact: ‘machine learning’ leaves ‘virtual machine’ alone. Individual words: "
                 "removes ‘machine’ and ‘learning’ separately. Wildcards: ‘comput*’ can match "
                 "‘computer’ and ‘computing’, including inside a quoted phrase.",
        )
    if query_enabled and allow_comparison:
        compare = st.checkbox(
            "Compare results with and without query exclusions", key=f"{prefix}-sensitivity",
            value=DEFAULT_CONFIG["thematic_compare_query"],
            help="Counts the same papers twice with all other vocabulary settings fixed; "
                 "compares term frequencies and selected document co-occurrence links. "
                 "Excluding search terms changes the vocabulary, not which papers were retrieved.",
        )
    with st.expander("Protected expressions and thesaurus"):
        protected = st.text_area(
            "Expressions to keep despite individual noise words", key=f"{prefix}-protected",
            value="\n".join(DEFAULT_CONFIG["thematic_protected_phrases"]),
            placeholder="large language model\nopen access", height=100,
            help="Enter one expression per line. A word can stay in a protected expression "
                 "without being kept everywhere else.",
        )
        rule_text = st.text_area(
            "Term replacements or exclusions", key=f"{prefix}-thesaurus",
            value="\n".join(f"{term} -> {other}" for term, other in
                            (DEFAULT_CONFIG["thematic_thesaurus"] or {}).items()),
            placeholder="cnn -> convolutional neural network\ncyber security -> cybersecurity\npreliminary result ->",
            height=110,
            help="Use one original -> replacement per line, or paste two tab-separated columns "
                 "(label and replace by). Leave the replacement empty to exclude an expression. "
                 "Changes apply to analysis text, not the original records.",
        )
        protected_phrases = tuple(sorted({line.strip().casefold() for line in protected.splitlines() if line.strip()}))
        rules, error = {}, None
        try:
            for phrase in protected_phrases:
                phrase_words(phrase)
            rules = parse_thesaurus_text(rule_text)
        except ValueError as exc:
            error = str(exc)
            st.error(error)
    return {
        "ngram_mode": mode, "ranking": rank, "query_mode": query_mode, "compare_query": compare,
        "protected_phrases": protected_phrases,
        "thesaurus": rules,
    }, error
