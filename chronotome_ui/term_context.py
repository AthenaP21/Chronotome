"""A shared, paginated concordance for the word clouds, variant review and VOS map."""

from __future__ import annotations

from hashlib import sha256
from html import escape
import weakref

import pandas as pd
import streamlit as st

from chronotome_core.term_context import ConceptPattern, context_pattern, find_term_context, original_excerpts


def highlighted_excerpt(text, pattern):
    """Only our mark elements are HTML; titles, abstracts and matches are always escaped."""
    pieces, start = [], 0
    for match in pattern.finditer(text):
        pieces.extend((escape(text[start:match.start()]), "<mark>", escape(match.group()), "</mark>"))
        start = match.end()
    return "".join(pieces) + escape(text[start:])


def _matches(data, pattern, scope, processed_term, exact_keyword, pattern_key):
    # Do not hash the corpus or copy its text into a global cache on chart selections.
    cache = st.session_state.setdefault("_recent_term_context", [])
    for reference, saved_pattern, saved_scope, saved_term, found in cache:
        if (reference() is data and saved_pattern == pattern_key
                and saved_scope == (scope, exact_keyword) and saved_term == processed_term):
            return found
    found = find_term_context(data, pattern, source_fields=scope, processed_term=processed_term, exact_keyword=exact_keyword)
    cache[:] = [entry for entry in cache if entry[0]() is not None][-3:]
    cache.append((weakref.ref(data), pattern_key, (scope, exact_keyword), processed_term, found))
    return found


def _metadata(row, position):
    items = [f"Paper {position + 1:,}"]
    for field in ("Publication Year", "DOI"):
        value = row.get(field)
        if pd.api.types.is_scalar(value) and pd.notna(value) and str(value).strip():
            items.append(escape(str(value)))
    return " · ".join(items)


def render_term_context(data, term, *, key, term_merges=None, source_fields=None, surface_forms=None,
                        phrase_aliases=None, use_processed=False, exact_keyword=False, papers=None, concept_index=None):
    """Show original prose and, separately, papers with the term in keywords only."""
    if concept_index is None:
        pattern = context_pattern(term, term_merges, surface_forms, phrase_aliases)
        pattern_key = pattern.pattern
    else:
        pattern = ConceptPattern(term, concept_index, term_merges, surface_forms, phrase_aliases)
        # The map key includes its phrase settings. Do not retain the index in the cache.
        pattern_key = (key, term, pattern.literal.pattern)
    scope = None if source_fields is None else tuple(source_fields)
    matches = _matches(data, pattern, scope, term if use_processed else None, exact_keyword, pattern_key)
    heading = "Concept in context" if concept_index is not None else "Words in context"
    st.html(f"<strong>{heading}: {escape(term)}</strong>")
    st.caption(
        f"{len(matches.sentences):,} papers with a title or abstract match · "
        f"{len(matches.keywords_only):,} with a keyword match only"
    )
    if not matches.sentences and not matches.keywords_only:
        if concept_index is not None:
            st.info("No original wording could be matched to this concept in the selected fields.")
            return
        st.info(
            "No matching original wording was found. A label may be normalized or may join "
            "words that were separated before filtering."
        )
        return
    signature = sha256(repr((pattern_key, scope, exact_keyword, id(data))).encode()).hexdigest()[:16]
    for label, positions, keywords_only in (
        ("Titles and abstract sentences", matches.sentences, False),
        ("Keyword-only matches", matches.keywords_only, True),
    ):
        if not positions:
            continue
        st.caption(label)
        pages = (len(positions) + 4) // 5
        page = st.number_input(
            f"{label} · page (of {pages:,})", 1, pages, 1, key=f"{key}-{signature}-{keywords_only}-page",
        ) if pages > 1 else 1
        for position in positions[(page - 1) * 5:page * 5]:
            row = data.iloc[position]
            excerpts = original_excerpts(row, pattern, keywords_only=keywords_only,
                                         exact_keyword=exact_keyword, source_fields=scope)
            paper = papers.iloc[position] if papers is not None else row
            title = paper.get("Title")
            lines = [f"<small>{_metadata(paper, position)}</small>"]
            if "Title" not in excerpts and isinstance(title, str) and title.strip():
                lines.append(f"<strong>{escape(title)}</strong>")
            lines.extend(
                f"<b>{field}:</b> {highlighted_excerpt(excerpt, pattern)}" for field, excerpt in excerpts.items()
            )
            st.html("<p>" + "<br>".join(lines) + "</p>")
