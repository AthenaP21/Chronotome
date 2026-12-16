"""Optional guided review of author, institution, and keyword mappings."""

from __future__ import annotations

import streamlit as st

from chronotome_core.cleaning_review import (
    CLEANING_FIELDS, CleaningDecision, find_cleaning_values, preview_cleaning_decision,
)


def _choose_original() -> None:
    selection = st.session_state.get("entity-cleaning-value-match")
    if selection:
        st.session_state["entity-cleaning-original"] = selection
        st.session_state.pop("entity_cleaning_preview", None)


def render_cleaning_review(
    result: dict, signature: tuple, decisions: tuple[CleaningDecision, ...],
) -> tuple[CleaningDecision, ...] | None:
    """Return a changed decision history only after an explicit apply or undo."""
    preview_key = "entity_cleaning_preview"
    lookup_key = "entity_cleaning_lookup"
    with st.expander("Review author, institution and keyword mappings"):
        st.caption(
            "Merge different names for the same author or institution, or standardize a keyword. "
            "Chronotome matches whole entries, ignoring letter case and extra spaces. "
            "These edits apply to the dataset used in later analyses."
        )
        kind = st.selectbox("Field to clean", list(CLEANING_FIELDS), key="entity-cleaning-kind")
        with st.form("entity-cleaning-search"):
            search_left, search_right = st.columns([3, 1], vertical_alignment="bottom")
            query = search_left.text_input("Find an existing value", placeholder="Enter part of a name or keyword")
            searched = search_right.form_submit_button("Find values")
        if searched:
            st.session_state.pop("entity-cleaning-value-match", None)
            st.session_state.pop(lookup_key, None)
            if len(query.strip()) < 2:
                st.info("Enter at least two characters to find existing values.")
            else:
                values, more = find_cleaning_values(result["article_summary"], kind, query)
                st.session_state[lookup_key] = signature, kind, values, more
        lookup = st.session_state.get(lookup_key)
        if lookup and lookup[:2] == (signature, kind):
            _, _, values, more = lookup
            if values:
                st.selectbox(
                    "Matching values", values, index=None, key="entity-cleaning-value-match",
                    placeholder="Select a value to copy into Current value", on_change=_choose_original,
                )
                if more:
                    st.caption("Showing up to 20 matches. Narrow the search to see a specific value.")
            else:
                st.info("No values matched. Try searching for a shorter part of the name or keyword.")

        with st.form("entity-cleaning-candidate"):
            left, right = st.columns(2)
            original = left.text_input(
                "Current value", key="entity-cleaning-original",
                help="Enter one whole name or keyword as it appears in the article dataset.",
            )
            replacement = right.text_input(
                "Replace with",
                help="Use the spelling you want to keep. Existing entries with that name also adopt this casing and spacing.",
            )
            submitted = st.form_submit_button("Preview affected articles")
        if submitted:
            st.session_state.pop(preview_key, None)
            try:
                decision = CleaningDecision(kind, original, replacement)
                count, examples = preview_cleaning_decision(result["article_summary"], decision)
                st.session_state[preview_key] = signature, decision, count, examples
            except ValueError as exc:
                st.warning(str(exc))
        preview = st.session_state.get(preview_key)
        if preview and preview[0] == signature:
            _, decision, count, examples = preview
            if count:
                st.caption(f"{decision.kind}: {decision.original} → {decision.replacement}")
                st.markdown(f"**{count:,} affected {'article' if count == 1 else 'articles'}**")
                if len(examples) < count:
                    st.caption(f"Showing {len(examples):,} examples.")
                st.dataframe(examples, hide_index=True, width="stretch")
                if decision.kind == "Author":
                    st.caption("Author analyses use full names when available, and abbreviated names otherwise.")
                if st.button("Apply reviewed mapping", key="entity-cleaning-apply", type="primary"):
                    return (*decisions, decision)
            else:
                st.info("No article values would change. Check the current spelling in the article-level summary.")

        if decisions:
            st.markdown("#### Applied mappings")
            st.dataframe(result["cleaning_decisions"], hide_index=True, width="stretch")
            download, undo = st.columns(2)
            download.download_button(
                "Download cleaning decisions", result["exports"]["cleaning_decisions.json"],
                file_name="cleaning_decisions.json", mime="application/json", key="entity-cleaning-download",
            )
            if undo.button("Undo last mapping", key="entity-cleaning-undo"):
                return decisions[:-1]
    return None
