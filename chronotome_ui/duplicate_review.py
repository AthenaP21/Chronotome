"""Compare potential duplicates before committing the researcher's decisions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chronotome_core.duplicate_review import MERGE, SEPARATE
from chronotome_core.preprocessing import select_author_text


def _show(value) -> str:
    if pd.isna(value) or not str(value).strip():
        return "—"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _compare(records: pd.DataFrame) -> None:
    authors = select_author_text(records)
    for column, (uid, record) in zip(st.columns(2, border=True), records.iterrows()):
        column.markdown(f"#### {record['Primary Database']}")
        # Render imported text literally, including Markdown in titles and names.
        column.text(_show(record.get("Title")))
        column.text(_show(authors.at[uid]))
        pages = [_show(record.get(field)) for field in ("Start Page", "End Page")]
        location = "–".join(dict.fromkeys(value for value in pages if value != "—"))
        column.text(
            f"Year: {_show(record.get('Publication Year'))}   ·   Citations: {_show(record.get('Cited by'))}\n"
            f"DOI: {_show(record.get('DOI'))}\n"
            f"Source: {_show(record.get('Source Title'))}\n"
            f"Volume: {_show(record.get('Volume'))}   ·   Issue: {_show(record.get('Issue'))}\n"
            f"Pages: {location or '—'}   ·   Article: {_show(record.get('Article Number'))}\n"
            f"Files: {'; '.join(record['Source Files'])}"
        )
    with st.expander("Compare abstracts"):
        for column, (_, record) in zip(st.columns(2), records.iterrows()):
            column.markdown(f"**{record['Primary Database']}**")
            column.text(_show(record.get("Abstract")))


def render_duplicate_review(review: dict, *, key: str) -> dict[str, str]:
    """Keep decisions outside widget state so revisiting a pair never resets it."""
    pairs = review["pairs"]
    if pairs.empty:
        return {}
    papers = review["papers"]
    ids = pairs["Pair ID"].tolist()
    decisions_key, selector = f"{key}-decisions", f"{key}-pair"
    decisions = st.session_state.get(decisions_key, {})
    merged_ids = {k for k, action in decisions.items() if action == MERGE}

    st.markdown("### Potential duplicate review")
    st.caption(
        f"{review['automatic_count']:,} papers after automatic matching, before the year filter. "
        "Each pair comes from two different databases. "
        "Each abstract must have at least 20 distinct words. Shared words must account for "
        "at least 80% of the combined vocabulary (case-insensitive Jaccard similarity)."
    )
    st.progress(
        len(decisions) / len(ids),
        text=f"{len(decisions):,} of {len(ids):,} reviewed · {len(merged_ids):,} to merge · "
             f"{len(decisions) - len(merged_ids):,} to keep separate",
    )

    titles = papers["Title"].reindex(pairs["Left ID"]).tolist()

    def label(position):
        pair_id = ids[position]
        return f"{position + 1} · {decisions.get(pair_id, 'Not reviewed')} · {_show(titles[position])[:90]}"

    position = st.selectbox("Compare a pair", range(len(ids)), key=selector, format_func=label)
    pair = pairs.iloc[position]
    pair_id = ids[position]
    selected = [pair["Left ID"], pair["Right ID"]]
    st.text(f"{pair['Reason']}   ·   {pair['Abstract overlap']:.1%} abstract overlap")
    _compare(papers.loc[selected])

    merged = pairs["Pair ID"].isin(merged_ids - {pair_id})
    conflicts = merged & (pairs["Left ID"].isin(selected) | pairs["Right ID"].isin(selected))
    blocked = [str(n) for n, conflict in enumerate(conflicts, 1) if conflict]
    if blocked:
        st.info(f"Already marked for merging in pair {', '.join(blocked)}. "
                "Change that decision before merging here.")
    else:
        primary = papers.at[pair["Primary ID"], "Primary Database"]
        st.text(
            f"If merged: {primary} as primary   ·   Year: {_show(pair['Retained year'])}"
            f"   ·   DOI: {_show(pair['Retained DOI'])}"
        )
        st.caption("The record with more citations takes priority. Ties follow import order. "
                   "Both sources and their citation counts remain available.")

    def choose(action):
        updated = {**decisions, pair_id: action}
        st.session_state[decisions_key] = updated
        # Advance to the next unanswered pair, including any skipped via the selector.
        for offset in range(1, len(ids)):
            following = (position + offset) % len(ids)
            if ids[following] not in updated:
                st.session_state[selector] = following
                break

    for column, action in zip(st.columns(2), (MERGE, SEPARATE)):
        column.button(
            action, key=f"{key}-{pair_id}-{action}", width="stretch",
            type="primary" if decisions.get(pair_id) == action else "secondary",
            disabled=bool(blocked) and action == MERGE, on_click=choose, args=(action,),
        )
    return dict(decisions)
