"""Explore fitted topic assignments; send only cell counts until a cell is selected."""

from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.components.v1 import declare_component

from chronotome_core.topic_evidence import (
    agreement_counts, agreement_papers, topic_labels, topic_pair_counts, topic_pair_papers,
)


_matrix = declare_component("topic_evidence_matrix", path=str(Path(__file__).with_name("topic_matrix_component")))


def _cell(value, counts, pairs):
    if not isinstance(value, (tuple, list)) or len(value) != 2 or any(type(i) is not int for i in value):
        return None
    r, c = value
    if r not in counts.index or c not in counts.columns or (pairs and r == c):
        return None
    return r, c


def _select_cell(counts, rows, cols, *, key, pairs=False):
    label = "Co-occurrence" if pairs else "LDA ↓ / NMF →"
    selected = _cell(st.session_state.get(key), counts, pairs)
    value = _matrix(
        title="Shared papers by topic pair" if pairs else "Dominant LDA and NMF topic assignments",
        corner=label, pairs=pairs, selected=selected, default=None, key=key,
        rows=[{"id": int(i), "label": rows[i]} for i in counts.index],
        cols=[{"id": int(i), "label": cols[i]} for i in counts.columns],
        counts=counts.to_numpy(dtype=int).tolist(),
    )
    return _cell(value, counts, pairs)


def _show_papers(papers: pd.DataFrame, description: str, key: str):
    st.text(description)
    if papers.empty:
        st.caption("No papers in this cell.")
        return
    # Keep the entire match set accessible without sending thousands of rows to the browser.
    size = 100
    start = 0
    if len(papers) > size:
        page = st.number_input("Page of papers", min_value=1, max_value=(len(papers) + size - 1) // size,
                               value=1, key=key)
        start = (int(page) - 1) * size
        st.caption(f"Papers {start + 1:,}–{min(start + size, len(papers)):,} of {len(papers):,}")
    st.dataframe(papers.iloc[start:start + size], width="stretch", hide_index=True)


def _counts(slot, signature, calculate):
    """Keep only the latest small count matrix of each kind, not copies of the corpus."""
    cache = st.session_state.get(slot)
    if cache is None or cache[0] != signature:
        cache = (signature, calculate())
        st.session_state[slot] = cache
    return cache[1]


def render_topic_agreement(final: dict, fit_key: str):
    data = final["data"]
    st.markdown("#### Where do LDA and NMF agree?")
    st.caption("Each paper appears once. Read across an LDA row to see whether its papers stay together "
               "or split across NMF topics. Topic numbers do not correspond between models. Select a count to see the papers.")
    counts = _counts("_topic_agreement_counts", fit_key,
                     lambda: agreement_counts(data, final["best_k"], final["best_nmf_k"]))
    lda = topic_labels(final["tables"]["lda_topic_descriptions"], "LDA")
    nmf = topic_labels(final["tables"]["nmf_topic_descriptions"], "NMF")
    key = f"topic-agreement-{fit_key}"
    pair = _select_cell(counts, lda, nmf, key=key)
    if pair:
        r, c = pair
        papers = agreement_papers(data, r, c)
        _show_papers(papers, f"{lda[r]} × {nmf[c]} · {len(papers):,} papers", f"{key}-{r}-{c}")


def render_topic_pairs(final: dict, model: str, threshold: float, fit_key: str):
    data = final["data"]
    if model == "NMF" and "NMF_Relative_Weights" not in data:
        st.info("This fit predates saved NMF weights. Run automatic topic modeling once to enable NMF intersections.")
        return
    counts = _counts("_topic_pair_counts", (fit_key, model, threshold),
                     lambda: topic_pair_counts(data, model, threshold))
    if counts.empty:
        st.info(f"No papers have usable {model} topic weights.")
        return
    labels = topic_labels(final["tables"][f"{model.lower()}_topic_descriptions"], model)
    st.caption("Select a count to see papers above the threshold for both topics. "
               "A paper can appear in more than one pair; the diagonal is not a pair.")
    if not counts.to_numpy().any():
        st.info("No paper clears this cutoff for two topics. Lower the cutoff to inspect weaker connections.")
    key = f"topic-pairs-{fit_key}-{model}-{threshold:.2f}"
    pair = _select_cell(counts, labels, labels, key=key, pairs=True)
    if pair:
        a, b = pair
        papers = topic_pair_papers(data, model, threshold, a, b)
        _show_papers(papers, f"{labels[a]} × {labels[b]} · {len(papers):,} papers", f"{key}-{a}-{b}")
