"""Explore metadata supporting individual institutional suggestions."""

import streamlit as st

from chronotome_core.export import dataframe_csv
from chronotome_core.network_periods import publication_year
from chronotome_core.partnerships import discover_partnerships, institution_counts, partnership_papers
from chronotome_ui.discovery_controls import report_zip


def _download(result):
    return report_zip({"metadata": result["metadata"], **result["tables"]}, "research_partners", None)


def render_partnerships(data, *, key):
    st.write("Find institutions working on similar questions without a joint paper in this dataset. "
             "These are leads to investigate, not predictions.")
    if "Institutions_Extracted" not in data:
        st.info("Partnership discovery needs resolved institutional affiliations.")
        return
    years = sorted({year for value in data.get("Publication Year", []) if (year := publication_year(value))})
    cutoff = None
    if st.toggle("Historical backtest", disabled=len(years) < 2, key=key + "-historical",
                 help="Compare suggestions with later joint papers. Requires at least two publication years."):
        cutoff = st.selectbox("Use papers published through", years[:-1], index=len(years) - 2,
                              key=key + "-cutoff")
        st.caption("Later papers are used only to check links. Undated papers, full-corpus text cleaning "
                   "and fitted topics are excluded from this test.")
    left, middle, right = st.columns(3)
    minimum = left.number_input("Minimum papers per candidate", 1, 1000, 2, key=key + "-minimum")
    top = middle.number_input("Maximum suggestions", 1, 100, 10, key=key + "-top")
    maximum = right.number_input("Institutions per paper, at most", 2, 500, 50, key=key + "-maximum")
    scope = cutoff, maximum
    if st.session_state.get(key + "-scope") != scope:
        counts = institution_counts(data, cutoff_year=cutoff, max_institutions_per_paper=maximum)
        st.session_state[key + "-counts"] = dict(sorted(counts.items(), key=lambda p: (-p[1], p[0])))
        st.session_state[key + "-scope"] = scope
    counts = st.session_state[key + "-counts"]
    if not counts:
        st.info("No eligible institutions in this selection.")
        return
    focus = st.selectbox("Research institution", list(counts), format_func=lambda n: f"{n} ({counts[n]:,})",
                         key=key + "-focus")
    with st.expander("How suggestions are ranked"):
        st.write("Any earlier joint publication credit excludes a pair, even on a large consortium paper. "
                 "Only eligible affiliations contribute to the profiles.")
        st.write("The score averages the available signals for the chosen institution. "
                 "Text similarity is the cosine between sums of paper TF-IDF vectors (up to 10,000 terms). "
                 "Topic similarity compares mean topic weights by cosine, averaged over available models. "
                 "If only dominant assignments are available, topic counts are used instead. "
                 "Each common partner contributes 1 divided by its number of collaborators; "
                 "the resource allocation sum R enters the average as R/(1+R). "
                 "Missing candidate evidence contributes no points. Only positive scores are listed.")
        st.caption("The backtest compares the same number of suggestions against the most published eligible "
                   "institutions. Ties are resolved by name. A hit is at least one later eligible joint paper.")
    settings = dict(min_papers=minimum, top_k=top, max_institutions_per_paper=maximum, cutoff_year=cutoff)
    signature = focus, settings
    if st.button("Find research partners", key=key + "-run", type="primary"):
        with st.spinner("Comparing institutional profiles…"):
            try:
                result = discover_partnerships(data, focus, **settings)
            except ValueError as exc:
                st.warning(str(exc))
                return
        st.session_state[key + "-result"] = signature, result, _download(result)
    saved = st.session_state.get(key + "-result")
    if not saved or saved[0] != signature:
        return
    _, result, archive = saved
    tables, meta = result["tables"], result["metadata"]
    ranking = tables["suggestions"]
    st.caption(f"{meta['candidate_count']:,} eligible candidates · "
               f"{meta['prior_partners_excluded']:,} previous co-credits excluded")
    if ranking.empty:
        st.info("No unlinked candidates with shared evidence. Try a lower paper minimum or another institution.")
        return
    if cutoff is not None:
        st.markdown("#### Later joint publications")
        st.dataframe(tables["backtest"], width="stretch", hide_index=True)
        st.caption("Precision at K is the share of the K institutions that later shared a paper "
                   "with the selected institution in this dataset.")
        with st.expander("Both shortlists and observed links"):
            st.dataframe(tables["later_links"], width="stretch", hide_index=True)
    st.markdown("#### Possible partners")
    st.caption("Select a row to see the papers, shared concepts and mutual collaborators.")
    selected = st.dataframe(ranking, width="stretch", hide_index=True, on_select="rerun",
                            selection_mode="single-row", key=f"{key}-candidates-{signature}")
    st.download_button("Download suggestions and evidence (ZIP)", archive,
                       "research_partners.zip", "application/zip", key=key + "-zip")
    if selected.selection.rows:
        name = ranking.iloc[selected.selection.rows[0]]["Institution"]
        st.text(f"{focus} ↔ {name}")
        details = tables["evidence"]
        st.dataframe(details[details["Institution"] == name].drop(columns="Institution"),
                     hide_index=True, width="stretch")
        st.caption("The largest 20 term contributions are shown. Contributions refer to the individual "
                   "signals, before averaging.")
        papers = partnership_papers(data, result, name)
        st.dataframe(papers, hide_index=True, width="stretch")
        st.download_button("Download profile papers (CSV)", dataframe_csv(papers),
                           "partner_papers.csv", "text/csv", key=key + "-papers")
