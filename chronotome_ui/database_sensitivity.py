"""On-demand comparison of retained papers, rankings and collaboration evidence."""

import streamlit as st

from chronotome_core.database_sensitivity import TERM_FIELDS, database_sensitivity
from chronotome_ui.figure_preview import render_svg


def _show(table):
    st.dataframe(table, hide_index=True, width="stretch")


def _changes(tables, sources, key):
    left, right = st.columns(2)
    source = left.selectbox("Compare with the combined corpus", sources, key=key + "-compare")
    group = right.selectbox("Ranking", ("Institution", "Country", "Term"), key=key + "-group")
    leaders = tables["top_rankings"]
    selected = leaders.loc[(leaders["Ranking"] == group) & leaders["Database"].isin([source, "Combined"])]
    if not selected.empty:
        for column, db in zip(st.columns(2), (source, "Combined")):
            column.markdown(f"**{db}**")
            part = selected.loc[selected["Database"] == db, ["Rank", "Name", "Papers"]]
            if part.empty:
                column.caption("No entries in this ranking.")
            else:
                column.dataframe(part, hide_index=True, width="stretch")
    else:
        st.caption("No entries in either ranking.")
    if group == "Institution":
        changes = tables["institution_rank_changes"]
        if not changes.empty:
            active = changes.loc[changes[source].notna() | changes["Combined"].notna()]
            with st.expander("Institution rank changes"):
                st.caption("A positive gain means a higher rank after combining sources. "
                           "A blank rank means the institution was absent.")
                _show(active[["Institution", source, "Combined", f"Gain from {source}"]].head(1000))
                if len(active) > 1000:
                    st.caption("Showing the first 1,000 institutions. The CSV includes all ranks.")
    with st.expander("Rank correlations and top-list overlap"):
        st.caption("Correlations compare common entries. If a list is short, the overlap uses "
                   "the shorter available length. Undefined comparisons are blank.")
        _show(tables["rank_agreement"])
    with st.expander("Vocabulary and collaboration links"):
        st.caption("Vocabulary divergence ranges from 0 for identical distributions to 1 for no shared terms.")
        _show(tables["vocabulary_divergence"])
        if not tables["edge_retention"].empty:
            st.caption("A retained in B is the percentage of distinct institutional links in A also found in B.")
            _show(tables["edge_retention"])
    with st.expander("Metadata coverage"):
        st.caption("Percent of distinct papers with a value in each database. Differences are in percentage points.")
        _show(tables["metadata_coverage"])
        _show(tables["coverage_differences"])


def render_database_sensitivity(data, *, ingestion, key):
    """Keep only the latest set of report options for this resolved collection."""
    sources = {db for group in data.get("Databases", ()) if isinstance(group, (list, tuple)) for db in group}
    if len(sources) < 2:
        st.info("Include at least two databases in the same collection to compare them.")
        return
    details = ingestion.get("linked_tables", {}).get("source_metadata")
    full = details is not None and not details.empty
    settings = {}
    if full:
        left, middle, right = st.columns(3)
        settings["term_source"] = left.selectbox("Terms to compare", tuple(TERM_FIELDS), key=key + "-terms")
        settings["top_n"] = middle.number_input("Entries per ranking", 1, 100, 10, key=key + "-top",
            help="The fixed top-10 and top-50 comparisons do not depend on this display limit.")
        settings["max_institutions_per_paper"] = right.number_input(
            "Institutions per paper", 2, 500, 50, key=key + "-limit",
            help="Papers above this limit count toward productivity but do not add links.")
    else:
        st.info("This project stores membership only. Re-import the original exports to compare "
                "rankings, terms, collaboration and metadata coverage.")

    slot = key + "-result"
    if st.button("Compare databases", key=key + "-run", type="primary"):
        st.session_state.pop(slot, None)
        try:
            with st.spinner("Comparing the databases in this collection…"):
                report = database_sensitivity(data, ingestion=ingestion,
                                              resolution=st.session_state.get("entity_resolution_results"), **settings)
            st.session_state[slot] = settings, report
        except ValueError as exc:
            st.warning(str(exc))
    cached = st.session_state.get(slot)
    if not cached or cached[0] != settings:
        return
    report = cached[1]
    tables, files = report["tables"], report["exports"]
    if full:
        for warning in report["warnings"]:
            st.warning(warning)
    st.markdown("#### What changes when you combine databases?")
    st.caption("Unique publications appear in just one database. The combined row counts each retained paper once.")
    _show(tables["summary"])
    if full:
        st.caption("International collaboration uses only papers with a recognized country.")
    render_svg(files["Plots/database_overlap.svg"])
    st.caption("Each column counts papers found in exactly the databases marked below it. "
               "[UpSet · Lex et al. (2014)](https://doi.org/10.1109/TVCG.2014.2346248)")
    with st.expander("Exact combinations and pairwise overlap"):
        _show(tables["intersections"])
        st.caption("Jaccard is the number of shared papers divided by the number found in either source.")
        _show(tables["publication_overlap"])
    if full:
        _changes(tables, report["metadata"]["databases"], key)
    with st.expander("How the comparison works"):
        for measure, definition in tables["methods"].itertuples(index=False, name=None):
            st.markdown(f"**{measure}.** {definition}")
    left, right = st.columns(2)
    left.download_button("Download report and figures (ZIP)", files["chronotome_database_sensitivity.zip"],
                         "chronotome_database_sensitivity.zip", "application/zip", key=key + "-zip")
    right.download_button("Download tables (Excel)", files["Results/database_sensitivity.xlsx"],
                          "database_sensitivity.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                          key=key + "-xlsx")
