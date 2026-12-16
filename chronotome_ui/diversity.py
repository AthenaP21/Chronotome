"""Explore one subject vocabulary at a time and inspect the underlying publications."""

from __future__ import annotations

import io
import json
import zipfile

import streamlit as st

from chronotome_core import DEFAULT_CONFIG
from chronotome_core.discovery_figures import category_shares
from chronotome_core.diversity import category_papers, classification_systems, run_diversity
from chronotome_core.export import dataframe_csv, figure_pdf, figure_png, figure_svg, release_figures


def _report_download(report):
    """Use a bounded preview but export every category and annual estimate."""
    tables = report["tables"]
    fig = category_shares(report)
    buffer = io.BytesIO()
    try:
        preview = figure_png(fig)
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, table in tables.items():
                if not table.empty:
                    archive.writestr(name + ".csv", dataframe_csv(table))
            archive.writestr("settings.json", json.dumps({**report["metadata"], "notes": report["warnings"]},
                                                         ensure_ascii=False, indent=2))
            archive.writestr("category_shares.png", preview)
            archive.writestr("category_shares.pdf", figure_pdf(fig))
            archive.writestr("category_shares.svg", figure_svg(fig))
    finally:
        release_figures([fig])
    return preview, buffer.getvalue()


def render_diversity(data, *, linked_tables, key):
    systems = classification_systems(data, linked_tables)
    if not systems:
        st.info("This collection has no subject classifications. Use an export with WoS categories, "
                "research areas, Fields of Research, MeSH, OpenAlex topics or SDGs.")
        return
    system = st.selectbox("Classification system", systems, key=key + "-system")
    if system == "WoS Categories":
        st.caption("Commas and semicolons separate categories. Names such as "
                   "“Computer Science, Artificial Intelligence” count as one category.")
    network = "Institutions_Extracted" in data and data["Institutions_Extracted"].str.len().ge(2).any()
    limit = DEFAULT_CONFIG["max_institutions_per_paper"]
    participation = network and st.checkbox("Include institutional participation across communities",
                                              value=True, key=key + "-partners")
    if participation:
        limit = st.number_input("Maximum institutions per paper for network links", 2, 300, limit,
                                key=key + "-limit")
    settings = (system, bool(participation), limit)
    if st.button("Measure diversity", type="primary", key=key + "-run"):
        with st.spinner("Counting subject assignments…"):
            try:
                result = run_diversity(data, system=system, linked_tables=linked_tables,
                                       max_institutions_per_paper=limit, participation=bool(participation))
            except ValueError as exc:
                st.warning(str(exc))
                return
            st.session_state[key + "-result"] = settings, result, _report_download(result)
    saved = st.session_state.get(key + "-result")
    if not saved or saved[0] != settings:
        return
    _, result, (image, archive) = saved
    tables = result["tables"]
    summary = tables["summary"].iloc[0]
    st.caption(f"{summary['Classified']:,} of {len(data):,} papers classified · "
               f"{summary['Multi-category papers']:,} assigned to more than one category. "
               "Each paper contributes one unit, divided equally among its categories.")
    for col, metric in zip(st.columns(4), ("Effective categories", "Shannon entropy",
                                          "Simpson diversity", "Rao–Stirling")):
        col.metric(metric, f"{summary[metric]:.3f}")
    for note in result["warnings"]:
        st.caption(note)
    with st.expander("How to read the indices"):
        st.write("Shannon entropy measures the spread of category shares in natural log units. "
                 "Its exponential gives the equivalent number of equally common categories. "
                 "Simpson diversity is the chance that two independent draws have different labels.")
        st.write("Rao–Stirling also weights how rarely categories occur together. Distance is one minus "
                 "cosine similarity across this corpus’s paper assignments, held fixed over years. "
                 "It measures separation in this collection, not an external distance between disciplines.")
    st.image(image, width="stretch")
    st.download_button("Download diversity tables and figures", archive, "knowledge_diversity.zip",
                       "application/zip", key=key + "-archive")
    tabs = st.tabs(["Categories", "By year", "Participation"] if participation else ["Categories", "By year"])
    with tabs[0]:
        labels = tables["categories"]["Category"].tolist()
        st.dataframe(tables["categories"], hide_index=True, width="stretch")
        selected = st.multiselect("Find papers assigned to both categories, or choose one",
                                  labels, max_selections=2, key=key + "-evidence-" + system)
        if selected:
            evidence = category_papers(data, system=system, categories=selected, linked_tables=linked_tables)
            st.caption(f"{len(evidence):,} matching publications")
            if not evidence.empty:
                st.dataframe(evidence, hide_index=True, width="stretch")
                st.download_button("Download matching papers", dataframe_csv(evidence),
                                   "category_papers.csv", "text/csv", key=key + "-papers")
    with tabs[1]:
        st.caption(f"{result['metadata']['undated_papers']:,} undated papers omitted from annual figures.")
        if not tables["annual"].empty:
            st.dataframe(tables["annual"], hide_index=True, width="stretch")
    if participation:
        with tabs[2]:
            if tables["participation"].empty:
                st.caption("No network result for this selection.")
            else:
                st.caption("Higher coefficients indicate partners spread across more communities. "
                           "Each partner counts once. Communities use weighted links on classified papers.")
                st.dataframe(tables["participation"], hide_index=True, width="stretch")
