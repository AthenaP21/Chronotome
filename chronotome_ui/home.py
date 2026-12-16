"""Chronotome landing page."""

import streamlit as st

from chronotome_ui.navigation import navigate_to_page


def render_home():
    """Render project context, outputs, archive information, and citation."""
    st.title("Chronotome")
    st.write(
        "Combine bibliographic exports from Scopus, Web of Science, PubMed, Dimensions or OpenAlex. "
        "You can also match the columns in your own table to Chronotome fields."
    )
    guided, batch = st.columns(2)
    with guided:
        st.subheader("Guided analysis")
        st.write("Review duplicates and affiliations, then choose which publications, topics or networks to explore.")
        if st.button("Start data ingestion", type="primary"):
            navigate_to_page("Data ingestion")
    with batch:
        st.subheader("Full workflow")
        st.write("Choose reports and maps in advance. Download the prepared data, tables and figures in one ZIP.")
        if st.button("Open Full workflow"):
            navigate_to_page("Full workflow")

    st.divider()
    st.subheader("Working with a prepared corpus")
    st.markdown(
        "After **Entity resolution**, open **Thematic analysis** for words and topics, "
        "**Institutional networks** or **Regional networks** for collaborations, or "
        "**Research discovery** to compare sources and periods. For country statistics, "
        "run **Corpus & production** first."
    )
    st.divider()
    st.subheader("Citing Chronotome")
    st.code(
        "Popescu-Apreutesei, L.-E., & Iosupescu, M.-S. (2025). "
        "Chronotome. Zenodo. https://doi.org/10.5281/zenodo.17514930",
        language=None,
    )

    st.link_button("Open the Zenodo record", "https://doi.org/10.5281/zenodo.17514930")
