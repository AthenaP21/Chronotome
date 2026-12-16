"""Chronotome landing page."""

from importlib.resources import files

import streamlit as st

from chronotome import __version__
from chronotome_ui.navigation import navigate_to_page

_GUIDE = "Chronotome_Technical_Guide.pdf"
_SOFTWARE_DOI = "https://doi.org/10.5281/zenodo.22646134"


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
    prepared, guide = st.columns(2)
    with prepared:
        st.subheader("Working with a prepared corpus")
        st.markdown(
            "After **Entity resolution**, open **Thematic analysis** for words and topics, "
            "**Institutional networks** or **Regional networks** for collaborations, or "
            "**Research discovery** to compare sources and periods. For country statistics, "
            "run **Corpus & production** first."
        )
    with guide:
        st.subheader("Technical guide")
        st.write("The 42-page guide covers Chronotome 2.0.0, from preparing exports to interpreting results.")
        st.download_button(
            "Download technical guide (PDF)",
            data=files("chronotome_ui").joinpath(_GUIDE).read_bytes,
            file_name=_GUIDE,
            mime="application/pdf",
            icon=":material/download:",
            on_click="ignore",
        )

    st.divider()
    st.subheader("Cite Chronotome (all versions)")
    st.markdown(
        "[Popescu, Lilia](https://orcid.org/0009-0000-0276-2285), & "
        "[Iosupescu, Mihai-Sorin](https://orcid.org/0009-0009-2248-9875). (2026). "
        "*Chronotome: An open-source Python library for bibliometric analysis and network visualization* "
        f"[Computer software]. Zenodo. [{_SOFTWARE_DOI}]({_SOFTWARE_DOI})"
    )
    st.caption("Zenodo published v1 on September 7, 2026. This DOI covers all versions of the software.")
    st.markdown(
        "[Hosted application](https://chronotome.aptivium.com/) · "
        f"[PyPI {__version__}](https://pypi.org/project/chronotome/{__version__}/) · "
        f"[GitHub release](https://github.com/AthenaP21/Chronotome/releases/tag/v{__version__})"
    )
