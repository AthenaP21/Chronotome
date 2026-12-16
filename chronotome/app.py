"""Installed Streamlit entry point for Chronotome."""

from __future__ import annotations

import streamlit as st

from chronotome_ui.advanced_analyses import render_advanced_analyses
from chronotome_ui.branding import apply_brand_theme, render_sidebar_brand
from chronotome_ui.corpus_bibliometrics import render_corpus_bibliometrics
from chronotome_ui.dataframe_display import install_safe_dataframe_display
from chronotome_ui.entity_resolution import render_entity_resolution
from chronotome_ui.full_workflow import render_full_workflow
from chronotome_ui.geographic_analysis import render_geographic_analysis
from chronotome_ui.home import render_home
from chronotome_ui.ingestion import render_ingestion
from chronotome_ui.institutional_analysis import render_institutional_analysis
from chronotome_ui.local_installation import render_local_installation
from chronotome_ui.navigation import scroll_to_top
from chronotome_ui.state import capability_blocker, page_label, workflow_blocker
from chronotome_ui.thematic_analysis import render_thematic_analysis


WORKFLOW_GROUPS = (
    ("", ("Home", "Local installation")),
    ("Prepare data", ("Data ingestion", "Entity resolution")),
    ("Analyze", (
        "Corpus & production", "Geographic analysis", "Advanced analyses",
        "Thematic analysis", "VOS term mapping", "Institutional analysis", "Regional analysis",
        "Research discovery",
    )),
    ("Batch run", ("Full workflow",)),
)
WORKFLOW_PAGES = tuple(page for _, pages in WORKFLOW_GROUPS for page in pages)


def _select_sidebar_page(page: str) -> None:
    if page != st.session_state.get("chronotome_page") and not workflow_blocker(page):
        st.session_state["_chronotome_navigate_to"] = page


def _render_sidebar_navigation(active: str) -> None:
    st.markdown("**Workflow**")
    for label, pages in WORKFLOW_GROUPS:
        if label:
            st.caption(label)
        for page in pages:
            blocker = workflow_blocker(page)
            st.button(
                page_label(page), key=f"workflow-nav-{page}", width="stretch",
                type="primary" if page == active else "secondary",
                disabled=blocker is not None,
                help=capability_blocker(page) or (f"Complete {page_label(blocker)} first." if blocker else None),
                on_click=_select_sidebar_page, args=(page,),
            )


def main() -> None:
    """Configure and render the Chronotome single-page workflow."""
    # Streamlit 1.53 added pixel widths as an alternative to the auto state.
    streamlit_version = tuple(map(int, st.__version__.split(".")[:2]))
    st.set_page_config(
        page_title="Chronotome", page_icon="⏳", layout="wide",
        initial_sidebar_state=260 if streamlit_version >= (1, 53) else "auto",
    )
    install_safe_dataframe_display()
    apply_brand_theme()
    top_scroll_mount = st.empty()
    st.markdown('<span id="chronotome-page-top"></span>', unsafe_allow_html=True)

    previous_page = st.session_state.get("chronotome_page", "Home")
    requested_page = st.session_state.pop("_chronotome_navigate_to", None)
    target = requested_page or previous_page
    page = target if target in WORKFLOW_PAGES else "Home"
    blocker = workflow_blocker(page)
    while prerequisite := workflow_blocker(page):
        page = prerequisite
    st.session_state["chronotome_page"] = page

    with st.sidebar:
        render_sidebar_brand()
        sidebar_navigation = st.container(key="workflow-navigation")

    if blocker:
        st.info(capability_blocker(target) or
                f"Complete **{page_label(blocker)}** before opening **{page_label(target)}**.")

    if page == "Home":
        render_home()
    elif page == "Local installation":
        render_local_installation()
    elif page == "Data ingestion":
        render_ingestion()
    elif page == "Entity resolution":
        render_entity_resolution()
    elif page == "Corpus & production":
        render_corpus_bibliometrics()
    elif page == "Geographic analysis":
        render_geographic_analysis()
    elif page == "Advanced analyses":
        render_advanced_analyses()
    elif page == "Thematic analysis":
        render_thematic_analysis()
    elif page == "VOS term mapping":
        from chronotome_ui.term_mapping import render_term_mapping

        render_term_mapping()
    elif page == "Institutional analysis":
        render_institutional_analysis()
    elif page == "Regional analysis":
        from chronotome_ui.regional_analysis import render_regional_analysis

        render_regional_analysis()
    elif page == "Research discovery":
        from chronotome_ui.discovery import render_discovery

        render_discovery()
    else:
        render_full_workflow()

    with sidebar_navigation:
        _render_sidebar_navigation(page)

    if page != previous_page:
        with top_scroll_mount:
            scroll_to_top()


if __name__ == "__main__":
    main()
