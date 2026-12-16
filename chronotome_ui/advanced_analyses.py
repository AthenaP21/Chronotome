"""Final summary and advanced bibliometrics for the current geographic dataset."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chronotome_core import run_advanced_analyses
from chronotome_ui.figure_controls import render_customizable_figure
from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.state import guided_handoff, page_label, workflow_blocker
from chronotome_core.readiness import dataset_readiness, limitations


def _render_figure(result: dict, basename: str, prefix: str):
    """Render a sharp vector preview and expose every publication format."""
    render_customizable_figure(
        result["exports"], basename, prefix, figure=result.get("figures", {}).get(basename),
        missing_message="There are no values to plot for this comparison.",
    )


def _section(number: int, title: str, caption: str | None = None):
    """Use the same full-width numbered-section rhythm as Geographic analysis."""
    st.markdown("---")
    st.markdown(f"## {number}. {title}")
    if caption:
        st.caption(caption)


def _component_result(key: str, label: str, data: pd.DataFrame, results: dict):
    """Generate a missing component once for the active dataset."""
    if key not in results:
        try:
            with st.spinner(f"Generating {label}…"):
                result = run_advanced_analyses(data, analyses=[key], include_dataset=False)
                result.pop("data", None)
                results[key] = result
        except (ValueError, KeyError) as exc:
            results[key] = {"error": f"{label.capitalize()} could not run: {exc}"}
        except Exception as exc:
            results[key] = {"error": f"An unexpected error stopped {label}: {exc}"}
    result = results[key]
    if "error" in result:
        st.error(result["error"])
        return None
    for warning in result["warnings"]:
        st.warning(warning)
    return result


def _common_downloads(result: dict, key: str):
    exports = result["exports"]
    st.download_button(
        "Download this analysis (ZIP)", exports["chronotome_advanced_analyses_outputs.zip"],
        f"chronotome_{key}_outputs.zip", "application/zip", key=f"advanced-{key}-zip",
    )
    st.download_button(
        "Download tables (Excel)", exports["Results/advanced_bibliometric_tables.xlsx"],
        f"chronotome_{key}_tables.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"advanced-{key}-xlsx",
    )


def render_advanced_analyses():
    """Run and render the seven analyses when the page is opened."""
    st.title(page_label("Advanced analyses"))
    data, signature, source = guided_handoff("Advanced analyses")
    if data is None:
        st.info(f"Complete {page_label(source)} first.")
        return
    missing = [column for column in ("Publication Year", "Cited by", "Source Title") if column not in data]
    if missing:
        st.error("Missing fields: " + ", ".join(missing))
        return

    st.caption(f"{len(data):,} publications from {source}")
    unavailable = limitations(dataset_readiness(data))

    if st.session_state.get("advanced_components_signature") != signature:
        st.session_state["advanced_component_results"] = {}
        st.session_state["advanced_components_signature"] = signature
    component_results = st.session_state.setdefault("advanced_component_results", {})

    def component(key, label):
        if reason := unavailable.get("advanced-" + key):
            st.caption(reason)
            return None
        return _component_result(key, label, data, component_results)

    _section(1, "Corpus summary")
    result = component("summary", "the corpus summary")
    if result:
        tables, exports = result["tables"], result["exports"]
        st.dataframe(tables["final_main_summary"], width="stretch", hide_index=True)
        st.markdown("#### Document types")
        st.dataframe(tables["document_type_snapshot"], width="stretch", hide_index=True)
        st.download_button(
            "Download summary (CSV)", exports["Results/final_main_summary.csv"],
            "final_main_summary.csv", "text/csv", key="advanced-summary-csv",
        )
        _common_downloads(result, "summary")

    _section(2, "Most cited papers")
    result = component("articles", "article impact ranking")
    if result:
        tables = result["tables"]
        st.dataframe(tables["top_10_most_cited_articles"], width="stretch", hide_index=True)
        with st.expander("All papers by citation count"):
            st.dataframe(tables["all_articles_ranked_by_citations"], width="stretch", hide_index=True)
        _common_downloads(result, "articles")

    _section(3, "Author rankings",
             "Authors are ranked by h-index within this corpus, then by citations and publication count.")
    result = component("authors", "author impact ranking")
    if result:
        tables = result["tables"]
        author_sources = result.get("author_source_counts", {})
        st.caption(
            f"Full names: {author_sources.get('usable_full_names', 0):,} papers · "
            f"Abbreviated names: {author_sources.get('used_abbreviated_names', 0):,} · "
            f"No author names: {author_sources.get('unusable_rows', 0):,}"
        )
        st.dataframe(tables["top_10_authors_by_impact"], width="stretch", hide_index=True)
        with st.expander("Complete author impact ranking"):
            st.dataframe(tables["all_authors_ranked_by_impact"], width="stretch", hide_index=True)
        _common_downloads(result, "authors")

    _section(4, "Source concentration (Bradford’s law)",
             "Sources are ranked by publication count. The three zones mark cumulative thirds of the papers.")
    result = component("bradford", "source concentration by Bradford’s law")
    if result:
        tables = result["tables"]
        st.dataframe(tables["bradford_zone_summary"], width="stretch", hide_index=True)
        _render_figure(result, "bradford_law_scattering", "advanced-bradford")
        with st.expander("Complete Bradford source table"):
            st.dataframe(tables["bradford_law_data"], width="stretch", hide_index=True)
        _common_downloads(result, "bradford")

    _section(5, "Most cited recent papers")
    result = component("hot", "the recent paper ranking")
    if result:
        tables = result["tables"]
        st.caption(f"Includes papers published in {result['recent_year']} or later.")
        if tables["top_10_hot_papers"].empty:
            if pd.to_numeric(data["Publication Year"], errors="coerce").ge(result["recent_year"]).any():
                st.info("Papers in the recent window have no reported citation counts.")
            else:
                st.info("No papers fall inside the recent-paper window.")
        else:
            st.dataframe(tables["top_10_hot_papers"], width="stretch", hide_index=True)
        with st.expander("Complete recent-paper ranking"):
            st.dataframe(tables["emerging_research_fronts_hot_papers"], width="stretch", hide_index=True)
        _common_downloads(result, "hot")

    _section(6, "Average citations by team size",
             "Papers are grouped by the number of authors listed.")
    result = component("team", "citations by team size")
    if result:
        tables = result["tables"]
        st.dataframe(tables["collaboration_impact_team_size"], width="stretch", hide_index=True)
        _render_figure(result, "collaboration_impact_team_size", "advanced-team")
        _common_downloads(result, "team")

    _section(7, "Publication volume and citation impact by source",
             "Both axes use a log scale. Bubble size and color show each source’s h-index in this corpus. "
             "Sources with zero or missing average citations appear only in the table.")
    result = component("landscape", "source comparisons")
    if result:
        tables = result["tables"]
        _render_figure(result, "journal_landscape_cividis", "advanced-landscape")
        st.dataframe(tables["journal_landscape_data"], width="stretch", hide_index=True)
        _common_downloads(result, "landscape")

    st.divider()
    st.markdown("#### Where next?")
    destinations = ("Thematic analysis", "Institutional analysis")
    for column, page in zip(st.columns(len(destinations)), destinations):
        if column.button(
            f"Continue to {page_label(page).lower()}", key=f"advanced-to-{page.split()[0].lower()}",
            disabled=bool(workflow_blocker(page)),
        ):
            navigate_to_page(page)
