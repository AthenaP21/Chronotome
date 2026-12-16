"""Guided page for corpus characteristics and production trends."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from chronotome_core import run_corpus_bibliometrics
from chronotome_core.citation_sources import (
    citation_view, compare_citation_sources, comparison_exports, observed_sources,
)
from chronotome_core.descriptive_bibliometrics import citation_coverage_label
from chronotome_core.runner import DEFAULT_CONFIG, _attach_archive
from chronotome_ui.citation_sources import render_citation_source
from chronotome_ui.figure_controls import render_customizable_figure
from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.state import capability_blocker, clear_downstream_state, guided_handoff, page_label, workflow_blocker


def _render_figure(exports: dict, basename: str, figure=None):
    """Render a sharp vector preview, then expose PNG, SVG, and PDF."""
    render_customizable_figure(exports, basename, f"corpus-{basename}", figure=figure)


def _section(number: int, title: str, caption: str | None = None):
    st.markdown("---")
    st.markdown(f"## {number}. {title}")
    if caption:
        st.caption(caption)


def _render_comparison(result: dict):
    st.markdown("#### Citation counts by source")
    st.dataframe(result["citation_coverage"], width="stretch", hide_index=True)
    with st.expander("Compare citations and MNCS for individual papers (first 50)"):
        st.dataframe(result["citation_preview"], width="stretch", hide_index=True)
    downloads = (
        ("Comparison (CSV)", "citation_comparison.csv", "text/csv"),
        ("Comparison (Excel)", "citation_comparison.xlsx",
         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("Coverage (CSV)", "citation_source_coverage.csv", "text/csv"),
    )
    for column, (label, name, mime) in zip(st.columns(len(downloads)), downloads):
        column.download_button(label, result["exports"][f"Results/{name}"], name, mime)


def render_corpus_bibliometrics():
    """Render descriptive/evaluative corpus analyses."""
    st.title("Corpus & production")
    data, dataset_signature, source = guided_handoff("Corpus & production")
    if data is None:
        st.info("Complete entity resolution before running corpus analysis.")
        return
    if "Publication Year" not in data:
        st.error("Required column missing: Publication Year")
        return

    default_cutoff = datetime.now().year
    ingestion_results = st.session_state.get("ingestion_results") or {}
    configured = ingestion_results.get("config", {}).get("collection_year")
    if configured:
        default_cutoff = int(configured)
    results = st.session_state.get("corpus_bibliometrics_results")
    observations = ingestion_results.get("linked_tables", {}).get("citation_observations")
    providers = observed_sources(observations) if "Chronotome_ID" in data else ()
    citation_source = render_citation_source(
        "corpus-citation-source", providers, default=(results or {}).get("citation_source", "primary"),
    )
    selected_data = citation_view(data, observations, citation_source)
    counts = (pd.to_numeric(selected_data["Cited by"], errors="coerce")
              if "Cited by" in selected_data else pd.Series(index=data.index, dtype=float))
    citations_available = bool(counts.notna().any())
    summary = f"{len(data):,} publications from {source}"
    if citations_available:
        summary += (f" · Citation coverage: {citation_coverage_label(counts)}"
                    f" · Mean per paper with citation data: {counts.mean():,.2f}")
    else:
        summary += " · Citation counts unavailable. Only publication and productivity results are shown."
    st.caption(summary)
    settings_left, settings_mid, settings_right = st.columns(3)
    cutoff_year = settings_left.number_input(
        "Citation cutoff year", min_value=1900,
        max_value=datetime.now().year + 5, value=default_cutoff,
        help="The last year used to calculate citations per year.",
        key="corpus_cutoff_year", disabled=not citations_available,
    )
    min_source_papers = settings_mid.number_input(
        "Minimum papers for source MNCS ranking", min_value=1, max_value=100,
        value=int(DEFAULT_CONFIG["min_source_papers"]), key="source_min_papers", disabled=not citations_available,
    )
    max_source_title_length = settings_right.number_input(
        "Source title limit (characters)", min_value=10, max_value=160,
        value=int(DEFAULT_CONFIG["max_source_title_length"]), key="source_title_length",
        help="Longer titles are shortened in the default charts. Turn on label wrapping in the chart settings to use full titles.",
    )
    generate_analysis = st.button(
        "Generate corpus analysis",
        type="primary",
        key="generate-corpus-analysis",
    )
    analysis_signature = (
        "svg-preview-v1", dataset_signature, int(cutoff_year), int(DEFAULT_CONFIG["top_n"]),
        int(min_source_papers), int(max_source_title_length), citation_source,
    )

    current = results is not None and st.session_state.get("corpus_bibliometrics_signature") == analysis_signature
    if generate_analysis and data is not None:
        try:
            with st.spinner("Computing corpus metrics and figures…"):
                result = run_corpus_bibliometrics(
                    selected_data, cutoff_year=int(cutoff_year), top_n=int(DEFAULT_CONFIG["top_n"]),
                    min_source_papers=int(min_source_papers),
                    max_source_title_length=int(max_source_title_length),
                    include_archive=citation_source != "comparison",
                )
                result["citation_source"] = citation_source
                if citation_source == "comparison":
                    comparison, coverage = compare_citation_sources(data, observations)
                    result["citation_preview"] = comparison.head(50).copy()
                    result["citation_coverage"] = coverage
                    for name, payload in comparison_exports(comparison, coverage).items():
                        result["exports"][f"Results/{name}"] = payload
                    _attach_archive(result["exports"], "chronotome_corpus_bibliometrics_outputs.zip")
                clear_downstream_state("corpus")
                st.session_state["corpus_bibliometrics_results"] = result
                st.session_state["corpus_bibliometrics_signature"] = analysis_signature
                results = result
                current = True
        except (ValueError, KeyError) as exc:
            st.error(f"Corpus analysis could not run: {exc}")
        except Exception as exc:
            st.error(f"An unexpected value stopped corpus analysis: {exc}")

    if not current:
        if results is not None and not generate_analysis:
            st.caption("Run the analysis again to apply the new settings.")
        return
    for warning in results["warnings"]:
        st.warning(warning)

    tables, figures, exports = results["tables"], results["figures"], results["exports"]
    _section(1, "Corpus summary")
    if citation_source == "comparison":
        _render_comparison(results)
    st.dataframe(tables["main_information_summary"], width="stretch", hide_index=True)
    with st.expander("Memory use"):
        st.dataframe(tables["dataframe_memory_audit"], width="stretch", hide_index=True)

    _section(2, "Corpus-internal year-normalized citation score (MNCS)")
    st.latex(r"MNCS_{paper} = \frac{Citations_{paper}}{Mean\ citations_{same\ corpus\ year}}")
    st.caption(
        "A score of 1 matches the mean for papers published that year in this corpus. "
        "Papers with zero citations count toward the mean. The score is undefined if the year or citation "
        "count is missing, or if the yearly mean is zero."
    )
    if citations_available:
        st.dataframe(tables["mncs_yearly_baselines"], width="stretch", hide_index=True)
        preview = [column for column in ["Title", "Publication Year", "Cited by", "MNCS"] if column in results["data"]]
        with st.expander("Article-level MNCS preview"):
            st.dataframe(results["data"][preview].head(50), width="stretch", hide_index=True)

    _section(3, "Document types")
    st.dataframe(tables["document_type_summary"], width="stretch", hide_index=True)
    _render_figure(exports, "document_types", figures.get("document_types"))

    author_sources = results.get("author_source_counts", {})
    _section(
        4,
        "Author productivity and impact",
        (
            f"Full names: {author_sources.get('usable_full_names', 0):,} papers · "
            f"Abbreviated names: {author_sources.get('used_abbreviated_names', 0):,} · "
            f"No author names: {author_sources.get('unusable_rows', 0):,}"
        ),
    )
    author_table = tables["author_metrics_complete"]
    if not author_table.empty:
        st.markdown("#### Authors by publication count")
        st.dataframe(
            author_table.sort_values(["Total_Papers", "Total_Citations"], ascending=False).head(10),
            width="stretch", hide_index=True,
        )
        _render_figure(exports, "author_productivity_ranking", figures.get("author_productivity_ranking"))
        st.markdown("#### Authors by fractional credit and MNCS")
        author_impact_table = author_table.dropna(subset=["Avg_MNCS"])
        if author_impact_table.empty:
            st.info("No author MNCS ranking is available because MNCS is undefined for this corpus.")
        else:
            st.dataframe(
                author_impact_table.sort_values(
                    ["Fractional_Credit", "Avg_MNCS"], ascending=False
                ).head(10),
                width="stretch", hide_index=True,
            )
            _render_figure(exports, "author_impact_panel_chart", figures.get("author_impact_panel_chart"))

    _section(5, "Publications by year", "Years without papers count as zero in the trend line.")
    st.dataframe(tables["annual_scientific_production"].tail(20), width="stretch", hide_index=True)
    st.dataframe(tables["growth_regression_statistics"], width="stretch", hide_index=True)
    _render_figure(exports, "annual_scientific_production", figures.get("annual_scientific_production"))

    _section(6, "Citations by publication year",
             "Compare the average citations per paper with the annualized average."
             if citations_available else "Unavailable without citation counts.")
    if citations_available:
        st.dataframe(tables["citation_dynamics"].tail(20), width="stretch", hide_index=True)
        _render_figure(exports, "citation_dynamics_dual_axis", figures.get("citation_dynamics_dual_axis"))

    _section(7, "Source productivity and citation impact" if citations_available else "Source productivity",
             "The h-, g- and m-indices count only papers in this corpus."
             if citations_available else None)
    source_stats = tables.get("all_sources_ranked", pd.DataFrame())
    if source_stats.empty:
        st.warning("No source-level results were available.")
    else:
        with st.expander("Complete source-level bibliometric indices"):
            st.dataframe(source_stats, width="stretch", hide_index=True)
        st.markdown("#### Leading sources")
        _render_figure(exports, "composite_top_sources_descriptive", figures.get("composite_top_sources_descriptive"))
        ranking_items = (
            ("Publications", "top_sources_by_volume"),
            ("Local H-index", "top_sources_by_h_index"),
            ("Local G-index", "top_sources_by_g_index"),
            ("Local M-index", "top_sources_by_m_index"),
            ("Mean MNCS", "top_sources_by_mncs"),
        )
        for label, key in ranking_items:
            if key not in tables:
                continue
            st.markdown(f"#### {label}")
            st.dataframe(tables.get(key, pd.DataFrame()), width="stretch", hide_index=True)
        if "Plots/top_10_journals_impact_analysis.png" in exports:
            st.markdown("#### Local h-index and mean MNCS")
            _render_figure(exports, "top_10_journals_impact_analysis", figures.get("top_10_journals_impact_analysis"))

    _section(8, "Downloads", "The ZIP contains figures in `Plots/` and tables in `Results/`.")
    st.download_button(
        "Download corpus analysis (ZIP)", exports["chronotome_corpus_bibliometrics_outputs.zip"],
        "chronotome_corpus_bibliometrics_outputs.zip", "application/zip", type="primary",
    )
    st.download_button(
        "Download all tables (Excel workbook)", exports["Results/descriptive_bibliometrics_tables.xlsx"],
        "descriptive_bibliometrics_tables.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.download_button(
        "Download dataset with MNCS (CSV)", exports["Results/bibliometric_dataset_with_mncs.csv"],
        "bibliometric_dataset_with_mncs.csv", "text/csv",
    )
    st.download_button(
        "Download dataset with MNCS (Excel)", exports["Results/bibliometric_dataset_with_mncs.xlsx"],
        "bibliometric_dataset_with_mncs.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()
    st.markdown("#### Where next?")
    destinations = ["Geographic analysis", "Thematic analysis", "Institutional analysis"]
    if capability_blocker("Geographic analysis") and not workflow_blocker("Advanced analyses"):
        destinations.insert(0, "Advanced analyses")
    for column, page in zip(st.columns(len(destinations)), destinations):
        blocked = workflow_blocker(page)
        if column.button(
            f"Continue to {page_label(page).lower()}", type="primary" if page == destinations[0] else "secondary",
            key=f"corpus-to-{page.split()[0].lower()}", disabled=bool(blocked),
            help=capability_blocker(page) if blocked else None,
        ):
            navigate_to_page(page)
