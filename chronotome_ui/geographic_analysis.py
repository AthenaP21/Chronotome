"""Guided page for country distribution, impact, and collaboration analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chronotome_core import run_country_case_study, run_geographic_bibliometrics
from chronotome_core.runner import DEFAULT_CONFIG
from chronotome_ui.figure_controls import render_customizable_figure
from chronotome_ui.figure_preview import render_svg
from chronotome_ui.navigation import navigate_to_page, scroll_to_top
from chronotome_ui.state import clear_downstream_state, guided_handoff, page_label, workflow_blocker


def _render_figure(exports: dict, basename: str, figure=None):
    """Render a sharp vector preview, then expose PNG, SVG, and PDF."""
    render_customizable_figure(exports, basename, f"geo-{basename}", figure=figure)


def _section(number: int, title: str, caption: str | None = None):
    st.markdown("---")
    st.markdown(f"## {number}. {title}")
    if caption:
        st.caption(caption)


def _matching_entity_affiliations(data: pd.DataFrame):
    """Return current exploded affiliations only when they match the selected articles."""
    entity_results = st.session_state.get("entity_resolution_results")
    if not entity_results:
        return None
    summary = entity_results.get("article_summary", pd.DataFrame())
    affiliations = entity_results.get("affiliations", pd.DataFrame())
    if summary.empty or affiliations.empty or len(summary) != len(data):
        return None
    compared = False
    for key in ("DOI", "Title"):
        if key in summary.columns and key in data.columns:
            compared = True
            left = set(summary[key].dropna().astype(str).str.strip())
            right = set(data[key].dropna().astype(str).str.strip())
            if left and left == right:
                return affiliations
    if compared:
        return None
    return affiliations if tuple(summary.index) == tuple(data.index) else None


def _request_case(country: str | None = None):
    """Queue one change of view. A null country returns to the overview."""
    st.session_state["geographic_case_token"] = country


def _change_country_view():
    """Scroll before the report starts, not on subsequent downloads or reruns."""
    country = st.session_state.pop("geographic_case_token")
    scroll_to_top()
    if country is None:
        st.session_state.pop("geographic_case_result", None)
        st.session_state["country_selector_epoch"] = st.session_state.get("country_selector_epoch", 0) + 1
        return
    results = st.session_state["geographic_analysis_results"]
    try:
        with st.spinner(f"Preparing the case study for {country}…"):
            st.session_state["geographic_case_result"] = run_country_case_study(
                results["data"], results["exploded_countries"], results["tables"]["country_master_stats"],
                country, affiliations=_matching_entity_affiliations(results["data"]),
            )
    except (ValueError, KeyError) as exc:
        st.error(f"Could not open the case study for {country}: {exc}")


def _render_country_case_study(case_result: dict):
    """Render one focused country dashboard with a reversible back action."""
    country = case_result["country"]
    safe_name = case_result["safe_country_name"]
    back_label = "← Back to " + page_label("Geographic analysis")
    st.button(back_label, key="case-study-top-back", on_click=_request_case)

    st.title(f"Country case study: {country}")
    for warning in case_result["warnings"]:
        st.warning(warning)
    metadata = case_result["metadata"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Publications", f"{metadata['unique_papers']:,}")
    c2.metric("Rank by publication count", f"#{metadata['overall_rank']} of {metadata['total_countries']}")
    c3.metric("Output group", metadata["category"].replace("Category ", "Tier "))

    tables, exports = case_result["tables"], case_result["exports"]
    _section(1, "Publication trends and country comparisons",
             "Compare annual output with countries in the same group and the ten most prolific countries in this corpus.")
    case_svg_path = f"Plots/{safe_name}_Deep_Dive_Analysis.svg"
    if case_svg_path in exports:
        render_svg(exports[case_svg_path])
    else:
        st.image(exports[f"Plots/{safe_name}_Deep_Dive_Analysis.png"], width="stretch")
    has_case_svg = case_svg_path in exports
    case_columns = st.columns(3 if has_case_svg else 2)
    left, right = case_columns[0], case_columns[-1]
    left.download_button(
        "Download PNG (300 DPI)",
        exports[f"Plots/{safe_name}_Deep_Dive_Analysis.png"],
        f"{safe_name}_Deep_Dive_Analysis.png", "image/png",
    )
    if has_case_svg:
        case_columns[1].download_button(
            "Download vector SVG", exports[case_svg_path],
            f"{safe_name}_Deep_Dive_Analysis.svg", "image/svg+xml",
        )
    right.download_button(
        "Download vector PDF", exports[f"Plots/{safe_name}_Deep_Dive_Analysis.pdf"],
        f"{safe_name}_Deep_Dive_Analysis.pdf", "application/pdf",
    )

    _section(2, "Sources and document types")
    summary_display = tables["country_case_summary"].copy()
    summary_display["Value"] = summary_display["Value"].astype(str)
    st.dataframe(summary_display, width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Databases covering these papers")
        st.dataframe(tables["database_provenance"], width="stretch", hide_index=True)
        st.markdown("#### Leading publication sources")
        st.dataframe(tables["top_journals"], width="stretch", hide_index=True)
    with right:
        st.markdown("#### Document types")
        st.dataframe(tables["document_types"], width="stretch", hide_index=True)
        st.markdown("#### Conferences")
        st.dataframe(tables["top_conferences"], width="stretch", hide_index=True)

    _section(3, "Institutions and collaboration partners")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Leading institutions")
        st.dataframe(tables["top_institutions"], width="stretch", hide_index=True)
    with right:
        st.markdown("#### Partner countries")
        st.dataframe(tables["collaboration_partners"], width="stretch", hide_index=True)

    _section(4, "Keywords and funding")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Author keywords")
        st.dataframe(tables["author_keywords"], width="stretch", hide_index=True)
    with right:
        st.markdown("#### Funding organizations")
        st.dataframe(tables["funding_organizations"], width="stretch", hide_index=True)

    _section(5, "Annual output, citations and rank")
    st.caption("Citation averages include reported zeros but exclude missing counts.")
    st.dataframe(tables["yearly_statistical_summary"], width="stretch", hide_index=True)
    st.markdown("#### Rank by year")
    st.dataframe(tables["country_rank_evolution"], width="stretch", hide_index=True)
    with st.expander("Country groups by publication count"):
        st.dataframe(tables["country_productivity_categories"], width="stretch", hide_index=True)

    _section(6, "Publications and authors",
             "Each paper appears once, in corpus order. The byline includes all authors, "
             "using full names when available and abbreviated names otherwise.")
    st.dataframe(tables["country_publications"], width="stretch", hide_index=True,
                 column_config={"Title": st.column_config.TextColumn(width="large"),
                                "Authors": st.column_config.TextColumn(width="large")})
    st.download_button(
        "Download publications and authors (CSV)",
        exports[f"Results/{safe_name}_country_publications.csv"],
        f"{safe_name}_country_publications.csv", "text/csv",
    )

    _section(7, "Downloads")
    st.download_button(
        "Download complete country case study (ZIP)",
        exports[f"{safe_name}_Chronotome_Case_Study.zip"],
        f"{safe_name}_Chronotome_Case_Study.zip", "application/zip", type="primary",
    )
    st.download_button(
        "Download country report (TXT)",
        exports[f"Results/{safe_name}_Statistical_Report.txt"],
        f"{safe_name}_Statistical_Report.txt", "text/plain",
    )
    st.download_button(
        "Download all case-study tables (Excel)",
        exports[f"Results/{safe_name}_Country_Case_Study.xlsx"],
        f"{safe_name}_Country_Case_Study.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()
    st.button(back_label, key="case-study-bottom-back", type="primary", on_click=_request_case)


def render_geographic_analysis():
    """Render country collaboration, impact, and network analyses."""
    if "geographic_case_token" in st.session_state:
        _change_country_view()
    if st.session_state.get("geographic_case_result") is not None:
        # Streamlit discards widgets that did not render. Keep the settings
        # associated with the existing results while the case study is open.
        for key in list(st.session_state):
            if key.startswith("geo_"):
                st.session_state[key] = st.session_state[key]
        _render_country_case_study(st.session_state["geographic_case_result"])
        return
    st.title(page_label("Geographic analysis"))
    data, dataset_signature, source = guided_handoff("Geographic analysis")
    if data is None:
        st.info("Run Corpus & production first.")
        return
    if "Countries_Extracted" not in data.columns:
        st.error("No country data were found. Review the affiliations in Entity resolution.")
        return
    known = int(data["Countries_Extracted"].str.len().gt(0).sum())
    st.caption(f"{len(data):,} publications from {source} · {known:,} ({known / len(data):.1%}) with a known country")
    missing = [column for column in ("Publication Year", "Cited by") if column not in data.columns]
    if missing:
        st.warning(f"Missing fields: {', '.join(missing)}. You can still compare publication counts and collaboration.")

    basic_left, basic_mid, basic_right, basic_last = st.columns(4)
    collaboration_top_n = basic_left.number_input(
        "Countries in the collaboration chart", min_value=1, max_value=50, value=10,
        help="Countries are ranked by publication count.", key="geo_collaboration_top_n",
    )
    impact_top_n = basic_mid.number_input(
        "Countries in the impact chart", min_value=1, max_value=50, value=15,
        help="Ranks countries by mean MNCS after applying the publication minimum.", key="geo_impact_top_n",
    )
    min_papers = basic_right.number_input(
        "Minimum papers for country impact", min_value=1, max_value=100,
        value=int(DEFAULT_CONFIG["country_min_papers"]),
        help="Reduces unstable MNCS rankings from countries with very few papers.", key="geo_min_papers",
    )
    exclude_unknown = basic_last.checkbox(
        "Exclude unknown countries from rankings", value=True,
        help="Papers without a known country remain in the publication table.", key="geo_exclude_unknown",
    )
    with st.expander("Citation charts and network settings"):
        adv_left, adv_mid, adv_right, adv_last = st.columns(4)
        advanced_min_publications = adv_left.number_input(
            "Minimum papers for performance matrix", min_value=1, max_value=100,
            value=int(DEFAULT_CONFIG["country_min_papers"]),
            key="geo_advanced_min_pubs",
        )
        citation_top_n = adv_mid.number_input(
            "Countries in citation distribution", min_value=1, max_value=50, value=15,
            key="geo_citation_top_n",
        )
        network_top_n = adv_right.number_input(
            "Countries in collaboration network", min_value=2, max_value=100, value=30,
            key="geo_network_top_n",
        )
        top_k_edges = adv_last.number_input(
            "Strongest ties per country", min_value=1, max_value=20, value=5,
            key="geo_top_k_edges",
        )
        network_iterations = st.number_input(
            "Spring-layout iterations", min_value=25, max_value=1000, value=250, step=25,
            help="Lower this for faster rendering on very large networks.", key="geo_network_iterations",
        )
    generate_analysis = st.button(
        "Generate geographic analysis",
        type="primary",
        key="generate-geographic-analysis",
    )
    analysis_signature = (
        "svg-preview-v1", dataset_signature, int(collaboration_top_n), int(impact_top_n),
        int(min_papers), bool(exclude_unknown), int(advanced_min_publications),
        int(citation_top_n), int(network_top_n), int(top_k_edges), int(network_iterations),
    )

    results = st.session_state.get("geographic_analysis_results")
    current = results is not None and st.session_state.get("geographic_analysis_signature") == analysis_signature
    if generate_analysis and data is not None:
        try:
            with st.spinner("Comparing countries and drawing the collaboration network…"):
                result = run_geographic_bibliometrics(
                    data,
                    collaboration_top_n=int(collaboration_top_n),
                    impact_top_n=int(impact_top_n),
                    min_papers=int(min_papers),
                    exclude_unknown=bool(exclude_unknown),
                    advanced_min_publications=int(advanced_min_publications),
                    citation_top_n=int(citation_top_n),
                    network_top_n=int(network_top_n),
                    top_k_edges_per_node=int(top_k_edges),
                    network_layout_iterations=int(network_iterations),
                )
                clear_downstream_state("geographic")
                st.session_state["geographic_analysis_results"] = result
                st.session_state["geographic_analysis_signature"] = analysis_signature
                results = result
                current = True
        except (ValueError, KeyError) as exc:
            st.error(f"Geographic analysis could not run: {exc}")
        except Exception as exc:
            st.error(f"An unexpected country value stopped geographic analysis: {exc}")

    if not current:
        if results is not None:
            st.caption("Settings changed. Generate the analysis again to update the results.")
        return
    for warning in results["warnings"]:
        st.warning(warning)

    tables, figures, exports = results["tables"], results["figures"], results["exports"]
    metadata = results["metadata"]
    _section(1, "Country coverage")
    with st.expander("How Chronotome counts papers by country"):
        st.markdown(
            """
**Single-country publications (SCP)** have affiliations in one country. **Multi-country publications (MCP)**
have affiliations in at least two countries. Papers without an identifiable country are marked **Unknown**.

Each country receives one count per paper, even if several authors share that country. A paper with
affiliations in Spain and Italy counts once for Spain and once for Italy.
            """
        )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Papers analyzed", f"{metadata['articles_analyzed']:,}")
    c2.metric("Countries", f"{metadata['active_countries']:,}")
    c3.metric("Domestic papers (SCP)", f"{metadata['scp_articles']:,}")
    c4.metric("International papers (MCP)", f"{metadata['mcp_articles']:,}")
    st.dataframe(tables["country_classification_summary"], width="stretch", hide_index=True)

    _section(2, "Domestic and international publications")
    st.dataframe(tables["top_countries_by_volume"], width="stretch", hide_index=True)
    _render_figure(exports, "top_10_countries_collaboration", figures.get("top_10_countries_collaboration"))
    with st.expander("Complete country collaboration table"):
        st.dataframe(tables["country_collaboration_summary"], width="stretch", hide_index=True)

    _section(3, "Citation impact by country",
             "Each country’s score averages the defined MNCS values of its papers. "
             "A paper with an MNCS of 1 received the corpus average for its publication year.")
    impact_table = tables["top_countries_by_mncs"]
    top_cited = tables["top_countries_by_total_citations"]
    if top_cited.empty:
        st.caption("No citation counts are available for the countries in this analysis.")
    elif impact_table.empty:
        st.caption("No country meeting the minimum-paper threshold has a defined MNCS.")
    else:
        st.dataframe(impact_table, width="stretch", hide_index=True)
        _render_figure(exports, "country_impact_comparison", figures.get("country_impact_comparison"))
    with st.expander("Complete country volume and impact table"):
        st.dataframe(tables["country_master_stats"], width="stretch", hide_index=True)

    _section(4, "Total citations by country",
             "Citation coverage is the share of papers with a reported count, including zero.")
    if top_cited.empty:
        st.caption("A ranking requires citation counts from the source database.")
    else:
        st.dataframe(top_cited, width="stretch", hide_index=True)
        _render_figure(exports, "Country_Citation_Impact_Distribution", figures.get("Country_Citation_Impact_Distribution"))

    _section(5, "Publication volume and citation impact",
             "The horizontal axis shows publication counts on a log scale. Height and color show mean MNCS. "
             "Larger bubbles indicate more total citations.")
    if "Plots/Scientometric_Performance_Matrix_Productivity_vs_Impact.png" in exports:
        _render_figure(
            exports, "Scientometric_Performance_Matrix_Productivity_vs_Impact",
            figures.get("Scientometric_Performance_Matrix_Productivity_vs_Impact"),
        )
        with st.expander("Countries included in the matrix"):
            st.dataframe(tables["country_performance_matrix_data"], width="stretch", hide_index=True)
    elif top_cited.empty:
        st.caption("The matrix requires citation counts and publication years.")
    else:
        st.caption("No country meeting the minimum-publication threshold has a defined MNCS.")

    _section(6, "International collaboration network",
             "Larger nodes have more collaborations across the displayed countries. "
             "Color shows mean MNCS, with gray for missing scores. Thicker links indicate more shared papers.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Countries in the network", f"{metadata['network_countries']:,}")
    c2.metric("Links in the network", f"{metadata['network_links']:,}")
    c3.metric("Countries shown", f"{metadata['displayed_network_countries']:,}")
    if "Plots/International_Collaboration_Network_Topology.png" in exports:
        _render_figure(
            exports, "International_Collaboration_Network_Topology",
            figures.get("International_Collaboration_Network_Topology"),
        )
        with st.expander("Network nodes"):
            st.dataframe(tables["international_collaboration_nodes"], width="stretch", hide_index=True)
        with st.expander("Network edges"):
            st.dataframe(tables["international_collaboration_edges"], width="stretch", hide_index=True)
    else:
        st.warning("No multi-country links were available for a collaboration network.")

    _section(7, "Countries and citations by paper", "Preview of up to 200 publications.")
    preview_columns = [
        column for column in (
            "Title", "Publication Year", "Countries_Extracted", "Country_Classification", "Cited by", "MNCS"
        ) if column in results["data"].columns
    ]
    st.dataframe(results["data"][preview_columns].head(200), width="stretch", hide_index=True)

    _section(8, "Downloads")
    st.download_button(
        "Download country tables, figures and network data (ZIP)",
        exports["chronotome_geographic_distribution_outputs.zip"],
        "chronotome_geographic_distribution_outputs.zip", "application/zip", type="primary",
    )
    st.download_button(
        "Download all country tables (Excel)",
        exports["Results/geographic_distribution_tables.xlsx"],
        "geographic_distribution_tables.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    for filename, label in (
        ("international_collaboration_nodes.csv", "Network nodes (CSV)"),
        ("international_collaboration_edges.csv", "Network edges (CSV)"),
        ("top_countries_by_total_citations.csv", "Top countries by citations (CSV)"),
    ):
        path = f"Results/{filename}"
        if path in exports:
            st.download_button(f"Download {label}", exports[path], filename, "text/csv", key=f"geo-{filename}")
    st.download_button(
        "Download country collaboration summary (CSV)", exports["Results/country_collaboration_summary.csv"],
        "country_collaboration_summary.csv", "text/csv",
    )
    st.download_button(
        "Download country statistics (CSV)", exports["Results/country_master_stats.csv"],
        "country_master_stats.csv", "text/csv",
    )
    st.download_button(
        "Download countries and citations by paper (Excel)",
        exports["Results/article_summary_with_country_classification.xlsx"],
        "article_summary_with_country_classification.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    _section(9, "Country case study",
             "Explore one country’s output over time, leading institutions, research partners and funding.")
    country_selector = results["tables"]["country_master_stats"].sort_values(
        ["Articles", "Country"], ascending=[False, True]
    )
    country_options = country_selector["Country"].astype(str).tolist()
    selector_epoch = st.session_state.get("country_selector_epoch", 0)
    selected_country = st.selectbox(
        "Country to analyze", country_options, index=None,
        placeholder="Select a country…", key=f"country-case-dropdown-{selector_epoch}",
    )
    if selected_country:
        selected_row = country_selector[country_selector["Country"].astype(str) == selected_country].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Publications", f"{int(selected_row['Articles']):,}")
        c2.metric("MCP share", f"{float(selected_row['MCP %']):.1f}%")
        selected_mncs = pd.to_numeric(selected_row["MNCS"], errors="coerce")
        c3.metric("MNCS", "N/A" if pd.isna(selected_mncs) else f"{selected_mncs:.2f}")
        st.button(f"Open {selected_country} case study", type="primary", key="case-study-open",
                  on_click=_request_case, args=(selected_country,))

    st.divider()
    st.markdown("#### Where next?")
    destinations = ("Advanced analyses", "Thematic analysis", "Institutional analysis")
    for column, page in zip(st.columns(len(destinations)), destinations):
        if column.button(
            f"Continue to {page_label(page).lower()}", type="primary" if page == destinations[0] else "secondary",
            key=f"geographic-to-{page.split()[0].lower()}", disabled=bool(workflow_blocker(page)),
        ):
            navigate_to_page(page)
