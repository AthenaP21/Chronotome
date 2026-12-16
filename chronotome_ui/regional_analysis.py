"""Regional research networks from the current resolved affiliations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chronotome_core import run_regional_analysis
from chronotome_core.regional_figures import RESEARCH_NETWORK_PALETTES
from chronotome_core.regions import COUNTRY_OPTIONS, REGION_PRESETS, canonicalize_region_country
from chronotome_ui.figure_controls import render_customizable_figure
from chronotome_ui.network_explorer import render_network_explorer_section
from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.research_network_comparison import (
    remember_regional_network, render_research_network_comparison,
)
from chronotome_ui.state import guided_handoff, page_label, workflow_blocker


_RESULT_KEY = "regional-analysis-result"
_NETWORK_SVG = "Plots/regional_collaboration_network.svg"
_EXCEL_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_PUBLICATION_LABELS = {
    "All": "All publications",
    "MCP": "Multi-country publications (MCP)",
    "SCP": "Single-country domestic production (SCP)",
}


def _region_settings(affiliations: pd.DataFrame) -> tuple[str, tuple[str, ...], str, str]:
    label = st.selectbox(
        "Region or membership group", [*REGION_PRESETS, "Custom countries"],
        key="regional-scope",
    )
    if label == "Custom countries":
        corpus_countries = {
            canonicalize_region_country(country)
            for country in affiliations["Country_Standardized"].dropna().unique()
        }
        options = sorted(set(COUNTRY_OPTIONS) | (corpus_countries - {None}), key=str.casefold)
        selected = st.multiselect(
            "Countries and areas to include", options, key="regional-custom-countries",
            placeholder="Search for countries or areas",
        )
        countries = tuple(sorted(selected))
        description, source = "Countries and areas selected for this analysis.", ""
    else:
        preset = REGION_PRESETS[label]
        countries, description, source = preset.countries, preset.description, preset.source_url
    st.caption(description)
    if source:
        st.markdown(f"[Membership or classification source]({source})")
    if countries:
        with st.expander(f"View the {len(countries):,} countries and areas in this scope"):
            st.dataframe(
                pd.DataFrame({"Country or area": countries}),
                hide_index=True, width="stretch", height=235,
            )
    return label, countries, description, source


def _article_country_counts() -> pd.Series | None:
    """Use whole-publication counts, including addresses without a resolved institution."""
    articles = st.session_state.get("entity_resolution_results", {}).get("article_summary")
    if not isinstance(articles, pd.DataFrame) or "Country_Count" not in articles:
        return None
    counts = articles["Country_Count"]
    if "Article_Index" in articles:
        return pd.Series(counts.array, index=articles["Article_Index"], copy=False)
    return counts


def _render_results(label: str, entry: dict, affiliations: pd.DataFrame) -> None:
    result = entry["result"]
    for warning in result["warnings"]:
        st.warning(warning)
    tables, metadata, exports = result["tables"], result["metadata"], result["exports"]
    st.header(f"Network summary: {label}")
    institutions, papers, links = st.columns(3)
    institutions.metric("Institutions in the region", f"{metadata['regional_institutions']:,}")
    papers.metric("Papers with a regional institution", f"{metadata['regional_papers']:,}")
    links.metric("Collaboration links", f"{metadata['network_edges']:,}")

    st.header("Institutions by publication count")
    ranking = tables["institution_ranking"]
    if ranking.empty:
        st.info("No resolved institutions match this selection in the current corpus.")
    else:
        st.dataframe(
            ranking[["Institution", "Publications"]].head(30),
            hide_index=True, width="stretch",
        )
    if "Plots/regional_institution_ranking.svg" in exports:
        render_customizable_figure(
            exports, "regional_institution_ranking", "regional-institution-ranking",
            figure=result.get("figures", {}).get("regional_institution_ranking"),
        )

    st.header("Institutional collaboration network")
    if _NETWORK_SVG in exports:
        svg = render_customizable_figure(
            exports, "regional_collaboration_network", "regional-collaboration-network",
            figure=result.get("figures", {}).get("regional_collaboration_network"),
        )
        render_network_explorer_section(svg, affiliations, entry, scope="regional")
    else:
        st.info("No collaboration links meet the current settings.")

    st.header("Downloads")
    archive, workbook, network = st.columns(3)
    archive.download_button(
        "Download regional results (ZIP)", exports["chronotome_regional_analysis.zip"],
        "chronotome_regional_analysis.zip", "application/zip", type="primary",
    )
    workbook.download_button(
        "Download regional tables (Excel)", exports["Results/regional_analysis_tables.xlsx"],
        "regional_analysis_tables.xlsx", _EXCEL_MIME,
    )
    network.download_button(
        "Download network (GraphML)", exports["Results/regional_network.graphml"],
        "regional_network.graphml", "application/graphml+xml",
    )


def render_regional_analysis() -> None:
    """Explore institutional coauthorship without re-uploading the corpus."""
    st.title(page_label("Regional analysis"))
    affiliations, dataset_signature, source = guided_handoff("Regional analysis")
    if affiliations is None:
        st.info("Complete Entity resolution to map regional networks.")
        return
    st.caption(f"{len(affiliations):,} affiliation records from {source}")

    st.subheader("Region and publication filters")
    label, countries, description, source_url = _region_settings(affiliations)
    choices = st.columns(2)
    publication_type = choices[0].selectbox(
        "Publications to include", tuple(_PUBLICATION_LABELS), format_func=_PUBLICATION_LABELS.__getitem__,
        key="regional-publication-type",
        help="MCP and SCP are based on all resolved affiliation countries on each publication, not just this region.",
    )
    palette = choices[1].selectbox("Network palette", RESEARCH_NETWORK_PALETTES, key="regional-network-palette")
    include_external = st.toggle(
        "Include partners outside the region", key="regional-external-partners",
        help="Add links between a regional institution and an external partner. The ranking stays regional.",
    )
    thresholds = st.columns(2)
    min_shared_papers = thresholds[0].number_input(
        "Minimum shared papers per link", 1, 5000, 1, key="regional-min-shared-papers",
        help="Raise this threshold to focus on repeated coauthorship.",
    )
    max_institutions = thresholds[1].number_input(
        "Maximum institutions per paper for links", 2, 500, 50, key="regional-max-institutions",
        help="Larger papers still count in the ranking but are excluded from collaboration links.",
    )
    signature = (
        dataset_signature, label, countries, publication_type, palette,
        include_external, min_shared_papers, max_institutions,
    )
    entry = st.session_state.get(_RESULT_KEY)
    if entry and entry["signature"][0] != dataset_signature:
        st.session_state.pop(_RESULT_KEY, None)
        entry = None
    if st.button("Generate regional analysis", type="primary", disabled=not countries, key="generate-regional-analysis"):
        try:
            with st.spinner(f"Building regional results for {label}…"):
                result = run_regional_analysis(
                    affiliations, countries, region_label=label,
                    region_definition=description, region_source_url=source_url,
                    publication_type=publication_type, article_country_counts=_article_country_counts(),
                    palette=palette, include_external=include_external,
                    min_shared_papers=min_shared_papers, max_institutions_per_paper=max_institutions,
                )
            entry = {"signature": signature, "result": result}
            st.session_state[_RESULT_KEY] = entry
            preview_label = f"{label} · {_PUBLICATION_LABELS[publication_type]} · {palette}"
            if include_external or min_shared_papers > 1 or max_institutions != 50:
                options = ["External partners"] if include_external else []
                if min_shared_papers > 1:
                    options.append(f"≥ {min_shared_papers} papers/link")
                if max_institutions != 50:
                    options.append(f"≤ {max_institutions} institutions/paper")
                preview_label += f" ({', '.join(options)})"
            remember_regional_network(
                dataset_signature, signature, preview_label, result["exports"].get(_NETWORK_SVG),
            )
        except (ValueError, KeyError) as exc:
            st.error(f"Could not build the regional network: {exc}")

    if not entry:
        if not countries:
            st.info("Select at least one country or area to run a custom analysis.")
    elif entry["signature"] != signature:
        st.info("Run the analysis again to apply the new settings.")
    else:
        _render_results(label, entry, affiliations)

    render_research_network_comparison(dataset_signature)
    st.divider()
    st.markdown("#### Where next?")
    if st.button("Continue to research discovery", type="primary", key="regional-to-discovery",
                 disabled=bool(workflow_blocker("Research discovery"))):
        navigate_to_page("Research discovery")
