"""Institutional productivity and collaboration networks."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chronotome_core import (
    run_institutional_analysis, run_institutional_community_visualization,
    run_topic_institutional_analysis,
)
from chronotome_core.institutional_bibliometrics import GLOBAL_INSTITUTIONAL_MODES
from chronotome_core.runner import DEFAULT_CONFIG
from chronotome_ui.figure_controls import render_customizable_figure
from chronotome_ui.navigation import navigate_to_page
from chronotome_ui.network_explorer import render_network_explorer_section
from chronotome_ui.state import guided_handoff, page_label, workflow_blocker


_PUBLICATION_LABELS = {
    "All": "All publications",
    "MCP": "MCP (multi-country publications)",
    "SCP": "SCP (single-country domestic production)",
}
ANALYSIS_LABELS = {
    mode: f"Global — {_PUBLICATION_LABELS[publication_type]}"
    for mode, publication_type in GLOBAL_INSTITUTIONAL_MODES.items()
}


def _section(number: int, title: str, caption: str | None = None):
    st.markdown("---")
    st.markdown(f"## {number}. {title}")
    if caption:
        st.caption(caption)


def _render_figure(exports: dict, basename: str, prefix: str):
    figure = st.session_state.get("_institutional_current_figures", {}).get(basename)
    render_customizable_figure(
        exports, basename, prefix, figure=figure,
        missing_message="No network figure could be produced for this filtered dataset.",
    )


def _matches_dataset(entry: dict, dataset_signature) -> bool:
    return isinstance(entry, dict) and entry.get("dataset_signature") == dataset_signature


def _matching_topic_dataset(dataset_signature):
    final = st.session_state.get("final_topic_model_results")
    if not final or st.session_state.get("thematic_model_dataset_signature") != dataset_signature:
        return None
    candidate = final.get("data", pd.DataFrame())
    if candidate.empty or "Dominant_Topic" not in candidate or "Institutions_Extracted" not in candidate:
        return None
    return candidate


def _next_regional_analysis():
    st.divider()
    st.markdown("#### Where next?")
    if st.button(
        "Continue to regional networks", key="institutional-to-regional",
        disabled=workflow_blocker("Regional analysis") is not None,
    ):
        navigate_to_page("Regional analysis")


def render_institutional_analysis():
    st.title(page_label("Institutional analysis"))
    data, dataset_signature, source = guided_handoff("Institutional analysis")
    if data is None:
        st.info("Complete entity resolution before building institutional networks.")
        return
    if "Institutions_Extracted" not in data:
        st.error("No institution data were found. Review affiliation coverage in Entity resolution.")
        return
    coverage = data["Institutions_Extracted"].str.len().gt(0).mean()
    st.caption(f"{len(data):,} publications from {source} · {coverage:.1%} with an identified institution")
    st.subheader("Global network settings")
    analysis_name = st.selectbox(
        "Publications to include", list(ANALYSIS_LABELS),
        format_func=lambda key: ANALYSIS_LABELS[key], key="institutional-analysis-mode",
    )
    with st.expander("How the publication filters are defined"):
        st.markdown(
            "- **All publications:** every publication.\n"
            "- **MCP:** papers with affiliations in at least two countries.\n"
            "- **SCP:** papers with affiliations in exactly one country."
        )
    setting_left, setting_right = st.columns(2)
    top_n_plot = setting_left.number_input(
        "Institutions shown in network", min_value=5, max_value=100,
        value=int(DEFAULT_CONFIG["institutional_top_n_plot"]),
        help="Top institutions by publication volume.", key="institutional-top-n-plot",
    )
    max_institutions = setting_right.number_input(
        "Maximum institutions per paper for links", min_value=2, max_value=500,
        value=int(DEFAULT_CONFIG["max_institutions_per_paper"]),
        help="Larger papers count toward productivity but do not add collaboration links.",
        key="institutional-max-institutions",
    )
    signature = (
        "institutional-v3", dataset_signature, analysis_name,
        int(top_n_plot), int(max_institutions),
    )
    cache = st.session_state.setdefault("institutional-analysis-cache", {})
    cached = cache.get(analysis_name)
    current = cached is not None and cached.get("signature") == signature
    if st.button("Generate institutional network", type="primary", key="generate-institutional-network"):
        try:
            with st.spinner("Building the institutional network…"):
                result = run_institutional_analysis(
                    data, analysis_name=analysis_name, top_n_list=1000,
                    top_n_plot=int(top_n_plot),
                    max_institutions_per_paper=int(max_institutions),
                )
            cache[analysis_name] = {
                "signature": signature,
                "dataset_signature": dataset_signature,
                "result": result,
            }
            # Keep completed scopes for visual comparison, but never retain
            # results from a different corpus in session.
            for cached_name, cached_entry in list(cache.items()):
                if not _matches_dataset(cached_entry, dataset_signature):
                    cache.pop(cached_name, None)
            current = True
        except (ValueError, KeyError) as exc:
            st.error(f"Institutional analysis could not run: {exc}")
        except Exception as exc:
            st.error(f"An unexpected institution value stopped the analysis: {exc}")
    if not current:
        if cached is not None:
            st.caption("Generate the network again to apply the new settings.")
        _next_regional_analysis()
        return
    result = cache[analysis_name]["result"]
    st.session_state["institutional-active-signature"] = signature
    st.session_state["institutional-analysis-results"] = result
    for warning in result["warnings"]:
        st.warning(warning)
    tables, exports, metadata = result["tables"], result["exports"], result["metadata"]
    st.session_state["_institutional_current_figures"] = result.get("figures", {})

    _section(1, "Network summary", ANALYSIS_LABELS[analysis_name])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered articles", f"{metadata['articles']:,}")
    c2.metric("Unique institutions", f"{metadata['institutions']:,}")
    c3.metric("Collaboration links", f"{metadata['network_edges']:,}")
    c4.metric("Mega-consortia excluded", f"{metadata['excluded_large_papers']:,}")
    st.dataframe(tables["analysis_summary"], width="stretch", hide_index=True)

    _section(2, "Institutions by publication count")
    st.dataframe(tables["institution_ranking"].head(15), width="stretch", hide_index=True)
    ranking_basename = f"Top_10_Institutions_By_Publications_{analysis_name}"
    _render_figure(exports, ranking_basename, f"institution-ranking-{analysis_name}")
    with st.expander("Complete institutional ranking"):
        st.dataframe(tables["institution_ranking"], width="stretch", hide_index=True)

    _section(3, "Institutional collaboration network",
             "Larger circles indicate more collaborations. Color shows degree centrality. Thicker links indicate more shared papers.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Full network nodes", f"{metadata['network_nodes']:,}")
    c2.metric("Full network edges", f"{metadata['network_edges']:,}")
    c3.metric("Displayed nodes", f"{metadata['displayed_nodes']:,}")
    network_basename = f"Collaboration_Network_Top_{int(top_n_plot)}_{analysis_name}"
    if f"Plots/{network_basename}.svg" in exports:
        affiliations = st.session_state.get("entity_resolution_results", {}).get("affiliations")
        svg = render_customizable_figure(
            exports, network_basename, f"institution-network-{analysis_name}",
            figure=result.get("figures", {}).get(network_basename),
        )
        render_network_explorer_section(svg, affiliations, cache[analysis_name], scope="global")
    else:
        st.warning("This scope contains no multi-institution edges to draw.")

    _section(4, "Collaboration communities",
             "The Louvain algorithm groups institutions by shared publications. Darker links connect members of the same group.")
    community_cache = st.session_state.setdefault("institutional-community-cache", {})
    cached_community = community_cache.get(analysis_name)
    button_label = "Regenerate communities" if cached_community else "Generate communities"
    if metadata["network_edges"] == 0:
        st.caption("Community detection requires at least one collaboration edge.")
    elif st.button(button_label, type="primary", key=f"generate-communities-{analysis_name}"):
        try:
            with st.spinner(f"Detecting and arranging {analysis_name} communities…"):
                community_result = run_institutional_community_visualization(
                    result, top_n_to_plot=int(DEFAULT_CONFIG["community_top_n_global"]),
                )
            community_cache[analysis_name] = {
                "signature": signature,
                "result": community_result,
            }
            for cached_name in list(community_cache):
                if cached_name != analysis_name:
                    community_cache.pop(cached_name, None)
            cached_community = community_cache[analysis_name]
        except (ValueError, KeyError) as exc:
            st.error(f"Communities could not be generated: {exc}")
        except Exception as exc:
            st.error(f"An unexpected network value stopped community generation: {exc}")
    if cached_community and cached_community.get("signature") == signature:
        community_result = cached_community["result"]
        st.session_state["_institutional_current_figures"] = community_result.get("figures", {})
        for warning in community_result["warnings"]:
            st.warning(warning)
        community_metadata = community_result["metadata"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Communities", f"{community_metadata['communities_full']:,}")
        c2.metric("Displayed institutions", f"{community_metadata['nodes_displayed']:,}")
        c3.metric("Partition source", community_metadata["community_source"])
        _render_figure(
            community_result["exports"], community_result["basename"],
            f"institution-community-{analysis_name}",
        )
        st.dataframe(community_result["tables"]["community_summary"], width="stretch", hide_index=True)
        with st.expander("Complete institution-to-community membership"):
            st.dataframe(
                community_result["tables"]["community_membership"],
                width="stretch", hide_index=True,
            )
        community_archive = f"chronotome_institutional_communities_{analysis_name}.zip"
        community_workbook = f"Results/Institutional_Communities_{analysis_name}.xlsx"
        left, right = st.columns(2)
        left.download_button(
            "Download community visualization package (ZIP)",
            community_result["exports"][community_archive], community_archive,
            "application/zip", key=f"community-zip-{analysis_name}",
        )
        right.download_button(
            "Download community membership (Excel)",
            community_result["exports"][community_workbook], community_workbook.split("/")[-1],
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"community-xlsx-{analysis_name}",
        )

    _section(5, "Institutions and shared papers")
    with st.expander("Collaboration pair counts", expanded=True):
        st.dataframe(tables["collaboration_counts"].head(250), width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Network nodes")
        st.dataframe(tables["network_nodes"].head(250), width="stretch", hide_index=True)
    with right:
        st.markdown("#### Network edges")
        st.dataframe(tables["network_edges"].head(250), width="stretch", hide_index=True)

    _section(6, "Network downloads")
    archive = f"chronotome_institutional_{analysis_name}_outputs.zip"
    workbook = f"Results/Institutional_Analysis_{analysis_name}.xlsx"
    left, right = st.columns(2)
    left.download_button(
        "Download institutional network (ZIP)", exports[archive], archive,
        "application/zip", type="primary",
    )
    right.download_button(
        "Download all institutional tables (Excel)", exports[workbook], workbook.split("/")[-1],
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    graphml = f"Results/network_data_{analysis_name}.graphml"
    st.download_button(
        "Download full network for Gephi/Cytoscape (GraphML)", exports[graphml], graphml.split("/")[-1],
        "application/graphml+xml",
    )

    _section(7, "Networks by LDA topic")
    topic_data = _matching_topic_dataset(dataset_signature)
    if topic_data is None:
        st.caption("Run topic modeling in Thematic analysis on this corpus to map institutions for a single topic.")
    else:
        topics = sorted(topic_data["Dominant_Topic"].dropna().unique(), key=lambda value: str(value))
        selected_topic = st.selectbox("Topic", topics, key="institutional-topic-selection")
        topic_key = str(selected_topic).replace(".", "_")
        topic_cache = st.session_state.setdefault("institutional-topic-cache", {})
        if st.button(f"Generate Topic {selected_topic} institutional network", key="run-topic-institutional"):
            try:
                with st.spinner(f"Building the Topic {selected_topic} institutional network…"):
                    topic_cache[topic_key] = run_topic_institutional_analysis(
                        topic_data, selected_topic, top_n_plot=25,
                        max_institutions_per_paper=int(max_institutions),
                    )
                    for cached_topic in list(topic_cache):
                        if cached_topic != topic_key:
                            topic_cache.pop(cached_topic, None)
            except (ValueError, KeyError) as exc:
                st.error(f"Topic network could not run: {exc}")
            except Exception as exc:
                st.error(f"An unexpected value stopped the topic network: {exc}")
        topic_result = topic_cache.get(topic_key)
        if topic_result:
            topic_name = topic_result["metadata"]["analysis_name"]
            st.session_state["_institutional_current_figures"] = topic_result.get("figures", {})
            st.dataframe(topic_result["tables"]["institution_ranking"].head(15), width="stretch", hide_index=True)
            _render_figure(
                topic_result["exports"], f"Top_10_Institutions_By_Publications_{topic_name}",
                f"topic-inst-ranking-{topic_key}",
            )
            topic_network = f"Collaboration_Network_Top_25_{topic_name}"
            if f"Plots/{topic_network}.svg" in topic_result["exports"]:
                _render_figure(topic_result["exports"], topic_network, f"topic-inst-network-{topic_key}")
            topic_archive = f"chronotome_institutional_{topic_name}_outputs.zip"
            st.download_button(
                f"Download Topic {selected_topic} institutional package (ZIP)",
                topic_result["exports"][topic_archive], topic_archive, "application/zip",
            )

    _next_regional_analysis()
