"""Explore term lineages and retrieve supporting papers for one transition at a time."""

from hashlib import sha256
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component

from chronotome_core.discovery_figures import _alluvial_svg
from chronotome_core.discovery_terms import dated_years
from chronotome_core.export import dataframe_csv
from chronotome_core.lineages import SIMILARITIES, default_periods, lineage_evidence, run_lineages
from chronotome_ui.discovery_controls import discovery_units, lineage_matching, parse_periods, report_zip


_diagram = declare_component("lineages", path=str(Path(__file__).with_name("lineages_component")))


def _show_transition(data, result, choice, key):
    transitions = result["transitions"]
    if not isinstance(choice, str) or choice not in set(transitions["Transition"]):
        return
    edge = transitions.loc[transitions["Transition"] == choice].iloc[0]
    source, target = edge["From"], edge["To"]
    kind = "Primary" if edge["Primary"] else "Secondary"
    st.markdown(f"#### {source} → {target} · {edge['Relationship']}")
    st.caption(f"{kind} link · Similarity {edge['Similarity']:.3f} · {len(edge['Terms'])} shared terms")
    members = result["memberships"]
    matched = members.loc[members["Theme"].isin((source, target)) & members["Term"].isin(edge["Terms"])]
    counts = matched.pivot(index="Term", columns="Theme", values="Papers")[[source, target]]
    st.dataframe(counts, width="stretch")
    papers = lineage_evidence(data, result, choice)
    st.caption(f"Showing up to 100 of {len(papers):,} papers with at least one shared term, 50 per period.")
    st.dataframe(papers.groupby("Side", sort=False).head(50), width="stretch", hide_index=True)
    st.download_button("Download all supporting papers (CSV)", dataframe_csv(papers),
                       f"{source}_to_{target}.csv", "text/csv", key=key + "-evidence")


def _show_diagnostics(result, key):
    pairs = result["diagnostics"]
    if pairs.empty:
        return
    with st.expander("Matching diagnostics", expanded=result["transitions"].empty):
        st.caption("Theme pairs that share terms are ranked by similarity. Select a row to read the full explanation "
                   "and shared terms. A dash means no pair shared terms or a period had no themes.")
        selected = st.dataframe(
            pairs.assign(Terms=pairs["Terms"].map(" · ".join)), width="stretch", hide_index=True,
            on_select="rerun", selection_mode="single-row",
            key=key + "-diagnostics", column_config={
                "Similarity": st.column_config.NumberColumn(format="%.4f"),
                "Terms": st.column_config.TextColumn("Shared concepts" if result["metadata"]["entity"] == "concepts"
                                                     else "Shared vocabulary"),
                "Reason": st.column_config.TextColumn(width="large"),
            },
        )
        index = selected.selection.rows[0] if selected.selection.rows else 0
        pair = pairs.iloc[index]
        if pair["Shared terms"]:
            metric = SIMILARITIES[result["metadata"]["similarity"]]
            st.caption(f"{pair['From']} → {pair['To']} · {metric}: {pair['Similarity']:.4f} · "
                       f"{pair['Decision']}. {pair['Reason']}")
            st.text(" · ".join(pair["Terms"]))
        else:
            st.caption(pair["Reason"])


def render_lineages(data, *, key):
    if "Publication Year" not in data:
        st.info("Thematic evolution requires publication years.")
        return
    years = sorted(set(map(int, dated_years(data))) - {0})
    if len(years) < 2:
        st.info("Thematic evolution requires at least two publication years.")
        return
    entity, ngram = discovery_units(data, key, words_only=True)
    if entity is None:
        return
    default = ", ".join(f"{start}–{end}" for start, end in default_periods(years))
    dates = st.text_input("Periods (inclusive)", default, key=key + "-periods",
                          help="Enter 2–12 non-overlapping periods in chronological order, separated by commas.")
    a, b, c = st.columns(3)
    minimum = a.number_input("Minimum papers per term per period", 1, value=2, key=key + "-min")
    limit = b.number_input("Maximum terms per period", 2, 250, 100, key=key + "-limit")
    metric = c.selectbox("Similarity", tuple(SIMILARITIES), format_func=SIMILARITIES.__getitem__, key=key + "-metric")
    try:
        matching = lineage_matching(key)
    except ValueError as exc:
        st.warning(str(exc))
        return
    with st.expander("How themes are linked"):
        st.caption("Each period groups co-occurring terms with Louvain clustering. Themes are compared using "
                   "the relative paper counts of their terms. Primary links maximize one-to-one similarity. "
                   "Secondary links identify splits and mergers only when one theme already has a primary "
                   "link between these periods. A missing link can reflect a threshold or vocabulary change, "
                   "not the end of research on a topic.")
    options = dict(entity=entity, ngram=ngram, min_documents=minimum, max_terms=limit, similarity=metric, **matching)
    slot = key + "-result"
    if st.button("Trace research lineages", type="primary", key=key + "-run"):
        st.session_state.pop(slot, None)
        try:
            with st.spinner("Matching term communities across periods…"):
                result = run_lineages(data, periods=parse_periods(dates), **options)
                svg = _alluvial_svg(result)
                archive = report_zip(result, "thematic_evolution", svg)
                st.session_state[slot] = dates, options, result, svg, archive
        except ValueError as exc:
            st.warning(str(exc))
    current = st.session_state.get(slot)
    if current is None or current[:2] != (dates, options):
        return
    _, _, result, svg, archive = current
    represented = int(result["periods"]["Papers"].sum())
    if represented != len(data):
        st.caption(f"{represented:,} of {len(data):,} papers fall within these periods. "
                   f"{result['metadata']['undated_papers']:,} papers have no usable publication year.")
    for warning in result["warnings"]:
        st.warning(warning)
    if not result["periods"]["Themes"].all():
        st.warning("At least one period has no linked terms. No change is inferred across this gap.")
    if result["transitions"].empty:
        st.info(result["metadata"]["matching_summary"])
    else:
        st.caption(result["metadata"]["matching_summary"])
        st.caption("Ribbon width counts shared terms, not papers. Darker ribbons mark primary continuations. "
                   "Select a ribbon to inspect the terms and papers behind it.")
    fingerprint = sha256(svg)
    fingerprint.update(repr((dates, options)).encode())
    chart_key = key + "-diagram-" + fingerprint.hexdigest()[:16]
    selection = _diagram(svg=svg.decode(), default=None, key=chart_key)
    _show_transition(data, result, selection, key)
    _show_diagnostics(result, chart_key)
    for name in ("themes", "transitions", "memberships", "periods"):
        with st.expander(name.capitalize()):
            st.dataframe(result[name], width="stretch", hide_index=True)
    st.download_button("Download lineage results (ZIP)", archive, "research_lineages.zip", "application/zip",
                       key=key + "-download")
