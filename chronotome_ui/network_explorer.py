"""Optional paper evidence and period comparison on an existing network figure."""

from __future__ import annotations

from functools import partial
from hashlib import sha256
from typing import Literal

import pandas as pd
import streamlit as st

from chronotome_core.export import dataframe_csv
from chronotome_core.institutional_explorer import institutional_edge_evidence, institutional_edge_history
from chronotome_core.network_backbone import network_backbone
from chronotome_core.network_periods import period_counts, rank_link_changes
from chronotome_core.regional_explorer import regional_edge_evidence, regional_edge_history
from chronotome_ui.network_explorer_component import render_network_explorer


def _period_label(period):
    first, last = period
    return str(first) if first == last else f"{first}–{last}"


def _time_controls(cache, edges, prefix, load_history):
    if "history" not in cache:
        with st.spinner("Counting shared papers by year…"):
            cache["history"] = load_history([(edge["source"], edge["target"]) for edge in edges])
    history = cache["history"]
    years = sorted(year for year in history["papers_by_year"] if year is not None)
    undated = history["papers_by_year"].get(None, 0)
    if len(years) < 2:
        st.info("Comparing periods needs papers from at least two publication years. Showing all years.")
        return None

    split = len(years) // 2
    with st.expander("Change periods"):
        left, right = st.columns(2)
        a = left.slider("Earlier period", years[0], years[-1], (years[0], years[split - 1]), key=prefix + "-a")
        b = right.slider("Later period", years[0], years[-1], (years[split], years[-1]), key=prefix + "-b")
        if undated:
            st.caption(f"{undated:,} papers without a publication year appear only in the all-years view.")
    if a[1] >= b[0]:
        st.warning("End the earlier period before the later one starts. Showing all years until the periods are separate.")
        return None
    total_a, counts_a = period_counts(history, a)
    total_b, counts_b = period_counts(history, b)
    st.markdown(f"#### What changed from {_period_label(a)} to {_period_label(b)}?")
    choices = {"highlights": "Biggest changes", "change": "All links", "a": "Earlier period", "b": "Later period"}
    view = st.radio(
        "Show on the map", list(choices), format_func=choices.__getitem__, horizontal=True,
        key=prefix + "-display", label_visibility="collapsed",
    )
    temporal_edges = []
    for edge in edges:
        pair = tuple(sorted((edge["source"], edge["target"])))
        temporal_edges.append({**edge, "a": counts_a.get(pair, 0), "b": counts_b.get(pair, 0)})
    if view == "highlights":
        ranked = rank_link_changes(temporal_edges, total_a, total_b)
        ranks = {key: i for i, key in enumerate(ranked, 1)}
        for edge in temporal_edges:
            edge["rank"] = ranks.get(edge["id"], 0)
        if ranked:
            first = next(edge for edge in temporal_edges if edge["rank"] == 1)
            direction = "rose" if first["b"] * total_a > first["a"] * total_b else "fell"
            # Institution names are data, not Markdown.
            st.text(f"Largest change: {first['u']} ↔ {first['v']}")
            st.write(f"Their share {direction} from **{100 * first['a'] / total_a:.1f}%** "
                     f"({first['a']:,} of {total_a:,} papers) to **{100 * first['b'] / total_b:.1f}%** "
                     f"({first['b']:,} of {total_b:,} papers).")
        elif not total_a or not total_b:
            st.info("One period has no eligible papers. Choose two periods with papers to compare their shares.")
        else:
            st.info("No links meet the highlight rule for these years. The all-years network is shown in gray.")
        st.caption("Up to five links, ranked by the change in their share of papers. A link needs at least "
                   "3 shared papers in either period and a shift of at least 1 percentage point.")
    else:
        st.caption(f"{_period_label(a)}: {total_a:,} eligible papers · {_period_label(b)}: {total_b:,} eligible papers")
    return view, (a, b), (total_a, total_b), temporal_edges


def _visible_papers(papers, view, periods):
    if view in {"all", "backbone", "backbone-context"}:
        return papers
    a, b = periods
    year = papers["Publication Year"]
    in_a, in_b = year.between(*a), year.between(*b)
    if view in {"a", "b"}:
        return papers.loc[in_a if view == "a" else in_b]
    visible = papers.loc[in_a | in_b].copy()
    visible.insert(0, "Period", in_a.loc[visible.index].map({True: "A", False: "B"}))
    return visible


def _backbone_controls(result, prefix):
    edges = result["map_edges"]
    graph = result["full_graph"] if "full_graph" in result else result["graph"]
    left, right = st.columns(2)
    mode = left.selectbox("Network view", (
        "Original network", "Strongest collaborations", "Locally significant backbone",
        "Backbone with faint contextual links",
    ), key=prefix + "-backbone-method")
    if mode == "Original network":
        return "all", edges
    context = mode == "Backbone with faint contextual links"
    if mode != "Strongest collaborations":
        alpha = right.select_slider("Local threshold (α)", options=[0.001, 0.01, 0.05, 0.1, 0.2],
                                    value=0.05, key=prefix + "-alpha")
        table = network_backbone(graph, edges, alpha=alpha)
        st.caption("A link stands out if its share of either institution’s collaborations is unusually large "
                   "in the full generated network (local p < α, unadjusted). An institution with one partner "
                   "cannot be tested on its own. [Method](https://doi.org/10.1073/pnas.0808904106)")
    else:
        count = right.number_input("Links to highlight", 1, len(edges), min(10, len(edges)), key=prefix + "-links")
        table = network_backbone(graph, edges, method="strongest", top_n=count)
        st.caption("Displayed links ranked by shared papers. Institution names break ties.")
    ranks = {item: i for i, item in enumerate(table.loc[table["Highlighted"], "Link ID"], 1)}
    st.caption(f"{len(ranks):,} of {len(edges):,} displayed links highlighted." +
               (" Other links remain in faint gray." if context else ""))
    with st.expander("Link evidence"):
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download link evidence (CSV)", dataframe_csv(table), "network_backbone.csv",
                           "text/csv", key=prefix + "-backbone-csv")
    return ("backbone-context" if context else "backbone",
            [{**edge, "rank": ranks.get(edge["id"], 0)} for edge in edges])


def render_network_explorer_section(
    svg: bytes | None, affiliations: pd.DataFrame | None, entry: dict, *, scope: Literal["global", "regional"],
) -> None:
    """Open a second, interactive view below the static map and its downloads."""
    result = entry["result"]
    edges = result.get("map_edges", [])
    if not edges or not svg:
        return
    # Scope-local node/edge IDs must not survive a change of dataset or settings.
    prefix = scope + "-explorer-" + sha256(repr(entry["signature"]).encode()).hexdigest()[:16]
    with st.container(border=True):
        explore = st.toggle("Explore this network", key=prefix + "-open",
                            help="Open the interactive map below. The original map stays above.")
        if not explore:
            entry.pop("explorer", None)
            return
        st.subheader("Interactive network")
        if scope == "regional":
            load_history = partial(regional_edge_history, affiliations, result)
            load_papers = partial(regional_edge_evidence, affiliations, result)
        else:
            load_history = partial(institutional_edge_history, result)
            load_papers = partial(institutional_edge_evidence, affiliations, result)
        needs_addresses = scope == "global" and (affiliations is None or "Article_Index" not in result["data"])
        _render_explorer(svg, entry, prefix, load_history, load_papers, needs_addresses)


def _render_explorer(svg, entry, prefix, load_history, load_papers, needs_addresses):
    result = entry["result"]
    edges = result["map_edges"]
    cache = entry.setdefault("explorer", {})
    view, periods, totals = "all", (), (0, 0)
    if st.toggle("Time Machine", key=prefix + "-time", help="Compare two publication periods on this map."):
        controls = _time_controls(cache, edges, prefix, load_history)
        if controls is not None:
            view, periods, totals, edges = controls
    else:
        view, edges = _backbone_controls(result, prefix)
    edge_id = render_network_explorer(
        svg, edges, key=prefix + "-map", view=view, totals=totals, selected=cache.get("selected"),
        period_labels=tuple(_period_label(period) for period in periods),
    )
    edge = next((item for item in edges if item["id"] == edge_id), None)
    if edge is None:
        cache.pop("selected", None)
        cache.pop("papers", None)
        return
    if cache.get("selected") != edge_id:
        cache["papers"] = load_papers(edge["source"], edge["target"])
        cache["selected"] = edge_id
    papers = _visible_papers(cache["papers"], view, periods)
    st.subheader("Papers behind this link")
    st.text(f"{edge['u']} ↔ {edge['v']}")
    if needs_addresses:
        st.caption("To see address entries alongside the papers, rerun Entity resolution and generate the network again.")
    if not len(papers):
        st.info("No shared papers for this link in the selected period.")
        return
    st.caption(f"{len(papers):,} shared paper{'s' if len(papers) != 1 else ''} · Affiliation entries from Entity resolution")
    page_size = 100
    offset = 0
    if len(papers) > page_size:
        pages = (len(papers) + page_size - 1) // page_size
        page = st.number_input("Page of papers", 1, pages, 1, key=f"{prefix}-{edge_id}-{view}-{periods}-page")
        offset = (page - 1) * page_size
    page_rows = papers.iloc[offset:offset + page_size]
    selection = st.dataframe(
        page_rows.rename(columns={
            "Article_Index": "Article ID",
            "Source affiliations": f"1 · {edge['u']} — affiliation entries",
            "Target affiliations": f"2 · {edge['v']} — affiliation entries",
        }),
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        key=f"{prefix}-{edge_id}-{view}-{periods}-{offset}-papers",
    )
    if len(papers) == 1 or selection.selection.rows:
        paper = page_rows.iloc[selection.selection.rows[0] if selection.selection.rows else 0]
        for column, label, field in zip(st.columns(2), (edge["u"], edge["v"]), ("Source affiliations", "Target affiliations")):
            with column:
                st.text(label)
                st.text(paper[field] if pd.notna(paper[field]) else "Affiliation entry unavailable.")
    else:
        st.caption("Select a paper to read its full affiliation entries.")
