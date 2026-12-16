"""Batch counterparts of the overlays in Explore this network."""

from __future__ import annotations

from copy import deepcopy

import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from .export import dataframe_csv, dataframe_excel, figure_pdf, figure_png, figure_svg, release_figures
from .institutional_explorer import institutional_edge_history
from .network_backbone import network_backbone
from .network_periods import period_counts, rank_link_changes
from .regional_explorer import regional_edge_history


def _edges(result):
    if not result or not result.get("map_edges"):
        raise ValueError("The selected network has no displayed collaboration links.")
    return result["map_edges"]


def _node_ids(table, edges):
    # Regional affiliations with identical institution labels can be distinct nodes.
    for side, key in (("A", "source"), ("B", "target")):
        table[f"Node {side}"] = table["Link ID"].map({edge["id"]: edge[key] for edge in edges})


def _overlay(result, title, highlights, styles):
    """Keep the original coordinates and draw highlights above faint all-years paths."""
    figure = deepcopy(result["map_figure"])
    axis = figure.axes[0]
    segments = {}
    for collection in axis.collections:
        group = collection.get_gid()
        if group in ("ct-edges-weak", "ct-edges-strong"):
            segments[group] = collection.get_segments()
            collection.set_color("#858585")
            collection.set_linewidth(0.65)
            collection.set_alpha(0.22)

    original = figure.legends[0]
    handles = original.legend_handles[:3]  # Keep the original three node encodings.
    labels = [text.get_text() for text in original.get_texts()[:3]]
    original.set_visible(False)
    for label, (color, linestyle) in styles.items():
        paths = [segments[e["group"]][e["index"]] for e in result["map_edges"]
                 if highlights.get(e["id"]) == label]
        if paths:
            axis.add_collection(LineCollection(paths, colors=color, linewidths=2.3, linestyles=linestyle,
                                               zorder=1.5, alpha=0.95), autolim=False)
            handles.append(Line2D([], [], color=color, linestyle=linestyle, linewidth=2.3))
            labels.append(label)
    if len(highlights) < len(result["map_edges"]):
        handles.append(Line2D([], [], color="#c8c8c8"))
        labels.append("Other all-years links")
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.015, 0.012), ncol=3, fontsize=12,
                  frameon=True, facecolor="white", framealpha=0.8)
    metadata = result["metadata"]
    scope = metadata.get("analysis_name") or f"{metadata.get('region_label', 'Regional')} · {metadata['publication_type']}"
    figure.suptitle(f"{scope.replace('_', ' ')}\n{title}", fontsize=20, parse_math=False)
    return figure


def _report(result, name, table, title, highlights, styles, include_archive):
    _node_ids(table, result["map_edges"])
    files = {
        f"Results/{name}.csv": dataframe_csv(table),
        f"Results/{name}.xlsx": dataframe_excel(table, name.replace("_", " ").title()),
    }
    if result.get("map_figure") is not None:
        figure = _overlay(result, title, highlights, styles)
        try:
            files[f"Plots/{name}.svg"] = figure_svg(figure)
            files[f"Plots/{name}.pdf"] = figure_pdf(figure)
            files[f"Plots/{name}.png"] = figure_png(figure, dpi=600)
        finally:
            release_figures([figure])
    if include_archive:
        from .runner import _attach_archive

        _attach_archive(files, f"{name}.zip")
    metadata = result["metadata"]
    return {
        "tables": {name: table}, "exports": files, "warnings": [],
        "metadata": {"n_documents": metadata.get("regional_papers", metadata.get("articles")),
                     "highlighted_links": len(highlights)},
    }


def run_backbone_report(result, *, method="disparity", alpha=0.05, top_n=10, include_archive=False):
    """Select displayed edges using the same full-graph weights as the guided report."""
    edges = _edges(result)
    graph = result["full_graph"] if "full_graph" in result else result["graph"]
    table = network_backbone(graph, edges, method=method, alpha=alpha, top_n=top_n)
    selected = table.loc[table["Highlighted"], "Link ID"]
    label = f"Local disparity filter (α = {alpha:g})" if method == "disparity" else "Strongest collaborations"
    title = f"{label} · {len(selected):,} of {len(edges):,} displayed links highlighted"
    return _report(result, "network_backbone", table, title, dict.fromkeys(selected, "Highlighted"),
                   {"Highlighted": ("#0069a6", "solid")}, include_archive)


def _windows(history, periods):
    if periods is None:
        years = sorted(year for year in history["papers_by_year"] if year is not None)
        if len(years) < 2:
            raise ValueError("Time Machine needs papers from at least two publication years.")
        middle = len(years) // 2
        return (years[0], years[middle - 1]), (years[middle], years[-1])
    from .lineages import normalize_periods

    windows = normalize_periods(periods)
    if len(windows) != 2:
        raise ValueError("Time Machine requires exactly two periods.")
    return windows


def _period_label(window):
    start, end = window
    return str(start) if start == end else f"{start}–{end}"


def run_time_machine(result, *, affiliations=None, periods=None, include_archive=False):
    """Compare shares of eligible publications without re-laying out the all-years map."""
    edges = _edges(result)
    pairs = [(edge["source"], edge["target"]) for edge in edges]
    if "full_graph" in result:
        history = institutional_edge_history(result, pairs)
    else:
        if affiliations is None:
            raise ValueError("Regional period comparisons need the resolved affiliation table.")
        history = regional_edge_history(affiliations, result, pairs)
    earlier, later = _windows(history, periods)
    total_a, counts_a = period_counts(history, earlier)
    total_b, counts_b = period_counts(history, later)
    if not total_a or not total_b:
        raise ValueError("Time Machine requires eligible publications in both periods.")

    temporal = []
    for edge, pair in zip(edges, pairs):
        key = tuple(sorted(pair))
        temporal.append({**edge, "a": counts_a[key], "b": counts_b[key]})
    ranks = {key: i for i, key in enumerate(rank_link_changes(temporal, total_a, total_b), 1)}
    highlights = {}
    rows = []
    for edge in temporal:
        a, b = edge["a"], edge["b"]
        delta = b * total_a - a * total_b
        if edge["id"] in ranks:
            highlights[edge["id"]] = "Larger share" if delta > 0 else "Smaller share"
        rows.append({
            "Link ID": edge["id"], "Institution A": edge["u"], "Institution B": edge["v"],
            "Shared papers (all years)": edge["count"],
            "Earlier start": earlier[0], "Earlier end": earlier[1], "Earlier eligible papers": total_a,
            "Earlier shared papers": a, "Earlier share (%)": 100 * a / total_a,
            "Later start": later[0], "Later end": later[1], "Later eligible papers": total_b,
            "Later shared papers": b, "Later share (%)": 100 * b / total_b,
            "Change (percentage points)": 100 * delta / (total_a * total_b),
            "Highlight rank": ranks.get(edge["id"]),
        })
    table = pd.DataFrame(rows)
    table["Highlight rank"] = table["Highlight rank"].astype("Int64")
    table = table.sort_values("Highlight rank", kind="stable", ignore_index=True)
    title = f"Time Machine · {_period_label(earlier)} to {_period_label(later)} · {len(ranks)} links highlighted"
    report = _report(result, "time_machine", table, title, highlights,
                     {"Larger share": ("#0072b2", "solid"), "Smaller share": ("#b54b00", "dashed")},
                     include_archive)
    report["metadata"].update(periods=(earlier, later), period_papers=(total_a, total_b))
    undated = history["papers_by_year"].get(None, 0)
    if undated:
        report["warnings"].append(f"Time Machine: {undated:,} papers without a year count only in all-years totals.")
    return report
