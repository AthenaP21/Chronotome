"""Explanatory overlays for an existing, possibly truncated, collaboration map."""

from __future__ import annotations

from numbers import Integral

import networkx as nx
import pandas as pd


def network_backbone(graph: nx.Graph, map_edges: list[dict], *, method: str = "disparity",
                     alpha: float = 0.05, top_n: int = 10) -> pd.DataFrame:
    """Assess displayed links without changing the graph or its layout.

    For the disparity filter, degree and strength refer to the full generated
    network, not the top-N view. Either testable endpoint can retain a link.
    See Serrano, Boguñá & Vespignani (2009), doi:10.1073/pnas.0808904106.
    """
    if method not in {"disparity", "strongest"} or not 0 < alpha < 1:
        raise ValueError("Choose disparity or strongest and an alpha strictly between zero and one.")
    if not isinstance(top_n, Integral) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("Choose a positive number of links.")
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError("Use an undirected, simple collaboration graph.")
    nodes = {edge[field] for edge in map_edges for field in ("source", "target")}
    degree = dict(graph.degree(nodes))
    strength = dict(graph.degree(nodes, weight="weight"))

    def endpoint(node, weight):
        # With one neighbor the sole weight is fixed. There is no local test.
        if degree[node] < 2:
            return None
        return ((strength[node] - weight) / strength[node]) ** (degree[node] - 1)

    rows = []
    for edge in map_edges:
        u, v = edge["source"], edge["target"]
        weight = graph.get_edge_data(u, v, default={}).get("weight")
        if u == v or not weight or weight < 0 or weight != edge["count"]:
            raise ValueError("The map link does not match the generated collaboration graph.")
        a, b = endpoint(u, weight), endpoint(v, weight)
        rows.append({
            "Link ID": edge["id"], "Institution A": edge["u"], "Institution B": edge["v"],
            "Shared papers": weight, "Degree A": degree[u], "Degree B": degree[v],
            "Strength A": strength[u], "Strength B": strength[v], "p A": a, "p B": b,
            "Highlighted": any(p is not None and p < alpha for p in (a, b)),
        })
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).sort_values(
        ["Shared papers", "Institution A", "Institution B", "Link ID"],
        ascending=[False, True, True, True], ignore_index=True,
    )
    if method == "strongest":
        table["Highlighted"] = table.index < top_n
    table["Method"] = method
    table["Threshold"] = alpha if method == "disparity" else top_n
    return table
