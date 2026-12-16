"""Regional figures using the institutional chart layout."""

from __future__ import annotations

from heapq import nsmallest

import networkx as nx
import pandas as pd
from matplotlib import colormaps, rc_context
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure

from .institutional_bibliometrics import _network_figure, _top_institutions_figure


_PALETTES = {
    "Research": LinearSegmentedColormap.from_list(
        "regional_research", ("#4A2274", "#355DAD", "#26968A", "#B4DC67"),
    ),
    "Plasma": "plasma",
    "Cividis": "cividis",
}
RESEARCH_NETWORK_PALETTES = tuple(_PALETTES)
_MAX_NETWORK_NODES = 30


def _regional_plot_nodes(graph: nx.Graph) -> list[str]:
    """Keep productive linked institutions, plus the strongest link's endpoints."""
    if not graph.number_of_edges():
        return []
    ranked = nsmallest(
        _MAX_NETWORK_NODES,
        (node for node, degree in graph.degree() if degree),
        key=lambda node: (-graph.nodes[node]["publications"], not graph.nodes[node]["in_region"], str(node)),
    )
    strongest = max(
        graph.edges(data=True), key=lambda edge: (edge[2]["weight"], *sorted(map(str, edge[:2]))),
    )
    return list(dict.fromkeys([*strongest[:2], *ranked]))[:_MAX_NETWORK_NODES]


def regional_figures(result: dict, region_label: str, *, palette: str = "Research") -> dict[str, Figure]:
    """Render the institutional layout and record the links actually visible on the map."""
    if palette not in _PALETTES:
        raise ValueError(f"Unknown research network palette: {palette!r}.")
    cmap = colormaps.get_cmap(_PALETTES[palette])
    graph = result["graph"]
    metadata = result["metadata"]
    analysis_name = f"Regional_{metadata['publication_type']}"
    ranked_nodes = pd.DataFrame({"Node ID": _regional_plot_nodes(graph)})
    ranking = result["tables"]["institution_ranking"].rename(
        columns={"Publications": "Number_of_Publications"},
    )
    map_edges = []
    with rc_context({"text.parse_math": False}):
        network, _ = _network_figure(
            graph, ranked_nodes, _MAX_NETWORK_NODES, analysis_name, cmap=cmap,
            node_column="Node ID", label_attribute="institution", strong_edge_color=to_hex(cmap(0.1)),
            map_edges=map_edges,
        )
        figures = {
            "regional_institution_ranking": _top_institutions_figure(
                ranking, analysis_name, metadata["regional_papers"], cmap=cmap, node_column="Node ID",
            ),
            "regional_collaboration_network": network,
        }
    result["map_edges"] = map_edges
    return {key: figure for key, figure in figures.items() if figure is not None}
