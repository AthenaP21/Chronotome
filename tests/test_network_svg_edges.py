"""Hit targets refer to original rendered links, not reprojected positions."""

import re
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import networkx as nx
import pandas as pd

from chronotome_core.export import figure_svg, release_figures
from chronotome_core.regional_figures import regional_figures


class NetworkSVGEdgeTests(unittest.TestCase):
    def test_actual_svg_paths_and_endpoint_ids_match_for_both_edge_groups(self):
        graph = nx.Graph()
        # The two Atlas institutions are deliberately indistinguishable by
        # display name. The evidence lookup must still address different IDs.
        for node, name in (("i1", "Atlas"), ("i2", "Atlas"), ("i3", "Zephyr"), ("i4", "Delta")):
            graph.add_node(node, institution=name, publications=5, in_region=True)
        for u, v, weight in (("i1", "i3", 4), ("i2", "i3", 3), ("i1", "i2", 1), ("i2", "i4", 2)):
            graph.add_edge(u, v, weight=weight)
        result = {
            "graph": graph,
            "tables": {"institution_ranking": pd.DataFrame({
                "Node ID": list(graph), "Institution": [d["institution"] for _, d in graph.nodes(data=True)],
                "Publications": [5] * 4,
            })},
            "metadata": {"publication_type": "All", "regional_papers": 10},
        }
        with patch("chronotome_core.institutional_bibliometrics.ADJUST_TEXT_AVAILABLE", False):
            figures = regional_figures(result, "Example")
        self.addCleanup(release_figures, figures.values())
        svg = ET.fromstring(figure_svg(figures["regional_collaboration_network"]))
        edges = result["map_edges"]
        self.assertEqual({e["id"] for e in edges}, {"weak-0", "weak-1", "strong-0", "strong-1"})
        positions = {}
        for edge in edges:
            group = svg.find(f".//*[@id='{edge['group']}']")
            self.assertIsNotNone(group)
            paths = group.findall("{http://www.w3.org/2000/svg}path")
            self.assertEqual(len(paths), 2)
            coords = re.findall(r"[-+]?[\d.]+(?:[eE][-+]?\d+)?", paths[edge["index"]].attrib["d"])
            self.assertEqual(len(coords), 4)
            u, v = edge["source"], edge["target"]
            for index in (edge["ui"], edge["vi"]):
                self.assertIsNotNone(svg.find(f".//*[@id='ct-label-{index}']"))
            self.assertEqual(edge["count"], graph[u][v]["weight"])
            self.assertEqual((edge["u"], edge["v"]), (graph.nodes[u]["institution"], graph.nodes[v]["institution"]))
            for node, xy in ((u, tuple(coords[:2])), (v, tuple(coords[2:]))):
                self.assertEqual(positions.setdefault(node, xy), xy)
        self.assertEqual(len(set(positions.values())), 4)
        for role in ("nodes", "legend", "colorbar"):
            self.assertIsNotNone(svg.find(f".//*[@id='ct-network-{role}']"))
        for which in ("strong", "weak"):
            for kind in ("handle", "label"):
                self.assertIsNotNone(svg.find(f".//*[@id='ct-legend-edge-{which}-{kind}']"))
        self.assertIsNotNone(svg.find(".//*[@id='ct-network-title']"))


if __name__ == "__main__":
    unittest.main()
