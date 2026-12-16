"""Regional maps share the original institutional plotting layout."""

import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import PathCollection

from chronotome_core.export import release_figures
from chronotome_core.institutional_bibliometrics import _network_figure
from chronotome_core.regional_figures import RESEARCH_NETWORK_PALETTES, regional_figures


def _bubbles(figure):
    return next(collection for collection in figure.axes[0].collections if isinstance(collection, PathCollection))


class RegionalFigureTests(unittest.TestCase):
    def setUp(self):
        graph = nx.Graph()
        graph.add_node("a", institution="University of Example", publications=12, in_region=True)
        graph.add_node("b", institution="Public Research Institute", publications=8, in_region=False)
        graph.add_node("c", institution="University of Example", publications=5, in_region=True)
        graph.add_edge("a", "b", weight=3)
        graph.add_edge("b", "c", weight=1)
        self.result = {
            "graph": graph,
            "tables": {"institution_ranking": pd.DataFrame({
                "Node ID": ["a", "c"], "Institution": ["University of Example"] * 2,
                "Publications": [12, 5],
            })},
            "metadata": {"regional_institutions": 2, "regional_papers": 17, "publication_type": "MCP"},
        }

    def test_regional_map_uses_institutional_geometry_with_a_different_palette(self):
        with patch("chronotome_core.institutional_bibliometrics.ADJUST_TEXT_AVAILABLE", False):
            original, _ = _network_figure(
                self.result["graph"], pd.DataFrame({"Institution": ["a", "b", "c"]}), 30, "Global_MCP",
            )
            figures = regional_figures(self.result, "Private Scope Example")
        self.addCleanup(release_figures, [original, *figures.values()])
        network = figures["regional_collaboration_network"]
        rank = figures["regional_institution_ranking"]

        self.assertEqual(tuple(network.get_size_inches()), (18, 16))
        self.assertEqual(tuple(rank.get_size_inches()), (10, 6))
        np.testing.assert_allclose(_bubbles(network).get_offsets(), _bubbles(original).get_offsets())
        np.testing.assert_allclose(_bubbles(network).get_sizes(), _bubbles(original).get_sizes())
        self.assertFalse(np.allclose(_bubbles(network).get_facecolors(), _bubbles(original).get_facecolors()))
        self.assertEqual(network.axes[1].get_ylabel(), original.axes[1].get_ylabel())
        self.assertEqual(len(network.texts), 1)  # Original title only; no custom figure footer.
        self.assertIn("Institutional Collaboration Network (Regional_MCP)", network.texts[0].get_text())
        self.assertNotIn("Private Scope Example", network.texts[0].get_text())
        self.assertCountEqual(
            [text.get_text() for text in network.axes[0].texts],
            ["University of Example", "Public Research Institute", "University of Example"],
        )
        self.assertEqual([text.get_text() for text in rank.axes[0].get_yticklabels()],
                         ["University of Example"] * 2)
        for figure in (original, network):
            figure.set_dpi(72)
            figure.canvas.draw()
            axis = figure.axes[0]
            self.assertIsNone(axis.get_legend())
            self.assertEqual(len(figure.legends), 1)
            renderer = figure.canvas.get_renderer()
            self.assertLess(figure.legends[0].get_window_extent(renderer).y1,
                            axis.get_window_extent(renderer).y0)

    def test_palette_choices_affect_network_colors(self):
        colors = []
        for palette in RESEARCH_NETWORK_PALETTES:
            with self.subTest(palette=palette), patch(
                "chronotome_core.institutional_bibliometrics.ADJUST_TEXT_AVAILABLE", False,
            ):
                figures = regional_figures(self.result, "Private Scope Example", palette=palette)
                try:
                    colors.append(tuple(_bubbles(figures["regional_collaboration_network"]).get_facecolors()[0]))
                finally:
                    release_figures(figures.values())
        self.assertEqual(len(set(colors)), len(RESEARCH_NETWORK_PALETTES))


if __name__ == "__main__":
    unittest.main()
