"""Backbones reuse generated paths, graph weights and paper evidence."""

import unittest
from unittest.mock import patch

import networkx as nx
import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.network_backbone import network_backbone
from chronotome_ui.network_explorer_component import render_network_explorer


def _entry(scope):
    graph = nx.Graph()
    graph.add_weighted_edges_from([("A", "B", 10), ("A", "C", 1), ("A", "D", 1), ("X", "Y", 30)])
    edges = [dict(id=f"weak-{i}", group="ct-edges-weak", index=i, source=u, target=v, u=u, v=v,
                  count=graph[u][v]["weight"]) for i, (u, v) in enumerate([("A", "B"), ("A", "C"), ("X", "Y")])]
    graph_key = "full_graph" if scope == "global" else "graph"
    result = {graph_key: graph, "map_edges": edges, "data": pd.DataFrame({"Article_Index": [1]})}
    return {"signature": ("test", scope), "result": result}


def _page():
    import streamlit as st
    from chronotome_ui.network_explorer import render_network_explorer_section
    render_network_explorer_section(b"<svg/>", None, st.session_state["entry"], scope=st.session_state["scope"])


class BackboneTests(unittest.TestCase):
    def test_disparity_uses_full_graph_either_endpoint_and_ignores_degree_one(self):
        result = _entry("global")["result"]
        graph, edges = result["full_graph"], result["map_edges"]
        table = network_backbone(graph, edges).set_index("Link ID")
        # D is off the map. Omitting its link would change p from 1/36 to 1/11.
        self.assertAlmostEqual(table.loc["weak-0", "p A"], (2 / 12) ** 2)
        self.assertTrue(pd.isna(table.loc["weak-0", "p B"]))
        self.assertEqual(table.index[table["Highlighted"]].tolist(), ["weak-0"])
        strongest = network_backbone(graph, edges, method="strongest", top_n=1)
        self.assertEqual(strongest.loc[strongest["Highlighted"], "Link ID"].tolist(), ["weak-2"])
        self.assertEqual(graph.number_of_edges(), 4)
        self.assertFalse(any("rank" in edge for edge in edges))
        with self.assertRaises(ValueError):
            network_backbone(graph, edges, alpha=0)

    def test_selecting_a_context_link_does_not_open_wrong_papers(self):
        edges = _entry("global")["result"]["map_edges"]
        edges[0]["rank"] = 1
        with patch("chronotome_ui.network_explorer_component._component", return_value="weak-2") as component:
            self.assertIsNone(render_network_explorer(b"<svg/>", edges, view="backbone", key="test"))
            self.assertEqual(len(component.call_args.kwargs["edges"]), 3)
            component.return_value = "weak-0"
            self.assertEqual(render_network_explorer(b"<svg/>", edges, view="backbone", key="test"), "weak-0")

    def test_both_explorers_keep_geometry_and_show_all_years_for_selected_link(self):
        for scope, source in [("global", "institutional"), ("regional", "regional")]:
            app = AppTest.from_function(_page)
            app.session_state["entry"] = _entry(scope)
            app.session_state["scope"] = scope
            papers = pd.DataFrame({"Title": ["Undated", "Paper"], "Publication Year": [None, 2019]})
            with (
                self.subTest(scope=scope),
                patch("chronotome_ui.network_explorer.render_network_explorer", return_value=None) as render,
                patch(f"chronotome_ui.network_explorer.{source}_edge_evidence", return_value=papers) as evidence,
            ):
                app.run()
                app.toggle[0].set_value(True).run()
                self.assertEqual(render.call_args.kwargs["view"], "all")
                render.return_value = "weak-0"
                app.selectbox[0].select("Backbone with faint contextual links").run()
                self.assertFalse(app.exception)
                self.assertEqual(render.call_args.kwargs["view"], "backbone-context")
                self.assertEqual(render.call_args.args[0], b"<svg/>")
                self.assertEqual([edge["rank"] for edge in render.call_args.args[1]], [1, 0, 0])
                self.assertEqual(evidence.call_args.args[-2:], ("A", "B"))
                self.assertEqual(app.dataframe[-1].value["Title"].tolist(), ["Undated", "Paper"])
                app.selectbox[0].select("Locally significant backbone").run()
                self.assertEqual(render.call_args.kwargs["view"], "backbone")
                app.selectbox[0].select("Strongest collaborations").run()
                self.assertFalse(app.exception)
                self.assertEqual([edge["rank"] for edge in render.call_args.args[1]], [2, 3, 1])
