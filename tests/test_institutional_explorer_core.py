"""Evidence must reproduce the generated global graph, not a regional reconstruction."""

import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import networkx as nx
import pandas as pd

from chronotome_core.export import figure_svg, release_figures
from chronotome_core.institutional_bibliometrics import institutional_analysis
from chronotome_core.institutional_explorer import institutional_edge_evidence, institutional_edge_history
from chronotome_core.network_periods import period_counts


class InstitutionalExplorerTests(unittest.TestCase):
    def setUp(self):
        # IDs deliberately differ from dataframe positions, both before and after filtering.
        self.frame = pd.DataFrame({
            "Article_Index": [78, 3, 14, 91, 2, 24, 42],
            "Title": list("ABCDEFG"), "Publication Year": [2010, 2012, pd.NA, 2012, 2012, 2010, 2010],
            "Countries_Extracted": [["France"], ["Italy", "France"], ["France"], ["Italy", "France"],
                                    ["France"], ["France"], []],
            "Institutions_Extracted": [["A", "B"], ["A", "B", "reviewed"], ["A", "B"],
                                       ["A", "B", "C"], ["A", "B"], ["A"], []],
            "Institutions_Network_Eligible": [[" A ", "B", "B"], ["B", "A"], ["A", "B"],
                                              ["A", "B", "C"], ["A"], ["A"], []],
            "DOI": [f"10.1/{n}" for n in range(7)],
        }, index=[9, 8, 7, 6, 5, 4, 3])
        self.aff = pd.DataFrame({
            "Article_Index": [3, 78, 3, 78, 78, 78, 91, 2],
            "Institution_Extracted": ["A", "B", "B", "A", " A ", "A", "B", "A"],
            "Affiliations_Cleaned": ["A Italy", "B France", "B France", "A France #1", "A France #2",
                                      "A France #1", "B consortium", "A (also credits B)"],
        })

    def analysis(self, scope, frame=None):
        with (
            patch("chronotome_core.institutional_bibliometrics._top_institutions_figure", return_value=None),
            patch("chronotome_core.institutional_bibliometrics._network_figure", return_value=(None, nx.Graph())),
        ):
            return institutional_analysis(self.frame if frame is None else frame, scope, max_institutions_per_paper=2)

    def test_evidence_and_periods_reconcile_to_all_three_existing_graphs(self):
        for scope, denominator, expected in (
            ("All", 7, [78, 3, 14]), ("MCP", 2, [3]), ("SCP", 4, [78, 14]),
        ):
            with self.subTest(scope=scope):
                result = self.analysis("Global_" + scope)
                history = institutional_edge_history(result, [("B", "A")])
                weight = result["full_graph"]["A"]["B"]["weight"]
                self.assertEqual(weight, len(expected))
                self.assertEqual(period_counts(history), (denominator, {("A", "B"): weight}))
                evidence = institutional_edge_evidence(self.aff, result, "A", "B")
                self.assertEqual(str(evidence["Publication Year"].dtype), "Int64")
                self.assertEqual(evidence["Article_Index"].tolist(), expected)
                if scope == "All":
                    self.assertEqual(history["papers_by_year"], {2010: 3, 2012: 3, None: 1})
                    self.assertEqual(period_counts(history, (2010, 2010)), (3, {("A", "B"): 1}))
                    single = institutional_edge_evidence(self.aff, result, "B", "A", period=(2010, 2010)).iloc[0]
                    self.assertEqual((single["Title"], single["DOI"]), ("A", "10.1/0"))
                    self.assertEqual(single["Source affiliations"], "B France")
                    self.assertEqual(single["Target affiliations"], "A France #1\nA France #2")
                    self.assertTrue(pd.isna(evidence.iloc[-1]["Source affiliations"]))
                if scope == "MCP":
                    self.assertEqual(evidence.iloc[0]["Source affiliations"], "A Italy")
        with self.assertRaisesRegex(ValueError, "generated"):
            institutional_edge_evidence(self.aff, result, "A", "reviewed")

    def test_missing_address_ids_do_not_fabricate_evidence(self):
        result = self.analysis("Global_All", self.frame.drop(columns=["Article_Index"]))
        evidence = institutional_edge_evidence(self.aff, result, "A", "B")
        self.assertEqual(evidence["Title"].tolist(), ["A", "B", "C"])
        self.assertTrue(evidence[["Article_Index", "Source affiliations", "Target affiliations"]].isna().all().all())
        frame = self.frame.copy()
        frame.iloc[1, frame.columns.get_loc("Article_Index")] = 78  # duplicate outside the SCP scope
        result = self.analysis("Global_SCP", frame)
        evidence = institutional_edge_evidence(self.aff, result, "A", "B")
        self.assertTrue(evidence[["Source affiliations", "Target affiliations"]].isna().all().all())

    def test_exact_global_svg_has_tags_for_only_the_drawn_network_links(self):
        with patch("chronotome_core.institutional_bibliometrics.ADJUST_TEXT_AVAILABLE", False):
            result = institutional_analysis(self.frame, "Global_All", top_n_plot=2)
        self.addCleanup(release_figures, result["figures"].values())
        svg = ET.fromstring(figure_svg(result["figures"]["Collaboration_Network_Top_2_Global_All"]))
        self.assertEqual(len(result["map_edges"]), 1)
        edge = result["map_edges"][0]
        self.assertEqual({edge["source"], edge["target"]}, {"A", "B"})
        self.assertEqual(edge["count"], 4)
        self.assertGreater(result["full_graph"].number_of_edges(), len(result["map_edges"]))
        self.assertIsNotNone(svg.find(f".//*[@id='{edge['group']}']/{{http://www.w3.org/2000/svg}}path"))
