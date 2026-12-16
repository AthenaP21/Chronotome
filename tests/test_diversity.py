"""Reference-free classification measures on hand-checkable publication sets."""

import io
import unittest
import zipfile
from math import log, sqrt
from unittest.mock import patch

import pandas as pd

from chronotome_core.diversity import category_papers, classification_systems, run_diversity
from chronotome_core.wos_categories import wos_categories
from chronotome_ui.diversity import _report_download


class DiversityTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "Chronotome_ID": ["p1", "p2", "p3", "p4"],
            "Title": ["Detection", "Retrieval", "Transfer", "Other"],
            "Publication Year": [2020, 2021, pd.NA, 2022],
            "WoS Categories": ["Astronomy", "Computing", "Astronomy; Computing; ASTRONOMY", None],
            "Institutions_Extracted": [["A", "B"], ["B", "C"], ["A", "D"], ["E", "F"]],
            "Institutions_Network_Eligible": [["A", "B"], ["B", "C"], ["A"], ["E", "F"]],
        }, index=[5, 6, 8, 10])
        self.linked = {"classifications": pd.DataFrame({
            "Chronotome_ID": ["p1", "p1", "p2", "p3", "outside"],
            "Vocabulary": ["MeSH", "MeSH", "MeSH", "OpenAlex Topics", "SDGs"],
            "Term": ["Stars", "Stars", "Planets", "AI", "Energy"],
        })}

    def test_fractional_distances_and_coverage(self):
        result = run_diversity(self.data, system="WoS Categories")
        summary = result["tables"]["summary"].iloc[0]
        self.assertEqual(summary["Classified"], 3)
        self.assertEqual(summary["Multi-category papers"], 1)
        self.assertEqual(summary["Coverage (%)"], 75)
        self.assertAlmostEqual(summary["Effective categories"], 2)
        self.assertAlmostEqual(summary["Shannon entropy"], log(2))
        self.assertAlmostEqual(summary["Simpson diversity"], .5)
        self.assertAlmostEqual(summary["Rao–Stirling"], .25)
        self.assertEqual(result["tables"]["categories"]["Fractional papers"].tolist(), [1.5, 1.5])
        self.assertEqual(result["metadata"]["undated_papers"], 1)
        years = result["tables"]["annual"].set_index("Year")
        self.assertTrue(pd.isna(years.loc[2022, "Shannon entropy"]))
        self.assertEqual(years.loc[2022, "Coverage (%)"], 0)
        self.assertEqual(years.loc[2020, "Rao–Stirling"], 0)
        evidence = category_papers(self.data, system="WoS Categories", categories=["Astronomy", "Computing"])
        self.assertEqual(evidence["Title"].tolist(), ["Transfer"])

    def test_comma_lists_use_the_same_memberships_as_semicolon_lists(self):
        baseline = run_diversity(self.data, system="WoS Categories", participation=False)
        self.data["WoS Categories"] = ["Astronomy", "Computing", ' Astronomy,Computing; ASTRONOMY, ;', pd.NA]
        original = self.data.copy()
        result = run_diversity(self.data, system="WoS Categories", participation=False)
        for key in ("summary", "annual", "categories"):
            pd.testing.assert_frame_equal(result["tables"][key], baseline["tables"][key])
        papers = category_papers(self.data, system="WoS Categories", categories=["Astronomy", "Computing"])
        self.assertEqual(papers.Chronotome_ID.tolist(), ["p3"])
        pd.testing.assert_frame_equal(self.data, original)

    def test_compound_category_names_survive_mixed_delimiters(self):
        self.assertEqual(wos_categories('"x category, y category"'), ("x category", "y category"))
        self.assertEqual(wos_categories(
            'Robotics, Computer Science,  Artificial Intelligence; Chemistry,Analytical, '
            'FILM, RADIO, TELEVISION; Literature, African, Australian, Canadian'
        ), ("Robotics", "Computer Science, Artificial Intelligence", "Chemistry, Analytical",
            "FILM, RADIO, TELEVISION", "Literature, African, Australian, Canadian"))
        self.assertEqual(wos_categories("Psychology; Social"), ("Psychology", "Social"))
        self.assertEqual(wos_categories("  , ; , "), ())
        names = ["Computer Science, Artificial Intelligence", "Robotics"]
        self.data["WoS Categories"] = [", ".join(names), names[0], names, None]
        categories = run_diversity(self.data, system="WoS Categories")["tables"]["categories"]
        self.assertEqual(categories.set_index("Category")["Fractional papers"].to_dict(),
                         {names[0]: 2., names[1]: 1.})
        matches = category_papers(self.data, system="WoS Categories", categories=names)
        self.assertEqual(matches.Chronotome_ID.tolist(), ["p1", "p3"])

    def test_comma_rule_is_local_to_wos(self):
        self.data["Research Areas"] = "One, two; Three"
        areas = run_diversity(self.data, system="Research Areas")["tables"]["categories"]
        self.assertEqual(set(areas.Category), {"One, two", "Three"})
        self.linked["classifications"].loc[0, "Term"] = "Disease, Occupational"
        mesh = run_diversity(self.data, system="MeSH", linked_tables=self.linked)["tables"]["categories"]
        self.assertIn("Disease, Occupational", mesh.Category.tolist())

    def test_asymmetric_and_identical_profiles(self):
        data = self.data.iloc[:2].copy()
        data["WoS Categories"] = ["A; B", "B"]
        summary = run_diversity(data, system="WoS Categories")["tables"]["summary"].iloc[0]
        self.assertAlmostEqual(summary["Rao–Stirling"], 2 * .25 * .75 * (1 - 1 / sqrt(2)))
        data["WoS Categories"] = "A; B"
        summary = run_diversity(data, system="WoS Categories")["tables"]["summary"].iloc[0]
        self.assertAlmostEqual(summary["Rao–Stirling"], 0)
        self.assertEqual(summary["Simpson diversity"], .5)

    def test_no_vocabulary_pooling(self):
        self.assertEqual(classification_systems(self.data, self.linked), ["WoS Categories", "OpenAlex Topics", "MeSH"])
        result = run_diversity(self.data, linked_tables=self.linked, system="MeSH")
        self.assertEqual(set(result["tables"]["categories"]["Category"]), {"Stars", "Planets"})
        self.assertEqual(result["tables"]["summary"].iloc[0]["Classified"], 2)
        with self.assertRaises(ValueError):
            run_diversity(self.data, linked_tables=self.linked, system="SDGs")
        with self.assertRaises(ValueError):
            run_diversity(self.data, linked_tables=self.linked, system="Author Keywords")

    def test_participation_requires_network_evidence(self):
        with patch("networkx.community.louvain_communities", return_value=[{"A", "B"}, {"C"}]) as cluster:
            result = run_diversity(self.data, system="WoS Categories")
        self.assertEqual(cluster.call_args.kwargs, {"weight": "weight", "seed": 42})
        coefficients = result["tables"]["participation"].set_index("Institution")["Participation coefficient"]
        self.assertEqual(coefficients.to_dict(), {"A": 0, "B": .5, "C": 0})
        self.assertTrue(run_diversity(self.data, system="WoS Categories", participation=False)
                        ["tables"]["participation"].empty)

    def test_download(self):
        result = run_diversity(self.data, system="WoS Categories")
        image, archive = _report_download(result)
        self.assertTrue(image.startswith(b"\x89PNG"))
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            self.assertTrue(bundle.read("category_shares.pdf").startswith(b"%PDF"))
            self.assertIn(b"<svg", bundle.read("category_shares.svg"))
            self.assertIn(b"Computing", bundle.read("categories.csv"))
            self.assertIn(b"Rao", bundle.read("summary.csv"))
