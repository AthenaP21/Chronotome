"""Every inspectable paper must also have been counted in the displayed link."""

import unittest

import pandas as pd

from chronotome_core.regional_bibliometrics import regional_analysis
from chronotome_core.network_periods import period_counts
from chronotome_core.regional_explorer import regional_edge_evidence, regional_edge_history


class RegionalExplorerTests(unittest.TestCase):
    def setUp(self):
        rows = []

        def add(article, year, *locations):
            for inst, country, address in locations:
                rows.append((article, year, f"Paper {article}", f"10.test/{article}", inst, country, address))

        a = ("Lab A", "France", "Optics, Lab A, Paris, France")
        b = ("Lab B", "France", "Physics, Lab B, Lyon, France")
        c = ("Lab C", "Japan", "Lab C, Tokyo, Japan")
        d = ("Lab D", "Japan", "Lab D, Tokyo, Japan")
        add(11, "2020", a, a, b)
        add(13, 2022, a, ("Lab A", "France", "Other branch, Lab A, France"), b, c)
        add(21, pd.NA, a, b)
        add(31, 2022, a)  # Unlinked; still in the base of regional papers.
        add(41, 2020, a, b, c, d)  # Over the three-institutions limit.
        add(51, 2020, c, d)  # No regional affiliation, not in denominator.
        self.aff = pd.DataFrame(rows, columns=[
            "Article_Index", "Publication Year", "Title", "DOI", "Institution_Extracted",
            "Country_Standardized", "Affiliations_Cleaned",
        ]).sample(frac=1, random_state=2)
        self.aff["Institutions_Credited"] = [["Joint Credit Only"]] * len(self.aff)
        # Article 21 had another country without a resolved institution.
        self.counts = pd.Series({11: 1, 13: 2, 21: 2, 31: 1, 41: 2, 51: 1}, dtype="Int64")

    def test_visible_subset_exact_papers_and_denominator(self):
        result = regional_analysis(self.aff, ["France"], include_external=True, max_institutions_per_paper=3)
        ids = {node["institution"]: k for k, node in result["graph"].nodes(data=True)}
        a, b = ids["Lab A"], ids["Lab B"]
        history = regional_edge_history(self.aff, result, [(b, a)])
        edge = tuple(sorted((a, b)))
        self.assertEqual(history["papers_by_year"], {2020: 2, 2022: 2, None: 1})
        self.assertEqual(period_counts(history), (5, {edge: 3}))
        self.assertEqual(period_counts(history, (2020, 2021)), (2, {edge: 1}))
        self.assertEqual(period_counts(history, (2022, 2022)), (2, {edge: 1}))
        self.assertEqual(period_counts(history, (1900, 1905)), (0, {edge: 0}))
        table = regional_edge_evidence(self.aff, result, b, a)
        self.assertEqual(str(table["Publication Year"].dtype), "Int64")
        self.assertEqual(table["Article_Index"].tolist(), [11, 13, 21])
        self.assertEqual(table["Title"].tolist(), ["Paper 11", "Paper 13", "Paper 21"])
        self.assertEqual(table.iloc[1]["DOI"], "10.test/13")
        self.assertEqual(table.iloc[0]["Target affiliations"], "Optics, Lab A, Paris, France")
        self.assertEqual(table.iloc[1]["Target affiliations"].splitlines(), [
            "Optics, Lab A, Paris, France", "Other branch, Lab A, France",
        ])
        self.assertEqual(set(table["Source affiliations"]), {"Physics, Lab B, Lyon, France"})
        dated = regional_edge_evidence(self.aff, result, a, b, period=(2022, 2022))
        self.assertEqual(dated["Article_Index"].tolist(), [13])
        self.assertTrue(pd.isna(table.iloc[-1]["Publication Year"]))

    def test_every_retained_link_reconciles_under_each_scope(self):
        for mode in ("All", "SCP", "MCP"):
            for external in (True, False):
                with self.subTest(mode=mode, external=external):
                    settings = dict(article_country_counts=self.counts)
                    result = regional_analysis(self.aff, ["France"], publication_type=mode,
                                               max_institutions_per_paper=3, include_external=external, **settings)
                    graph = result["graph"]
                    history = regional_edge_history(self.aff, result, graph.edges())
                    denominator, totals = period_counts(history)
                    self.assertEqual(denominator, result["metadata"]["regional_papers"])
                    for pair, total in totals.items():
                        self.assertEqual(total, graph.edges[pair]["weight"])
                        evidence = regional_edge_evidence(self.aff, result, *pair)
                        self.assertEqual(total, len(evidence))
                        self.assertTrue(evidence["Article_Index"].is_unique)
                        self.assertNotIn(41, evidence["Article_Index"].values)
                        if mode == "MCP" and {graph.nodes[n]["institution"] for n in pair} == {"Lab A", "Lab B"}:
                            self.assertEqual(evidence["Article_Index"].tolist(), [13, 21])

    def test_same_name_locations_and_missing_metadata(self):
        aff = pd.DataFrame({
            "Article_Index": [0, 0, 1, 1], "Institution_Extracted": ["University"] * 4,
            "Country_Standardized": ["France", "Italy", "France", "Italy"],
            "Affiliations_Cleaned": ["Address F", "Address I", pd.NA, "Address I"],
        })
        result = regional_analysis(aff, ["France"], include_external=True, min_shared_papers=2)
        a, b = next(iter(result["graph"].edges()))
        evidence = regional_edge_evidence(aff, result, a, b)
        self.assertEqual(evidence["Source affiliations"].iat[0], "Address F")
        self.assertTrue(pd.isna(evidence["Source affiliations"].iat[1]))
        self.assertEqual(evidence["Target affiliations"].tolist(), ["Address I", "Address I"])
        for col in ("Title", "Publication Year", "DOI"):
            self.assertTrue(evidence[col].isna().all())
        hist = regional_edge_history(aff, result, [(a, b)])
        self.assertEqual(hist["papers_by_year"], {None: 2})
        self.assertEqual(period_counts(hist, (2000, 2025)), (0, {(a, b): 0}))
        with self.assertRaisesRegex(ValueError, "chronological"):
            period_counts(hist, (2025, 2000))
        with self.assertRaisesRegex(ValueError, "generated"):
            regional_edge_evidence(aff, result, b, b)


if __name__ == "__main__":
    unittest.main()
