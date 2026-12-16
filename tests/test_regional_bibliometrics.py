"""Regional institutional evidence uses actual primary affiliation locations."""

import unittest

import pandas as pd

from chronotome_core.regional_bibliometrics import regional_analysis


def _affiliations(rows):
    return pd.DataFrame(rows, columns=[
        "Article_Index", "Institution_Extracted", "Country_Standardized",
        "Title", "Publication Year", "DOI",
    ])


class RegionalBibliometricsTests(unittest.TestCase):
    def test_regional_locations_do_not_cross_product_and_links_are_deduplicated(self):
        data = _affiliations([
            (0, "University of Example", "France", "First paper", 2020, "10.1234/first"),
            (0, "School B", "United States", "First paper", 2020, "10.1234/first"),
            (0, "Firm Ltd", "Belgium", "First paper", 2020, "10.1234/first"),
            (0, "Firm Ltd", "Belgium", "First paper", 2020, "10.1234/first"),
            (1, "Institute", "France", "Second paper", 2021, None),
            (1, "Institute", "Belgium", "Second paper", 2021, None),
            (1, "External Lab", "Japan", "Second paper", 2021, None),
            (1, "School B", "United States", "Second paper", 2021, None),
            (2, "Nobody Ltd", None, "Third paper", 2022, None),
        ])
        data["Institutions_Credited"] = [[name, "Credited Joint Lab"] for name in data.Institution_Extracted]
        before = data.copy(deep=True)

        regional = regional_analysis(data, ["France", "Belgium"])
        ranked = regional["tables"]["institution_ranking"]
        self.assertCountEqual(ranked["Institution"], ["University of Example", "Firm Ltd", "Institute", "Institute"])
        self.assertTrue(ranked["Node ID"].is_unique)
        self.assertEqual(regional["metadata"]["regional_papers"], 2)
        self.assertEqual(regional["metadata"]["network_edges"], 2)
        self.assertEqual(regional["metadata"]["unresolved_affiliation_rows"], 1)
        self.assertEqual(ranked.loc[ranked["Institution"].eq("Firm Ltd"), "Publications"].iat[0], 1)
        self.assertEqual(
            set(regional["tables"]), {"institution_ranking", "network_nodes", "network_edges", "analysis_summary"},
        )
        self.assertEqual(set(ranked), {"Node ID", "Institution", "In region", "Publications"})
        for _, attrs in regional["graph"].nodes(data=True):
            self.assertEqual(set(attrs), {"institution", "in_region", "publications"})
        for _, _, attrs in regional["graph"].edges(data=True):
            self.assertEqual(set(attrs), {"weight", "scope"})

        cross = regional_analysis(data, ["France", "Belgium"], include_external=True)
        outside_links = cross["tables"]["network_edges"].query('Scope == "With external partner"')
        self.assertEqual(len(outside_links), 6)
        self.assertTrue((outside_links["Shared papers"] == 1).all())
        self.assertEqual(cross["tables"]["network_nodes"]["In region"].value_counts().to_dict(), {True: 4, False: 2})
        pd.testing.assert_frame_equal(before, data)

    def test_pair_counts_are_deterministic_and_threshold_does_not_change_rankings(self):
        data = _affiliations([
            (1, "Ministry of Research", "France", "First", 2022, "10.1234/a"),
            (1, "Industry Partner GmbH", "Germany", "First", 2022, "10.1234/a"),
            (1, "Regional University", "France", "First", 2022, "10.1234/a"),
            (1, "Unmarked Lab", "United States", "First", 2022, "10.1234/a"),
            (5, "Ministry of Research", "France", "Other", 2023, "10.1234/b"),
            (5, "Industry Partner GmbH", "Germany", "Other", 2023, "10.1234/b"),
            (5, "Industry Partner GmbH", "Germany", "Other", 2023, "10.1234/b"),
        ])
        countries = ["France", "Germany"]
        base = regional_analysis(data, countries, include_external=True)
        shuffled = regional_analysis(data.sample(frac=1, random_state=2), countries, include_external=True)
        for table_name in base["tables"]:
            pd.testing.assert_frame_equal(base["tables"][table_name], shuffled["tables"][table_name])
        self.assertEqual(base["tables"]["network_edges"]["Shared papers"].tolist(), [2, 1, 1, 1, 1, 1])

        minimum = regional_analysis(data, countries, min_shared_papers=3)
        self.assertTrue(minimum["tables"]["network_edges"].empty)
        self.assertEqual(minimum["metadata"]["regional_institutions"], 3)
        self.assertEqual(minimum["tables"]["institution_ranking"]["Publications"].tolist(), [2, 2, 1])

    def test_oversized_papers_contribute_to_regional_counts_but_not_links(self):
        data = _affiliations([
            (0, "Ministry of Research", "France", "Large", 2020, None),
            (0, "Partner GmbH", "France", "Large", 2020, None),
            (0, "External University", "Belgium", "Large", 2020, None),
            (1, "Ministry of Research", "France", "Retained", 2021, "10.1234/keep"),
            (1, "Partner GmbH", "France", "Retained", 2021, "10.1234/keep"),
        ])
        result = regional_analysis(data, ["France"], max_institutions_per_paper=2)
        self.assertEqual(result["metadata"]["excluded_large_papers"], 1)
        self.assertEqual(result["tables"]["institution_ranking"]["Publications"].tolist(), [2, 2])
        self.assertEqual(result["tables"]["network_edges"]["Shared papers"].tolist(), [1])

    def test_country_harmonization_keeps_taiwan_separate_without_exposing_affiliation_locations(self):
        data = pd.DataFrame({
            "Article_Index": [0, 0, 1, 1],
            "Institution_Extracted": ["Ministry of Research", "Partner Ltd", "Ministry of Research", "Partner Ltd"],
            "Country_Standardized": ["Taiwan, Province of China", "Taiwan", "China", "China"],
        })
        result = regional_analysis(data, ["TW"])
        self.assertEqual(result["metadata"]["regional_papers"], 1)
        self.assertEqual(result["tables"]["network_edges"]["Shared papers"].tolist(), [1])
        self.assertNotIn("Country", result["tables"]["network_nodes"])
        self.assertEqual(result["metadata"]["countries"], ["Taiwan"])

    def test_publication_modes_use_the_entire_paper_and_unknown_is_not_domestic(self):
        data = pd.DataFrame({
            "Article_Index": [0, 0, 1, 1, 1, 2, 2, 3, None],
            "Institution_Extracted": ["Lab A", "Lab B", "Lab A", "Lab B", None,
                                      "Lab A", "Lab B", "Lab D", "Unlinked"],
            "Country_Standardized": ["France", "France", "France", "France", "Japan",
                                     "France", "France", None, "France"],
        })
        inferred_mcp = regional_analysis(data, ["France"], publication_type="MCP")
        self.assertEqual(inferred_mcp["metadata"]["regional_papers"], 1)
        self.assertEqual(inferred_mcp["tables"]["network_edges"]["Shared papers"].tolist(), [1])
        self.assertEqual(inferred_mcp["metadata"]["unresolved_affiliation_rows"], 3)
        inferred_scp = regional_analysis(data, ["France"], publication_type="SCP")
        self.assertEqual(inferred_scp["metadata"]["regional_papers"], 2)
        self.assertEqual(inferred_scp["tables"]["network_edges"]["Shared papers"].tolist(), [2])

        # The complete summary retains a known location not in the institution-linked table for paper 2.
        counts = pd.Series([1, 2, 2, pd.NA], index=[0, 1, 2, 3], dtype="Int64")
        mcp = regional_analysis(data, ["France"], publication_type="MCP", article_country_counts=counts)
        scp = regional_analysis(data, ["France"], publication_type="SCP", article_country_counts=counts)
        self.assertEqual(mcp["metadata"]["publication_type"], "MCP")
        self.assertEqual(mcp["metadata"]["regional_papers"], 2)
        self.assertEqual(mcp["tables"]["network_edges"]["Shared papers"].tolist(), [2])
        self.assertEqual(scp["metadata"]["regional_papers"], 1)
        self.assertEqual(scp["tables"]["network_edges"]["Shared papers"].tolist(), [1])

        unknown = regional_analysis(data, ["France"], publication_type="SCP",
                                    article_country_counts=pd.Series([pd.NA, 2, 2], index=[0, 1, 2]))
        self.assertEqual(unknown["metadata"]["regional_papers"], 0)

    def test_empty_scope_and_invalid_input_are_distinct(self):
        data = _affiliations([(0, "Institute", "France", "Paper", 2020, None)])
        result = regional_analysis(data, ["Japan"])
        self.assertTrue(result["tables"]["institution_ranking"].empty)
        self.assertEqual(result["metadata"]["network_nodes"], 0)
        self.assertTrue(result["warnings"])
        with self.assertRaisesRegex(ValueError, "Select at least"):
            regional_analysis(data, [])
        with self.assertRaisesRegex(ValueError, "Unrecognized regional country"):
            regional_analysis(data, ["not a country"])
        with self.assertRaisesRegex(ValueError, "Publication type"):
            regional_analysis(data, ["France"], publication_type="International")
        with self.assertRaisesRegex(ValueError, "unique Article_Index"):
            regional_analysis(data, ["France"], article_country_counts=pd.Series([1, 1], index=[0, 0]))


if __name__ == "__main__":
    unittest.main()
