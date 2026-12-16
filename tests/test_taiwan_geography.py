"""Taiwan has a separate canonical label from China throughout geography."""

import unittest

import matplotlib.pyplot as plt
import pandas as pd

from chronotome_core.entity_resolution import canonicalize_country_name, resolve_entities
from chronotome_core.geographic_bibliometrics import (
    advanced_country_analysis,
    geographic_distribution_analysis,
)
from chronotome_core.institutional_bibliometrics import prepare_institutional_dataset


class TaiwanGeographyTests(unittest.TestCase):
    def test_country_names_and_codes(self):
        for label in ("Taiwan", "Taiwan, Province of China", "Taiwan Province of China", "TW", "TWN"):
            with self.subTest(label=label):
                self.assertEqual(canonicalize_country_name(label), "Taiwan")
        self.assertEqual(canonicalize_country_name("China"), "China")
        self.assertEqual(canonicalize_country_name("PEOPLES R CHINA"), "China")

    def test_affiliation_suffix_counts_and_link(self):
        # Synthetic fixture matching the requested 4 SCP / 13 MCP proportions.
        self.addCleanup(plt.close, "all")
        taiwan = "National Taiwan University, Taipei, Taiwan, Province of China"
        china = "Peking University, Beijing, PEOPLES R CHINA"
        japan = "University of Tokyo, Tokyo, Japan"
        affiliations = (
            [taiwan] * 2 + ["National Taiwan University, Taipei, Taiwan", "Academia Sinica, Taipei, TW"]
            + [f"{taiwan}; {japan}"] * 12 + [f"{taiwan}; {china}", china]
        )
        data = pd.DataFrame({
            "Title": [f"Paper {index}" for index, _ in enumerate(affiliations)],
            "Publication Year": [2020] * len(affiliations),
            "Cited by": list(range(1, len(affiliations) + 1)),
            "Affiliations": affiliations,
        })

        resolved = resolve_entities(data)
        taiwan_rows = resolved["affiliations"].query("Country_Standardized == 'Taiwan'")
        self.assertEqual(len(taiwan_rows), 17)
        self.assertIn("Taiwan, Province of China", set(taiwan_rows["Country_Raw"]))
        self.assertTrue(resolved["audit"]["unresolved_countries"].empty)
        articles = resolved["article_summary"]
        self.assertEqual(articles["Countries_Extracted"].iloc[-2], ["China", "Taiwan"])
        institutional, _ = prepare_institutional_dataset(articles)
        self.assertEqual(institutional["Countries_Extracted"].iloc[-2], ["China", "Taiwan"])

        geographic = geographic_distribution_analysis(articles, min_papers=1)
        collaboration = geographic["tables"]["country_collaboration_summary"]
        counts = collaboration.set_index("Country")
        self.assertEqual(counts.loc["Taiwan", ["Articles", "SCP", "MCP"]].tolist(), [17, 4, 13])
        self.assertEqual(counts.loc["China", ["Articles", "SCP", "MCP"]].tolist(), [2, 1, 1])
        self.assertNotIn("Taiwan, Province of China", counts.index)

        advanced = advanced_country_analysis(
            geographic["data"], collaboration, min_publications=1, layout_iterations=5,
        )
        network = advanced["network"]
        self.assertEqual(set(network.nodes), {"Taiwan", "China", "Japan"})
        self.assertEqual(network.edges["China", "Taiwan"]["weight"], 1)


if __name__ == "__main__":
    unittest.main()
