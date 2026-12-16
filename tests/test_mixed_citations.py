"""Observed-only citation denominators must not reduce publication counts."""

import io
import unittest
from datetime import datetime
from unittest.mock import patch

import pandas as pd

from chronotome_core import run_advanced_analyses, run_corpus_bibliometrics
from chronotome_core.advanced_analyses import run_advanced_bibliometric_analysis
from chronotome_core.descriptive_bibliometrics import (
    calculate_local_g_index, calculate_local_h_index, run_descriptive_bibliometrics,
)
from chronotome_core.export import release_figures


def articles():
    return pd.DataFrame({
        "Title": ["Red", "Green", "Blue"],
        "Cited by": pd.Series([20, 10, pd.NA], dtype="Float64"),
        "Publication Year": [datetime.now().year - 1] * 3,
        "Authors": ["Smith", "Smith", "Smith"],
        "Source Title": ["Journal"] * 3,
        "Document Type": ["Article"] * 3,
    })


class MixedCitationTests(unittest.TestCase):
    def test_summary_and_exported_denominators(self):
        data = articles()
        with patch("chronotome_core.runner.figure_png", return_value=b"png"):
            corpus = run_corpus_bibliometrics(data, include_archive=False)
            advanced = run_advanced_analyses(data, include_archive=False)
        for result, table_name, label, metric in (
            (corpus, "main_information_summary", "Metric", "Avg. Citations per Doc"),
            (advanced, "final_main_summary", "Description", "Average Citations per Doc"),
        ):
            summary = result["tables"][table_name].set_index(label)["Value"]
            self.assertEqual(summary[metric], "15.00")
            self.assertEqual(summary["Citation coverage"], "66.7% (2 of 3)")
            csv = pd.read_csv(io.BytesIO(result["exports"]["Results/citation_coverage.csv"]))
            self.assertEqual(csv.iloc[0].to_dict(), {
                "Papers": 3, "Papers_with_Citation_Data": 2, "Citation_Coverage_pct": 66.7,
            })
            self.assertTrue(pd.isna(result["data"].loc[2, "Cited by"]))
        self.assertTrue(pd.isna(data.loc[2, "Cited by"]))
        self.assertEqual(corpus["data"]["MNCS_Reference_Set_Size"].tolist(), [2, 2, 2])
        self.assertTrue(pd.isna(corpus["data"].loc[2, "MNCS"]))
        for table in (
            corpus["tables"]["citation_dynamics"], corpus["tables"]["all_sources_ranked"],
            corpus["tables"]["author_metrics_complete"], advanced["tables"]["all_authors_ranked_by_impact"],
            advanced["tables"]["collaboration_impact_team_size"], advanced["tables"]["journal_landscape_data"],
        ):
            self.assertEqual(table.loc[0, "Papers_with_Citation_Data"], 2)
            self.assertEqual(table.loc[0, "Citation_Coverage_pct"], 66.7)
        self.assertEqual(corpus["tables"]["annual_scientific_production"].loc[0, "Count"], 3)
        self.assertEqual(corpus["tables"]["citation_dynamics"].loc[0, "MeanTotalCitations"], 15)
        self.assertEqual(corpus["tables"]["author_metrics_complete"].loc[0, "Total_Papers"], 3)
        team = advanced["tables"]["collaboration_impact_team_size"].iloc[0]
        self.assertEqual((team.Number_of_Articles, team.Average_Citations), (3, 15))
        source = advanced["tables"]["journal_landscape_data"].iloc[0]
        self.assertEqual((source.Number_of_Publications, source.Avg_Citations, source.g_index), (3, 15, 2))
        self.assertEqual(advanced["tables"]["all_articles_ranked_by_citations"]["Title"].tolist(), ["Red", "Green"])
        self.assertEqual(advanced["tables"]["top_10_hot_papers"]["Cited by"].tolist(), [20, 10])

    def test_missing_group_is_not_a_zero_group(self):
        data = articles()
        data["Authors"] = ["Measured", "Zero", "Unknown; Other"]
        data["Source Title"] = ["Measured", "Zero", "Unknown"]
        data.loc[1, "Cited by"] = 0
        data.loc[2, "Publication Year"] -= 1
        corpus = run_descriptive_bibliometrics(data, min_source_papers=1)
        self.addCleanup(release_figures, list(corpus["figures"].values()))
        advanced = run_advanced_bibliometric_analysis(data)
        self.addCleanup(release_figures, list(advanced["figures"].values()))
        self.assertEqual(corpus["metrics"]["Avg. Citations per Doc"], 10)
        tables = corpus["tables"]
        sources = tables["all_sources_ranked"].set_index("OriginalTitle")
        for metric in ("Total_Citations", "h_index", "g_index", "m_index"):
            self.assertTrue(pd.isna(sources.loc["Unknown", metric]))
            self.assertEqual(sources.loc["Zero", metric], 0)
        authors = tables["author_metrics_complete"].set_index("Author")
        self.assertTrue(pd.isna(authors.loc["Unknown", "Total_Citations"]))
        self.assertEqual(authors.loc["Zero", "Total_Citations"], 0)
        self.assertEqual(set(tables["top_sources_by_volume"]["OriginalTitle"]), {"Unknown", "Measured", "Zero"})
        for field in ("h_index", "g_index", "m_index"):
            self.assertEqual(set(tables[f"top_sources_by_{field}"]["OriginalTitle"]), {"Measured", "Zero"})
        self.assertTrue(pd.isna(tables["citation_dynamics"].loc[0, "MeanTotalCitations"]))
        self.assertEqual(tables["citation_dynamics"].loc[0, "Papers_with_Citation_Data"], 0)
        advanced_tables = advanced["tables"]
        self.assertEqual(advanced_tables["all_authors_ranked_by_impact"]["Author"].tolist(), ["Measured", "Zero"])
        self.assertEqual(advanced_tables["top_10_most_cited_articles"]["Cited by"].tolist(), [20, 0])
        self.assertTrue(pd.isna(advanced_tables["collaboration_impact_team_size"].loc[1, "Average_Citations"]))
        landscape = advanced_tables["journal_landscape_data"].set_index("OriginalTitle")
        self.assertTrue(pd.isna(landscape.loc["Unknown", "Avg_Citations"]))
        self.assertEqual(landscape.loc["Zero", "Avg_Citations"], 0)
        scatter = advanced["figures"]["journal_landscape_cividis"].axes[0].collections[0]
        self.assertEqual(len(scatter.get_offsets()), 1)

    def test_indices_use_observed_papers_only(self):
        for indicator in (calculate_local_h_index, calculate_local_g_index):
            self.assertTrue(pd.isna(indicator([None, pd.NA])))
            self.assertEqual(indicator([None, 0]), 0)
            self.assertEqual(indicator([20, None]), 1)


if __name__ == "__main__":
    unittest.main()
