"""An export without citation counts can still support collaboration analysis."""

import io
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from chronotome_core import run_country_case_study, run_geographic_bibliometrics, run_ingestion
from chronotome_core.entity_resolution import resolve_entities
from chronotome_core.geographic_bibliometrics import (
    advanced_country_analysis, country_case_study_analysis, geographic_distribution_analysis,
)
from chronotome_core.institutional_bibliometrics import institutional_analysis
from chronotome_core.thematic_bibliometrics import advanced_thematic_analysis


class GeographyCitationCoverageTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(plt.close, "all")

    def test_pubmed_collaboration_without_citation_rankings(self):
        upload = io.BytesIO(
            b"PMID- 1\nTI  - Study A\nDP  - 2020\nFAU - Alice\n"
            b"AD  - Heidelberg University, Heidelberg, Germany\n\n"
            b"PMID- 2\nTI  - Study B\nDP  - 2021\nFAU - Bob\n"
            b"AD  - Heidelberg University, Heidelberg, Germany\nFAU - Claire\n"
            b"AD  - Sorbonne University, Paris, France\n"
        )
        upload.name = "example.nbib"
        source = run_ingestion(files=[upload])["processed_data"]
        self.assertTrue(source["Cited by"].isna().all())
        data = resolve_entities(source)["article_summary"]
        with patch("chronotome_core.runner.figure_png", return_value=b"png"), \
                patch("chronotome_core.runner.figure_pdf", return_value=b"pdf"), \
                patch("chronotome_core.runner.figure_svg", return_value=b"svg"):
            geo = run_geographic_bibliometrics(data, min_papers=1, advanced_min_publications=1,
                                               network_layout_iterations=3)
        tables = geo["tables"]
        self.assertTrue(tables["country_master_stats"][["MNCS", "Total_Citations"]].isna().all().all())
        self.assertTrue(tables["top_countries_by_total_citations"].empty)
        self.assertTrue(tables["top_countries_by_mncs"].empty)
        self.assertTrue(tables["country_performance_matrix_data"].empty)
        self.assertNotIn("Results/top_countries_by_total_citations.csv", geo["exports"])
        self.assertNotIn("Plots/Country_Citation_Impact_Distribution.png", geo["exports"])
        self.assertIn("Plots/International_Collaboration_Network_Topology.png", geo["exports"])
        self.assertIn("Plots/top_10_countries_collaboration.png", geo["exports"])
        self.assertEqual(geo["network"]["France"]["Germany"]["weight"], 1)
        self.assertEqual(geo["metadata"]["scp_articles"], 1)
        self.assertEqual(geo["metadata"]["mcp_articles"], 1)
        self.assertEqual(institutional_analysis(data)["full_graph"].number_of_edges(), 1)
        case = country_case_study_analysis(
            geo["data"], geo["exploded_countries"], tables["country_master_stats"], "Germany",
        )
        yearly = case["tables"]["yearly_statistical_summary"]
        self.assertEqual(yearly["Papers"].sum(), 2)
        self.assertTrue(yearly[["Citations_Sum", "Avg Cites per Paper"]].isna().all().all())

    def test_country_publications_use_corpus_rows_and_complete_bylines(self):
        frame = pd.DataFrame({
            "Title": ["=A", "Other country", "=A", None],
            "OriginalTitle": ["Journal"] * 4,
            "Author Full Names": ["André, Alice; Doe, Jane", None, "N/A", None],
            "Authors": ["André A.; Doe J.", "Doe J.", "Smith B.", None],
            "Publication Year": [2022, 2021, 2020, None],
            "Chronotome_ID": ["a", "b", "c", "d"],
            "DOI": ["10.1000/a", None, "10.1000/c", None],
            "Countries_Extracted": [["France", "France", "Spain"], ["Spain"], ["France"], ["France"]],
        }, index=[9, 2, 9, 3])
        geo = geographic_distribution_analysis(frame, include_outputs=False)
        with (
            patch("chronotome_core.runner.figure_png", return_value=b"PNG"),
            patch("chronotome_core.runner.figure_pdf", return_value=b"PDF"),
            patch("chronotome_core.runner.figure_svg", return_value=b"SVG"),
        ):
            case = run_country_case_study(
                geo["data"], geo["exploded_countries"], geo["tables"]["country_master_stats"], "France",
            )
        publications = case["tables"]["country_publications"]
        self.assertEqual(len(publications), case["metadata"]["unique_papers"])
        self.assertEqual(publications["Paper"].tolist(), [1, 3, 4])
        self.assertEqual(publications["Chronotome_ID"].tolist(), ["a", "c", "d"])
        self.assertEqual(publications["Title"].dropna().tolist(), ["=A", "=A"])
        self.assertEqual(publications["Authors"].dropna().tolist(), ["André, Alice; Doe, Jane", "Smith B."])
        self.assertEqual(publications["Publication Year"].dropna().tolist(), [2022, 2020])
        self.assertEqual(publications["DOI"].dropna().tolist(), ["10.1000/a", "10.1000/c"])
        self.assertIn("André, Alice; Doe, Jane", case["report_text"])
        self.assertNotIn("Other country", case["report_text"])
        workbook = io.BytesIO(case["exports"]["Results/France_Country_Case_Study.xlsx"])
        exported = pd.read_excel(workbook, sheet_name="country_publications")
        pd.testing.assert_frame_equal(exported.convert_dtypes(), publications.convert_dtypes())

    def test_missing_column_zero_and_partial_data(self):
        frame = pd.DataFrame({
            "Publication Year": [2020, 2020], "Countries_Extracted": [["Germany"], ["France"]],
        })
        stats = geographic_distribution_analysis(frame)["tables"]["country_master_stats"]
        self.assertTrue(stats["Total_Citations"].isna().all())
        for observed in (0, 7):
            with self.subTest(observed=observed):
                frame["Cited by"] = pd.array([observed, 0 if observed == 0 else pd.NA], dtype="Float64")
                geo = geographic_distribution_analysis(frame)
                advanced = advanced_country_analysis(geo["data"], geo["tables"]["country_collaboration_summary"])
                ranking = advanced["tables"]["top_countries_by_total_citations"]
                self.assertEqual(ranking.set_index("Country")["Total_Citations"].to_dict(),
                                 {"Germany": 0, "France": 0} if observed == 0 else {"Germany": 7})
                self.assertIn("Country_Citation_Impact_Distribution", advanced["figures"])

    def test_partial_countries_and_country_years(self):
        frame = pd.DataFrame({
            "Publication Year": [2020, 2020, 2020, 2021, 2022],
            "Countries_Extracted": [["Germany"], ["Germany", "France"], ["Germany"],
                                    ["Germany", "France"], ["Italy"]],
            "Cited by": pd.array([4, pd.NA, 0, pd.NA, 0], dtype="Float64"),
        })
        geo = geographic_distribution_analysis(frame, min_papers=1)
        advanced = advanced_country_analysis(geo["data"], geo["tables"]["country_master_stats"],
                                            min_publications=1, layout_iterations=3)
        for result in (geo, advanced):
            stats = result["tables"]["country_master_stats"].set_index("Country")
            self.assertEqual(stats.loc["Germany", "Articles"], 4)
            self.assertEqual(stats.loc["Germany", "Total_Citations"], 4)
            self.assertEqual(stats.loc["Germany", "Papers with citation data"], 2)
            self.assertEqual(stats.loc["Germany", "Citation coverage (%)"], 50)
            self.assertEqual(stats.loc["Germany", "Papers with MNCS"], 2)
            self.assertEqual(stats.loc["Germany", "MNCS"], 1)
            self.assertTrue(pd.isna(stats.loc["France", "Total_Citations"]))
            self.assertEqual(stats.loc["France", "Citation coverage (%)"], 0)
            self.assertEqual(stats.loc["Italy", "Total_Citations"], 0)
            self.assertEqual(stats.loc["Italy", "Citation coverage (%)"], 100)
            self.assertEqual(stats.loc["Italy", "Papers with MNCS"], 0)
        self.assertEqual(advanced["tables"]["top_countries_by_total_citations"]["Country"].tolist(),
                         ["Germany", "Italy"])
        self.assertEqual(advanced["tables"]["country_performance_matrix_data"]["Country"].tolist(), ["Germany"])
        self.assertEqual(advanced["network"]["Germany"]["France"]["weight"], 2)
        case = country_case_study_analysis(geo["data"], geo["exploded_countries"],
                                           advanced["tables"]["country_master_stats"], "Germany")
        publications = case["tables"]["country_publications"]
        self.assertEqual(len(publications), 4)
        self.assertTrue(publications[["Title", "Authors"]].isna().all().all())
        yearly = case["tables"]["yearly_statistical_summary"].set_index("Publication Year")
        self.assertEqual(yearly.loc[2020, "Papers"], 3)
        self.assertEqual(yearly.loc[2020, "Papers with citation data"], 2)
        self.assertEqual(yearly.loc[2020, "Citation coverage (%)"], 66.67)
        self.assertEqual(yearly.loc[2020, "Avg Cites per Paper"], 2)
        self.assertTrue(pd.isna(yearly.loc[2021, "Citations_Sum"]))
        self.assertTrue(pd.isna(yearly.loc[2021, "Avg Cites per Paper"]))

    def test_topic_rankings_require_observations(self):
        frame = pd.DataFrame({
            "Title": ["Missing", "Observed zero", "Unknown topic impact", "Other"],
            "Publication Year": [2021] * 4,
            "Cited by": pd.array([pd.NA, 0, pd.NA, 4], dtype="Float64"),
            "Dominant_Topic": [1, 1, 2, 3],
            "Topic_Distribution": [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        })
        tables = advanced_thematic_analysis(frame)["tables"]
        self.assertEqual(tables["most_cited_article_per_topic"]["Topic"].tolist(), [1, 3])
        self.assertEqual(len(tables["all_articles_by_topic_and_citation"]), 4)
        impact = tables["topic_citation_impact_mncs"].set_index("Dominant_Topic")
        self.assertEqual(impact.loc[1, "Papers with citation data"], 1)
        self.assertEqual(impact.loc[1, "Papers with MNCS"], 1)
        self.assertEqual(impact.loc[1, "Citation coverage (%)"], 50)
        self.assertEqual(impact.loc[1, "Topic_MNCS"], 0)
        self.assertTrue(pd.isna(impact.loc[2, "Topic_MNCS"]))
        self.assertEqual(impact.loc[2, "Citation coverage (%)"], 0)
        no_counts = advanced_thematic_analysis(frame.drop(columns=["Cited by"]))
        self.assertTrue(no_counts["tables"]["most_cited_article_per_topic"].empty)
        self.assertNotIn("topic_citation_impact_mncs", no_counts["figures"])
        self.assertFalse(no_counts["tables"]["topic_cooccurrence_matrix"].empty)
