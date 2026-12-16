"""Absence of citation observations is distinct from measured zero citations."""

import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core import run_ingestion
from chronotome_core.descriptive_bibliometrics import (
    corpus_characteristics, run_descriptive_bibliometrics, source_impact_analysis,
)
from chronotome_core.export import release_figures


class CorpusCitationCoverageTests(unittest.TestCase):
    def test_pubmed_csv_has_productivity_without_invented_citation_metrics(self):
        source = (
            b"PMID,Title,Authors,Citation,Journal/Book,Publication Year,PMCID,NIHMS ID,DOI\n"
            b"123,Red,Smith A,J Test 2018,J Test,2018,,,\n"
            b"456,Blue,Smith A,J Test 2019,J Test,2019,,,\n"
        )
        data = run_ingestion(files=[source], include_archive=False)["processed_data"]
        self.assertEqual(set(data["Primary Database"]), {"PubMed"})
        self.assertTrue(data["Cited by"].isna().all())
        result = run_descriptive_bibliometrics(data)
        figures, tables = result["figures"], result["tables"]
        self.addCleanup(release_figures, list(figures.values()))
        self.assertTrue(pd.isna(result["metrics"]["Avg. Citations per Doc"]))
        summary = tables["main_information_summary"].set_index("Metric")["Value"]
        self.assertEqual(summary["Avg. Citations per Doc"], "Unavailable")
        self.assertEqual(tables["annual_scientific_production"]["Count"].tolist(), [1, 1])
        authors = tables["author_metrics_complete"]
        self.assertEqual(authors["Total_Papers"].tolist(), [2])
        self.assertTrue(authors[["Total_Citations", "Avg_MNCS"]].isna().all().all())
        sources = tables["top_sources_by_volume"]
        self.assertEqual(sources["Number_of_Publications"].tolist(), [2])
        self.assertTrue(sources[["Total_Citations", "h_index", "g_index", "m_index", "Avg_MNCS"]].isna().all().all())
        self.assertNotIn("top_sources_by_h_index", tables)
        self.assertNotIn("citation_dynamics_dual_axis", figures)
        self.assertIn("author_productivity_ranking", figures)
        self.assertEqual(len(figures["composite_top_sources_descriptive"].axes), 1)

    def test_zero_is_observed_but_missing_is_not(self):
        for citations, mean, h_index in (([0, 0], 0, 0), ([4, None], 4, 1)):
            with self.subTest(citations=citations):
                data = pd.DataFrame({"Cited by": citations, "Publication Year": [2020, 2021],
                                     "Source Title": ["Journal", "Journal"]})
                metrics, _, _ = corpus_characteristics(data)
                self.assertEqual(metrics["Avg. Citations per Doc"], mean)
                _, tables, _, _ = source_impact_analysis(data, metrics_only=True)
                self.assertEqual(tables["all_sources_ranked"].loc[0, "h_index"], h_index)

    def test_guided_page_accepts_absent_column_and_omits_impact_rankings(self):
        app = AppTest.from_string(
            "from chronotome_ui.corpus_bibliometrics import render_corpus_bibliometrics\n"
            "render_corpus_bibliometrics()"
        )
        data = pd.DataFrame({"Title": ["Red", "Blue"], "Publication Year": [2018, 2019],
                             "Authors": ["Smith", "Smith"], "Source Title": ["Journal", "Journal"]})
        app.session_state["entity_resolution_results"] = {"article_summary": data}
        app.run()
        self.assertFalse(app.button(key="generate-corpus-analysis").disabled)
        with patch("chronotome_core.runner.figure_png", return_value=b"png"), \
                patch("chronotome_ui.corpus_bibliometrics._render_figure") as render:
            app.button(key="generate-corpus-analysis").click().run(timeout=15)
        self.assertFalse(app.exception)
        self.assertFalse(app.error, [item.value for item in app.error])
        self.assertNotIn("citation_dynamics_dual_axis", [call.args[1] for call in render.call_args_list])
        self.assertFalse(any("Local H-index" in item.value for item in app.markdown))
        self.assertTrue(any("Source productivity" in item.value for item in app.markdown))


if __name__ == "__main__":
    unittest.main()
