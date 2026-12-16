"""Citation projections in the guided corpus report must not change imported papers."""

from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_ui.state import guided_handoff


class GuidedCitationSourcesTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "Chronotome_ID": ["A", "B", "C"], "Title": ["Red", "Green", "Blue"],
            "Publication Year": [2020, 2020, 2021], "Cited by": [20, 10, None],
            "Primary Database": ["Web of Science", "Scopus", "PubMed"],
            "Source Title": ["Journal"] * 3, "Authors": ["Doe, A."] * 3,
        })
        self.observations = pd.DataFrame({
            "Chronotome_ID": ["B", "A", "A", "C"],
            "Database": ["Scopus", "Scopus", "Web of Science", "PubMed"],
            "Cited by": [10, 0, 20, None],
        })
        self.enterContext(patch("chronotome_core.runner.figure_png", return_value=b"png"))
        self.enterContext(patch("chronotome_ui.corpus_bibliometrics._render_figure"))

    def corpus(self, observations, limitations=None):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
        app.session_state["ingestion_results"] = {"linked_tables": {"citation_observations": observations}}
        app.session_state["entity_resolution_results"] = {"article_summary": self.data, "limitations": limitations or {}}
        app.run()
        app.button(key="workflow-nav-Corpus & production").click().run()
        self.assertFalse(app.exception)
        return app

    def test_setup_shows_one_corpus_summary_before_generating(self):
        app = self.corpus(self.observations)
        summary = [c.value for c in app.caption if "publications from Entity resolution" in c.value]
        self.assertEqual(len(summary), 1)
        self.assertIn("3 publications", summary[0])
        self.assertIn("66.7% (2 of 3)", summary[0])
        self.assertIn("15.00", summary[0])
        self.assertFalse(app.metric)
        self.assertNotIn("corpus_bibliometrics_results", app.session_state)
        self.assertFalse(any("Analytical environment" in item.value for item in app.markdown))
        self.assertTrue(app.button(key="generate-corpus-analysis"))

    def generate(self, app):
        app.button(key="generate-corpus-analysis").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertFalse(app.error, [e.value for e in app.error])
        return app.session_state["corpus_bibliometrics_results"]

    def test_select_provider_persist_revisit_and_invalidate_display(self):
        original = self.data.copy()
        app = self.corpus(self.observations)
        select = app.selectbox(key="corpus-citation-source")
        self.assertEqual(select.options, ["Primary record", "Scopus only", "Web of Science only",
                                         "Maximum observed", "Side-by-side comparison"])
        self.assertTrue(any("66.7% (2 of 3)" in c.value and "15.00" in c.value for c in app.caption))
        select.set_value("Scopus").run()
        self.assertTrue(any("66.7% (2 of 3)" in c.value and "5.00" in c.value for c in app.caption))
        results = self.generate(app)
        self.assertEqual(results["citation_source"], "Scopus")
        counts = results["data"]["Cited by"]
        self.assertEqual(counts.iloc[:2].tolist(), [0, 10])
        self.assertTrue(pd.isna(counts.iloc[2]))
        self.assertEqual(results["data"]["MNCS"].iloc[:2].tolist(), [0, 2])
        corpus_state = {
            key: app.session_state[key]
            for key in ("corpus_bibliometrics_results", "corpus_bibliometrics_signature")
        }
        downstream, _, _ = guided_handoff("Geographic analysis", corpus_state)
        pd.testing.assert_series_equal(counts, downstream["Cited by"])
        pd.testing.assert_frame_equal(original, self.data)
        app.button(key="workflow-nav-Home").click().run()
        app.button(key="workflow-nav-Corpus & production").click().run()
        self.assertEqual(app.selectbox(key="corpus-citation-source").value, "Scopus")
        self.assertTrue(app.get("download_button"))
        app.selectbox(key="corpus-citation-source").set_value("maximum").run()
        self.assertFalse(app.get("download_button"))

    def test_comparison_with_one_provider_preserves_primary_counts_and_offers_downloads(self):
        app = self.corpus(self.observations.iloc[:2])
        app.selectbox(key="corpus-citation-source").set_value("comparison").run()
        self.assertFalse(app.get("download_button"))
        result = self.generate(app)
        self.assertEqual(result["data"]["Cited by"].dropna().tolist(), [20, 10])
        self.assertTrue(any("Scopus · Citations" in f.value for f in app.dataframe))
        self.assertIn("Comparison (CSV)", [b.label for b in app.get("download_button")])
        with ZipFile(BytesIO(result["exports"]["chronotome_corpus_bibliometrics_outputs.zip"])) as archive:
            for name in ("citation_comparison.csv", "citation_comparison.xlsx", "citation_source_coverage.csv"):
                self.assertIn(f"Results/{name}", archive.namelist())

    def test_without_observations_and_unavailable_geography(self):
        limitations = {page: "Insufficient data" for page in
                       ("Geographic analysis", "Institutional analysis", "Thematic analysis")}
        app = self.corpus(None, limitations)
        self.assertFalse(any(s.label == "Citation source" for s in app.selectbox))
        result = self.generate(app)
        self.assertEqual(result["citation_source"], "primary")
        for key in ("geographic", "institutional", "thematic"):
            self.assertTrue(app.button(key=f"corpus-to-{key}").disabled)
        self.assertFalse(app.button(key="corpus-to-advanced").disabled)
