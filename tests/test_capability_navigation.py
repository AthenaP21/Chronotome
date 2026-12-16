"""Use the available publication metadata to gate guided and batch reports."""

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from chronotome_core import run_advanced_analyses, run_entity_resolution, run_ingestion


APP = Path(__file__).resolve().parents[1] / "app.py"
PUBMED = (
    b"PMID,Title,Authors,Citation,Journal/Book,Publication Year,PMCID,NIHMS ID,DOI\n"
    b"123,Red,Smith A,J Test 2018,J Test,2018,,,\n"
    b"456,Blue,Lee B,J Other 2019,J Other,2019,,,\n"
)
CITATION_REPORTS = ("articles", "authors", "hot", "team", "landscape")
NETWORK_OUTPUTS = ("run_geographic", "Global_All", "Global_MCP", "Global_SCP", "run_topic_institutional",
                   "run_communities")


class CapabilityNavigationTests(unittest.TestCase):
    def pubmed_app(self):
        ingestion = run_ingestion(files=[PUBMED], include_archive=False)
        resolved = run_entity_resolution(ingestion["processed_data"], include_archive=False)
        app = AppTest.from_file(str(APP), default_timeout=20)
        app.session_state["ingestion_results"] = ingestion
        app.session_state["entity_resolution_results"] = resolved
        return app.run()

    def assert_clean(self, app):
        self.assertFalse(app.exception, [item.value for item in app.exception])
        self.assertFalse(app.error, [item.value for item in app.error])

    def test_advanced_source_reports_open_from_corpus_without_geography(self):
        app = self.pubmed_app()
        self.assert_clean(app)
        self.assertFalse(app.button(key="workflow-nav-Thematic analysis").disabled)
        self.assertTrue(app.button(key="workflow-nav-Advanced analyses").disabled)
        app.button(key="workflow-nav-Corpus & production").click().run()
        with (
            patch("chronotome_core.runner.figure_png", return_value=b"PNG fixture"),
            patch("chronotome_ui.corpus_bibliometrics._render_figure"),
            patch("chronotome_ui.advanced_analyses.run_advanced_analyses", wraps=run_advanced_analyses) as run,
        ):
            app.button(key="generate-corpus-analysis").click().run()
            self.assert_clean(app)
            for page in ("Geographic analysis", "Institutional analysis", "Regional analysis"):
                self.assertTrue(app.button(key=f"workflow-nav-{page}").disabled, page)
            self.assertFalse(app.button(key="workflow-nav-Advanced analyses").disabled)
            app.button(key="workflow-nav-Advanced analyses").click().run()
            self.assert_clean(app)
            reports = [name for call in run.call_args_list for name in call.kwargs["analyses"]]
            self.assertCountEqual(reports, ["summary", "bradford"])
            self.assertEqual(set(app.session_state["advanced_component_results"]), {"summary", "bradford"})

    def test_reused_ingestion_blocks_only_unavailable_outputs_even_after_reset(self):
        app = self.pubmed_app()
        app.button(key="workflow-nav-Full workflow").click().run()
        for reset in (False, True):
            if reset:
                app.button(key="full-standard-outputs").click().run()
            self.assert_clean(app)
            for name in ("run_corpus", "run_thematic_preprocessing", "advanced-summary", "advanced-bradford"):
                self.assertFalse(app.checkbox(key=f"full-output-{name}").disabled, name)
            for name in NETWORK_OUTPUTS + tuple(f"advanced-{report}" for report in CITATION_REPORTS):
                choice = app.checkbox(key=f"full-output-{name}")
                self.assertTrue(choice.disabled, name)
                self.assertFalse(choice.value, name)
            self.assertTrue(app.multiselect(key="full-output-regions").disabled)
            self.assertFalse(app.button(key="run-all-workflow").disabled)

    def test_review_uses_all_rows_and_counts_observed_zero_after_preview(self):
        app = AppTest.from_file(str(APP), default_timeout=20).run()
        app.button(key="workflow-nav-Full workflow").click().run()
        header = "Title,Year,EID,Cited by,Authors,Source title\n"
        rows = "".join(f"Study {i},2019,2-s2.0-{i},,Smith A,J Test\n" for i in range(24))
        for count in ("", "0"):
            text = header + rows + f"Last,2020,2-s2.0-25,{count},Lee B,J Other\n"
            app.file_uploader[0].set_value([("renamed.txt", text.encode(), "application/octet-stream")]).run()
            next(b for b in app.button if b.label == "Inspect uploaded files").click().run()
            self.assert_clean(app)
            self.assertFalse(app.button(key="run-all-workflow").disabled)
            self.assertTrue(app.checkbox(key="full-output-run_geographic").disabled)
            for report in CITATION_REPORTS:
                option = app.checkbox(key=f"full-output-advanced-{report}")
                self.assertEqual(option.disabled, count == "", report)


if __name__ == "__main__":
    unittest.main()
