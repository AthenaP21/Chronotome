"""The guided workflow exposes only analyses with completed prerequisites."""

import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_ui.state import clear_downstream_state, guided_handoff, workflow_blocker


class GuidedWorkflowTests(unittest.TestCase):
    def test_latest_clean_handoff_without_analytical_uploads(self):
        entity = pd.DataFrame({"Title": ["A paper"], "Countries_Extracted": [["Taiwan"]]})
        corpus = entity.assign(MNCS=1.0)
        geographic = corpus.copy()
        prepared_text = entity.assign(Processed_Text="paper")
        state = {"entity_resolution_results": {"article_summary": entity}}

        self.assertIs(guided_handoff("Corpus & production", state)[0], entity)
        self.assertIs(guided_handoff("Thematic analysis", state)[0], entity)
        self.assertIs(guided_handoff("Institutional analysis", state)[0], entity)
        self.assertEqual(workflow_blocker("Geographic analysis", state), "Corpus & production")
        self.assertEqual(workflow_blocker("VOS term mapping", state), "Thematic analysis")

        state["corpus_bibliometrics_results"] = {"data": entity}
        self.assertEqual(workflow_blocker("Geographic analysis", state), "Corpus & production")
        state["corpus_bibliometrics_results"] = {"data": corpus}
        self.assertIs(guided_handoff("Geographic analysis", state)[0], corpus)
        self.assertIs(guided_handoff("Thematic analysis", state)[0], corpus)
        self.assertEqual(workflow_blocker("Advanced analyses", state), "Geographic analysis")

        state["geographic_analysis_results"] = {"data": geographic}
        self.assertIs(guided_handoff("Advanced analyses", state)[0], geographic)
        self.assertIs(guided_handoff("Thematic analysis", state)[0], geographic)
        state["thematic_preprocessing_results"] = {"data": prepared_text}
        self.assertIs(guided_handoff("VOS term mapping", state)[0], prepared_text)

    def test_sidebar_unlocks_after_completion_and_redirects_a_locked_request(self):
        import streamlit as st

        def ingest():
            if st.button("Complete synthetic ingestion", key="fixture-ingestion"):
                st.session_state["ingestion_results"] = {
                    "processed_data": pd.DataFrame({"Title": ["A paper"]}),
                }

        def resolve():
            if st.button("Complete synthetic resolution", key="fixture-resolution"):
                st.session_state["entity_resolution_results"] = {
                    "article_summary": pd.DataFrame({"Title": ["A paper"]}),
                }

        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        with (
            patch("chronotome.app.render_ingestion", side_effect=ingest),
            patch("chronotome.app.render_entity_resolution", side_effect=resolve),
            patch("chronotome.app.render_thematic_analysis") as thematic,
        ):
            app.run()
            self.assertTrue(app.button(key="workflow-nav-Entity resolution").proto.disabled)
            self.assertTrue(app.button(key="workflow-nav-Thematic analysis").proto.disabled)
            self.assertFalse(app.button(key="workflow-nav-Full workflow").proto.disabled)

            app.session_state["_chronotome_navigate_to"] = "Thematic analysis"
            app.run()
            self.assertEqual(app.session_state["chronotome_page"], "Data ingestion")
            thematic.assert_not_called()

            app.button(key="fixture-ingestion").click().run()
            self.assertFalse(app.button(key="workflow-nav-Entity resolution").proto.disabled)
            app.button(key="workflow-nav-Entity resolution").click().run()
            app.button(key="fixture-resolution").click().run()
            self.assertFalse(app.button(key="workflow-nav-Thematic analysis").proto.disabled)
            self.assertFalse(app.button(key="workflow-nav-Institutional analysis").proto.disabled)
            self.assertTrue(app.button(key="workflow-nav-Geographic analysis").proto.disabled)

            app.button(key="workflow-nav-Thematic analysis").click().run()
            self.assertEqual(app.session_state["chronotome_page"], "Thematic analysis")
            thematic.assert_called_once()
            self.assertFalse(app.exception)

    def test_a_cleaning_edit_invalidates_analysis_without_discarding_entity_state(self):
        state = {
            "entity_resolution_results": {"article_summary": pd.DataFrame({"Title": ["A paper"]})},
            "entity_cleaning_decisions": ("reviewed",),
            "corpus_bibliometrics_results": {},
            "geographic_analysis_results": {},
            "thematic_preprocessing_results": {},
            "term_mapping_results": {},
            "institutional-analysis-cache": {},
            "regional-analysis-result": {},
            "regional-network-previews": {},
        }
        with patch("chronotome_ui.state.st.session_state", state):
            clear_downstream_state("entity_review")
        self.assertEqual(set(state), {"entity_resolution_results", "entity_cleaning_decisions"})

    def test_scroll_is_only_requested_when_the_destination_page_changes(self):
        import streamlit as st

        def ingest():
            st.checkbox("Draft setting", key="fixture-draft")

        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        with (
            patch("chronotome.app.render_ingestion", side_effect=ingest),
            patch("chronotome.app.scroll_to_top") as scroll,
        ):
            app.run()
            scroll.assert_not_called()

            next(button for button in app.button if button.label == "Start data ingestion").click().run()
            self.assertEqual(app.session_state["chronotome_page"], "Data ingestion")
            scroll.assert_called_once_with()

            app.checkbox(key="fixture-draft").check().run()
            app.button(key="workflow-nav-Data ingestion").click().run()
            scroll.assert_called_once_with()

            app.button(key="workflow-nav-Home").click().run()
            self.assertEqual(app.session_state["chronotome_page"], "Home")
            self.assertEqual(scroll.call_count, 2)
            self.assertFalse(app.exception)

    def test_thematic_cleaning_leaves_unrelated_base_networks_available(self):
        state = {
            "thematic_preprocessing_results": {},
            "term_mapping_results": {},
            "institutional-analysis-cache": {},
            "institutional-topic-cache": {},
            "geographic_analysis_results": {},
        }
        with patch("chronotome_ui.state.st.session_state", state):
            clear_downstream_state("thematic")
        self.assertEqual(
            set(state), {"thematic_preprocessing_results", "institutional-analysis-cache",
                         "geographic_analysis_results"},
        )


if __name__ == "__main__":
    unittest.main()
