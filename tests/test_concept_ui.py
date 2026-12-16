"""Concept maps use the same vocabulary and phrase controls on both pages."""

import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.readiness import dataset_readiness
from chronotome_core.term_mapping import review_concept_map, run_term_map


class ConceptControlsTests(unittest.TestCase):
    def guided(self, mode="source_adjacent"):
        app = AppTest.from_string(
            "import streamlit as st\nfrom chronotome_ui.term_mapping import _term_map\n"
            "_term_map(st.session_state['thematic_preprocessing_results']['data'], st.session_state['stage'])",
            default_timeout=20,
        )
        texts = ["artificial intelligence", "human intelligence", "artificial light"]
        app.session_state["stage"] = "original"
        app.session_state["thematic_preprocessing_results"] = {
            "data": pd.DataFrame({"Processed_Text": texts, "Lexical_Segments": texts}),
            "lexical_vocabulary": ("artificial", "intelligence", "artificial intelligence", "human", "light"),
            "lexical_settings": {"ngram_mode": mode},
        }
        app.run()
        self.assertFalse(app.exception, [exc.message for exc in app.exception])
        return app

    def test_review_is_optional_cached_and_bound_to_stage_and_settings(self):
        with patch("chronotome_ui.term_mapping.review_concept_map", wraps=review_concept_map) as check:
            app = self.guided()
            self.assertEqual(app.selectbox(key="vos-term-source").value, "concepts")
            check.assert_not_called()
            app.checkbox(key="vos-auto-min").uncheck().run()
            app.number_input(key="vos-min").set_value(1)
            app.button(key="vos-review").click().run()
            app.run()
            check.assert_called_once()
            self.assertEqual(check.call_args.kwargs["config"]["ngram_range"], (1, 3))
            self.assertEqual(app.dataframe[0].value.loc[0, "Outside"], 1)
            app.session_state["stage"] = "new"
            app.run()
            self.assertFalse(app.dataframe)
            app.button(key="vos-review").click().run()
            app.text_area(key="vos-split-phrases").set_value("Artificial   Intelligence").run()
            self.assertFalse(app.dataframe)
            self.assertEqual(check.call_count, 2)
            with patch("chronotome_ui.term_mapping.run_term_map", wraps=run_term_map) as run:
                app.button(key="vos-generate").click().run()
                self.assertFalse(app.exception, [exc.message for exc in app.exception])
                self.assertFalse(app.error, [item.value for item in app.error])
                self.assertIn("Vocabulary review", [tab.label for tab in app.tabs])
                tables = app.session_state["term_mapping_results"]["tables"]
                self.assertNotIn("artificial intelligence", set(tables["terms"]["label"]))
                self.assertEqual(run.call_args.kwargs["config"]["split_phrases"], ("artificial intelligence",))
                self.assertEqual(run.call_args.kwargs["lexical_vocabulary"], check.call_args.kwargs["lexical_vocabulary"])
                self.assertEqual(run.call_args.kwargs["lexical_settings"], check.call_args.kwargs["lexical_settings"])

    def test_filtered_tokens_can_still_generate_an_overlapping_map(self):
        app = self.guided("filtered_tokens")
        self.assertTrue(any("Adjacent in the source" in note.value for note in app.info))
        self.assertNotIn("vos-generate", [button.key for button in app.button])
        app.selectbox(key="vos-term-source").set_value("lexical").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.button(key="vos-generate").disabled)
        self.assertNotIn("vos-review", [button.key for button in app.button])

    def test_full_workflow_concept_settings_are_isolated_from_lexical_maps(self):
        data = pd.DataFrame({"Title": ["Artificial intelligence", "Human intelligence", "Artificial light"],
                             "Chronotome_ID": list("ABC"), "Publication Year": [2020, 2021, 2022]})
        app = AppTest.from_string(
            "from chronotome_ui.full_workflow import render_full_workflow\nrender_full_workflow()",
            default_timeout=20,
        )
        app.session_state["ingestion_results"] = {"processed_data": data, "readiness": dataset_readiness(data)}
        with patch("chronotome_ui.full_workflow._run_preview") as preview:
            app.run()
            app.button(key="full-clear-outputs").click().run()
            app.checkbox(key="full-output-run_term_map").check().run()
            self.assertFalse(app.exception, [exc.message for exc in app.exception])
            self.assertEqual(app.selectbox(key="full-term-source").value, "concepts")
            app.selectbox(key="full-map-concept-length").select(4)
            app.text_area(key="full-map-split-phrases").set_value("Artificial Intelligence\nartificial intelligence").run()
            options = preview.call_args.args[0]["term_map_config"]
            self.assertEqual(options["ngram_range"], (1, 4))
            self.assertEqual(options["split_phrases"], ("artificial intelligence",))
            self.assertFalse(app.button(key="run-all-workflow").disabled)
            app.selectbox(key="full-lexical-adjacency").set_value("filtered_tokens").run()
            self.assertTrue(app.button(key="run-all-workflow").disabled)
            app.selectbox(key="full-term-source").set_value("lexical").run()
            self.assertFalse(app.button(key="run-all-workflow").disabled)
            self.assertNotIn("split_phrases", preview.call_args.args[0]["term_map_config"])
            app.checkbox(key="full-output-discovery-radar").check().run()
            app.selectbox(key="full-radar-entity").set_value("concepts").run()
            self.assertTrue(app.button(key="run-all-workflow").disabled)
            app.selectbox(key="full-lexical-adjacency").set_value("source_adjacent").run()
            self.assertFalse(app.button(key="run-all-workflow").disabled)
