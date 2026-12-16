"""Thematic choices must be explicit, reversible and independent of topic fitting."""

import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_ui.lexical_controls import parse_thesaurus_text
from chronotome_core.map_term_sources import resolve_map_thesaurus


_GUIDED = """
from chronotome_ui.thematic_analysis import render_thematic_analysis
render_thematic_analysis()
"""


class LexicalControlTests(unittest.TestCase):
    def test_pasted_thesaurus_preserves_explicit_exclusions_and_validates_lines(self):
        self.assertEqual(parse_thesaurus_text("CO₂ -> Carbon dioxide\nβ-rays ->", validate=resolve_map_thesaurus),
                         {"co₂": "carbon dioxide", "β-rays": ""})
        self.assertEqual(parse_thesaurus_text(
            "label\treplace by\nCNN\tconvolutional neural network\nDisclaimer\t\n"
            "Cyber Security -> Cybersecurity"
        ), {"cnn": "convolutional neural network", "disclaimer": "", "cyber security": "cybersecurity"})
        for raw in ("network", "-> b", "a -> b\na -> c", "a -> b\nb -> c", "same -> same"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_thesaurus_text(raw)

    def test_guided_run_passes_reviewed_controls_and_does_not_fit_topics(self):
        data = pd.DataFrame({"Title": ["open access", "a virtual machine", "machine learning"]})
        tables = {f"{kind}_frequency": pd.DataFrame() for kind in
                  ("unigram", "bigram", "trigram", "quadgram", "combined_ngram")}
        result = {
            "data": data, "tables": tables, "warnings": [], "preprocessing_method": "fixture",
            "search_terms": ["machine learning"], "min_df": 1,
        }
        app = AppTest.from_string(_GUIDED)
        with (
            patch("chronotome_ui.thematic_analysis.guided_handoff", return_value=(data, "fixture", "resolved")),
            patch("chronotome_ui.thematic_analysis.run_thematic_preprocessing", return_value=result) as pre,
            patch("chronotome_ui.thematic_analysis.run_topic_model_evaluation") as model,
            patch("chronotome_ui.thematic_analysis._stage_downloads"),
            patch("chronotome_ui.thematic_analysis._render_figure"),
        ):
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.checkbox(key="thematic_auto_min_df").disabled)
            self.assertNotIn("thematic-lexical-query-mode", [el.key for el in app.selectbox])
            app.toggle(key="thematic_remove_search_terms_v2").set_value(True).run()
            self.assertTrue(app.button(key="run-thematic-preprocessing").disabled)
            app.text_area(key="thematic_search_string_v2").set_value('"machine learning"').run()
            app.selectbox(key="thematic-lexical-query-mode").set_value("wildcard").run()
            app.selectbox(key="thematic-lexical-adjacency").set_value("filtered_tokens").run()
            app.selectbox(key="thematic-lexical-rank").set_value("document_frequency").run()
            app.text_area(key="thematic-lexical-protected").set_value("open access").run()
            app.text_area(key="thematic-lexical-thesaurus").set_value("bad row").run()
            self.assertTrue(app.button(key="run-thematic-preprocessing").disabled)
            self.assertTrue(any("Thesaurus line 1" in el.value for el in app.error))
            app.text_area(key="thematic-lexical-thesaurus").set_value("cnn -> neural network").run()
            app.checkbox(key="thematic-lexical-sensitivity").set_value(True).run()
            pre.assert_not_called()
            app.button(key="run-thematic-preprocessing").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(pre.call_args.args[1], '"machine learning"')
            self.assertEqual(pre.call_args.kwargs["ngram_mode"], "filtered_tokens")
            self.assertEqual(pre.call_args.kwargs["query_mode"], "wildcard")
            self.assertEqual(pre.call_args.kwargs["ranking"], "document_frequency")
            self.assertEqual(pre.call_args.kwargs["protected_phrases"], ("open access",))
            self.assertEqual(pre.call_args.kwargs["thesaurus"], {"cnn": "neural network"})
            self.assertTrue(pre.call_args.kwargs["compare_query"])
            app.toggle(key="thematic_remove_search_terms_v2").set_value(False).run()
            self.assertTrue(app.button(key="run-automatic-topic-modeling").disabled)
            app.button(key="run-thematic-preprocessing").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(pre.call_args.args[1], "")
            self.assertEqual(pre.call_args.kwargs["query_mode"], "off")
            self.assertFalse(pre.call_args.kwargs["compare_query"])
            model.assert_not_called()

    def test_sensitivity_preview_handles_an_unchanged_network(self):
        app = AppTest.from_string(
            "import streamlit as st\nfrom chronotome_ui.thematic_analysis import _render_query_sensitivity\n"
            "_render_query_sensitivity(st.session_state.tables)"
        )
        app.session_state["tables"] = {
            "query_sensitivity_summary": pd.DataFrame({"Measure": ["Papers"], "Value": [5]}),
            "query_sensitivity_terms": pd.DataFrame(
                {"ngram": ["term"], "tf_change": [0], "df_change": [0],
                 "eligible_before": [True], "eligible_after": [True]}
            ),
            "query_sensitivity_links": pd.DataFrame(columns=["term_1", "term_2", "change"]),
        }
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("No differences" in row.value for row in app.caption))
        self.assertTrue(any("No link counts changed" in row.value for row in app.caption))

    def test_guided_comparison_exports_paired_counts_without_topic_models(self):
        data = pd.DataFrame({"Title": ["virtual machine", "machine learning", "machine learning"]})
        app = AppTest.from_string(_GUIDED)
        with (
            patch("chronotome_ui.thematic_analysis.guided_handoff", return_value=(data, "fixture", "resolved")),
            patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None),
            patch("chronotome_ui.thematic_analysis.run_topic_model_evaluation") as topic_fit,
        ):
            app.run()
            app.toggle(key="thematic_remove_search_terms_v2").set_value(True).run()
            app.text_area(key="thematic_search_string_v2").set_value('"machine learning"').run()
            app.checkbox(key="thematic_auto_min_df").set_value(False).run()
            app.number_input(key="thematic_min_df").set_value(1).run()
            app.slider(key="thematic_ngram_max_df").set_value(1.0).run()
            app.checkbox(key="thematic-lexical-sensitivity").set_value(True).run()
            app.button(key="run-thematic-preprocessing").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            result = app.session_state["thematic_preprocessing_results"]
            terms = result["tables"]["query_sensitivity_terms"].set_index("ngram")
            self.assertEqual(terms.loc["machine learning", ["df_before", "df_after"]].tolist(), [2, 0])
            self.assertEqual(terms.at["virtual machine", "df_change"], 0)
            self.assertIn("Results/query_sensitivity_links.csv", result["exports"])
            self.assertTrue(any("largest changes" in row.value for row in app.markdown))
            topic_fit.assert_not_called()
