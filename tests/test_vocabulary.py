"""Vocabulary source choices, linked rows and guided/batch parity."""

import json
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core import resolve_config, run_ingestion, run_thematic_preprocessing
from chronotome_core.map_term_sources import document_source
from chronotome_core.term_context import context_pattern, find_term_context, original_excerpts
from chronotome_core.vocabulary import vocabulary_frame
from chronotome_ui.vocabulary import thematic_context_data


class VocabularyTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "Chronotome_ID": ["B", "A", "C"],
            "Title": ["Comet", "Satellite", "Galaxy"],
            "Affiliations": ["University of Oxford, Oxford, United Kingdom"] * 3,
            "Author Keywords": ["transit", None, None],
            "Keywords Plus": [None, "spectrum", None],
            "Scopus Indexed Keywords": ["orbit", None, None],
        }, index=[7, 1, 4])
        cols = ["Chronotome_ID", "Vocabulary", "Term"]
        self.linked = {
            "keywords": pd.DataFrame([
                ("A", "MeSH", "Solar wind"), ("A", "MeSH", "Star"), ("A", "MeSH", "Star"),
                ("B", "MeSH", "Stars"), ("C", "Author Keywords", "Removed"),
                ("B", "Scopus Indexed Keywords", "Superseded"),
                ("B", "Other Keywords", "Signal"), ("A", "OpenAlex Keywords", "Albedo"),
                ("X", "MeSH", "Discarded"),
            ], columns=cols),
            "classifications": pd.DataFrame([
                ("A", "Primary OpenAlex Topic", "Planet"), ("A", "OpenAlex Topics", "planet"),
                ("A", "OpenAlex Topics", "Astronomy"), ("B", "Fields of Research", "Optics"),
                ("B", "SDGs", "Climate action"),
            ], columns=cols),
        }

    def test_default_preserves_cleaned_columns_and_both_indexed_sources(self):
        frame = vocabulary_frame(self.data, self.linked)
        self.assertEqual(list(frame), ["Keywords Plus", "Scopus Indexed Keywords", "Author Keywords", "Title"])
        pd.testing.assert_frame_equal(frame, self.data[list(frame)])
        factory, fields = document_source(self.data, "indexed_keywords", {"term_thesaurus": {}}, None)
        self.assertEqual(fields, ("Keywords Plus", "Scopus Indexed Keywords"))
        self.assertEqual([list(doc) for doc in factory()], [["orbit"], ["spectrum"], []])

    def test_primary_topic_excluded_from_topic_list_only_when_also_selected(self):
        frame = vocabulary_frame(self.data, self.linked, ("OpenAlex Topics",))
        self.assertEqual(frame.iloc[1, 0], ("planet", "Astronomy"))
        frame = vocabulary_frame(self.data, self.linked, ("OpenAlex Topics", "Primary OpenAlex Topic"))
        self.assertEqual(frame.iloc[1].tolist(), [("Astronomy",), ("Planet",)])

    def test_native_exports_supply_only_their_own_linked_terms(self):
        work = {
            "id": "https://openalex.org/W13", "title": "Original title", "publication_year": 2018,
            "keywords": [{"display_name": "Albedo"}],
            "topics": [{"display_name": "Optics"}], "primary_topic": {"display_name": "Optics"},
        }
        sources = (
            (json.dumps(work).encode(), ("OpenAlex Keywords", "OpenAlex Topics", "Primary OpenAlex Topic"),
             "Albedo Optics"),
            (b"PMID- 123\nTI  - Study\nDP  - 2020 Jun\nFAU - Test, A\nMH  - Stars\n", ("MeSH",), "Stars"),
        )
        for content, fields, expected in sources:
            with self.subTest(fields=fields):
                result = run_ingestion(files=[content], include_archive=False)
                texts = run_thematic_preprocessing(result["processed_data"], "", {}, set(), include_outputs=False,
                                                   linked_tables=result["linked_tables"], vocabulary_sources=fields)
                self.assertEqual(texts["data"]["Combined_Raw_Text"].iloc[0].split(), expected.split())

    def test_selected_terms_only_feed_counts_variants_and_context(self):
        original = self.data.copy()
        with patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None):
            report = run_thematic_preprocessing(
                self.data, "", {}, set(), min_df=1, max_df=1., include_archive=False,
                vocabulary_sources=("MeSH",), linked_tables=self.linked,
            )
        pd.testing.assert_frame_equal(self.data, original)
        pd.testing.assert_frame_equal(report["data"][list(original)], original.reset_index(drop=True))
        self.assertEqual(report["data"]["Combined_Raw_Text"].tolist(), ["Stars", "Solar wind Star", ""])
        self.assertEqual(report["lexical_settings"]["document_denominator"], 3)
        self.assertEqual(report["lexical_settings"]["text_fields"], ["MeSH"])
        self.assertEqual(report["tables"]["term_variant_merges"].values.tolist(), [["stars", "star", 1]])
        self.assertEqual(report["tables"]["bigram_frequency"]["ngram"].tolist(), ["solar wind"])
        state = {"ingestion_results": {"linked_tables": self.linked}}
        with patch("chronotome_ui.vocabulary.st.session_state", state):
            context = thematic_context_data(report)
        pattern = context_pattern("solar wind")
        matches = find_term_context(context, pattern, processed_term="solar wind")
        self.assertEqual(list(matches.keywords_only), [1])
        self.assertEqual(original_excerpts(context.iloc[1], pattern, keywords_only=True), {"MeSH": "Solar wind"})
        self.assertNotIn("Title", context)

    def test_bad_or_unavailable_source_never_falls_back_to_title(self):
        for choice in ([], "MeSH", ["not a field"]):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                resolve_config({"thematic_vocabulary_sources": choice})
        with self.assertRaisesRegex(ValueError, "No text"):
            vocabulary_frame(self.data, {}, ("MeSH",))

    def test_guided_preset_and_custom_combination_change_the_variant_scope(self):
        app = AppTest.from_string(
            "from chronotome_ui.thematic_analysis import render_thematic_analysis\nrender_thematic_analysis()"
        )
        app.session_state["entity_resolution_results"] = {"article_summary": self.data}
        app.session_state["ingestion_results"] = {"processed_data": self.data, "linked_tables": self.linked}
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(app.session_state["_thematic_term_variant_review"]["suggestions"].empty)
        app.selectbox(key="thematic-vocabulary").select("Controlled vocabularies").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["_thematic_term_variant_review"]["suggestions"]["Plural"].tolist(), ["stars"])
        app.selectbox(key="thematic-vocabulary").select("Custom combination").run()
        app.multiselect(key="thematic-vocabulary-fields").set_value(["Other Keywords", "OpenAlex Keywords"]).run()
        with patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None):
            app.button(key="run-thematic-preprocessing").click().run()
        self.assertFalse(app.exception)
        report = app.session_state["thematic_preprocessing_results"]
        self.assertEqual(report["data"]["Processed_Text"].tolist(), ["signal", "albedo", ""])
        app.selectbox(key="thematic-vocabulary").select("Author terminology").run()
        self.assertTrue(app.button(key="run-automatic-topic-modeling").disabled)

    def test_batch_selects_the_same_labels_and_blocks_empty_custom_selection(self):
        app = AppTest.from_string(
            "from chronotome_ui.full_workflow import render_full_workflow\nrender_full_workflow()"
        )
        app.session_state["ingestion_results"] = {"processed_data": self.data, "linked_tables": self.linked}
        app.run()
        app.button(key="full-clear-outputs").click().run()
        app.checkbox(key="full-output-run_thematic_preprocessing").check().run()
        app.selectbox(key="full-vocabulary").select("Custom combination").run()
        self.assertTrue(app.button(key="run-all-workflow").disabled)
        app.multiselect(key="full-vocabulary-fields").set_value(["Other Keywords", "OpenAlex Keywords"]).run()
        with patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None):
            app.button(key="run-all-workflow").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error, [item.value for item in app.error])
        report = app.session_state["full_workflow_results"]
        self.assertEqual(report["config"]["thematic_vocabulary_sources"],
                         ("Other Keywords", "OpenAlex Keywords"))
        self.assertEqual(report["processed_data"]["Processed_Text"].tolist(), ["signal", "albedo", ""])


if __name__ == "__main__":
    unittest.main()
