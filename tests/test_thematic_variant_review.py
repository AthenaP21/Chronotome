"""The guided workflow merges detected pairs by default, with corpus-scoped exceptions."""

from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.term_variants import suggest_term_variants


class ThematicVariantReviewTests(unittest.TestCase):
    def test_advanced_report_explains_the_selected_model_before_running(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
        app.session_state["entity_resolution_results"] = {
            "article_summary": pd.DataFrame({"Title": ["Planetary atmospheres", "Spectral analysis"]})
        }
        app.run()
        app.button(key="workflow-nav-Thematic analysis").click().run()
        for model in ("LDA", "NMF"):
            app.radio(key="thematic-pair-model").set_value(model).run()
            self.assertFalse(app.exception)
            notes = [m.value for m in app.markdown if f"{model} topic co-occurrence matrix" in m.value]
            self.assertEqual(len(notes), 1)
            for phrase in ("LDA topic", "MNCS", "most-cited", "country"):
                self.assertIn(phrase, notes[0])
            self.assertTrue(app.button(key="run-advanced-thematic").disabled)

    def test_guided_run_changes_cleaned_text_not_the_original_and_never_rescans(self):
        data = pd.DataFrame({"Title": ["exoplanet satellite", "exoplanets satellites"]})
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.session_state["entity_resolution_results"] = {"article_summary": data}
        app.session_state["entity_resolution_signature"] = "review corpus"
        with (
            patch("chronotome_core.thematic_bibliometrics.suggest_term_variants",
                  side_effect=AssertionError("Preprocessing must reuse the candidates already shown.")),
            patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None),
        ):
            app.run()
            app.button(key="workflow-nav-Thematic analysis").click().run()
            app.button(key="run-thematic-preprocessing").click().run()
            self.assertFalse(app.exception)
            processed = app.session_state["thematic_preprocessing_results"]["data"]
            self.assertEqual(processed["Processed_Text"].tolist(), ["exoplanet satellite"] * 2)
            app.multiselect[0].select(("satellites", "satellite")).run()
            app.button(key="run-thematic-preprocessing").click().run()
            self.assertFalse(app.exception)
            processed = app.session_state["thematic_preprocessing_results"]["data"]
            self.assertEqual(processed["Processed_Text"].tolist(), ["exoplanet satellite", "exoplanet satellites"])
            self.assertEqual(processed["Title"].tolist(), ["exoplanet satellite", "exoplanets satellites"])

    def test_auto_merges_and_reversible_exceptions_are_bound_to_the_dataset(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        data = pd.DataFrame({
            "Title": ["Exoplanet detection", "Detecting exoplanets", "Satellite data", "Satellites"],
            "Abstract": ["An exoplanet survey", "Two exoplanets", "", ""],
        })
        tables = {f"{kind}_frequency": pd.DataFrame() for kind in (
            "unigram", "bigram", "trigram", "quadgram", "combined_ngram",
        )}
        result = {
            "data": data,
            "tables": tables,
            "warnings": [],
            "preprocessing_method": "Test fixture",
            "search_terms": [],
            "min_df": 2,
        }
        with (
            patch("chronotome_ui.thematic_analysis.suggest_term_variants", wraps=suggest_term_variants) as suggest,
            patch("chronotome_ui.thematic_analysis.run_thematic_preprocessing", return_value=result) as run,
            patch("chronotome_ui.thematic_analysis.thematic_resource_status", return_value=dict.fromkeys(
                ("nltk_package", "wordnet", "stopwords", "punkt", "tagger"), True,
            )),
            patch("chronotome_ui.thematic_analysis._stage_downloads"),
            patch("chronotome_ui.thematic_analysis._render_figure"),
        ):
            app.session_state["geographic_analysis_results"] = {"data": data}
            app.session_state["geographic_analysis_signature"] = ("test corpus",)
            app.run()
            suggest.assert_not_called()
            app.button(key="workflow-nav-Thematic analysis").click().run()
            self.assertFalse(app.exception)
            review = app.multiselect[0]
            self.assertEqual(review.label, "Pairs to keep separate")
            self.assertIn("exoplanets / exoplanet", review.options)
            self.assertEqual(review.value, [])
            suggest.assert_called_once()
            run.assert_not_called()
            app.button(key="run-thematic-preprocessing").click().run()
            self.assertFalse(app.exception)
            defaults = {"exoplanets": "exoplanet", "satellites": "satellite"}
            self.assertEqual(run.call_args.kwargs["term_merges"], defaults)
            discovered = app.session_state["_thematic_term_variant_review"]["suggestions"]
            self.assertIs(run.call_args.kwargs["variant_candidates"], discovered)
            self.assertFalse(app.button(key="run-automatic-topic-modeling").proto.disabled)

            pair = ("exoplanets", "exoplanet")
            app.multiselect[0].select(pair).run()
            self.assertTrue(app.button(key="run-automatic-topic-modeling").proto.disabled)
            self.assertTrue(any("text-cleaning settings changed" in item.value for item in app.warning))
            self.assertTrue(any("1 to merge · 1 to keep separate" in item.value for item in app.caption))
            self.assertEqual(run.call_count, 1)
            suggest.assert_called_once()

            app.button(key="run-thematic-preprocessing").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(run.call_args.kwargs["term_merges"], {"satellites": "satellite"})
            self.assertFalse(app.button(key="run-automatic-topic-modeling").proto.disabled)
            app.button(key="workflow-nav-Home").click().run()
            app.button(key="workflow-nav-Thematic analysis").click().run()
            self.assertEqual(app.multiselect[0].value, [pair])
            suggest.assert_called_once()

            # Removing a chip restores the merge, without starting preprocessing by itself.
            app.multiselect[0].unselect(pair).run()
            self.assertTrue(app.button(key="run-automatic-topic-modeling").proto.disabled)
            self.assertEqual(run.call_count, 2)
            app.button(key="run-thematic-preprocessing").click().run()
            self.assertEqual(run.call_args.kwargs["term_merges"], defaults)

            # Even a new corpus with identical candidates must not inherit exclusions.
            app.multiselect[0].select(pair).run()
            app.session_state["geographic_analysis_results"] = {"data": data.copy()}
            app.session_state["geographic_analysis_signature"] = ("replacement corpus",)
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.multiselect[0].value, [])
            self.assertTrue(app.button(key="run-automatic-topic-modeling").proto.disabled)
            self.assertEqual(suggest.call_count, 2)

            app.session_state["geographic_analysis_results"] = {"data": pd.DataFrame({"Title": ["No pairs"]})}
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.multiselect)
            self.assertTrue(any("No likely pairs" in item.value for item in app.info))
            self.assertEqual(suggest.call_count, 3)


if __name__ == "__main__":
    unittest.main()
