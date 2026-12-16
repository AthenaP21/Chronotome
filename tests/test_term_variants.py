"""Regression tests for reviewed singular/plural variants in thematic analysis."""

import io
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import pandas as pd

from chronotome_core.runner import run_thematic_preprocessing
from chronotome_core.term_variants import suggest_term_variants
from chronotome_core.thematic_bibliometrics import _preprocessor, _topic_model_inputs


@contextmanager
def _nltk_path(use_wordnet):
    """Exercise both cleaning paths independently of installed NLTK data."""
    if use_wordnet:
        lemmas = {
            "checks": "check", "planets": "planet", "species": "specie", "dynamics": "dynamic",
        }
        with (
            patch("nltk.tokenize.word_tokenize", side_effect=str.split),
            patch("nltk.pos_tag", side_effect=lambda tokens: [(token, "NN") for token in tokens]),
            patch("nltk.stem.WordNetLemmatizer") as lemmatizer,
        ):
            lemmatizer.return_value.lemmatize.side_effect = lambda word, *_: lemmas.get(word, word)
            yield
    else:
        with patch("nltk.tokenize.word_tokenize", side_effect=LookupError("missing punkt")):
            yield


class TermVariantTests(unittest.TestCase):
    def test_suggestions_only_count_pairs_attested_in_thematic_fields(self):
        data = pd.DataFrame({
            "Title": ["Exoplanets and an exoplanet", "Planet and planets", pd.NA],
            "Abstract": ["Exoplanets", "species specie dynamics dynamic physics physic", pd.NA],
            "Author Keywords": [pd.NA, "exoplanet", None],
            "Keywords Plus": [pd.NA, "EXOPLANETS", "telescopes"],
            "Authors": ["telescope", "telescopes", "exoplanet"],
        })
        original = data.copy(deep=True)
        suggestions = suggest_term_variants(data)
        self.assertEqual(
            suggestions.set_index("Plural")[
                ["Singular", "Plural occurrences", "Singular occurrences"]
            ].to_dict("index"),
            {
                "exoplanets": {"Singular": "exoplanet", "Plural occurrences": 3, "Singular occurrences": 2},
                "planets": {"Singular": "planet", "Plural occurrences": 1, "Singular occurrences": 1},
            },
        )
        pd.testing.assert_frame_equal(
            suggestions, suggest_term_variants(data.iloc[::-1]),
        )
        pd.testing.assert_frame_equal(data, original)

    def test_no_thematic_text_produces_no_suggestions(self):
        for data in (pd.DataFrame(), pd.DataFrame({"Authors": ["Stars and star"]})):
            with self.subTest(columns=data.columns.tolist()):
                self.assertTrue(suggest_term_variants(data).empty)

    def test_list_valued_keywords_are_detected_and_can_be_kept_separate(self):
        data = pd.DataFrame({"Author Keywords": [["exoplanet"], ("exoplanets", pd.NA)]})
        with _nltk_path(True), patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None):
            auto = self._preprocess(data)
            kept = self._preprocess(data, {})
        self.assertEqual(auto["data"]["Processed_Text"].tolist(), ["exoplanet", "exoplanet"])
        self.assertEqual(kept["data"]["Processed_Text"].tolist(), ["exoplanet", "exoplanets"])
        self.assertEqual(auto["tables"]["term_variant_merges"].values.tolist(), [["exoplanets", "exoplanet", 1]])
        self.assertEqual(data.iloc[0, 0], ["exoplanet"])

    def test_common_plural_endings_and_irregular_forms_are_suggested(self):
        data = pd.DataFrame({
            "Title": ["Galaxies and galaxy; telescopes and telescope; branches and branch; analyses and analysis"],
        })
        suggestions = suggest_term_variants(data)
        self.assertEqual(
            suggestions.set_index("Plural")["Singular"].to_dict(),
            {"galaxies": "galaxy", "telescopes": "telescope", "branches": "branch", "analyses": "analysis"},
        )

    def test_competing_singulars_are_not_suggested(self):
        data = pd.DataFrame({"Title": ["Axes axis axe; parties party partie; sub-networks sub-network"]})
        self.assertEqual(
            suggest_term_variants(data).set_index("Plural")["Singular"].to_dict(),
            {"sub-networks": "sub-network"},
        )

    def test_wordnet_preserves_opt_out_even_for_a_verb_tag(self):
        with (
            patch("nltk.tokenize.word_tokenize", side_effect=str.split),
            patch("nltk.pos_tag", side_effect=lambda tokens: [
                (token, "VBZ" if token in {"detects", "counts"} else "NN") for token in tokens
            ]),
            patch("nltk.stem.WordNetLemmatizer") as lemmatizer,
        ):
            lemmatizer.return_value.lemmatize.side_effect = (
                lambda word, pos="n": {"detects": "detect", "counts": "count", "signals": "signal"}.get(word, word)
            )
            process, _ = _preprocessor(set(), review_pairs={"detects": "detect", "signals": "signal"})
            self.assertEqual(process("detects signals counts"), "detects signals count")

    def test_approved_pair_merges_before_ngrams_and_topic_vectorization(self):
        data = pd.DataFrame({
            "Title": [
                "Exoplanet transit and planet",
                "Exoplanets transit and planets",
                "Machine learning species dynamics",
            ],
        })
        original = data.copy(deep=True)
        for use_wordnet in (True, False):
            with (
                self.subTest(use_wordnet=use_wordnet),
                _nltk_path(use_wordnet),
                patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None),
            ):
                result = self._preprocess(data, {"exoplanets": "exoplanet"})
                self.assertEqual(result["data"]["Title"].tolist(), original["Title"].tolist())
                self.assertEqual(result["data"]["Combined_Raw_Text"].tolist(), original["Title"].tolist())
                text = result["data"]["Processed_Text"].tolist()
                self.assertIn("exoplanet transit", text[1])
                self.assertNotIn("exoplanets", text[1].split())
                self.assertIn("planets", text[1].split())
                self.assertIn("machine learning", text[2])
                self.assertIn("species", text[2].split())
                self.assertIn("dynamics", text[2].split())
                bigrams = result["tables"]["bigram_frequency"].set_index("ngram")["count"]
                self.assertEqual(bigrams["exoplanet transit"], 2)
                self.assertNotIn("exoplanets transit", bigrams)
                _, terms, *_ = _topic_model_inputs(result["data"], min_df=1, max_df=1.0)
                self.assertIn("exoplanet", terms)
                self.assertNotIn("exoplanets", terms)
        pd.testing.assert_frame_equal(data, original)

    def test_default_merges_pairs_but_empty_override_keeps_them_separate(self):
        data = pd.DataFrame({"Title": ["Planet and exoplanet", "Planets and exoplanets"]})
        for use_wordnet in (True, False):
            with (
                _nltk_path(use_wordnet),
                patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None),
            ):
                with self.subTest(use_wordnet=use_wordnet):
                    auto = self._preprocess(data)
                    counts = auto["tables"]["unigram_frequency"].set_index("ngram")["count"]
                    self.assertEqual(counts.to_dict(), {"planet": 2, "exoplanet": 2})
                    self.assertTrue(auto["tables"]["term_variant_exclusions"].empty)
                    self.assertEqual(auto["data"]["Title"].tolist(), data["Title"].tolist())
                    kept = self._preprocess(data, {})
                    unigrams = kept["tables"]["unigram_frequency"].set_index("ngram")["count"]
                    self.assertEqual(unigrams[["planet", "planets", "exoplanet", "exoplanets"]].tolist(), [1] * 4)
                    self.assertNotIn("Results/term_variant_merges.csv", kept["exports"])
                    exclusions = pd.read_csv(io.BytesIO(kept["exports"]["Results/term_variant_exclusions.csv"]))
                    self.assertEqual(dict(zip(exclusions.Plural, exclusions.Singular)),
                                     {"planets": "planet", "exoplanets": "exoplanet"})

    def test_reviewed_candidates_are_reused_without_scanning_and_exclusions_are_audited(self):
        data = pd.DataFrame({"Title": ["An exoplanet transit", "Exoplanets and transits"]})
        candidates = suggest_term_variants(data)
        with (
            _nltk_path(False),
            patch("chronotome_core.thematic_bibliometrics.suggest_term_variants",
                  side_effect=AssertionError("Review already scanned this dataset")),
            patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None),
        ):
            result = run_thematic_preprocessing(data, "", {}, set(), min_df=1, max_df=1.0, include_archive=False,
                                                term_merges={"exoplanets": "exoplanet"}, variant_candidates=candidates)
        self.assertEqual(result["tables"]["term_variant_exclusions"].values.tolist(), [["transits", "transit"]])
        self.assertEqual(result["tables"]["term_variant_merges"].values.tolist(), [["exoplanets", "exoplanet", 1]])
        self.assertIn("transits", result["data"]["Processed_Text"].iloc[1].split())

    def test_applied_merges_are_in_csv_and_workbook(self):
        data = pd.DataFrame({"Title": ["An exoplanet", "Exoplanets"]})
        with (
            _nltk_path(True),
            patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None),
        ):
            result = self._preprocess(data, {"exoplanets": "exoplanet"})
        expected = pd.DataFrame({"Plural": ["exoplanets"], "Singular": ["exoplanet"]})
        exported = result["exports"]
        audited = result["tables"]["term_variant_merges"]
        pd.testing.assert_frame_equal(audited[expected.columns], expected)
        csv = pd.read_csv(io.BytesIO(exported["Results/term_variant_merges.csv"]))
        pd.testing.assert_frame_equal(csv[expected.columns], expected)
        workbook = pd.read_excel(
            io.BytesIO(exported["Results/thematic_preprocessing_tables.xlsx"]),
            sheet_name="term_variant_merges",
        )
        pd.testing.assert_frame_equal(workbook[expected.columns], expected)

    def test_approved_merge_respects_noise_filter_on_either_form(self):
        data = pd.DataFrame({"Title": ["Exoplanet orbit", "Exoplanets transit"]})
        for use_wordnet in (True, False):
            with (
                _nltk_path(use_wordnet),
                patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None),
            ):
                for noise_term in ("exoplanet", "exoplanets"):
                    with self.subTest(use_wordnet=use_wordnet, noise_term=noise_term):
                        result = run_thematic_preprocessing(
                            data, "", {"Custom": {noise_term}}, set(), min_df=1, max_df=1.0,
                            include_archive=False, term_merges={"exoplanets": "exoplanet"},
                        )
                        self.assertEqual(result["data"]["Processed_Text"].tolist(), ["orbit", "transit"])
                        self.assertEqual(result["tables"]["term_variant_merges"]["Merged occurrences"].tolist(), [0])

    @staticmethod
    def _preprocess(data, term_merges=None):
        return run_thematic_preprocessing(
            data, "", {}, set(), min_df=1, max_df=1.0, include_archive=False,
            term_merges=term_merges,
        )


if __name__ == "__main__":
    unittest.main()
