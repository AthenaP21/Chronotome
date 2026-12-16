import unittest
from unittest.mock import patch

import pandas as pd

from chronotome_core.lexical_stats import iter_ngrams
from chronotome_core.thematic_bibliometrics import (
    DEFAULT_NOISE_LISTS, parse_search_string, thematic_preprocessing,
)


class LexicalStatsTests(unittest.TestCase):
    def setUp(self):
        stub = patch("nltk.tokenize.word_tokenize", side_effect=LookupError("offline"))
        stub.start()
        self.addCleanup(stub.stop)

    def run_lex(self, data, **kwargs):
        return thematic_preprocessing(
            pd.DataFrame(data), kwargs.pop("query", ""), kwargs.pop("noise", {}),
            kwargs.pop("blocklist", set()), kwargs.pop("min_df", 1), kwargs.pop("max_df", 1.0),
            make_figures=kwargs.pop("make_figures", False), **kwargs,
        )

    def test_source_and_filtered_modes_respect_hard_boundaries(self):
        rows = {"Title": ["network for intrusion detection. Stellar orbit; telescope"],
                "Abstract": ["spectra light, transit Alpha42 curve."],
                "Keywords Plus": [["red giant", "cold dwarf"]],
                "Author Keywords": ["lens; radial velocity"]}
        for mode in ("source_adjacent", "filtered_tokens"):
            result = self.run_lex(rows, ngram_mode=mode)
            grams = set(result["tables"]["combined_ngram_frequency"].ngram)
            self.assertIn("red giant", grams)
            self.assertIn("intrusion detection", grams)
            self.assertEqual("network intrusion detection" in grams, mode == "filtered_tokens")
            for artificial in ("detection stellar", "orbit telescope", "giant cold", "dwarf lens",
                               "lens radial", "light transit", "transit curve", "velocity spectra"):
                self.assertNotIn(artificial, grams)

    def test_total_occurrences_document_frequency_and_empty_document_denominator(self):
        result = self.run_lex({
            "Title": ["intrusion detection", "stellar transit", None],
            "Abstract": ["intrusion detection. " * 5 + "Stellar transit", None, ""],
            "Author Keywords": ["intrusion detection", None, None],
            "Keywords Plus": ["intrusion detection", None, None],
        }, ranking="document_frequency")
        table = result["tables"]["bigram_frequency"].set_index("ngram")
        self.assertEqual(table.index[0], "stellar transit")
        t = table.loc["intrusion detection"]
        self.assertEqual((t["count"], t.document_frequency), (8, 1))
        self.assertAlmostEqual(t.prevalence_pct, 100 / 3)
        self.assertEqual(table.loc["stellar transit", "document_frequency"], 2)

    def test_ranking_cloud_uses_selected_metric_and_preserves_tf_in_exports(self):
        with patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None) as cloud:
            result = self.run_lex({"Title": ["transit transit transit stellar", "stellar"]},
                                  ranking="document_frequency", make_figures=True)
        for call in cloud.call_args_list:
            self.assertEqual(call.args[2], "document_frequency")
        self.assertEqual(result["tables"]["unigram_frequency"].iloc[1]["count"], 3)

    def test_removing_noise_phrases_modifies_processed_text_not_just_output_tables(self):
        result = self.run_lex({"Title": ["red giant orbit; red dwarf; giant planet; dust cloud dissipates"]},
                              noise={"custom": {"red giant"}}, blocklist={"dust cloud"})
        text = result["data"].iloc[0].Processed_Text
        self.assertEqual(text, "orbit red dwarf giant planet dissipate")
        self.assertNotIn("dust", set(result["tables"]["unigram_frequency"].ngram))

    def test_protected_phrase_overrides_word_noise_but_not_explicit_query_exclusion(self):
        data = {"Title": ["intrusion detection systems. systems design"]}
        with patch("chronotome_core.thematic_bibliometrics._simple_lemma",
                   side_effect=lambda word: {"systems": "system"}.get(word, word)):
            keep = self.run_lex(data, noise={"custom": {"system"}}, protected_phrases=["intrusion detection system"])
            mask = self.run_lex(data, noise={"custom": {"system"}}, protected_phrases=["intrusion detection system"],
                                query="detection")
        self.assertIn("intrusion detection system", set(keep["tables"]["trigram_frequency"].ngram))
        self.assertNotIn("system design", set(keep["tables"]["bigram_frequency"].ngram))
        self.assertNotIn("detection", mask["data"].iloc[0].Processed_Text)
        actual = self.run_lex({"Title": ["large language model; data mining; open access; information security; scientometrics"]},
                              noise=DEFAULT_NOISE_LISTS)
        words = set(actual["tables"]["combined_ngram_frequency"].ngram)
        self.assertTrue({"large language model", "data mining", "open access", "information security", "scientometrics"} <= words)

    def test_query_modes_and_boolean_syntax(self):
        query = 'TITLE-ABS-KEY(("machine learning" OR comput*) AND "planetary transit*")'
        self.assertEqual(parse_search_string(query, "wildcard"), {"machine learning", "comput*", "planetary transit*"})
        self.assertEqual(parse_search_string('TS=("neural networks") OR vision[tiab]'), {"neural networks", "vision"})
        self.assertEqual(parse_search_string('TS=(“neural networks” OR hubble)'), {"neural networks", "hubble"})
        for invalid in ('TS=("neural networks") AND PY=(2025)', 'transit[tiab] AND 2025[dp]'):
            with self.assertRaisesRegex(ValueError, "filters"):
                parse_search_string(invalid)
        data = {"Title": ["machine learning. virtual machine. learning outcomes. computers. planetary transits. transit."]}
        exact = self.run_lex(data, query=query)
        constituent = self.run_lex(data, query=query, query_mode="constituent_words")
        wildcard = self.run_lex(data, query=query, query_mode="wildcard")
        unfiltered = self.run_lex(data, query=query, query_mode="off")
        def grams(result):
            return set(result["tables"]["combined_ngram_frequency"].ngram)
        self.assertNotIn("machine learning", grams(exact))
        self.assertTrue({"virtual machine", "learning outcome", "computer", "planetary transit"} <= grams(exact))
        self.assertFalse({"machine", "learning"} & grams(constituent))
        self.assertFalse({"computer", "planetary transit"} & grams(wildcard))
        self.assertIn("transit", grams(wildcard))
        self.assertIn("machine learning", grams(unfiltered))

    def test_thesaurus_longest_match_and_exclusion_survive_to_model_inputs(self):
        result = self.run_lex({"Title": ["CNN; convolutional neural network; deep CNN; preliminary result"]},
                              thesaurus={"cnn": "convolutional neural network", "deep cnn": "deep classifier",
                                         "preliminary result": ""}, noise={"custom": {"neural"}})
        grams = result["tables"]["combined_ngram_frequency"].set_index("ngram")
        self.assertEqual(grams.loc["convolutional neural network", "count"], 2)
        self.assertEqual(grams.loc["deep classifier", "count"], 1)
        self.assertNotIn("preliminary", result["data"].iloc[0].Processed_Text)
        self.assertEqual(result["term_phrase_aliases"]["convolutional neural network"], ["cnn"])
        for bad in ({"cnn": "cnn"}, {"cnn": "net", "net": "network"}, {"a": "b", "b": "a"}):
            with self.assertRaises(ValueError):
                self.run_lex({"Title": ["CNN"]}, thesaurus=bad)

    def test_lexical_vocabulary_only_is_filtered_without_building_clouds(self):
        data = {"Title": ["red red; neural network nn; orbit transit; stellar", "red; orbit transit", "red"]}
        with patch("chronotome_core.thematic_bibliometrics._wordcloud", side_effect=AssertionError):
            full = self.run_lex(data, min_df=2, max_df=.9)
            lean = self.run_lex(data, min_df=2, max_df=.9, include_outputs=False, need_vocabulary=True)
        self.assertEqual(set(lean["lexical_vocabulary"]), {"orbit", "transit", "orbit transit"})
        self.assertEqual(set(full["tables"]["combined_ngram_frequency"].ngram), set(lean["lexical_vocabulary"]))
        self.assertEqual(lean["tables"], {})
        self.assertNotIn("red neural", set(iter_ngrams(lean["data"].iloc[0].Lexical_Segments)))

    def test_spilling_large_candidate_vocabulary_preserves_exact_paper_counts(self):
        data = {"Title": ["collaboration network network", "network collaboration", "stellar orbit"] * 3}
        in_memory = self.run_lex(data)["tables"]["combined_ngram_frequency"]
        with patch("chronotome_core.lexical_stats._DF_BUFFER_TERMS", 2):
            spilled = self.run_lex(data)["tables"]["combined_ngram_frequency"]
        pd.testing.assert_frame_equal(in_memory, spilled)

    def test_scientific_hyphenated_stems_match_only_in_requested_mode(self):
        data = {"Title": ["super-earth exoplanet; super-earths; earth"],
                "Abstract": ["super-Earth network"]}
        result = self.run_lex(data, query='TITLE-ABS-KEY("super-earth*")', query_mode="wildcard")
        self.assertEqual(set(result["tables"]["unigram_frequency"].ngram), {"earth", "network", "exoplanet"})
        mapped = self.run_lex(data, thesaurus={"super-earth": "terrestrial planet"})
        self.assertIn("super-earth", mapped["term_phrase_aliases"]["terrestrial planet"])


if __name__ == "__main__":
    unittest.main()
