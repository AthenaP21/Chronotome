import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.map_term_sources import _noun_runs
from chronotome_core.term_mapping import run_term_map


_FAST = {
    "make_figure": False, "min_occurrences": 1, "max_doc_share": 1,
    "largest_component_only": False, "clustering_random_starts": 1,
    "clustering_iterations": 1, "layout_max_iterations": 3,
}


def _map(frame, source, **options):
    vocabulary = options.pop("lexical_vocabulary", None)
    return run_term_map(frame, config={**_FAST, "term_source": source, **options},
                        lexical_vocabulary=vocabulary, include_archive=False)


def _links(result):
    terms = result["tables"]["terms"].set_index("id")["label"]
    return {(terms[a], terms[b]): strength for a, b, strength in
            result["tables"]["links"].itertuples(index=False, name=None)}


class MapTermSourceTests(unittest.TestCase):
    def test_keywords_remain_whole_and_counts_deduplicate_across_fields(self):
        frame = pd.DataFrame({
            "Author Keywords": ["CNN; Open access; CNN", ["C++", "Open access"], None],
            "Keywords Plus": ["Convolutional neural network; C++", "C++; methods, qualitative", ""],
        })
        results = _map(frame, "combined_keywords",
                       term_thesaurus={"cnn": "convolutional neural network", "methods, qualitative": ""})
        items = results["tables"]["terms"].set_index("label")
        self.assertEqual(items["weight<Occurrences>"].to_dict(),
                         {"c++": 2, "convolutional neural network": 1, "open access": 2})
        self.assertEqual(_links(results), {("c++", "convolutional neural network"): 1,
                                          ("c++", "open access"): 2,
                                          ("convolutional neural network", "open access"): 1})
        self.assertAlmostEqual(results["tables"]["term_selection"].set_index("term").loc[
            "open access", "document_prevalence_pct"], 100 * 2 / 3)
        with self.assertRaisesRegex(ValueError, "binary counting"):
            _map(frame, "author_keywords", counting="full")
        self.assertEqual(set(_map(frame, "author_keywords")["tables"]["terms"]["label"]),
                         {"c++", "cnn", "open access"})
        self.assertEqual(set(_map(frame, "indexed_keywords")["tables"]["terms"]["label"]),
                         {"c++", "convolutional neural network", "methods, qualitative"})

    def test_lexical_links_use_only_surviving_terms_and_preserve_boundaries(self):
        data = pd.DataFrame({
            "Lexical_Segments": ["network\nintrusion detection", "transit photometry\nnetwork",
                                 "transit photometry\nintrusion detection"],
            "Processed_Text": ["network intrusion detection", "transit photometry network",
                               "transit photometry intrusion detection"],
        })
        result = _map(data, "lexical", ngram_range=(1, 2), lexical_vocabulary=[
            "network", "intrusion detection", "transit photometry", "network intrusion",
        ])
        self.assertEqual(_links(result), {("intrusion detection", "network"): 1,
                                         ("network", "transit photometry"): 1,
                                         ("intrusion detection", "transit photometry"): 1})
        self.assertEqual(result["metadata"]["source_fields"], ["Lexical_Segments"])
        self.assertNotIn("network intrusion", result["tables"]["term_selection"]["term"].tolist())
        with self.assertRaisesRegex(ValueError, "retained thematic vocabulary"):
            _map(data, "lexical")

    def test_document_intersection_differs_at_identical_marginal_frequencies(self):
        a = pd.DataFrame({"Author Keywords": ["a;b", "a;b", "c", "c"]})
        b = pd.DataFrame({"Author Keywords": ["a;c", "a;c", "b", "b"]})
        first = _map(a, "author_keywords")
        second = _map(b, "author_keywords")
        pd.testing.assert_series_equal(first["tables"]["terms"]["weight<Occurrences>"],
                                       second["tables"]["terms"]["weight<Occurrences>"])
        self.assertEqual(_links(first), {("a", "b"): 2})
        self.assertEqual(_links(second), {("a", "c"): 2})

    def test_raw_processed_field_uses_known_boundaries_when_available(self):
        data = pd.DataFrame({"Processed_Text": ["alpha beta gamma delta"],
                             "Lexical_Segments": ["alpha beta\ngamma delta"]})
        result = _map(data, "raw_text", ngram_range=(1, 2))
        self.assertEqual(result["metadata"]["source_fields"], ["Lexical_Segments"])
        self.assertNotIn("beta gamma", set(result["tables"]["terms"]["label"]))
        legacy = _map(data[["Processed_Text"]], "raw_text", ngram_range=(1, 2))
        self.assertEqual(legacy["metadata"]["source_fields"], ["Processed_Text"])
        self.assertIn("beta gamma", set(legacy["tables"]["terms"]["label"]))

    def test_noun_grammar_uses_longest_contiguous_phrase_and_requires_tagger(self):
        self.assertEqual(list(_noun_runs([("Artificial", "JJ"), ("neural", "JJ"), ("network", "NN"),
                                         ("detects", "VBZ"), ("malware", "NN")])),
                         ["artificial neural network", "malware"])
        # Some English model releases tag "detects" as NNS in this sentence.
        with patch("chronotome_core.map_term_sources._verb_only_inflection", return_value=True):
            self.assertEqual(list(_noun_runs([("network", "NN"), ("detects", "NNS"), ("malware", "NN")])),
                             ["network", "malware"])
        fields = pd.DataFrame({"Title": ["alpha beta"], "Abstract": ["gamma. Delta"],
                               "Author Keywords": ["should not occur"]})
        with patch("nltk.pos_tag", side_effect=lambda tokens: [(t, "NN" if t.isalpha() else ".") for t in tokens]):
            result = _map(fields, "noun_phrases")
        self.assertEqual(set(result["tables"]["terms"]["label"]), {"alpha beta", "gamma", "delta"})
        self.assertEqual(result["metadata"]["source_fields"], ["Title", "Abstract"])
        with patch("nltk.pos_tag", side_effect=LookupError), self.assertRaisesRegex(ValueError, "English POS tagger"):
            _map(fields, "noun_phrases")

    def test_more_than_one_sparse_block_counts_presences_and_score_coverage(self):
        d = pd.DataFrame({"Author Keywords": ["alpha;beta"] * 260 + ["alpha;gamma", "gamma;beta"],
                          "Cited by": [3] * 258 + [None] * 4})
        result = _map(d, "author_keywords")
        self.assertEqual(_links(result), {("alpha", "beta"): 260, ("alpha", "gamma"): 1, ("beta", "gamma"): 1})
        counts = result["tables"]["score_coverage"].set_index("term")
        self.assertEqual(counts["Avg. citations"].to_dict(), {"alpha": 258, "beta": 258, "gamma": 0})

    def test_guided_map_defaults_to_retained_vocabulary_and_can_switch_to_whole_keywords(self):
        data = pd.DataFrame({
            "Title": ["alpha beta", "alpha gamma", "beta gamma"],
            "Lexical_Segments": ["alpha beta", "alpha gamma", "beta gamma"],
            "Processed_Text": ["alpha beta", "alpha gamma", "beta gamma"],
            "Author Keywords": ["science policy;AI", "science policy;AI", "AI;open access"],
        })
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.session_state["thematic_preprocessing_results"] = {
            "data": data, "tables": {"combined_ngram_frequency": pd.DataFrame({"ngram": ["alpha", "beta", "gamma"]})},
        }
        app.run()
        app.button(key="workflow-nav-VOS term mapping").click().run()
        self.assertEqual(app.selectbox(key="vos-term-source").value, "concepts")
        app.selectbox(key="vos-term-source").set_value("author_keywords").run()
        app.checkbox(key="vos-auto-min").uncheck().run()
        app.number_input(key="vos-min").set_value(1)
        app.slider(key="vos-max-share").set_value(1.0)
        app.text_area(key="vos-thesaurus").set_value("ai -> artificial intelligence")
        app.button(key="vos-generate").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        terms = app.session_state["term_mapping_results"]["tables"]["terms"]
        self.assertEqual(set(terms["label"]), {"science policy", "artificial intelligence", "open access"})


if __name__ == "__main__":
    unittest.main()
