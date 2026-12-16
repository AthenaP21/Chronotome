"""Concept maps count actual independent mentions; lexical reports keep overlaps."""
import io
import json
import unittest
import zipfile
from unittest.mock import patch

import pandas as pd

from chronotome_core.concepts import ConceptIndex
from chronotome_core.runner import resolve_config, run_chronotome
from chronotome_core.thematic_bibliometrics import thematic_preprocessing
from chronotome_core.term_mapping import (
    resolve_term_map_config, restyle_term_map, review_concept_map, run_term_map,
)
from chronotome_core.workflow_plan import workflow_plan


AI = "artificial intelligence"
VOCAB = ("artificial", "intelligence", AI, "orbit", "radar")
FAST = dict(make_figure=False, min_occurrences=1, max_doc_share=1.,
            layout_max_iterations=3, clustering_iterations=1, clustering_random_starts=1)


def _map(runs, vocab=VOCAB, **kwargs):
    return run_term_map(pd.DataFrame({"Lexical_Segments": runs}),
                        lexical_vocabulary=vocab, config={**FAST, **kwargs})


def _links(result):
    items = result["tables"]["terms"].set_index("id")["label"]
    return {frozenset((items[a], items[b])): strength
            for a, b, strength in result["tables"]["links"].itertuples(index=False, name=None)}


class ConceptTests(unittest.TestCase):
    def test_ten_of_eighteen_papers_and_no_synthetic_triangle(self):
        runs = [AI + "\norbit"] * 5 + [AI + "\nradar"] * 5 + ["orbit radar"] * 8
        lexical = _map(runs, term_source="lexical", ngram_range=(1, 2))
        self.assertEqual(_links(lexical)[frozenset(("artificial", "intelligence"))], 10)
        result = _map(runs, min_occurrences=None, max_doc_share=.90)
        self.assertEqual(result["metadata"]["term_source"], "concepts")
        self.assertEqual(_links(result), {frozenset((AI, "orbit")): 5, frozenset((AI, "radar")): 5,
                                          frozenset(("orbit", "radar")): 8})
        review = result["tables"]["concept_review"]
        self.assertEqual(set(review["term"]), {"artificial", "intelligence"})
        self.assertEqual(review["inside_phrase"].tolist(), [10, 10])
        self.assertEqual(review["independent_documents"].tolist(), [0, 0])
        preview = review_concept_map(pd.DataFrame({"Lexical_Segments": runs}), lexical_vocabulary=VOCAB)
        pd.testing.assert_frame_equal(preview, review)
        updated = restyle_term_map(result, {"saturation": .8})
        self.assertIs(updated["concept_index"], result["concept_index"])
        self.assertIn("term_map_concept_review.csv", updated["exports"])
        book = pd.read_excel(io.BytesIO(updated["exports"]["term_map_tables.xlsx"]), sheet_name="Concept Review")
        pd.testing.assert_frame_equal(book, review)
        manifest = json.loads(updated["exports"]["term_map_manifest.json"])
        self.assertEqual(manifest["settings"]["ngram_range"], [1, 3])

    def test_independent_and_repeated_mentions_in_one_paper(self):
        runs = [f"{AI} {AI} intelligence intelligence\norbit", f"{AI} radar", "intelligence radar"]
        for counting, expected in (("binary", 1), ("full", 4)):
            with self.subTest(counting=counting):
                result = _map(runs, counting=counting)
                self.assertEqual(_links(result)[frozenset((AI, "intelligence"))], expected)
                row = result["tables"]["concept_review"].set_index("term").loc["intelligence"]
                self.assertEqual((row.documents, row.inside_phrase, row.outside_phrase, row.independent_documents),
                                 (3, 2, 2, 2))
                self.assertNotIn("artificial", result["tables"]["terms"]["label"].tolist())

    def test_boundaries_and_precedence(self):
        vocab = ["deep", "deep artificial", "deep artificial intelligence", *VOCAB]
        index = ConceptIndex(iter(vocab))
        self.assertEqual(list(index.terms("deep artificial intelligence\nartificial\nintelligence")),
                         ["deep artificial intelligence", "artificial", "intelligence"])
        index = ConceptIndex(vocab, protected=(AI,))
        self.assertEqual(list(index.terms("deep artificial intelligence")), ["deep", AI])
        self.assertEqual(list(index.terms(None)), [])
        index = ConceptIndex(["solar wind", "wind speed", "speed"])
        self.assertEqual(list(index.terms("solar wind speed")), ["solar wind", "speed"])

    def test_only_eligible_mentions_claim_tokens_and_split_is_local(self):
        runs = [f"{AI} orbit", "artificial radar", "intelligence radar", "orbit radar"]
        result = _map(runs, min_occurrences=2)
        self.assertEqual(set(result["tables"]["terms"]["label"]), set(VOCAB) - {AI})
        result = _map(runs, split_phrases=[" Artificial  Intelligence ", AI])
        self.assertEqual(set(result["tables"]["terms"]["label"]), set(VOCAB) - {AI})
        self.assertEqual(result["metadata"]["settings"]["split_phrases"], (AI,))
        self.assertIn(AI, _map(runs)["tables"]["terms"]["label"].tolist())
        result = _map(runs, vocab=VOCAB[:2] + VOCAB[3:])
        self.assertNotIn(AI, result["tables"]["terms"]["label"].tolist())

    def test_display_labels_are_attested_and_reversible(self):
        frame = pd.DataFrame({
            "Lexical_Segments": ["ubiquitous compute\norbit", "ubiquitous compute\nradar", "radar orbit"],
            "Combined_Raw_Text": ["Ubiquitous computing. Orbit.", "Ubiquitous computing. Radar.", "Radar orbit."],
        })
        frame.attrs["concept_endings"] = {"compute": ("computing",)}
        vocab = ["ubiquitous", "compute", "ubiquitous compute", "orbit", "radar"]
        result = run_term_map(frame, lexical_vocabulary=vocab, config=FAST)
        self.assertIn("ubiquitous computing", result["tables"]["terms"]["label"].tolist())
        self.assertEqual(result["concept_index"].normalized("ubiquitous computing"), "ubiquitous compute")
        frame["Combined_Raw_Text"] = "Unrelated computing."
        unchanged = run_term_map(frame, lexical_vocabulary=vocab, config=FAST)
        self.assertIn("ubiquitous compute", unchanged["tables"]["terms"]["label"].tolist())

    def test_presentation_does_not_change_lexical_or_topic_inputs(self):
        source = pd.DataFrame({"Title": ["Calm computing. Orbit.", "Calm computing. Radar.", "Orbit. Radar."]})
        with (patch("nltk.tokenize.word_tokenize", return_value=[]),
              patch("nltk.pos_tag", side_effect=lambda words: [(w, "VB") for w in words]),
              patch("nltk.stem.WordNetLemmatizer.lemmatize",
                    side_effect=lambda word, *args: "compute" if word == "computing" else word)):
            report = thematic_preprocessing(source, "", {}, set(), min_df=1, max_df=1., make_figures=False)
        data = report["data"]
        counts = report["tables"]["combined_ngram_frequency"]
        before = data.copy()
        result = run_term_map(data, lexical_vocabulary=counts.ngram, lexical_settings=report["lexical_settings"],
                              config=FAST)
        pd.testing.assert_frame_equal(data, before)
        self.assertIn("calm compute", data.Processed_Text[0])
        self.assertTrue({"calm", "compute", "calm compute"}.issubset(counts.ngram))
        self.assertEqual(set(result["tables"]["terms"].label), {"calm computing", "orbit", "radar"})

    def test_nested_phrases_and_outside_is_not_always_standalone(self):
        data = pd.DataFrame({"Lexical_Segments": [
            "artificial intelligence\nhuman intelligence", "human intelligence", "artificial intelligence",
        ]})
        table = review_concept_map(data, lexical_vocabulary=[*VOCAB, "human", "human intelligence"],
                                   config=FAST).set_index(["term", "phrase"])
        row = table.loc["intelligence", AI]
        self.assertEqual((row.inside_phrase, row.outside_phrase, row.independent_documents), (2, 2, 0))

    def test_configuration_and_preparation_dependencies(self):
        for config in ({"split_phrases": AI}, {"split_phrases": ["single"]}, {"ngram_range": (2, 3)}):
            with self.assertRaises(ValueError):
                resolve_term_map_config({"term_source": "concepts", **config})
        with self.assertRaisesRegex(ValueError, "source_adjacent"):
            review_concept_map(pd.DataFrame({"Lexical_Segments": [AI]}), lexical_vocabulary=VOCAB,
                               lexical_settings={"ngram_mode": "filtered_tokens"})
        for report in ("radar", "lineages"):
            options = dict(run_topic_models=False, run_advanced_thematic=False, run_topic_institutional=False,
                           run_thematic_preprocessing=False, discovery_reports=[report],
                           discovery_settings={report: {"entity": "concepts"}})
            plan = workflow_plan(resolve_config(options))
            self.assertTrue(plan.thematic)
            self.assertFalse(plan.topics)
            with self.assertRaisesRegex(ValueError, "source_adjacent"):
                resolve_config({**options, "thematic_ngram_mode": "filtered_tokens"})

    def test_map_only_workflow_default_has_review_without_models_or_clouds(self):
        source = pd.DataFrame({"Title": [f"{AI}. Orbit.", f"{AI}. Radar.", "Orbit. Radar."]})
        config = dict(run_corpus=False, run_geographic=False, advanced_analyses=(), run_topic_models=False,
                      run_advanced_thematic=False, run_topic_institutional=False, institutional_networks=(),
                      run_communities=False, run_thematic_preprocessing=False, run_term_map=True,
                      thematic_min_df=1, thematic_max_df=1., thematic_protected_phrases=[AI], term_map_config=FAST)
        with (patch("chronotome_core.runner.run_entity_resolution", return_value={"article_summary": source}),
              patch("chronotome_core.thematic_bibliometrics._wordcloud", side_effect=AssertionError),
              patch("chronotome_core.runner.run_topic_model_evaluation", side_effect=AssertionError)):
            report = run_chronotome(ingestion_result={"processed_data": source, "exports": {}}, config=config)
        self.assertEqual(report["stages"]["11_term_mapping"]["status"], "Complete")
        with zipfile.ZipFile(io.BytesIO(report["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            terms = pd.read_csv(io.BytesIO(archive.read("11_term_mapping/term_map_terms.csv")))
            self.assertEqual(set(terms["label"]), {AI, "orbit", "radar"})
            self.assertIn("11_term_mapping/term_map_concept_review.csv", archive.namelist())
