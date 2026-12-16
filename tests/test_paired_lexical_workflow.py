import io
import json
import unittest
import zipfile
from unittest.mock import patch

import pandas as pd

from chronotome_core.runner import run_chronotome, run_thematic_preprocessing
from chronotome_core.term_context import context_pattern, find_term_context, original_excerpts


class PairedLexicalWorkflowTests(unittest.TestCase):
    def test_sensitivity_recounts_terms_below_df_cutoff_on_the_same_papers(self):
        source = pd.DataFrame({"Title": ["Red orbit radar.", "Red orbit radar.", "Orbit radar.", None]})
        with patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None):
            report = run_thematic_preprocessing(source, '"red orbit"', {}, set(), min_df=2, max_df=1.,
                                                compare_query=True, include_archive=False)
        orbit = report["tables"]["query_sensitivity_terms"].set_index("ngram").loc["orbit"]
        self.assertEqual((orbit.df_before, orbit.df_after, orbit.prevalence_change_pp), (3, 1, -50.0))
        self.assertTrue(orbit.eligible_before)
        self.assertFalse(orbit.eligible_after)
        links = report["tables"]["query_sensitivity_links"].set_index(["term_1", "term_2"])
        self.assertEqual(links.loc[("orbit", "radar")].tolist(), [3, 1, -2])
        self.assertTrue(all(i < j for i, j in links.index))
        config = json.loads(report["exports"]["Results/lexical_settings.json"])
        self.assertEqual((config["query_mode"], config["document_denominator"]), ("exact_phrase", 4))
        self.assertNotIn("Processed_Text", source.columns)

    def test_empty_paired_vocabularies_are_reported_without_a_topic_fit(self):
        report = run_thematic_preprocessing(pd.DataFrame({"Title": ["The", None]}), '"orbit"', {}, set(),
                                            min_df=1, max_df=1., compare_query=True, include_archive=False)
        self.assertTrue(report["tables"]["query_sensitivity_terms"].empty)
        self.assertTrue(report["tables"]["query_sensitivity_links"].empty)
        self.assertEqual(report["tables"]["query_sensitivity_summary"].papers.iloc[0], 2)
        self.assertIn("Results/query_sensitivity_links.csv", report["exports"])

    def test_original_evidence_under_an_alias_and_whole_keyword_restriction(self):
        paper = pd.DataFrame({"Abstract": ["A CNN classifier.", "A neural network."],
                              "Author Keywords": ["noise;CNN", "neural network;theory"],
                              "Keywords Plus": ["CNN model", "CNN"]})
        canonical = "convolutional neural network"
        aliases = {canonical: ["cnn"]}
        self.assertEqual(context_pattern(canonical + " classifier", phrase_aliases=aliases)
                         .search(paper.Abstract[0]).group(), "CNN classifier")
        pattern = context_pattern(canonical, phrase_aliases=aliases)
        matches = find_term_context(paper, pattern, source_fields=["Author Keywords"], exact_keyword=True)
        self.assertEqual(list(matches.sentences), [0])
        self.assertFalse(matches.keywords_only)
        self.assertEqual(original_excerpts(paper.iloc[1], pattern, keywords_only=True, exact_keyword=True,
                                           source_fields=("Keywords Plus",)), {"Keywords Plus": "CNN"})
        self.assertFalse(find_term_context(paper, context_pattern("network"), source_fields=["Author Keywords"],
                                           exact_keyword=True).keywords_only)

    def map_only_options(self, source):
        return dict(run_corpus=False, run_geographic=False, advanced_analyses=(), run_topic_models=False,
                       run_advanced_thematic=False, run_topic_institutional=False, institutional_networks=(),
                       run_communities=False, run_thematic_preprocessing=False, run_term_map=True,
                       term_map_config={"term_source": source, "min_occurrences": 1,
                                        "max_doc_share": 1., "make_figure": False, "layout_max_iterations": 5,
                                        "clustering_iterations": 1, "clustering_random_starts": 1})

    def test_keyword_only_batch_does_not_run_text_cleaning_or_topic_models(self):
        source = pd.DataFrame({"Author Keywords": ["orbit;solar wind", "solar wind;aurora", "orbit;aurora"]})
        options = self.map_only_options("author_keywords")
        with (patch("chronotome_core.runner.run_entity_resolution", return_value={"article_summary": source}),
              patch("chronotome_core.runner.run_thematic_preprocessing", side_effect=AssertionError),
              patch("chronotome_core.runner.run_topic_model_evaluation", side_effect=AssertionError)):
            report = run_chronotome(ingestion_result={"processed_data": source, "exports": {}}, config=options)
        self.assertEqual(report["stages"]["11_term_mapping"]["status"], "Complete")
        self.assertNotIn("06_thematic_preprocessing", report["stages"])
        with zipfile.ZipFile(io.BytesIO(report["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            terms = pd.read_csv(io.BytesIO(archive.read("11_term_mapping/term_map_terms.csv")))
            self.assertEqual(set(terms["label"]), {"solar wind", "orbit", "aurora"})

    def test_lexical_map_only_batch_preserves_boundaries_and_exports_its_rules(self):
        source = pd.DataFrame({"Title": ["Orbit for solar wind", "Solar wind radar", "Orbit radar", None]})
        options = self.map_only_options("lexical")
        options.update(thematic_min_df=1, thematic_max_df=1., thematic_search_string='"solar wind"')
        options["term_map_config"]["ngram_range"] = (1, 2)
        with (patch("chronotome_core.runner.run_entity_resolution", return_value={"article_summary": source}),
              patch("chronotome_core.thematic_bibliometrics._wordcloud", side_effect=AssertionError),
              patch("chronotome_core.runner.run_topic_model_evaluation", side_effect=AssertionError)):
            report = run_chronotome(ingestion_result={"processed_data": source, "exports": {}}, config=options)
        self.assertEqual(report["stages"]["11_term_mapping"]["status"], "Complete")
        with zipfile.ZipFile(io.BytesIO(report["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            terms = pd.read_csv(io.BytesIO(archive.read("11_term_mapping/term_map_terms.csv")))
            self.assertEqual(set(terms["label"]), {"orbit", "radar", "orbit radar"})
            settings = json.loads(archive.read("00_Workflow_Summary/lexical_settings.json"))
            self.assertEqual(settings["retrieval_query"], '"solar wind"')
            self.assertEqual(settings["document_denominator"], 4)
            self.assertEqual(settings, json.loads(archive.read("11_term_mapping/term_map_manifest.json"))["lexical_settings"])
            self.assertFalse(any("/Plots/" in name for name in archive.namelist()))

    def test_single_field_batch_maps_titles_without_cleaning_or_touching_abstracts(self):
        source = pd.DataFrame({"Title": ["Orbit radar", "Radar aurora", "Aurora orbit"],
                               "Abstract": ["contaminant"] * 3})
        options = self.map_only_options("raw_text")
        options["term_map_text_field"] = "Title"
        with (patch("chronotome_core.runner.run_entity_resolution", return_value={"article_summary": source}),
              patch("chronotome_core.runner.run_thematic_preprocessing", side_effect=AssertionError)):
            report = run_chronotome(ingestion_result={"processed_data": source, "exports": {}}, config=options)
        with zipfile.ZipFile(io.BytesIO(report["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            terms = pd.read_csv(io.BytesIO(archive.read("11_term_mapping/term_map_terms.csv")))
            self.assertEqual(set(terms["label"]), {"orbit", "radar", "aurora"})
            self.assertEqual(json.loads(archive.read("11_term_mapping/term_map_manifest.json"))["source_fields"], ["Title"])
