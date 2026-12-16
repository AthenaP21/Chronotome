"""Topic assignment regressions for papers with little or no usable text."""

import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chronotome_core.runner import run_topic_institutional_analysis
from chronotome_core.thematic_bibliometrics import (
    advanced_thematic_analysis, final_topic_models, thematic_preprocessing, topic_model_evaluation,
)


class TopicAssignmentTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_unchecked_reports_keep_the_same_assignments_without_rendering(self):
        data = pd.DataFrame({
            "Title": ["orchard fruit plum", "fruit orchard apple", "stellar orbit transit", "orbit stellar telescope"],
            "Publication Year": [2018, 2019, 2022, None],
        })
        with patch("chronotome_core.thematic_bibliometrics._wordcloud", return_value=None):
            report = thematic_preprocessing(data, "", {}, set(), min_df=1)
        with patch("chronotome_core.thematic_bibliometrics.CountVectorizer", side_effect=AssertionError):
            pre = thematic_preprocessing(data, "", {}, set(), min_df=1, include_outputs=False)
        pd.testing.assert_frame_equal(pre["data"], report["data"])
        self.assertEqual(pre["tables"], {})
        with patch("chronotome_core.thematic_bibliometrics._topic_coherence", return_value=(0.5, "c_v")):
            expected_k = topic_model_evaluation(report["data"], [2], min_df=1)
            with patch.object(plt, "subplots", side_effect=AssertionError("Unrequested model report")):
                actual_k = topic_model_evaluation(pre["data"], [2], min_df=1, include_outputs=False)
                assignments = final_topic_models(pre["data"], actual_k["best_k"], actual_k["best_nmf_k"],
                                                 min_df=1, include_outputs=False)
        self.assertEqual((actual_k["best_k"], actual_k["best_nmf_k"]),
                         (expected_k["best_k"], expected_k["best_nmf_k"]))
        expected = final_topic_models(report["data"], 2, 2, min_df=1)
        pd.testing.assert_frame_equal(assignments["data"], expected["data"])
        for result in (pre, actual_k, assignments):
            self.assertEqual(result["figures"], {})

    def test_tokenless_and_filtered_papers_stay_unassigned(self):
        papers = pd.DataFrame({
            "Title": ["Orchard", "Harvest", "Telescope", "Stars"],
            "Processed_Text": [
                "common orchard fruit", "common orchard fruit",
                "common galaxy orbit", "common galaxy orbit",
            ],
            "Publication Year": [2020, 2020, 2022, 2022],
        })
        extra = pd.DataFrame({
            "Title": ["Blank", "Tokenless", "Filtered"],
            "Processed_Text": ["", "a b", "common unique"],
            "Publication Year": [2018, 2021, 2021],
        })
        expanded = pd.concat([papers, extra], ignore_index=True)
        result = final_topic_models(expanded, 2, 2, bin_duration=1, min_df=2, max_df=0.9)
        original = final_topic_models(papers, 2, 2, bin_duration=1, min_df=2, max_df=0.9)
        fitted = result["data"]
        self.assertEqual(len(fitted), 7)
        self.assertNotIn("Dominant_Topic", expanded)
        self.assertTrue(fitted.iloc[4:][["Dominant_Topic", "NMF_Dominant_Topic", "Topic_Distribution"]].isna().all().all())
        np.testing.assert_allclose(
            np.vstack(fitted["Topic_Distribution"].iloc[:4]),
            np.vstack(original["data"]["Topic_Distribution"]),
        )
        audit = result["tables"]["topic_document_audit"]
        self.assertEqual(audit.iloc[4:]["Exclusion_Reason"].tolist(), [
            "empty_or_tokenless_text", "empty_or_tokenless_text", "all_terms_filtered",
        ])
        self.assertEqual(int(audit["LDA_Topic_Assigned"].sum()), 4)
        coverage = result["tables"]["topic_evolution_denominators"].set_index("Time_Slice")
        self.assertEqual(coverage["LDA_Assigned_Documents"].to_dict(), {
            "2020-2020": 2, "2021-2021": 0, "2022-2022": 2,
        })
        proportions = result["tables"]["topic_evolution_proportions"].set_index("Time_Slice")
        self.assertTrue(proportions.loc["2021-2021"].isna().all())

    def test_automatic_selection_keeps_two_topic_fallback(self):
        papers = pd.DataFrame({
            "Processed_Text": ["stellar transit orbit", "neural signal classification", None],
        })
        result = topic_model_evaluation(papers, range(3, 11), min_df=1, max_df=1.0)
        self.assertEqual(result["tables"]["topic_model_evaluation"]["k"].tolist(), [2])
        self.assertEqual((result["best_k"], result["best_nmf_k"]), (2, 2))
        final = final_topic_models(papers, result["best_k"], result["best_nmf_k"], min_df=1, max_df=1.0)
        self.assertEqual(final["data"]["Dominant_Topic"].notna().sum(), 2)
        self.assertEqual(final["figures"], {})

    def test_zero_nmf_component_weights_do_not_assign_topic_one(self):
        papers = pd.DataFrame({"Processed_Text": ["fruit orchard", "stellar orbit", "rare topic terms"]})
        weights = np.array([[3, 0], [0, 3], [0, 0]])

        def fit_transform(model, matrix):
            model.components_ = np.ones((2, matrix.shape[1]))
            return weights

        with patch("chronotome_core.thematic_bibliometrics.NMF.fit_transform", fit_transform):
            result = final_topic_models(papers, 2, 2, min_df=1, max_df=1.0)
        self.assertEqual(result["data"]["NMF_Dominant_Topic"].iloc[:2].tolist(), [1, 2])
        self.assertTrue(pd.isna(result["data"]["NMF_Dominant_Topic"].iloc[2]))
        self.assertTrue(result["tables"]["topic_document_audit"]["LDA_Topic_Assigned"].iloc[2])

    def test_advanced_topics_keep_existing_mncs_and_specialization_baselines(self):
        papers = pd.DataFrame({
            "Title": ["Multinational", "Romanian", "Unknown country", "No assignment"],
            "Dominant_Topic": pd.Series([1, 2, 2, pd.NA], dtype="Int64"),
            "Topic_Distribution": [[0.9, 0.1], [0.1, 0.9], [0.2, 0.8], None],
            "Publication Year": [2020] * 4,
            "Cited by": [1, 2, 3, 100],
            "Countries_Extracted": [["Romania", "Germany"], ["Romania"], [], ["Italy"]],
        })
        result = advanced_thematic_analysis(papers, cooccurrence_threshold=0.15, min_country_documents=1)
        self.assertEqual(len(result["data"]), 4)
        self.assertEqual(result["data"]["MNCS_Baseline_Citations"].tolist(), [26.5] * 4)
        stats = result["tables"]["topic_citation_impact_mncs"].set_index("Dominant_Topic")
        self.assertAlmostEqual(stats.loc[2, "Topic_MNCS"], 2.5 / 26.5)
        self.assertEqual(stats["Number_of_Documents"].sum(), 3)
        cooccurrence = result["tables"]["topic_cooccurrence_matrix"].set_index("Topic")
        self.assertEqual(cooccurrence.loc["T1", "T2"], 1)
        activity = result["tables"]["topic_country_activity_index"].set_index("Country")
        self.assertAlmostEqual(activity.loc["Romania", "Topic 1"], 0.75)
        self.assertAlmostEqual(activity.loc["Romania", "Topic 2"], 1.5)
        self.assertAlmostEqual(activity.loc["Germany", "Topic 1"], 1.5)
        self.assertNotIn("Italy", activity.index)

    def test_topic_network_accepts_csv_inferred_float_topics(self):
        papers = pd.DataFrame({
            "Title": ["Topic one", "No assignment", "Topic two"],
            "Dominant_Topic": [1.0, np.nan, 2.0],
        })
        with (
            patch("chronotome_core.runner.institutional_analysis", return_value={"metadata": {}}) as analysis,
            patch("chronotome_core.runner._institutional_exports"),
        ):
            run_topic_institutional_analysis(papers, 1, include_archive=False, include_dataset=False)
        self.assertEqual(analysis.call_args.args[0]["Title"].tolist(), ["Topic one"])
