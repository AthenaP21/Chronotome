"""Verify that clicked thematic matrix cells account for exactly their papers."""

import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chronotome_core.thematic_bibliometrics import advanced_thematic_analysis, final_topic_models
from chronotome_core.topic_evidence import (
    agreement_counts, agreement_papers, nmf_relative_weights, topic_labels,
    topic_pair_counts, topic_pair_papers,
)


class TopicEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "Title": ["Pair LDA", "Exactly at threshold", "Both pairs", "NMF only", "No text"],
            "Dominant_Topic": [1, 1, 2, pd.NA, pd.NA],
            "NMF_Dominant_Topic": [2, pd.NA, 1, 2, pd.NA],
            "Topic_Distribution": [[.6, .4], [.75, .25], "[0.3, 0.7]", None, None],
            "NMF_Relative_Weights": [[0, 1], None, [.55, .45], [.4, .6], None],
            "Cited by": [3, 2, 1, 0, 0],
            "Publication Year": [2022] * 5,
        }, index=[11, 55, 55, 77, 42])

    def tearDown(self):
        plt.close("all")

    def test_agreement_partitions_all_papers_including_unassigned(self):
        counts = agreement_counts(self.data, 2, 3)
        self.assertEqual(list(counts.index), [1, 2, 0])
        self.assertEqual(list(counts.columns), [1, 2, 3, 0])
        self.assertEqual(counts.to_numpy().sum(), len(self.data))
        recovered = []
        for lda in counts.index:
            for nmf in counts.columns:
                evidence = agreement_papers(self.data, lda, nmf)
                self.assertEqual(len(evidence), counts.loc[lda, nmf])
                recovered.extend(evidence["Paper"])
        self.assertEqual(sorted(recovered), [1, 2, 3, 4, 5])
        self.assertEqual(agreement_papers(self.data, 1, 2)["Title"].tolist(), ["Pair LDA"])
        self.assertEqual(agreement_papers(self.data, 0, 2)["Title"].tolist(), ["NMF only"])

    def test_model_specific_threshold_and_weights_match_selected_cell(self):
        for model, papers, weights in [
            ("LDA", [1, 3], [[.6, .4], [.3, .7]]),
            ("NMF", [3, 4], [[.55, .45], [.4, .6]]),
        ]:
            matrix = topic_pair_counts(self.data, model, .25)
            self.assertEqual(matrix.to_numpy().tolist(), [[0, 2], [2, 0]])
            details = topic_pair_papers(self.data, model, .25, 1, 2)
            self.assertEqual(len(details), matrix.loc[1, 2])
            self.assertEqual(details["Paper"].tolist(), papers)
            self.assertEqual(details[[f"{model} 1 weight", f"{model} 2 weight"]].values.tolist(), weights)
            self.assertEqual(topic_pair_papers(self.data, model, .25, 2, 1)["Paper"].tolist(), papers)
            self.assertTrue(topic_pair_papers(self.data, model, .75, 1, 2).empty)

    def test_relative_nmf_weights_use_reconstructed_mass_and_are_scale_invariant(self):
        w = np.array([[.9, .8], [0, 1], [0, 0]])
        h = np.array([[1., 1], [4, 2]])
        scale = np.array([3, 1 / 7])
        expected = [[1.8 / 6.6, 4.8 / 6.6], [0, 1], [np.nan, np.nan]]
        np.testing.assert_allclose(nmf_relative_weights(w, h), expected)
        np.testing.assert_allclose(nmf_relative_weights(w * scale, h / scale[:, None]), expected)

    def test_final_fit_stores_relative_weights_without_changing_dominant_nmf_assignment(self):
        papers = pd.DataFrame({"Processed_Text": ["rock radio", "apple pear", "star galaxy", ""]})

        def fake_fit(model, matrix):
            model.components_ = np.repeat([[1.], [2.]], repeats=matrix.shape[1], axis=1)
            return np.array([[1., .9], [0., 2.], [0., 0.]])

        with patch("chronotome_core.thematic_bibliometrics.NMF.fit_transform", fake_fit):
            fitted = final_topic_models(papers, 2, 2, min_df=1, max_df=1.0)
        data, tables = fitted["data"], fitted["tables"]
        self.assertEqual(data["NMF_Dominant_Topic"].iloc[:2].tolist(), [1, 2])
        self.assertTrue(data["NMF_Dominant_Topic"].iloc[2:].isna().all())
        self.assertTrue(data["NMF_Relative_Weights"].iloc[2:].isna().all())
        np.testing.assert_allclose(data["NMF_Relative_Weights"].iloc[0], [1 / 2.8, 1.8 / 2.8])
        labels = topic_labels(tables["nmf_topic_descriptions"], "NMF")
        self.assertTrue({labels[1], labels[2], labels[0]} <= set(tables["topic_model_agreement"]))
        self.assertEqual(tables["topic_model_agreement"].iloc[:, 1:].values.sum(), 4)

    def test_advanced_nmf_selection_changes_only_cooccurrence(self):
        lda = advanced_thematic_analysis(self.data, .35)
        nmf = advanced_thematic_analysis(self.data, .35, cooccurrence_model="NMF")
        self.assertEqual(lda["tables"]["topic_cooccurrence_matrix"].loc[0, "T2"], 1)
        self.assertEqual(nmf["tables"]["topic_cooccurrence_matrix"].loc[0, "T2"], 2)
        self.assertEqual(nmf["tables"]["topic_cooccurrence_settings"].loc[0, "Eligible papers"], 3)
        audit = nmf["tables"]["topic_analysis_document_audit"].iloc[3]
        self.assertFalse(audit["Included_In_LDA_Indicators"])
        self.assertTrue(audit["Eligible_For_NMF_Cooccurrence"])
        pd.testing.assert_frame_equal(
            lda["tables"]["topic_citation_impact_mncs"], nmf["tables"]["topic_citation_impact_mncs"],
        )
        self.assertIn("NMF share", nmf["figures"]["topic_cooccurrence_heatmap"].axes[0].get_title())
        missing = self.data.assign(NMF_Relative_Weights=None)
        result = advanced_thematic_analysis(missing, .35, cooccurrence_model="NMF")
        self.assertNotIn("topic_cooccurrence_heatmap", result["figures"])
        self.assertTrue(any("No papers have usable NMF" in message for message in result["warnings"]))

    def test_counts_are_wide_enough_and_invalid_pairs_are_rejected(self):
        many = pd.concat([self.data.iloc[[0]]] * 300)
        self.assertEqual(topic_pair_counts(many, "LDA", .2).loc[1, 2], 300)
        with self.assertRaisesRegex(ValueError, "different topics"):
            topic_pair_papers(many, "LDA", .1, 1, 1)
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            topic_pair_counts(many, "LDA", np.nan)


if __name__ == "__main__":
    unittest.main()
