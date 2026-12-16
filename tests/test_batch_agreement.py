"""Batch agreement reuses one fit and accounts for every retained paper."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from chronotome_core.batch_agreement import run_topic_agreement
from chronotome_core.export import raster_export_policy, release_figures
from chronotome_core.runner import run_chronotome
from chronotome_core.thematic_bibliometrics import final_topic_models


class BatchAgreementTests(TestCase):
    def setUp(self):
        self.papers = pd.DataFrame({
            "Chronotome_ID": [f"CT{i}" for i in range(7)],
            "Publication Year": [2020, 2021, 2021, 2021, 2022, 2022, 2023],
            "Title": ["Tree", "Sky", "Plum", "Planet", "Orange", "Moon", "=No text"],
            "Processed_Text": [
                "apple tree orchard", "moon sky orbit", "plum tree orchard",
                "planet sky orbit", "orange fruit orchard", "planet moon orbit", "",
            ],
        }, index=[3, 10, 4, 8, 3, 22, 23])

    def test_select_agreement_without_generating_model_outputs(self):
        with patch("chronotome_core.thematic_bibliometrics.plt.subplots",
                   side_effect=AssertionError("Unrequested topic report")):
            assignments = final_topic_models(self.papers, 2, 3, min_df=1, include_outputs=False)
            compact = final_topic_models(self.papers, 2, 3, min_df=1, include_outputs=False, include_agreement=True)
        self.assertEqual(assignments["tables"], {})
        self.assertEqual(compact["figures"], {})
        self.assertEqual(set(compact["tables"]), {
            "topic_model_agreement", "lda_topic_descriptions", "nmf_topic_descriptions",
        })
        full = final_topic_models(self.papers, 2, 3, min_df=1)
        self.addCleanup(release_figures, full["figures"].values())
        pd.testing.assert_frame_equal(assignments["data"], full["data"])
        pd.testing.assert_frame_equal(compact["data"], full["data"])
        for name, table in compact["tables"].items():
            pd.testing.assert_frame_equal(table, full["tables"][name])

    def test_exported_matrix_matches_every_assignment_and_does_not_refit(self):
        model = final_topic_models(self.papers, 2, 3, min_df=1, include_outputs=False, include_agreement=True)
        with (
            patch("chronotome_core.thematic_bibliometrics.LatentDirichletAllocation.fit_transform",
                  side_effect=AssertionError("Refit LDA")),
            patch("chronotome_core.thematic_bibliometrics.NMF.fit_transform", side_effect=AssertionError("Refit NMF")),
            raster_export_policy(max_dpi=150),
        ):
            report = run_topic_agreement(model)
        files = report["exports"]
        self.assertFalse(any(path.endswith(".zip") for path in files))
        self.assertTrue(files["Plots/topic_model_agreement.pdf"].startswith(b"%PDF"))
        self.assertTrue(files["Plots/topic_model_agreement.png"].startswith(b"\x89PNG"))
        self.assertIn(b"<svg", files["Plots/topic_model_agreement.svg"])
        self.assertIn("Results/topic_model_agreement.csv", files)
        self.assertIn("Results/topic_agreement_papers.csv", files)
        sheets = pd.read_excel(BytesIO(files["Results/topic_agreement.xlsx"]), sheet_name=None)
        matrix = sheets["topic_model_agreement"].set_index("LDA")
        papers = sheets["topic_agreement_papers"]
        self.assertEqual(papers["Paper"].tolist(), list(range(1, 8)))
        self.assertEqual(papers["Chronotome_ID"].tolist(), self.papers["Chronotome_ID"].tolist())
        self.assertEqual(papers.iloc[-1]["Title"], "=No text")
        self.assertEqual(papers.iloc[-1]["NMF"], "NMF · Unassigned")
        self.assertEqual(papers.iloc[-1]["LDA"], "LDA · Unassigned")
        self.assertNotIn("Processed_Text", papers)
        self.assertNotIn("Topic_Distribution", papers)
        self.assertEqual(matrix.to_numpy().sum(), len(self.papers))
        for lda in matrix.index:
            for nmf in matrix.columns:
                self.assertEqual(matrix.loc[lda, nmf], ((papers["LDA"] == lda) & (papers["NMF"] == nmf)).sum())

    def test_agreement_only_workflow_exports_no_model_or_preprocessing_reports(self):
        config = {
            "run_corpus": False, "run_geographic": False, "advanced_analyses": (),
            "run_thematic_preprocessing": False, "run_topic_models": False,
            "run_advanced_thematic": False, "run_topic_institutional": False,
            "institutional_networks": (), "run_communities": False,
            "run_topic_agreement": True, "topic_model_min_df": 1,
        }
        with (
            patch("chronotome_core.runner.run_entity_resolution", return_value={"article_summary": self.papers}),
            patch("chronotome_core.runner.run_thematic_preprocessing", return_value={"data": self.papers}),
            patch("chronotome_core.runner.run_topic_model_evaluation", return_value={"best_k": 2, "best_nmf_k": 3}),
            patch("chronotome_core.runner.final_topic_models", wraps=final_topic_models) as fit,
            patch("chronotome_core.batch_agreement.figure_png", return_value=b"PNG"),
        ):
            result = run_chronotome(config=config, ingestion_result={"processed_data": self.papers})
        fit.assert_called_once()
        self.assertTrue(fit.call_args.kwargs["include_agreement"])
        self.assertFalse(fit.call_args.kwargs["include_outputs"])
        with ZipFile(BytesIO(result["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            names = archive.namelist()
            self.assertIn("08_topic_agreement/Results/topic_agreement.xlsx", names)
            self.assertIn("08_topic_agreement/Plots/topic_model_agreement.svg", names)
            self.assertFalse(any(name.startswith(("06_thematic_", "07_topic_", "08_final_")) for name in names))

    def test_no_model_is_a_skippable_report(self):
        with self.assertRaisesRegex(ValueError, "final LDA and NMF"):
            run_topic_agreement(None)
