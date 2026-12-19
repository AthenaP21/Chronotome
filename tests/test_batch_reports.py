"""Verify the ZIP and execution plan from a mixed database import."""

from io import BytesIO
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from chronotome_core import resolve_config, run_chronotome, run_ingestion
from chronotome_core.batch_discovery import DISCOVERY_REPORTS
from chronotome_core.workflow_plan import workflow_plan


PREP = {
    "run_corpus": False, "run_geographic": False, "advanced_analyses": (),
    "run_thematic_preprocessing": False, "run_topic_models": False,
    "run_advanced_thematic": False, "run_topic_institutional": False,
    "run_term_map": False, "institutional_networks": (), "run_communities": False,
    "regional_networks": (),
}


class BatchReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        one = BytesIO(
            b"Title,Year,EID,Cited by,DOI,Author Keywords,Affiliations\n"
            b'Planet orbit transit,2018,2-s2.0-123,4,10.1000/a,transit,"Sorbonne University, Paris, France"\n'
            b'Planet orbit survey,2019,2-s2.0-124,3,10.1000/b,orbit,"Sorbonne University, Paris, France"\n'
            b'Planet orbit period,2020,2-s2.0-125,1,10.1000/c,orbit,"University of Oxford, UK"\n'
            b'Planet orbit signals,2021,2-s2.0-126,0,10.1000/d,signals,"University of Oxford, UK"\n'
        )
        two = BytesIO(
            b"Article Title\tPublication Year\tUT\tTimes Cited, WoS Core\tDOI\tAddresses\tWoS Categories\tAuthors\n"
            b"Planet orbit transit\t2018\tWOS:110\t1\t10.1000/a\tUniversity of Cambridge, UK\tAstronomy\tDoe J.\n"
            b"Planet transit measurements\t2020\tWOS:111\t1\t10.1000/e\tUniversity of Lyon, France\tPhysics\tSmith A.\n"
        )
        one.name, two.name = "observations.csv", "survey.txt"
        cls.ingestion = run_ingestion(scopus_files=[one], wos_files=[two], include_archive=False)

    def workflow(self, **choices):
        result = run_chronotome(config={**PREP, **choices}, ingestion_result=self.ingestion)
        archive = self.enterContext(ZipFile(BytesIO(result["exports"]["chronotome_complete_background_workflow.zip"])))
        self.assertEqual(len(set(archive.namelist())), result["metadata"]["packaged_files"])
        self.assertFalse(any(path.endswith(".zip") for path in archive.namelist()))
        saved = json.loads(archive.read("00_Workflow_Summary/selected_outputs.json"))
        replay = resolve_config(saved)
        self.assertEqual({key: replay[key] for key in saved}, {key: result["config"][key] for key in saved})
        return result, archive

    def test_all_five_reports_on_the_same_retained_corpus_without_models(self):
        with patch("chronotome_core.runner.run_topic_model_evaluation", side_effect=AssertionError):
            result, archive = self.workflow(
                discovery_reports=tuple(DISCOVERY_REPORTS),
                discovery_settings={"lineages": {"periods": [[2018, 2019], [2020, 2021]]}},
            )
        self.assertEqual(result["metadata"]["documents"], 5)
        for key in DISCOVERY_REPORTS:
            folder = f"50_discovery/{key}"
            self.assertEqual(result["stages"][folder]["status"], "Complete", result["manifest"].to_dict("records"))
            self.assertIn(f"{folder}/Results/{key}.xlsx", archive.namelist())
            settings = json.loads(archive.read(f"{folder}/Results/settings.json"))
            self.assertEqual(settings["n_documents"], 5)
            if key == "database_sensitivity":
                self.assertFalse(settings["membership_only"])
        self.assertIn("50_discovery/lineages/Plots/thematic_evolution.svg", archive.namelist())
        self.assertIn("50_discovery/diversity/Plots/category_shares.pdf", archive.namelist())
        self.assertIn("source_metadata", self.ingestion["linked_tables"])
        self.assertNotIn("06_thematic_preprocessing", result["stages"])

    def test_country_profile_only_preserves_affiliation_evidence_and_skips_missing_country(self):
        with (
            patch("chronotome_core.runner.advanced_country_analysis", side_effect=AssertionError),
            patch("chronotome_core.runner.figure_png", return_value=b"PNG"),
        ):
            result, archive = self.workflow(country_case_studies=["France", "Japan"])
        self.assertFalse(any(path.startswith("04_geographic_analysis/") for path in archive.namelist()))
        folder = "04_cases/001/Results/"
        papers = pd.read_csv(BytesIO(archive.read(folder + "France_country_publications.csv")))
        workbook = BytesIO(archive.read(folder + "France_Country_Case_Study.xlsx"))
        pd.testing.assert_frame_equal(papers, pd.read_excel(workbook, sheet_name="country_publications"))
        self.assertEqual(len(papers), 3)
        self.assertEqual(papers.set_index("Title").at["Planet transit measurements", "Authors"], "Smith A.")
        self.assertFalse(any("Japan_" in path for path in archive.namelist()))
        rows = result["manifest"].set_index("Stage")
        self.assertEqual(rows.at["Country case study: France", "Documents"], 3)
        self.assertEqual(rows.at["Country case study: Japan", "Status"], "Skipped")
        self.assertNotIn("exploded affiliation table was unavailable", str(result["warnings"]))

    def test_automatic_case_and_unavailable_report_leave_other_results_intact(self):
        with patch("chronotome_core.runner.figure_png", return_value=b"PNG"):
            result, archive = self.workflow(country_case_studies=["Top country"], discovery_reports=["radar"],
                                            discovery_settings={"radar": {"min_documents": 1000}})
        self.assertIn("Country case study: France", result["manifest"]["Stage"].tolist())
        self.assertEqual(result["stages"]["50_discovery/radar"]["status"], "Skipped")
        self.assertTrue(any(path.endswith("France_Deep_Dive_Analysis.svg") for path in archive.namelist()))

    def test_topic_reports_share_one_fit_and_keep_model_reports_optional(self):
        from chronotome_core.runner import run_final_topic_models

        prepared = self.ingestion["processed_data"].assign(Processed_Text=[
            "orbit sky planet", "planet star orbit", "planet star survey", "moon sky survey", "moon sky transit",
        ])
        with (
            patch("chronotome_core.runner.run_thematic_preprocessing", return_value={"data": prepared}),
            patch("chronotome_core.runner.run_topic_model_evaluation",
                  return_value={"best_k": 2, "best_nmf_k": 2}) as evaluate,
            patch("chronotome_core.runner.run_final_topic_models", wraps=run_final_topic_models) as fit,
            patch("chronotome_core.runner.figure_png", return_value=b"PNG"),
            patch("chronotome_core.batch_agreement.figure_png", return_value=b"PNG"),
        ):
            result, archive = self.workflow(
                run_topic_agreement=True, run_advanced_thematic=True, topic_model_min_df=1,
                topic_cooccurrence_model="NMF", topic_cooccurrence_threshold=.2,
                discovery_reports=["radar"], discovery_settings={"radar": {"entity": "nmf", "min_documents": 1}},
            )
        evaluate.assert_called_once()
        fit.assert_called_once()
        self.assertFalse(fit.call_args.kwargs["include_outputs"])
        self.assertIn("08_topic_agreement/Results/topic_agreement.xlsx", archive.namelist())
        self.assertFalse(any(path.startswith("08_final_topic_models/") for path in archive.namelist()))
        self.assertEqual(result["stages"]["09_advanced_thematic"]["status"], "Complete", result["warnings"])
        self.assertEqual(json.loads(archive.read("50_discovery/radar/Results/settings.json"))["entity"], "nmf")
        table = pd.read_csv(BytesIO(archive.read("08_topic_agreement/Results/topic_agreement_papers.csv")))
        self.assertEqual(len(table), len(prepared))

    def test_independent_controls_and_invalid_settings(self):
        self.assertFalse(workflow_plan(resolve_config({**PREP, "discovery_reports": ["lineages"]})).topics)
        self.assertTrue(workflow_plan(resolve_config({
            **PREP, "discovery_reports": ["radar"], "discovery_settings": {"radar": {"entity": "lda"}},
        })).topics)
        for choice in (
            {"run_time_machine": True}, {"backbone_alpha": False}, {"backbone_top_n": 0},
            {"run_topic_agreement": 1}, {"time_machine_periods": [(2010, 2015), (2014, 2019)]},
            {"country_case_studies": ("Top country", "France")}, {"country_case_studies": "France"},
            {"country_case_studies": ["Not a country"]}, {"discovery_reports": ["unknown"]},
            {"topic_cooccurrence_model": "all"}, {"topic_cooccurrence_threshold": float("nan")},
        ):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                resolve_config({**PREP, **choice})
