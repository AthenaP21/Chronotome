"""Batch output selection: verify execution and archive contents, not just widget values."""

import io
import json
import unittest
import zipfile
from contextlib import ExitStack
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core import resolve_config, run_advanced_analyses, run_chronotome
from chronotome_core.regions import REGION_PRESETS
from chronotome_core.workflow_plan import WORKFLOW_DEFAULTS


PREPARATION_ONLY = {
    "run_corpus": False, "run_geographic": False, "advanced_analyses": (),
    "run_thematic_preprocessing": False, "run_topic_models": False,
    "run_advanced_thematic": False, "run_topic_institutional": False,
    "run_term_map": False, "institutional_networks": (), "run_communities": False,
    "regional_networks": (),
}


class WorkflowSelectionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.articles = pd.DataFrame({
            "Title": ["Orbital periods", "Variable stars"], "Article_Index": [14, 7],
            "Cited by": [2, 6], "Publication Year": [2024, 2024],
            "Country_Count": [2, 1],
            "Countries_Extracted_List": [["France", "United States"], ["France"]],
        })
        self.affiliations = pd.DataFrame({
            "Article_Index": [14, 7], "Country_Standardized": ["France", "France"],
            "Institution_Extracted": ["Paris Observatory", "Paris Observatory"],
        })
        self.ingestion = {"processed_data": self.articles, "exports": {"ingestion.csv": b"source"}}
        stack.enter_context(patch("chronotome_core.runner.run_entity_resolution", side_effect=lambda *a, **k: {
            "article_summary": self.articles, "affiliations": self.affiliations,
            "exports": {"affiliations.csv": b"resolved"},
        }))
        self.stages = {}
        for name in (
            "corpus_bibliometrics", "geographic_bibliometrics", "advanced_analyses",
            "thematic_preprocessing", "topic_model_evaluation", "final_topic_models",
            "advanced_thematic_analysis", "topic_institutional_analysis", "term_map",
            "institutional_analysis", "institutional_community_visualization", "regional_analysis",
        ):
            module = "term_mapping" if name == "term_map" else "runner"
            self.stages[name] = stack.enter_context(patch(
                f"chronotome_core.{module}.run_{name}",
                side_effect=AssertionError(f"Unrequested stage ran: {name}"),
            ))

    def allow(self, name, fn):
        self.stages[name].side_effect = fn

    def batch(self, **choices):
        result = run_chronotome(ingestion_result=self.ingestion, config={**PREPARATION_ONLY, **choices})
        with zipfile.ZipFile(io.BytesIO(result["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            names = archive.namelist()
            saved = json.loads(archive.read("00_Workflow_Summary/selected_outputs.json"))
        self.assertEqual(set(saved), set(WORKFLOW_DEFAULTS))
        replay = resolve_config(saved)
        self.assertEqual({key: replay[key] for key in saved}, {key: result["config"][key] for key in saved})
        self.assertEqual(len(names), len(set(names)), "Each selected output needs its own archive path")
        self.assertEqual(len(names), result["metadata"]["packaged_files"])
        return result, names

    def test_preparation_only_has_no_optional_calls_or_stage_files(self):
        result, names = self.batch()
        self.assertEqual({name.split("/")[0] for name in names}, {
            "00_Workflow_Summary", "01_ingestion", "02_entity_resolution",
        })
        self.assertIn("01_ingestion/ingestion.csv", names)
        self.assertIn("02_entity_resolution/affiliations.csv", names)
        self.assertIn("00_Workflow_Summary/full_workflow_manifest.xlsx", names)
        pd.testing.assert_frame_equal(result["processed_data"], self.articles)
        self.assertEqual(self.ingestion["exports"], {"ingestion.csv": b"source"})

    def test_select_individual_citation_report_without_geography_or_other_rankings(self):
        self.allow("advanced_analyses", run_advanced_analyses)
        _, names = self.batch(advanced_analyses=("articles",))
        files = [name.split("/")[-1] for name in names if name.startswith("05_advanced_evaluative/")]
        self.assertCountEqual(files, [
            "all_articles_ranked_by_citations.csv", "top_10_most_cited_articles.csv",
            "advanced_bibliometric_tables.xlsx",
        ])

    def test_only_selected_global_network_no_communities(self):
        self.allow("institutional_analysis", lambda *a, **k: {"exports": {"network.graphml": b"map"}})
        _, names = self.batch(institutional_networks=("Global_MCP",))
        network = self.stages["institutional_analysis"]
        network.assert_called_once()
        self.assertEqual(network.call_args.kwargs["analysis_name"], "Global_MCP")
        maps = [name for name in names if name.endswith(".graphml")]
        self.assertEqual(len(maps), 1)
        self.assertIn("Global_MCP", maps[0])

    def test_exact_regions_and_scopes_use_full_article_counts(self):
        def regional(affiliations, countries, *, region_label, publication_type, article_country_counts, **kwargs):
            pd.testing.assert_frame_equal(affiliations, self.affiliations)
            self.assertEqual(set(countries), set(REGION_PRESETS[region_label].countries))
            self.assertEqual(article_country_counts.to_dict(), {14: 2, 7: 1})
            self.assertFalse(kwargs["include_archive"])
            return {"exports": {"Results/regional_network.graphml": b"map"}}

        self.allow("regional_analysis", regional)
        _, names = self.batch(regional_networks=(("EU-27", "MCP"), ("OECD", "All")))
        calls = self.stages["regional_analysis"].call_args_list
        self.assertCountEqual(
            [(call.kwargs["region_label"], call.kwargs["publication_type"]) for call in calls],
            [("EU-27", "MCP"), ("OECD", "All")],
        )
        self.assertEqual(len([name for name in names if name.endswith("/regional_network.graphml")]), 2)

    def test_term_map_does_not_fit_topics_or_generate_institutional_maps(self):
        clean = self.articles.assign(Processed_Text=["orbit period", "variable star"])
        self.allow("thematic_preprocessing", lambda *a, **k: {"data": clean, "exports": {}})
        self.allow("term_map", lambda data, **k: {"exports": {"map.svg": b"map"}})
        _, names = self.batch(run_term_map=True)
        self.stages["thematic_preprocessing"].assert_called_once()
        self.assertFalse(self.stages["thematic_preprocessing"].call_args.kwargs["include_outputs"])
        self.stages["term_map"].assert_called_once()
        pd.testing.assert_frame_equal(self.stages["term_map"].call_args.args[0], clean)
        self.assertTrue(any(name.endswith("/map.svg") for name in names))

    def test_advanced_topics_keep_automatic_topic_selection(self):
        clean = self.articles.assign(Processed_Text=["orbit period", "variable star"])
        topics = clean.assign(Dominant_Topic=[1, 2])
        self.allow("thematic_preprocessing", lambda *a, **k: {"data": clean, "exports": {}})
        self.allow("topic_model_evaluation", lambda *a, **k: {"best_k": 4, "best_nmf_k": 5, "exports": {}})
        self.allow("final_topic_models", lambda *a, **k: {"data": topics, "exports": {}})
        self.allow("advanced_thematic_analysis", lambda *a, **k: {"exports": {"topics.xlsx": b"topics"}})
        result, names = self.batch(run_advanced_thematic=True)
        self.stages["topic_model_evaluation"].assert_called_once()
        for stage in ("thematic_preprocessing", "topic_model_evaluation", "final_topic_models"):
            self.assertFalse(self.stages[stage].call_args.kwargs["include_outputs"])
        self.assertEqual(self.stages["final_topic_models"].call_args.args[1:3], (4, 5))
        pd.testing.assert_frame_equal(self.stages["advanced_thematic_analysis"].call_args.args[0], topics)
        pd.testing.assert_frame_equal(result["processed_data"], topics)
        self.assertTrue(any(name.endswith("/topics.xlsx") for name in names))

    def test_unknown_choices_and_non_booleans_fail_before_running(self):
        for supplied in (
            {"regional_networks": (("Atlantis", "All"),)}, {"regional_networks": (("EU-27", "Domestic"),)},
            {"institutional_networks": ("EU_All",)}, {"advanced_analyses": ("all",)},
            {"run_geographic": "false"}, {"run_communities": 1}, {"regional_networks": "OECD"},
            {"regional_networks": ("EU-27", "MCP")}, {"regional_networks": (("EU-27",),)},
        ):
            with self.subTest(supplied=supplied), self.assertRaises(ValueError):
                resolve_config(supplied)

    def test_config_uses_each_selected_network_once_in_catalog_order(self):
        chosen = resolve_config({
            "regional_networks": [["OECD", "SCP"], ["EU-27", "MCP"], ["OECD", "SCP"]],
            "institutional_networks": ["Global_SCP", "Global_All", "Global_All"],
        })
        self.assertEqual(chosen["regional_networks"], (("EU-27", "MCP"), ("OECD", "SCP")))
        self.assertEqual(chosen["institutional_networks"], ("Global_All", "Global_SCP"))

    def test_default_batch_keeps_standard_outputs_and_does_not_add_regions(self):
        defaults = resolve_config({})
        for field in ("run_corpus", "run_geographic", "run_thematic_preprocessing",
                      "run_topic_models", "run_advanced_thematic", "run_topic_institutional",
                      "run_communities"):
            self.assertIs(defaults[field], True, field)
        self.assertEqual(tuple(defaults["institutional_networks"]), ("Global_All", "Global_MCP", "Global_SCP"))
        self.assertEqual(set(defaults["advanced_analyses"]), {
            "summary", "articles", "authors", "bradford", "hot", "team", "landscape",
        })
        self.assertFalse(defaults["run_term_map"])
        self.assertFalse(defaults["regional_networks"])


class FullWorkflowPageTests(unittest.TestCase):
    def test_select_outputs_run_explicitly_and_hide_stale_download(self):
        app = AppTest.from_string(
            "from chronotome_ui.full_workflow import render_full_workflow\nrender_full_workflow()"
        )
        app.session_state["ingestion_results"] = {"processed_data": pd.DataFrame({"Title": ["Sample"]})}
        result = {
            "warnings": [], "manifest": pd.DataFrame({"Stage": ["Data ingestion"], "Status": ["Complete"]}),
            "metadata": {"documents": 1, "packaged_files": 3, "final_rss_mb": 10},
            "exports": {"chronotome_complete_background_workflow.zip": b"zip",
                        "full_workflow_manifest.xlsx": b"excel"},
        }
        with patch("chronotome_ui.full_workflow.run_chronotome", return_value=result) as run:
            app.run()
            app.button(key="full-clear-outputs").click().run()
            self.assertFalse(app.checkbox(key="full-output-run_topic_models").value)
            self.assertFalse(app.checkbox(key="full-output-Global_All").value)
            app.multiselect(key="full-output-regions").select("EU-27").run()
            app.checkbox(key="full-output-regional-EU-27-All").uncheck().run()
            self.assertTrue(app.button(key="run-all-workflow").proto.disabled)
            app.checkbox(key="full-output-regional-EU-27-MCP").check().run()
            app.multiselect(key="full-output-regions").select("OECD").run()
            run.assert_not_called()
            app.button(key="run-all-workflow").click().run()
            self.assertFalse(app.exception)
            run.assert_called_once()
            actual = run.call_args.kwargs["config"]
            self.assertCountEqual(actual["regional_networks"], (("EU-27", "MCP"), ("OECD", "All")))
            self.assertFalse(actual["run_corpus"] or actual["run_communities"] or actual["run_topic_institutional"])
            self.assertEqual(len(app.get("download_button")), 2)

            app.checkbox(key="full-output-run_corpus").check().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.get("download_button"))
            app.button(key="full-standard-outputs").click().run()
            self.assertTrue(app.checkbox(key="full-output-run_topic_models").value)
            self.assertTrue(app.checkbox(key="full-output-Global_All").value)
            self.assertEqual(app.multiselect(key="full-output-regions").value, [])
            self.assertFalse(app.checkbox(key="full-output-run_term_map").value)
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
