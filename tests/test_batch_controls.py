"""Additional reports are opt-in, configurable and checked before a batch starts."""

import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.batch_discovery import DISCOVERY_REPORTS
from chronotome_core.readiness import dataset_readiness
from chronotome_core.runner import resolve_config


class BatchControlsTests(unittest.TestCase):
    def page(self, data=None):
        if data is None:
            data = pd.DataFrame({
                "Title": ["Orbital motion", "Transit survey", "Planet detection", "Exoplanet detection"],
                "Chronotome_ID": list("ABCD"),
                "Publication Year": [2018, 2019, 2020, 2021],
                "Affiliations": ["University of Paris, Paris, France"] * 4,
                "WoS Categories": ["Astronomy"] * 4,
                "Databases": [["Scopus", "Web of Science"], ["Scopus"], ["Scopus"], ["Scopus"]],
            })
        app = AppTest.from_string(
            "from chronotome_ui.full_workflow import render_full_workflow\nrender_full_workflow()",
            default_timeout=15,
        )
        app.session_state["ingestion_results"] = {"processed_data": data, "readiness": dataset_readiness(data)}
        self.run_batch = self.enterContext(patch("chronotome_ui.full_workflow.run_chronotome", return_value={
            "warnings": [], "manifest": pd.DataFrame({"Stage": ["Import"], "Status": ["Complete"]}),
            "metadata": {"documents": len(data), "packaged_files": 1, "final_rss_mb": 10},
            "exports": {"chronotome_complete_background_workflow.zip": b"ZIP",
                        "full_workflow_manifest.xlsx": b"XLSX"},
        }))
        app.run()
        self.assertFalse(app.exception, [exc.message for exc in app.exception])
        app.button(key="full-clear-outputs").click().run()
        return app

    def submit(self, app):
        self.run_batch.assert_not_called()
        self.assertFalse(app.button(key="run-all-workflow").disabled)
        app.button(key="run-all-workflow").click().run()
        self.assertFalse(app.exception, [exc.message for exc in app.exception])
        self.assertFalse(app.error, [e.value for e in app.error])
        self.run_batch.assert_called_once()
        return resolve_config(self.run_batch.call_args.kwargs["config"])

    def test_select_independent_discovery_reports_and_reset(self):
        app = self.page()
        app.button(key="full-select-discovery").click().run()
        for name in DISCOVERY_REPORTS:
            self.assertTrue(app.checkbox(key="full-output-discovery-" + name).value, name)
        app.text_input(key="full-partner-name").set_value("University of Paris")
        app.selectbox(key="full-partner-cutoff").select(2019)
        app.selectbox(key="full-radar-entity").select("nmf")
        app.text_input(key="full-lineage-periods").set_value("2018–2019, 2020–2021")
        app.selectbox(key="full-diversity-system").select("WoS Categories")
        app.run()
        self.assertTrue(any("automatic LDA/NMF" in c.value for c in app.caption))
        self.assertFalse(any("Preparation only" in c.value for c in app.caption))
        config = self.submit(app)
        self.assertFalse(config["run_topic_models"])
        self.assertEqual(config["discovery_reports"], tuple(DISCOVERY_REPORTS))
        settings = config["discovery_settings"]
        self.assertEqual(settings["partnerships"]["institution"], "University of Paris")
        self.assertEqual(settings["partnerships"]["cutoff_year"], 2019)
        self.assertEqual(settings["radar"]["entity"], "nmf")
        self.assertEqual(settings["lineages"]["periods"], ((2018, 2019), (2020, 2021)))
        self.assertEqual(settings["lineages"]["matching_mode"], "standard")
        self.assertEqual(settings["diversity"]["system"], "WoS Categories")
        app.button(key="full-standard-outputs").click().run()
        for name in DISCOVERY_REPORTS:
            self.assertFalse(app.checkbox(key="full-output-discovery-" + name).value)
        self.assertFalse(app.get("download_button"))

    def test_lineage_modes_reject_invalid_custom_values_and_clear_them_for_presets(self):
        app = self.page()
        app.checkbox(key="full-output-discovery-lineages").check().run()
        mode = "full-lineage-matching-mode"
        app.radio(key=mode).set_value("custom").run()
        app.number_input(key="full-lineage-primary").set_value(.10).run()
        self.assertTrue(app.button(key="run-all-workflow").disabled)
        app.number_input(key="full-lineage-secondary").set_value(.05).run()
        self.assertFalse(app.button(key="run-all-workflow").disabled)
        app.radio(key=mode).set_value("exploratory").run()
        settings = self.submit(app)["discovery_settings"]["lineages"]
        self.assertEqual(settings["matching_mode"], "exploratory")
        self.assertNotIn("primary_threshold", settings)
        self.assertNotIn("secondary_threshold", settings)

    def test_network_views_require_a_map_and_separate_periods(self):
        app = self.page()
        for name in ("run_network_backbone", "run_time_machine"):
            self.assertTrue(app.checkbox(key="full-output-" + name).disabled)
        app.multiselect(key="full-output-regions").select("EU-27").run()
        app.checkbox(key="full-output-run_network_backbone").check()
        app.checkbox(key="full-output-run_time_machine").check().run()
        app.selectbox(key="full-backbone-method").select("strongest")
        app.text_input(key="full-time-periods").set_value("2018-2020, 2020-2021").run()
        self.assertTrue(app.button(key="run-all-workflow").disabled)
        app.number_input(key="full-backbone-count").set_value(7)
        app.text_input(key="full-time-periods").set_value("2018-2019, 2020-2021").run()
        config = self.submit(app)
        self.assertEqual(config["backbone_method"], "strongest")
        self.assertEqual(config["backbone_top_n"], 7)
        self.assertEqual(config["time_machine_periods"], ((2018, 2019), (2020, 2021)))
        app.button(key="full-clear-outputs").click().run()
        for name in ("run_network_backbone", "run_time_machine"):
            self.assertFalse(app.checkbox(key="full-output-" + name).value)

    def test_country_and_topic_controls_are_independent(self):
        app = self.page()
        for name in ("cases", "run_topic_agreement", "run_advanced_thematic"):
            app.checkbox(key="full-output-" + name).check()
        app.run()
        app.multiselect(key="full-case-countries").select("France")
        app.radio(key="full-topic-model").set_value("NMF").run()
        app.slider(key="full-topic-threshold-NMF").set_value(.2).run()
        config = self.submit(app)
        self.assertEqual(config["country_case_studies"], ("France",))
        self.assertFalse(config["run_geographic"])
        self.assertTrue(config["run_topic_agreement"])
        self.assertEqual(config["topic_cooccurrence_model"], "NMF")
        self.assertEqual(config["topic_cooccurrence_threshold"], .2)

    def test_unavailable_reports_cannot_be_submitted(self):
        app = self.page(pd.DataFrame({"Title": ["Paper"], "Publication Year": [2020], "Databases": [["PubMed"]]}))
        for name in ("cases", *("discovery-" + report for report in DISCOVERY_REPORTS)):
            self.assertTrue(app.checkbox(key="full-output-" + name).disabled, name)
        self.assertFalse(app.checkbox(key="full-output-run_topic_agreement").disabled)
        self.assertTrue(app.button(key="full-select-discovery").disabled)
        self.assertTrue(any("Preparation only" in c.value for c in app.caption))

    def test_raw_upload_rechecks_time_based_reports_after_year_filter_changes(self):
        app = AppTest.from_string(
            "from chronotome_ui.full_workflow import render_full_workflow\nrender_full_workflow()",
            default_timeout=15,
        ).run()
        raw = b"Title,Year,EID,Cited by\nSurvey,2018,2-s2.0-123,2\nObservations,2020,2-s2.0-456,1\n"
        app.file_uploader[0].set_value([("renamed.csv", raw, "text/csv")]).run()
        next(b for b in app.button if b.label == "Inspect uploaded files").click().run()
        app.checkbox(key="full-time-filter").check().run()
        self.assertFalse(app.exception, [exc.message for exc in app.exception])
        self.assertFalse(app.checkbox(key="full-output-discovery-radar").disabled)
        self.assertTrue(app.checkbox(key="full-output-discovery-database_sensitivity").disabled)
        app.checkbox(key="full-output-discovery-radar").check().run()
        app.number_input(key="full-cutoff-year").set_value(2020).run()
        self.assertFalse(app.exception, [exc.message for exc in app.exception])
        self.assertTrue(app.checkbox(key="full-output-discovery-radar").disabled)
        self.assertFalse(app.checkbox(key="full-output-discovery-radar").value)
        self.assertTrue(app.checkbox(key="full-output-discovery-lineages").disabled)
