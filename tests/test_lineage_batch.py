"""Check matching mode replay and the evidence shipped with Research Lineages."""

from io import BytesIO
import json
import unittest
from zipfile import ZipFile

from openpyxl import load_workbook
import pandas as pd

from chronotome_core import resolve_config
from chronotome_core.batch_discovery import run_discovery_report
from chronotome_core.lineages import run_lineages


class LineageBatchTests(unittest.TestCase):
    def setUp(self):
        # Two equally weighted four-term themes share one term: Jaccard = 1/7.
        self.papers = pd.DataFrame({
            "Publication Year": [2018, 2018, 2021, 2021],
            "Processed_Text": ["transit orbit star planet"] * 2 + ["transit cloud wind dust"] * 2,
        })

    def test_batch_modes_replay_and_match_guided_results(self):
        for mode, primary, secondary, expected_links in (
            ("standard", .25, .15, 0), ("exploratory", .10, .08, 1), ("custom", .18, .07, 0),
        ):
            with self.subTest(mode=mode):
                settings = {"matching_mode": mode}
                if mode == "custom":
                    settings.update(primary_threshold=primary, secondary_threshold=secondary)
                config = resolve_config({
                    "discovery_reports": ["lineages"], "discovery_settings": {"lineages": settings},
                })
                options = json.loads(json.dumps(config["discovery_settings"]))["lineages"]
                batch = run_discovery_report("lineages", self.papers, settings=options)
                guided = run_lineages(self.papers, periods=((2018, 2018), (2021, 2021)), **settings)
                for table in ("transitions", "diagnostics"):
                    pd.testing.assert_frame_equal(batch["tables"][table], guided[table])
                self.assertEqual(len(batch["tables"]["transitions"]), expected_links)
                metadata = json.loads(batch["exports"]["Results/settings.json"])
                self.assertEqual(metadata["matching_mode"], mode)
                self.assertEqual(metadata["primary_threshold"], primary)
                self.assertEqual(metadata["secondary_threshold"], secondary)
                self.assertTrue(guided["warnings"])
                expected_notes = list(guided["warnings"])
                if not expected_links:
                    expected_notes.append(metadata["matching_summary"])
                self.assertEqual(metadata["notes"], expected_notes)
                self.assertEqual(batch["warnings"], expected_notes)

    def test_excluded_pairs_survive_download_without_becoming_transitions(self):
        result = run_discovery_report("lineages", self.papers, include_archive=True)
        with ZipFile(BytesIO(result["exports"]["chronotome_lineages.zip"])) as archive:
            diagnostics = pd.read_csv(BytesIO(archive.read("Results/diagnostics.csv")))
            self.assertTrue(pd.read_csv(BytesIO(archive.read("Results/transitions.csv"))).empty)
            workbook = load_workbook(BytesIO(archive.read("Results/lineages.xlsx")), read_only=True)
        self.addCleanup(workbook.close)
        header, row = workbook["diagnostics"].values
        self.assertEqual(json.loads(row[header.index("Terms")]), ["transit"])
        self.assertEqual(json.loads(diagnostics.at[0, "Terms"]), ["transit"])
        self.assertAlmostEqual(diagnostics.at[0, "Similarity"], 1 / 7)
        self.assertEqual(diagnostics.at[0, "Decision"], "Excluded")
        self.assertTrue(diagnostics.at[0, "Reason"])

    def test_reject_invalid_settings_before_running_the_workflow(self):
        for settings in (
            {"matching_mode": "automatic"},
            {"matching_mode": "custom", "primary_threshold": .25},
            {"matching_mode": "custom", "primary_threshold": .25, "secondary_threshold": .30},
            {"matching_mode": "custom", "primary_threshold": float("nan"), "secondary_threshold": .15},
            {"matching_mode": "standard", "primary_threshold": .10, "secondary_threshold": .08},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                resolve_config({"discovery_settings": {"lineages": settings}})
