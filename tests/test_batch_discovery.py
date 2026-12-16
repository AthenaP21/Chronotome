"""Batch discovery runs use the same evidence, figures and controls as the guided reports."""

from io import BytesIO
import json
import unittest

from openpyxl import load_workbook
import pandas as pd

from chronotome_core.batch_discovery import normalize_discovery_settings, run_discovery_report
from chronotome_core.entity_resolution import resolve_entities
from chronotome_core.export import raster_export_policy
from chronotome_core.lineages import run_lineages
from chronotome_core.radar import run_radar
from chronotome_core.runner import run_ingestion


class BatchDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(raster_export_policy(max_dpi=120))
        self.papers = pd.DataFrame({
            "Chronotome_ID": [f"ct{i}" for i in range(36)],
            "Publication Year": [2017] * 12 + [2019] * 12 + [2021] * 12,
            "Title": ["Planet atmosphere"] * 24 + ["Planet atmosphere retrieval"] * 12,
            "Databases": [["Scopus"], ["Scopus", "Web of Science"]] * 18,
            "Institutions_Extracted": [["A"], ["B"]] * 12 + [["C"]] * 12,
        })

    def report(self, name, **kwargs):
        result = run_discovery_report(name, self.papers, **kwargs)
        files = result["exports"]
        self.assertFalse(any(path.endswith(".zip") for path in files))
        self.assertIn(f"Results/{name}.xlsx", files)
        self.assertEqual(json.loads(files["Results/settings.json"])["n_documents"], len(self.papers))
        return result

    def test_partnerships_automatic_focus_ignores_future_papers_and_breaks_ties_by_name(self):
        self.papers.loc[24:, "Institutions_Extracted"] = pd.Series(
            [["C", "B"]] * 12, index=self.papers.index[24:])
        result = self.report("partnerships", settings={"cutoff_year": 2019, "top_k": 1})
        self.assertEqual(result["metadata"]["institution"], "A")
        self.assertEqual(result["tables"]["suggestions"]["Institution"].tolist(), ["B"])
        self.assertIn("Results/backtest.csv", result["exports"])
        self.assertIn("Results/evidence.csv", result["exports"])
        selected = self.report("partnerships", settings={"institution": "C"})
        self.assertEqual(selected["metadata"]["institution"], "C")
        with self.assertRaisesRegex(ValueError, "No eligible"):
            self.report("partnerships", settings={"institution": "Nonexistent"})

    def test_radar_and_lineages_preserve_cleaned_text_and_periods(self):
        self.papers["Processed_Text"] = self.papers["Title"].str.replace("retrieval", "spectroscopy")
        radar = self.report("radar")
        expected = run_radar(self.papers)
        pd.testing.assert_frame_equal(radar["tables"]["annual_counts"], expected["annual_counts"])
        self.assertEqual(radar["tables"]["bursts"]["Term"].tolist(), ["spectroscopy"])
        self.assertIn("Plots/burst_timeline.svg", radar["exports"])
        lineages = self.report("lineages")
        self.assertEqual(lineages["metadata"]["periods"], ((2017, 2017), (2019, 2019), (2021, 2021)))
        expected = run_lineages(self.papers, periods=lineages["metadata"]["periods"])
        pd.testing.assert_frame_equal(lineages["tables"]["transitions"], expected["transitions"])
        self.assertIn("Plots/thematic_evolution.svg", lineages["exports"])
        workbook = load_workbook(BytesIO(lineages["exports"]["Results/lineages.xlsx"]), read_only=True)
        self.addCleanup(workbook.close)
        header, row, *_ = workbook["transitions"].values
        self.assertCountEqual(json.loads(row[header.index("Terms")]), ["planet", "atmosphere"])

    def test_wos_diversity_uses_the_same_categories_in_batch_and_downloads(self):
        sample = BytesIO(
            b"Article Title\tPublication Year\tUT\tWoS Categories\n"
            b"Robotics study\t2020\tWOS:123\tRobotics, Computer Science, Artificial Intelligence\n"
            b"Other paper\t2021\tWOS:456\tRobotics; Automation & Control Systems\n"
        )
        sample.name = "categories.txt"
        ingestion = run_ingestion(files=[sample], include_archive=False)
        self.papers = ingestion["processed_data"]
        result = self.report("diversity", settings={"system": "WoS Categories", "participation": False})
        table = pd.read_csv(BytesIO(result["exports"]["Results/categories.csv"]))
        self.assertEqual(table.set_index("Category")["Fractional papers"].to_dict(),
                         {"Robotics": 1., "Computer Science, Artificial Intelligence": .5,
                          "Automation & Control Systems": .5})
        self.assertEqual(result["tables"]["summary"].at[0, "Multi-category papers"], 2)

    def test_diversity_uses_one_classification_from_the_linked_tables(self):
        linked = pd.DataFrame({"Chronotome_ID": self.papers["Chronotome_ID"],
                               "Vocabulary": ["OpenAlex Topics", "MeSH"] * 18,
                               "Term": ["Astrophysics", "Astronomy"] * 18})
        result = self.report("diversity", settings={"system": "MeSH", "participation": False},
                             ingestion={"linked_tables": {"classifications": linked}})
        self.assertEqual(result["tables"]["categories"]["Category"].tolist(), ["Astronomy"])
        self.assertIn("Plots/category_shares.pdf", result["exports"])
        self.assertEqual(result["metadata"]["classification"], "MeSH")
        self.assertFalse(result["metadata"]["participation"])

    def test_database_comparison_includes_source_specific_fields_not_just_fused_counts(self):
        one = BytesIO(b"Title,Year,EID,Cited by,DOI,Author Keywords\nPlanets,2020,2-s2.0-123,7,10.1000/a,planet\n")
        two = BytesIO(b"Article Title\tPublication Year\tUT\tTimes Cited, WoS Core\tDOI\tAuthor Keywords\n"
                      b"Planets\t2020\tWOS:123\t9\t10.1000/a\ttransit\n")
        one.name, two.name = "first.csv", "second.txt"
        ingestion = run_ingestion(scopus_files=[one], wos_files=[two], include_archive=False)
        resolution = resolve_entities(ingestion["processed_data"])
        self.papers = resolution["article_summary"]
        result = self.report("database_sensitivity", ingestion=ingestion, resolution=resolution,
                             settings={"term_source": "Author keywords"})
        rows = result["tables"]["summary"].set_index("Database")
        self.assertEqual(rows.at["Web of Science", "Most prevalent term"], "transit")
        self.assertEqual(rows.at["Scopus", "Most prevalent term"], "planet")
        self.assertIn("Plots/database_overlap.svg", result["exports"])
        self.assertFalse(result["metadata"]["membership_only"])

    def test_missing_evidence_has_a_report_specific_reason(self):
        self.papers = self.papers.iloc[:1]
        for report, reason in (
            ("diversity", "classification"), ("lineages", "two publication years"),
            ("database_sensitivity", "two databases"), ("radar", "two publication years"),
        ):
            with self.subTest(report=report), self.assertRaisesRegex(ValueError, reason):
                run_discovery_report(report, self.papers)

    def test_nested_config_replay_and_strict_validation(self):
        source = {"lineages": {"periods": [[2000, 2002], [2003, 2005]]},
                  "radar": {"entity": "nmf", "incomplete_years": [2026, 2025]}}
        settings = normalize_discovery_settings(source)
        self.assertEqual(settings["radar"]["incomplete_years"], (2025, 2026))
        self.assertEqual(normalize_discovery_settings(json.loads(json.dumps(settings))), settings)
        self.assertEqual(source["radar"]["incomplete_years"], [2026, 2025])
        for bad in ({"other": {}}, {"radar": {"entity": "terms", "width": 1}},
                    {"radar": {"max_entities": False}}, {"lineages": {"periods": [[2020, 2022], [2022, 2023]]}},
                    {"diversity": {"system": "Author Keywords"}}, {"partnerships": {"top_k": 101}},
                    {"lineages": {"secondary_threshold": .5, "primary_threshold": .35}}):
            with self.subTest(settings=bad), self.assertRaises(ValueError):
                normalize_discovery_settings(bad)
