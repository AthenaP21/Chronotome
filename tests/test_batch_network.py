"""Static network overlays keep the guided map's scope and all-years geometry."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from chronotome_core.batch_network import run_backbone_report, run_time_machine
from chronotome_core.export import raster_export_policy, release_figures
from chronotome_core.institutional_bibliometrics import institutional_analysis
from chronotome_core.regional_bibliometrics import regional_analysis
from chronotome_core.regional_figures import regional_figures
from chronotome_core.runner import run_chronotome


class BatchNetworkTests(TestCase):
    def setUp(self):
        self.enterContext(patch("chronotome_core.institutional_bibliometrics.ADJUST_TEXT_AVAILABLE", False))
        self.enterContext(raster_export_policy(max_dpi=150))
        self.papers = pd.DataFrame({
            "Institutions_Extracted": [["A", "B"]] * 3 + [["A", "C"], ["A", "B", "C"], ["A"], ["A", "B"]],
            "Publication Year": [2018, 2019, 2019, 2022, 2023, 2023, pd.NA],
        })

    def global_map(self):
        result = institutional_analysis(self.papers, max_institutions_per_paper=2)
        release_figures(result["figures"].values())
        result["map_figure"] = result.pop("figures")["Collaboration_Network_Top_30_Global_All"]
        return result

    def test_global_report_keeps_both_links_and_full_scope_denominators(self):
        result = self.global_map()
        figure = result["map_figure"]
        before = [(c.get_gid(), c.get_alpha()) for c in figure.axes[0].collections]
        title = figure._suptitle.get_text()
        report = run_time_machine(result)
        self.assertEqual(report["metadata"]["periods"], ((2018, 2019), (2022, 2023)))
        self.assertEqual(report["metadata"]["period_papers"], (3, 3))  # Includes solo and consortium papers.
        self.assertIn("without a year", report["warnings"][0])
        files = report["exports"]
        table = pd.read_excel(BytesIO(files["Results/time_machine.xlsx"]))
        self.assertEqual(len(table), 2)
        self.assertEqual(table["Highlight rank"].dropna().tolist(), [1])
        self.assertEqual(table.at[0, "Change (percentage points)"], -100)
        self.assertEqual(table.at[0, "Shared papers (all years)"], 4)
        self.assertEqual(table.at[1, "Later shared papers"], 1)
        self.assertIn(b"#b54b00", files["Plots/time_machine.svg"])
        self.assertIn(b"#858585", files["Plots/time_machine.svg"])
        self.assertTrue(files["Plots/time_machine.pdf"].startswith(b"%PDF"))
        self.assertTrue(files["Plots/time_machine.png"].startswith(b"\x89PNG"))
        self.assertEqual(title, figure._suptitle.get_text())
        self.assertEqual(before, [(c.get_gid(), c.get_alpha()) for c in figure.axes[0].collections])
        self.assertTrue(all("a" not in edge for edge in result["map_edges"]))

    def test_regional_same_name_affiliations_and_custom_periods(self):
        affiliations = pd.DataFrame({
            "Article_Index": [1, 1, 2, 2, 3, 4], "Publication Year": [2019, 2019, 2021, 2021, 2022, 2022],
            "Institution_Extracted": ["A", "A", "A", "A", "B", "C"],
            "Country_Standardized": ["France", "Italy", "France", "Italy", "Italy", "Spain"],
        })
        result = regional_analysis(affiliations, ["France", "Italy"])
        figures = regional_figures(result, "Test")
        release_figures(figures.values())
        result["map_figure"] = figures["regional_collaboration_network"]
        report = run_backbone_report(result, method="strongest", top_n=1)
        table = report["tables"]["network_backbone"]
        self.assertTrue(table.at[0, "Highlighted"])
        self.assertNotEqual(table.at[0, "Node A"], table.at[0, "Node B"])
        self.assertIn(b"#0069a6", report["exports"]["Plots/network_backbone.svg"])
        report = run_time_machine(result, affiliations=affiliations, periods=((2019, 2019), (2021, 2022)))
        self.assertEqual(report["metadata"]["period_papers"], (1, 2))  # Spain excluded.
        self.assertEqual(report["metadata"]["highlighted_links"], 0)
        self.assertEqual(report["tables"]["time_machine"].at[0, "Change (percentage points)"], -50)
        self.assertIn("Results/time_machine.csv", report["exports"])

    def test_batch_retains_original_maps_and_exports_both_overlays_for_each_scope(self):
        config = {
            "run_corpus": False, "run_geographic": False, "advanced_analyses": (),
            "run_thematic_preprocessing": False, "run_topic_models": False,
            "run_advanced_thematic": False, "run_topic_institutional": False,
            "institutional_networks": ("Global_All",), "regional_networks": (("EU-27", "All"),),
            "run_communities": False, "run_network_backbone": True, "run_time_machine": True,
            "backbone_method": "strongest", "backbone_top_n": 1,
        }
        affiliations = pd.DataFrame([
            (i, year, inst, "France")
            for i, (names, year) in enumerate(self.papers.itertuples(index=False, name=None))
            for inst in names
        ], columns=["Article_Index", "Publication Year", "Institution_Extracted", "Country_Standardized"])
        with (
            patch("chronotome_core.runner.run_entity_resolution", return_value={
                "article_summary": self.papers, "affiliations": affiliations,
            }),
            patch("chronotome_core.runner.figure_png", return_value=b"PNG"),
            patch("chronotome_core.batch_network.figure_png", return_value=b"PNG"),
        ):
            result = run_chronotome(config=config, ingestion_result={"processed_data": self.papers})
        with ZipFile(BytesIO(result["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            names = archive.namelist()
            self.assertTrue(any("Collaboration_Network_Top_" in k and k.endswith(".svg") for k in names))
            self.assertTrue(any(k.endswith("regional_collaboration_network.svg") for k in names))
            for report in ("network_backbone", "time_machine"):
                for ext in ("csv", "xlsx", "svg", "pdf", "png"):
                    self.assertEqual(sum(k.endswith(f"/{report}.{ext}") for k in names), 2, names)
            for path in names:
                if path.endswith("/network_backbone.csv"):
                    table = pd.read_csv(BytesIO(archive.read(path)))
                    self.assertEqual(table["Highlighted"].sum(), 1)

    def test_undefined_periods_and_unavailable_links_skip_cleanly(self):
        with self.assertRaisesRegex(ValueError, "no displayed"):
            run_backbone_report({"map_edges": []})
        result = self.global_map()
        with self.assertRaisesRegex(ValueError, "both periods"):
            run_time_machine(result, periods=((1900, 1910), (2019, 2022)))
        with self.assertRaises(ValueError):
            run_time_machine(result, periods=((2018, 2020), (2020, 2022)))
        result["data"]["Publication Year"] = 2020
        with self.assertRaisesRegex(ValueError, "two publication years"):
            run_time_machine(result)
