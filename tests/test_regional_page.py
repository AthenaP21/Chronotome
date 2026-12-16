"""The guided regional page uses resolved addresses and explicit user choices."""

import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_ui import research_network_comparison as comparison


class RegionalPageTests(unittest.TestCase):
    def test_institutional_page_exposes_only_the_three_global_scopes(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.run()
        app.session_state["entity_resolution_results"] = {
            "article_summary": pd.DataFrame({
                "Institutions_Extracted": [["A Lab", "B Lab"]],
                "Countries_Extracted": [["France", "Japan"]],
            }),
        }
        app.session_state["institutional-analysis-mode"] = "EU_All"
        app.run()
        app.button(key="workflow-nav-Institutional analysis").click().run()
        self.assertFalse(app.exception)
        scope = app.selectbox(key="institutional-analysis-mode")
        self.assertEqual(scope.value, "Global_All")
        self.assertEqual(scope.options, [
            "Global — All publications",
            "Global — MCP (multi-country publications)",
            "Global — SCP (single-country domestic production)",
        ])

    def test_regional_publication_filter_and_network_comparison(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        with (
            patch("chronotome_core.runner.figure_png", return_value=b"png"),
            patch("chronotome_core.runner.figure_svg", return_value=b"<svg/>"),
            patch("chronotome_core.runner.figure_pdf", return_value=b"pdf"),
            patch("chronotome_ui.regional_analysis.render_customizable_figure"),
            patch("chronotome_ui.research_network_comparison.render_svg") as compared,
        ):
            app.run()
            self.assertTrue(app.button(key="workflow-nav-Regional analysis").proto.disabled)
            sidebar_pages = [button.label for button in app.sidebar.button]
            self.assertEqual(sidebar_pages[sidebar_pages.index("Institutional networks") + 1], "Regional networks")
            app.session_state["entity_resolution_results"] = {
                "article_summary": pd.DataFrame({"Country_Count": [1, 2, 2]}),
                "affiliations": pd.DataFrame({
                    # Article 2 has a resolved foreign address without a resolved
                    # institution; its whole-publication classification is still MCP.
                    "Article_Index": [0, 0, 1, 1, 1, 2, 2],
                    "Institution_Extracted": ["A Lab", "B Lab", "A Lab", "B Lab", "C Lab", "A Lab", "B Lab"],
                    "Country_Standardized": ["France", "France", "France", "France", "Japan", "France", "France"],
                }),
            }
            app.run()
            app.button(key="workflow-nav-Regional analysis").click().run()
            self.assertFalse(app.exception)
            scope = app.selectbox(key="regional-scope")
            self.assertTrue(
                {"EU-27", "OECD", "NATO", "UN member states", "EMEA", "Custom countries"}.issubset(scope.options),
            )
            self.assertTrue(any("Membership or classification source" in item.value for item in app.markdown))
            self.assertFalse(any("snapshot" in item.value.casefold() for item in app.markdown))
            scope.select("Custom countries").run()
            self.assertTrue(app.button(key="generate-regional-analysis").proto.disabled)
            self.assertIn("Japan", app.multiselect(key="regional-custom-countries").options)
            app.multiselect(key="regional-custom-countries").select("France").run()
            self.assertFalse(app.button(key="generate-regional-analysis").proto.disabled)
            self.assertNotIn("regional-analysis-result", app.session_state)
            app.button(key="generate-regional-analysis").click().run(timeout=20)
            self.assertFalse(app.exception)
            first = app.session_state["regional-analysis-result"]["result"]
            self.assertEqual(first["metadata"]["regional_papers"], 3)
            self.assertFalse(compared.called)

            publications = app.selectbox(key="regional-publication-type")
            self.assertEqual(publications.options, [
                "All publications", "Multi-country publications (MCP)", "Single-country domestic production (SCP)",
            ])
            publications.select("MCP").run()
            app.button(key="generate-regional-analysis").click().run(timeout=20)
            self.assertFalse(app.exception)
            result = app.session_state["regional-analysis-result"]["result"]
            self.assertEqual(result["metadata"]["regional_papers"], 2)
            self.assertIn("chronotome_regional_analysis.zip", result["exports"])
            self.assertTrue(any(
                table.value.columns.tolist() == ["Institution", "Publications"]
                and table.value["Institution"].tolist() == ["A Lab", "B Lab"]
                for table in app.dataframe
            ))
            self.assertNotIn("Country", result["tables"]["network_nodes"].columns)
            self.assertFalse(any("sector" in widget.label.casefold() for widget in app.selectbox))
            rendered_copy = "\n".join(item.value.casefold() for item in [*app.markdown, *app.caption])
            old_copy = (
                "map coauthorship between research institutions", "bubble size shows",
                "collaboration clusters", "colors follow each map's legend",
            )
            self.assertEqual([phrase for phrase in old_copy if phrase in rendered_copy], [])
            self.assertEqual(app.header[-1].value, "Compare research networks")
            self.assertEqual(compared.call_count, 2)
            self.assertTrue(any(
                "Multi-country publications" in name for name in app.selectbox(key="research-networks-compare-second").options
            ))

            app.button(key="regional-to-discovery").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["chronotome_page"], "Research discovery")

    def test_comparison_keeps_only_recent_regional_svg_previews(self):
        session = {}
        with patch.object(comparison.st, "session_state", session):
            for index in range(10):
                comparison.remember_regional_network("corpus A", index, str(index), b"<svg/>")
            stored = session["regional-network-previews"]
            self.assertEqual(list(stored["previews"]), list(range(2, 10)))
            self.assertEqual(stored["previews"][9], ("9", b"<svg/>"))

            comparison.remember_regional_network("corpus B", 10, "next", b"<svg/>")
            self.assertEqual(session["regional-network-previews"], {
                "dataset_signature": "corpus B", "previews": {10: ("next", b"<svg/>")},
            })

    def test_comparison_ignores_stale_global_or_non_global_results(self):
        def result(scope, dataset_signature):
            return {
                "dataset_signature": dataset_signature,
                "result": {"exports": {f"Plots/Collaboration_Network_Top_25_{scope}.svg": b"<svg/>"}},
            }

        session = {"institutional-analysis-cache": {
            "Global_All": result("Global_All", "current"),
            "Global_MCP": result("Global_MCP", "old"),
            "Not global": result("Not global", "current"),
        }}
        with (
            patch.object(comparison.st, "session_state", session),
            patch.object(comparison, "guided_handoff", return_value=(None, "current", "")),
        ):
            self.assertEqual(comparison._global_previews(), {
                ("global", "Global_All"): ("Global · All publications", b"<svg/>"),
            })


if __name__ == "__main__":
    unittest.main()
