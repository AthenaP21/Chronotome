"""The global explorer is opt-in and follows the generated institutional scope."""

import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.entity_resolution import resolve_entities
from chronotome_core.institutional_explorer import institutional_edge_evidence, institutional_edge_history
from chronotome_ui.figure_preview import render_svg


def _page():
    from chronotome_ui.institutional_analysis import render_institutional_analysis
    render_institutional_analysis()


class InstitutionalExplorerPageTests(unittest.TestCase):
    def test_optional_global_map_keeps_static_exports_and_uses_matching_addresses(self):
        resolved = resolve_entities(pd.DataFrame({
            "Title": ["Domestic paper", "International paper", "Second domestic paper"],
            "Publication Year": [2015, 2019, 2021],
            "Affiliations": [
                "Harvard University, Cambridge, USA; Cornell University, Ithaca, USA",
                "Harvard University, Cambridge, USA; University of Toronto, Toronto, Canada",
                "Harvard University, Cambridge, USA; Cornell University, New York, USA",
            ],
        }, index=[50, 120, 400]))
        self.assertEqual(resolved["article_summary"]["Article_Index"].tolist(), [0, 1, 2])
        app = AppTest.from_function(_page)
        app.session_state["entity_resolution_results"] = resolved
        # Another guided stage may change the display order; an address belongs
        # to the entity-resolution ID, not the current row or Publication_ID.
        later = resolved["article_summary"].iloc[::-1].reset_index(drop=True)
        later["Country_Classification"] = ["SCP", "MCP", "SCP"]
        app.session_state["geographic_analysis_results"] = {"data": later}
        renders = []

        def pin(svg, edges, **kwargs):
            renders.append((svg, kwargs))
            if kwargs["view"] == "highlights" and not any(edge["rank"] for edge in edges):
                return None
            return next(edge["id"] for edge in edges if "Cornell University" in (edge["u"], edge["v"]))

        def toggle(label):
            return next(item for item in app.toggle if item.label == label)

        def assert_static_map_above_explorer():
            positions = list(app.main)
            checks = [next(i for i, node in enumerate(positions)
                           if node.type == "markdown" and 'id="ct-edges-' in node.value)]
            for suffix in ("png", "svg", "pdf"):
                checks.append(next(i for i, node in enumerate(positions) if node.type == "download_button"
                                   and node.key == f"institution-network-Global_All-{suffix}"))
            for label in ("Explore this network", "Time Machine"):
                checks.append(next(i for i, node in enumerate(positions) if node.type == "toggle" and node.label == label))
            self.assertEqual(checks, sorted(checks))

        with (
            patch("chronotome_core.runner.figure_png", return_value=b"png"),
            patch("chronotome_core.runner.figure_pdf", return_value=b"pdf"),
            patch("chronotome_ui.figure_controls.render_svg", wraps=render_svg) as static,
            patch("chronotome_ui.network_explorer.render_network_explorer", side_effect=pin),
            patch("chronotome_ui.network_explorer.institutional_edge_history", wraps=institutional_edge_history) as history,
            patch("chronotome_ui.network_explorer.institutional_edge_evidence", wraps=institutional_edge_evidence) as evidence,
        ):
            app.run()
            app.button(key="generate-institutional-network").click().run(timeout=20)
            self.assertFalse(app.exception)
            self.assertFalse(renders or history.called or evidence.called)
            original_svg = static.call_args.args[0]
            self.assertFalse(any(item.label == "Time Machine" for item in app.toggle))
            toggle("Explore this network").set_value(True).run()
            self.assertFalse(app.exception)
            self.assertEqual(original_svg, renders[-1][0])
            assert_static_map_above_explorer()
            self.assertFalse(history.called)
            papers = next(grid.value for grid in app.dataframe if "Article ID" in grid.value)
            self.assertCountEqual(papers["Title"], ["Domestic paper", "Second domestic paper"])
            row = papers[papers["Title"] == "Domestic paper"].iloc[0].tolist()
            self.assertTrue(any("Ithaca" in str(cell) for cell in row))
            self.assertFalse(any("New York" in str(cell) for cell in row))
            toggle("Time Machine").set_value(True).run()
            self.assertFalse(app.exception)
            assert_static_map_above_explorer()
            self.assertEqual(app.radio[0].value, "highlights")
            self.assertEqual((renders[-1][0], renders[-1][1]["view"]), (original_svg, "highlights"))
            self.assertTrue(any("No links meet" in note.value for note in app.info))
            self.assertFalse(any(item.value == "Papers behind this link" for item in app.subheader))
            self.assertEqual(evidence.call_count, 1)
            app.radio[0].set_value("change").run()
            self.assertEqual(renders[-1][1]["totals"], (1, 2))
            self.assertEqual(renders[-1][1]["period_labels"], ("2015", "2019–2021"))
            self.assertEqual(history.call_count, 1)
            self.assertEqual(evidence.call_count, 2)
            toggle("Explore this network").set_value(False).run()
            self.assertEqual(static.call_args.args[0], original_svg)
            self.assertFalse(any(item.value == "Papers behind this link" for item in app.subheader))
            app.selectbox(key="institutional-analysis-mode").set_value("Global_MCP").run()
            app.button(key="generate-institutional-network").click().run(timeout=20)
            self.assertFalse(app.exception)
            self.assertFalse(toggle("Explore this network").value)
            self.assertEqual(history.call_count, 1)
            self.assertEqual(evidence.call_count, 2)
