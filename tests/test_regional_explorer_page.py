"""Exercise the Streamlit handoff between SVG link selection, evidence and time windows."""

import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core import run_regional_analysis
from chronotome_ui.figure_preview import render_svg
from chronotome_ui.network_explorer_component import render_network_explorer


def _page():
    from chronotome_ui.regional_analysis import render_regional_analysis
    render_regional_analysis()


class RegionalExplorerPageTests(unittest.TestCase):
    def test_map_selection_and_time_windows_reuse_the_same_generated_network(self):
        app = AppTest.from_function(_page)
        rows = []
        for article, year, names in [
            (0, 2010, ("A Lab", "B Lab")), (1, 2015, ("A Lab", "B Lab")),
            (2, 2020, ("A Lab", "B Lab")), (3, None, ("A Lab", "B Lab")),
            (4, 2020, ("A Lab",)),
            (5, 2020, ("A Lab", "B Lab")), (6, 2020, ("A Lab", "B Lab")),
        ]:
            for lab in names:
                rows.append((article, lab, "France", year, f"Paper {article}", f"{lab}, address {article}"))
        addresses = pd.DataFrame(rows, columns=[
            "Article_Index", "Institution_Extracted", "Country_Standardized", "Publication Year",
            "Title", "Affiliations_Cleaned",
        ])
        app.session_state["entity_resolution_results"] = {"affiliations": addresses}
        renders = []

        def clicked(svg, edges, **kwargs):
            renders.append((svg, edges, kwargs))
            return edges[0]["id"]

        def evidence():
            self.assertFalse(app.exception)
            return next(item.value for item in app.dataframe if "Title" in item.value)

        def assert_layout(opened):
            # Inspect the mounted page, not just which renderer was called last.
            items = []
            for node in app.main:
                if node.type == "markdown" and 'id="ct-edges-' in node.value:
                    items.append("static map")
                elif node.type == "download_button" and (node.key or "").startswith("regional-collaboration-network-"):
                    items.append(node.label)
                elif node.type == "toggle" and node.label in ("Explore this network", "Time Machine"):
                    items.append(node.label)
            self.assertEqual(items, [
                "static map", "Download 600-DPI PNG", "Download vector SVG", "Download vector PDF",
                "Explore this network", *(["Time Machine"] if opened else []),
            ])

        with (
            patch("chronotome_core.runner.figure_png", return_value=b"png"),
            patch("chronotome_core.runner.figure_pdf", return_value=b"pdf"),
            patch("chronotome_ui.regional_analysis.run_regional_analysis", wraps=run_regional_analysis) as ran,
            patch("chronotome_ui.network_explorer.render_network_explorer", side_effect=clicked),
            patch("chronotome_ui.figure_controls.render_svg", wraps=render_svg) as static_map,
        ):
            app.run()
            app.button(key="generate-regional-analysis").click().run(timeout=20)
            self.assertFalse(app.exception)
            self.assertFalse(renders)
            assert_layout(False)
            self.assertFalse(any(t.label == "Time Machine" for t in app.toggle))
            static_svg = static_map.call_args.args[0]
            next(t for t in app.toggle if t.label == "Explore this network").set_value(True).run()
            all_papers = evidence()
            assert_layout(True)
            self.assertEqual(len(all_papers), 6)
            self.assertTrue(any("address 0" in str(value) for value in all_papers.iloc[0]))
            initial_svg = renders[-1][0]
            self.assertEqual(initial_svg, static_svg)
            next(toggle for toggle in app.toggle if toggle.label == "Time Machine").set_value(True).run()
            self.assertEqual(renders[-1][2]["view"], "highlights")
            self.assertEqual(renders[-1][1][0]["rank"], 1)
            self.assertEqual(renders[-1][2]["totals"], (1, 5))
            self.assertTrue(any("share fell" in note.value for note in app.markdown))
            self.assertCountEqual(evidence()["Period"], ["A", "B", "B", "B", "B"])
            app.radio[0].set_value("b").run()
            self.assertEqual(evidence()["Title"].tolist(), ["Paper 1", "Paper 2", "Paper 5", "Paper 6"])
            app.slider[1].set_range(2020, 2020).run()
            self.assertEqual(evidence()["Title"].tolist(), ["Paper 2", "Paper 5", "Paper 6"])
            assert_layout(True)
            app.radio[0].set_value("change").run()
            self.assertEqual(evidence()["Title"].tolist(), ["Paper 0", "Paper 2", "Paper 5", "Paper 6"])
            app.slider[0].set_range(2010, 2020).run()
            self.assertTrue(any("separate" in warning.value for warning in app.warning))
            self.assertEqual(len(evidence()), 6)
            self.assertTrue(all(svg == initial_svg for svg, _, _ in renders))
            n = len(renders)
            next(t for t in app.toggle if t.label == "Explore this network").set_value(False).run()
            assert_layout(False)
            self.assertEqual(len(renders), n)
            self.assertFalse(any(t.label == "Time Machine" for t in app.toggle))
            self.assertFalse(any(x.value == "Papers behind this link" for x in app.subheader))
            self.assertEqual(static_map.call_args.args[0], static_svg)
            self.assertEqual(ran.call_count, 1)

    def test_wrapper_rejects_a_stale_or_period_invisible_selection(self):
        edge = dict(id="strong-0", group="ct-edges-strong", index=0, u="A", v="B", count=1, a=1, b=0,
                    unused="not for the component")
        with patch("chronotome_ui.network_explorer_component._component", return_value="strong-0") as component:
            self.assertIsNone(render_network_explorer(b"<svg/>", [edge], key="test", view="b"))
            self.assertNotIn("unused", component.call_args.kwargs["edges"][0])
            self.assertEqual(render_network_explorer(b"<svg/>", [edge], key="test", view="a"), "strong-0")
            component.return_value = "not-on-this-map"
            self.assertIsNone(render_network_explorer(b"<svg/>", [edge], key="test"))
