"""Country case studies are nested views, not new geographic analyses."""

from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core import run_country_case_study, run_geographic_bibliometrics
from chronotome_ui.state import page_label


class CountryNavigationTests(unittest.TestCase):
    def test_scroll_once_per_case_transition_and_keep_nondefault_settings(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
        papers = pd.DataFrame({
            "Title": ["Paper A", "Paper B", "Paper C"],
            "Authors": ["Dupont J.", "Garcia P.", "Lopez L."],
            "Author Full Names": ["Dupont, Jean", " ", None],
            "Publication Year": [2020, 2021, 2022],
            "Cited by": [3, 0, 2],
            "MNCS": [1., None, 1.],
            "Countries_Extracted": [["France"], ["France", "Spain"], ["Spain"]],
        })
        app.session_state["corpus_bibliometrics_results"] = {"data": papers}
        events = []

        def build(*args, **kwargs):
            events.append("build")
            return run_country_case_study(*args, **kwargs)

        with (
            patch("chronotome_core.runner.figure_png", return_value=b"PNG"),
            patch("chronotome_core.runner.figure_svg", return_value=b'<svg viewBox="0 0 1 1"></svg>'),
            patch("chronotome_core.runner.figure_pdf", return_value=b"PDF"),
            patch("chronotome_ui.geographic_analysis.run_geographic_bibliometrics",
                  wraps=run_geographic_bibliometrics) as analyze,
            patch("chronotome_ui.geographic_analysis.scroll_to_top", side_effect=lambda: events.append("scroll")),
            patch("chronotome_ui.geographic_analysis.run_country_case_study", side_effect=build),
        ):
            app.run()
            app.button(key="workflow-nav-Geographic analysis").click().run()
            app.number_input(key="geo_min_papers").set_value(1).run()
            app.number_input(key="geo_collaboration_top_n").set_value(7).run()
            app.button(key="generate-geographic-analysis").click().run()
            self.assertFalse(app.exception, [e.value for e in app.exception])
            self.assertFalse(app.error, [e.value for e in app.error])
            self.assertTrue(any("## 1. Country coverage" in item.value for item in app.markdown))
            self.assertFalse(any("Sections 17" in item.value for item in app.markdown))
            for i, back in enumerate(("case-study-bottom-back", "case-study-top-back")):
                app.selectbox(key=f"country-case-dropdown-{i}").set_value("France").run()
                self.assertEqual(events, [])
                app.button(key="case-study-open").click().run()
                self.assertFalse(app.exception, [e.value for e in app.exception])
                self.assertEqual(events, ["scroll", "build"])
                self.assertEqual(app.title[0].value, "Country case study: France")
                publications = next(grid.value for grid in app.dataframe if "Authors" in grid.value)
                self.assertEqual(publications["Title"].tolist(), ["Paper A", "Paper B"])
                self.assertEqual(publications["Authors"].tolist(), ["Dupont, Jean", "Garcia P."])
                self.assertEqual(app.button(key="case-study-top-back").label,
                                 app.button(key="case-study-bottom-back").label)
                app.run()
                self.assertEqual(events, ["scroll", "build"])
                app.button(key=back).click().run()
                self.assertFalse(app.exception, [e.value for e in app.exception])
                self.assertEqual(app.title[0].value, page_label("Geographic analysis"))
                self.assertEqual(app.number_input(key="geo_collaboration_top_n").value, 7)
                self.assertIsNone(app.selectbox(key=f"country-case-dropdown-{i+1}").value)
                app.run()
                self.assertEqual(events, ["scroll", "build", "scroll"])
                events.clear()
            self.assertEqual(analyze.call_count, 1)
