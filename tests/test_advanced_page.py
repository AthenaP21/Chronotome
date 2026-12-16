"""Regression checks for opening the Advanced analyses page."""

from datetime import date
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core import run_advanced_analyses


class AdvancedPageTests(unittest.TestCase):
    def test_analyses_run_automatically_once_per_geographic_dataset(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.run()
        components = {"summary", "articles", "authors", "bradford", "hot", "team", "landscape"}
        data = pd.DataFrame({
            "Title": ["Paper Alpha", "Paper Beta"],
            "Publication Year": [date.today().year - 1] * 2,
            "Authors": ["Doe, A.", "Doe, A.; Roe, B."],
            "Cited by": [8, 3],
            "Source Title": ["Journal Alpha", "Journal Beta"],
            "Document Type": ["Article", "Article"],
        })

        with (
            patch("chronotome_ui.advanced_analyses.run_advanced_analyses", wraps=run_advanced_analyses) as runner,
            patch("chronotome_core.runner.figure_png", return_value=b"PNG fixture"),
        ):
            self.assertTrue(app.button(key="workflow-nav-Advanced analyses").proto.disabled)
            runner.assert_not_called()

            app.session_state["geographic_analysis_results"] = {"data": data, "metadata": {}}
            app.session_state["geographic_analysis_signature"] = ("first dataset",)
            app.run()
            app.button(key="workflow-nav-Advanced analyses").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertCountEqual([call.kwargs["analyses"][0] for call in runner.call_args_list], components)
            self.assertTrue(all(call.kwargs["include_dataset"] is False for call in runner.call_args_list))
            self.assertFalse(any(button.label.startswith(("Generate ", "Regenerate ")) for button in app.button))
            self.assertTrue(any("Paper Alpha" in frame.value.to_string() for frame in app.dataframe))
            self.assertTrue(any("<svg " in item.value for item in app.markdown))

            app.run()
            app.button(key="workflow-nav-Home").click().run()
            app.button(key="workflow-nav-Advanced analyses").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(runner.call_count, len(components))

            updated = data.assign(Title=["Updated Alpha", "Updated Beta"], **{"Publication Year": 2000})
            app.session_state["geographic_analysis_results"] = {"data": updated, "metadata": {}}
            app.session_state["geographic_analysis_signature"] = ("replacement dataset",)
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertCountEqual(
                [call.kwargs["analyses"][0] for call in runner.call_args_list[len(components):]],
                components,
            )
            self.assertTrue(any("Updated Alpha" in frame.value.to_string() for frame in app.dataframe))
            self.assertFalse(any("Paper Alpha" in frame.value.to_string() for frame in app.dataframe))
            self.assertTrue(any("No papers fall inside the recent-paper window" in item.value for item in app.info))
            self.assertTrue(any(button.proto.id.endswith("-advanced-hot-xlsx") for button in app.get("download_button")))
            hot_papers = app.session_state["advanced_component_results"]["hot"]
            workbook = hot_papers["exports"]["Results/advanced_bibliometric_tables.xlsx"]
            self.assertTrue(pd.read_excel(BytesIO(workbook), sheet_name="top_10_hot_papers").empty)
