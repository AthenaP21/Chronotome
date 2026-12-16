"""The discovery workspace shares the resolved corpus and optional thematic outputs."""

from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_ui.discovery import discovery_data
from chronotome_ui.state import clear_downstream_state


APP = str(Path(__file__).resolve().parents[1] / "app.py")


class DiscoveryTests(unittest.TestCase):
    def test_alignment_and_cache_invalidation(self):
        papers = pd.DataFrame({"Chronotome_ID": ["x", "y"], "Title": ["Red", "Blue"],
                               "Cited References Raw": ["irrelevant", "ignored"]}, index=[10, 20])
        text = pd.DataFrame({"Chronotome_ID": ["y", "x"], "Processed_Text": ["blue", "red"]})
        topics = text.assign(Dominant_Topic=[2, 1], NMF_Dominant_Topic=[1, 2],
                             Topic_Distribution=[[.1, .9], [.6, .4]])
        state = {"thematic_preprocessing_results": {"data": text}, "final_topic_model_results": {"data": topics}}
        joined = discovery_data(papers, state)
        self.assertEqual(joined["Processed_Text"].tolist(), ["red", "blue"])
        self.assertEqual(joined["Dominant_Topic"].tolist(), [1, 2])
        self.assertEqual(joined["Topic_Distribution"].tolist(), [[.6, .4], [.1, .9]])
        self.assertNotIn("Processed_Text", papers)
        self.assertNotIn("Cited References Raw", joined)
        topics.loc[0, "Chronotome_ID"] = "other"
        self.assertNotIn("Dominant_Topic", discovery_data(papers, state))
        state.update({"discovery-partners-result": 1, "discovery-radar-result": 2})
        with patch("chronotome_ui.state.st.session_state", state):
            clear_downstream_state("entity_review")
        self.assertEqual(state, {})

    def test_guided_page_across_reports_without_references_or_models(self):
        app = AppTest.from_file(APP, default_timeout=25).run()
        self.assertTrue(app.button(key="workflow-nav-Research discovery").disabled)
        papers = pd.DataFrame({
            "Chronotome_ID": [f"p{i}" for i in range(12)],
            "Publication Year": [2017] * 4 + [2019] * 4 + [2021] * 4,
            "Title": ["Planet atmosphere"] * 8 + ["Planet atmosphere retrieval"] * 4,
            "WoS Categories": ["Astronomy, Computing", "Astronomy"] * 6,
            "Institutions_Extracted": [["A"], ["B"], ["C"], ["A", "B"]] * 3,
            "Databases": [["Scopus"]] * 12,
        })
        app.session_state["entity_resolution_results"] = {"article_summary": papers}
        app.run()
        app.button(key="workflow-nav-Research discovery").click().run()
        self.assertEqual(app.session_state["chronotome_page"], "Research discovery")
        self.assertNotIn("discovery-report", [widget.key for widget in app.radio])
        self.assertEqual([heading.value for heading in app.header], [
            "1. Research partnerships", "2. Database sensitivity", "3. Emerging research radar",
            "4. Research lineages", "5. Knowledge diversity",
        ])
        for report, key in (("Research partnerships", "partners"), ("Knowledge diversity", "diversity"),
                            ("Emerging research radar", "radar"), ("Research lineages", "lineages")):
            with self.subTest(report=report):
                self.assertFalse(app.exception, [x.value for x in app.exception])
                self.assertNotIn(f"discovery-{key}-result", app.session_state)
                app.button(key=f"discovery-{key}-run").click().run()
                self.assertFalse(app.exception, [x.value for x in app.exception])
                self.assertFalse(app.error, [x.value for x in app.error])
                self.assertIn(f"discovery-{key}-result", app.session_state)
                if key == "diversity":
                    app.multiselect(key="discovery-diversity-evidence-WoS Categories").set_value(["Astronomy", "Computing"]).run()
                    self.assertFalse(app.exception)
                    self.assertTrue(any("6 matching publications" in note.value for note in app.caption))
        self.assertFalse(app.exception)
        self.assertTrue(any("two databases" in note.value for note in app.info))
        for key in ("partners", "diversity", "radar", "lineages"):
            self.assertIn(f"discovery-{key}-result", app.session_state)
