"""Institutional research leads are evidence, not forecasts."""

import io
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from chronotome_core.partnerships import discover_partnerships, partnership_papers
from chronotome_ui.partnerships import _download


def _papers():
    return pd.DataFrame({
        "Chronotome_ID": list("abcdef"),
        "Title": ["exoplanet transit", "exoplanet atmosphere", "exoplanet transit", "carbon", "stable", "climates"],
        "Publication Year": pd.array([2019] * 6, dtype="Int64"),
        "Institutions_Extracted": [["A", "P"], ["B", "P"], ["B"], ["C"], ["C"], ["C"]],
        "Cited References Raw": ["irrelevant"] * 6,
        "Dominant_Topic": pd.array([1, 1, None, 2, 2, 2], dtype="Int64"),
        "Topic_Distribution": [[0.9, 0.1], [0.6, 0.4], None, [0.2, 0.8], [0.2, 0.8], [0.2, 0.8]],
        "NMF_Dominant_Topic": [1, 1, 2, None, None, None],
        "NMF_Relative_Weights": [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], None, None, None],
    }, index=[3, 5, 9, 10, 12, 14])


class PartnershipTests(unittest.TestCase):
    def test_scoring_profiles_contributions_and_original_papers(self):
        data = _papers()
        result = discover_partnerships(data, "A")
        tables = result["tables"]
        row = tables["suggestions"].iloc[0]
        self.assertEqual(row["Institution"], "B")
        self.assertEqual(row["Papers"], 2)
        self.assertEqual(row["Resource allocation"], 1 / 2)
        self.assertAlmostEqual(row["LDA cosine"], .58 / np.sqrt(.82 * .52))
        self.assertAlmostEqual(row["NMF cosine"], 1 / np.sqrt(2))
        self.assertAlmostEqual(row["Overlap score"],
                               (1 / 3 + row["TF-IDF cosine"] + (row["LDA cosine"] + row["NMF cosine"]) / 2) / 3)
        evidence = tables["evidence"].query("Institution == 'B'")
        self.assertIn("P", evidence["Shared item"].tolist())
        self.assertIn("exoplanet", evidence["Shared item"].tolist())
        papers = partnership_papers(data, result, "B")
        self.assertEqual(papers["Chronotome_ID"].tolist(), list("abc"))
        self.assertEqual(papers["Common partners"].tolist(), ["P", "P", ""])
        self.assertTrue(pd.isna(papers.loc[2, "LDA 1 weight"]))
        self.assertEqual(papers.loc[2, "NMF 1 weight"], 0)
        self.assertNotIn("NMF 2 weight", papers)  # Not shared with the focal profile.
        self.assertNotIn("Cited References Raw", papers)
        without = discover_partnerships(data.drop(columns="Cited References Raw"), "A")
        pd.testing.assert_frame_equal(tables["suggestions"], without["tables"]["suggestions"])
        pd.testing.assert_frame_equal(data, _papers())

    def test_all_credits_veto_pairs_even_credits_not_eligible_for_networks(self):
        data = _papers()
        data = data.reindex([*data.index, 15])
        data["Institutions_Network_Eligible"] = data["Institutions_Extracted"]
        data.at[3, "Institutions_Extracted"] = ["A", "P", "B"]
        data.at[15, "Institutions_Extracted"] = ["A", "Q", "C"]
        data.at[15, "Institutions_Network_Eligible"] = ["A", "Q", "C"]
        result = discover_partnerships(data, "A", max_institutions_per_paper=2)
        self.assertTrue(result["tables"]["suggestions"].empty)
        self.assertEqual(result["metadata"]["candidate_count"], 0)
        with self.assertRaises(ValueError):
            partnership_papers(data, result, "B")

    def test_backtest_uses_training_only_and_the_same_k_as_popularity(self):
        data = _papers()
        data = data.reindex([*data.index, 18, 19])
        data.at[18, "Institutions_Extracted"] = ["A", "B"]
        data.at[18, "Publication Year"] = 2021
        data.at[19, "Institutions_Extracted"] = ["A", "B"]
        data.at[19, "Title"] = "undated record"
        result = discover_partnerships(data, "A", cutoff_year=2019)
        tables = result["tables"]
        self.assertEqual(tables["suggestions"]["Institution"].tolist(), ["B"])
        self.assertEqual(tables["later_links"]["Institution"].tolist(), ["B", "C"])
        self.assertEqual(tables["backtest"]["K"].tolist(), [1, 1])
        self.assertEqual(tables["backtest"]["Precision at K"].tolist(), [1.0, 0.0])
        self.assertEqual(partnership_papers(data, result, "B")["Chronotome_ID"].tolist(), list("abc"))
        data["Processed_Text"] = "postcutoff data"
        data["Topic_Distribution"] = "not valid for training"
        data.at[18, "Institutions_Extracted"] = ["A", "C", "New"]
        data.at[18, "Title"] = "exoplanet carbon"
        changed = discover_partnerships(data, "A", cutoff_year=2019)["tables"]
        pd.testing.assert_frame_equal(tables["suggestions"], changed["suggestions"])
        pd.testing.assert_frame_equal(tables["evidence"], changed["evidence"])
        self.assertEqual(changed["backtest"]["Precision at K"].tolist(), [0.0, 1.0])
        with zipfile.ZipFile(io.BytesIO(_download(result))) as archive:
            self.assertIn("later_links.csv", archive.namelist())
            self.assertIn("settings.json", archive.namelist())
        with self.assertRaisesRegex(ValueError, "after"):
            discover_partnerships(data, "A", cutoff_year=2021)

    def test_cleaned_terms_and_topics_are_optional(self):
        data = _papers()[["Institutions_Extracted"]]
        result = discover_partnerships(data, "A")
        self.assertAlmostEqual(result["tables"]["suggestions"].iloc[0]["Overlap score"], 1 / 3)
        data = data.assign(Processed_Text=["orbit", "", "space", "orbit", "orbit", "orbit"])
        result = discover_partnerships(data, "A")
        self.assertEqual(result["tables"]["suggestions"].iloc[0]["Institution"], "C")
        self.assertEqual(result["metadata"]["text_fields"], ["Processed_Text"])

    def test_panel_only_runs_on_request_and_scopes_results_to_controls(self):
        app = AppTest.from_string(
            "import streamlit as st\nfrom chronotome_ui.partnerships import render_partnerships\n"
            "render_partnerships(st.session_state['papers'], key='discovery-test')"
        )
        app.session_state["papers"] = _papers()
        with patch("chronotome_ui.partnerships.discover_partnerships", wraps=discover_partnerships) as run:
            app.run()
            app.selectbox(key="discovery-test-focus").select("A").run()
            run.assert_not_called()
            app.button(key="discovery-test-run").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value.loc[0, "Institution"], "B")
            self.assertTrue(app.get("download_button"))
            # AppTest's dataframe widget doesn't yet expose a row-selection action.
            dataframe = st.dataframe

            def choose_first(*args, **kwargs):
                rendered = dataframe(*args, **kwargs)
                return SimpleNamespace(selection=SimpleNamespace(rows=[0])) if "on_select" in kwargs else rendered

            with patch.object(st, "dataframe", side_effect=choose_first):
                app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[-1].value["Chronotome_ID"].tolist(), list("abc"))
            self.assertEqual(len(app.get("download_button")), 2)
            app.number_input(key="discovery-test-top").set_value(5).run()
            self.assertFalse(app.get("download_button"))
            run.assert_called_once()
