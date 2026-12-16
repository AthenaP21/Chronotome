"""Guided topic evidence uses saved fits and the same counts as the model exports."""

import io
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.export import dataframe_csv, dataframe_excel
from chronotome_ui.topic_exploration import _cell


_PAGE = """
import streamlit as st
from chronotome_ui.topic_exploration import render_topic_agreement, render_topic_pairs
model = st.radio("Model", ["LDA", "NMF"])
cutoff = st.slider("Cutoff", 0.01, 0.50, 0.20)
render_topic_agreement(st.session_state.final, "fit1")
render_topic_pairs(st.session_state.final, model, cutoff, "fit1")
"""


class TopicExplorationPageTests(unittest.TestCase):
    def test_selecting_cells_and_switching_model_uses_the_retained_fit(self):
        desc = pd.DataFrame({"Topic": [1, 2], "Top Terms": ["orbit | transit", "star | gas"]})
        data = pd.DataFrame({
            "Title": ["LDA pair", "NMF pair", "Blank"],
            "Dominant_Topic": [1, 2, None], "NMF_Dominant_Topic": [1, 1, None],
            "Topic_Distribution": [[.6, .4], [.05, .95], None],
            "NMF_Relative_Weights": [[1., 0.], [.7, .3], None],
        })
        app = AppTest.from_string(_PAGE)
        app.session_state["final"] = {"data": data, "best_k": 2, "best_nmf_k": 2,
                                      "tables": {"lda_topic_descriptions": desc, "nmf_topic_descriptions": desc}}

        def click(**args):
            self.assertNotIn("Title", args)  # Only aggregate counts go to the matrix component.
            if not args["pairs"]:
                self.assertIn("orbit, transit", args["rows"][0]["label"])
            return [1, 2] if args["pairs"] else [0, 0]

        with (
            patch("chronotome_ui.topic_exploration._matrix", side_effect=click),
            patch("chronotome_core.thematic_bibliometrics.NMF.fit_transform", side_effect=AssertionError("refit")),
            patch("chronotome_core.thematic_bibliometrics.LatentDirichletAllocation.fit_transform",
                  side_effect=AssertionError("refit")),
        ):
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value.Title.tolist(), ["Blank"])
            self.assertEqual(app.dataframe[1].value.Title.tolist(), ["LDA pair"])
            app.radio[0].set_value("NMF").run()
            self.assertFalse(app.exception)
            matches = app.dataframe[1].value
            self.assertEqual(matches.Title.tolist(), ["NMF pair"])
            self.assertEqual(matches["NMF 2 weight"].tolist(), [.3])
            app.slider[0].set_value(.30).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("No papers in this cell" in c.value for c in app.caption))

    def test_rejects_stale_out_of_bounds_or_diagonal_cell(self):
        counts = pd.DataFrame([[2, 1]], index=[1], columns=[1, 2])
        for value in (None, {}, [1, 3], [True, 1], ["1", 1], [1, 1]):
            self.assertIsNone(_cell(value, counts, True))
        self.assertEqual(_cell([1, 1], counts, False), (1, 1))

    def test_stored_weights_round_trip_in_both_tabular_exports(self):
        vector = np.array([.25, .75])
        data = pd.DataFrame({"Topic_Distribution": [vector, None], "NMF_Relative_Weights": [vector, None],
                             "Title": ["Assigned", "Unassigned"]})
        for frame in (pd.read_csv(io.BytesIO(dataframe_csv(data))),
                      pd.read_excel(io.BytesIO(dataframe_excel(data)))):
            for column in ("Topic_Distribution", "NMF_Relative_Weights"):
                self.assertEqual(json.loads(frame.loc[0, column]), [.25, .75])
                self.assertTrue(pd.isna(frame.loc[1, column]))
        self.assertIs(data.iloc[0, 0], vector)
