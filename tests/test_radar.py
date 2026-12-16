"""Kleinberg burst detection on paper-level annual batches."""

from itertools import product
from math import log
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.radar import _burst_path, run_radar


def corpus():
    return pd.DataFrame({
        "Publication Year": [2018] * 30 + [2019] * 30 + [2020] * 30 + [None],
        "Processed_Text": ["other"] * 60 + ["solar flare solar flare"] * 30 + ["solar flare"],
    })


class RadarTests(unittest.TestCase):
    def test_exact_viterbi_cost_against_enumeration(self):
        hits = np.array([[0, 5, 0, 3, 5], [0, 0, 8, 8, 0]])
        totals = np.array([10, 10, 10, 10, 10])
        path, gain = _burst_path(hits, totals, 2., .7)
        for observed, gains, selected in zip(hits, gain, path):
            p = observed.sum() / totals.sum()
            np.testing.assert_allclose(gains, observed * log(2.) + (totals - observed) * log((1 - 2*p)/(1 - p)))

            def value(candidate):
                rises = sum(np.diff([0, *candidate]) > 0)
                return np.dot(candidate, gains) - rises * .7 * log(len(totals))
            self.assertAlmostEqual(value(selected), max(map(value, product((0, 1), repeat=len(totals)))))

    def test_corpus_growth_at_constant_prevalence_is_not_a_burst(self):
        frames = [pd.DataFrame({"Publication Year": year,
                                "Processed_Text": ["rare rare"] * n + ["other"] * (9*n)})
                  for year, n in [(2018, 2), (2019, 20), (2020, 200)]]
        result = run_radar(pd.concat(frames))
        self.assertTrue(result["bursts"].empty)
        annual = result["annual_counts"]
        self.assertEqual(annual.loc[annual.Term == "rare", "Share (%)"].tolist(), [10., 10., 10.])
        self.assertEqual(result["metadata"]["without_elevated_state"], 1)

    def test_count_once_flag_incomplete_and_label_ongoing_at_last_included_batch(self):
        frame = corpus()
        frame.loc[len(frame)] = [2021, "other"]
        result = run_radar(frame, ngram=2, incomplete_years=[2021])
        burst = result["bursts"].set_index("Term").loc["solar flare"]
        self.assertEqual((burst["Burst start"], burst["Burst end"], burst["Last observed year"]), (2020, "Ongoing", 2020))
        self.assertEqual(burst["Papers in burst"], 30)
        self.assertAlmostEqual(burst["Strength"], 30 * log(2))
        self.assertTrue(result["years"]["Incomplete"].iloc[-1])
        self.assertFalse(result["years"]["Included"].iloc[-1])
        self.assertEqual(result["metadata"]["undated_papers"], 1)
        with self.assertRaisesRegex(ValueError, "at least two"):
            run_radar(frame, incomplete_years=[2019, 2020, 2021])
        rerun = run_radar(frame, ngram=2, incomplete_years=[2020], include_incomplete=True)
        self.assertTrue(rerun["bursts"].iloc[0]["Includes incomplete years"])

    def test_all_metadata_units_without_fitting_models(self):
        frame = corpus()
        recent = list(frame["Publication Year"] == 2020)
        frame["Author Full Names"] = None
        frame["Authors"] = ["Lee; Lee" if v else None for v in recent]
        frame["Institutions_Extracted"] = [["UNIV"] if v else [] for v in recent]
        frame["Countries_Extracted"] = [["Taiwan"] if v else ["Unknown"] for v in recent]
        frame["Source Title"] = ["Journal" if v else None for v in recent]
        frame["Author Keywords"] = ["Solar Flare; solar flare" if v else None for v in recent]
        frame["Dominant_Topic"] = pd.Series([2 if v else None for v in recent], dtype="Int64")
        frame["NMF_Dominant_Topic"] = pd.Series([1 if v else None for v in recent], dtype="Int64")
        for entity, label in [("authors", "Lee"), ("institutions", "UNIV"), ("countries", "Taiwan"),
                              ("journals", "Journal"), ("keywords", "solar flare"),
                              ("lda", "LDA topic 2"), ("nmf", "NMF topic 1")]:
            with self.subTest(entity=entity):
                bursts = run_radar(frame, entity=entity)["bursts"]
                self.assertEqual(bursts["Term"].tolist(), [label])
                self.assertEqual(bursts["Papers in burst"].tolist(), [30])

    def test_raw_text_and_preprocessed_phrases_cannot_cross_boundaries(self):
        frame = corpus().rename(columns={"Processed_Text": "Title"})
        frame["Abstract"] = "magnetic. rotation"
        result = run_radar(frame, ngram=2)
        terms = set(result["annual_counts"]["Term"])
        self.assertIn("solar flare", terms)
        self.assertNotIn("flare magnetic", terms)
        self.assertNotIn("magnetic rotation", terms)
        frame["Lexical_Segments"] = frame["Title"].str.replace("flare solar", "flare\nsolar")
        self.assertEqual(set(run_radar(frame, ngram=2)["annual_counts"]["Term"]), {"solar flare"})

    def test_streamlit_explicit_generation_and_settings_invalidation(self):
        app = AppTest.from_string(
            "import streamlit as st\nfrom chronotome_ui.radar import render_radar\n"
            "render_radar(st.session_state['data'], key='discovery-test')", default_timeout=15)
        app.session_state["data"] = corpus()
        app.run()
        self.assertFalse(app.get("download_button"))
        app.button(key="discovery-test-run").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertTrue(app.get("download_button"))
        self.assertTrue(any("svg" in m.value for m in app.markdown))
        app.number_input(key="discovery-test-min").set_value(4).run()
        self.assertFalse(app.get("download_button"))
