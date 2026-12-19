"""Exercise review decisions through real Streamlit widget callbacks."""

import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest


def _app(*, overlap=False):
    papers = pd.DataFrame({
        "Chronotome_ID": ["s1", "w1", "s2", "w2"],
        "Primary Database": ["Scopus", "Web of Science"] * 2,
        "Source Files": [["first.csv"], ["second.xls"]] * 2,
        "Title": ["Literal <b>title</b>", "Title", "A different year", "A different year"],
        "Authors": ["Doe J.", "Roe P.", "Doe B.", "Doe B."],
        "Author Full Names": ["Doe, Jane; Roe, Peter", "", pd.NA, None],
        "Publication Year": [2025., 2025., 2024., 2023.],
        "Cited by": [0., 4., pd.NA, 1.],
        "DOI": ["10.1/first", "10.1/second", None, pd.NA],
        "Source Title": ["Journal"] * 4,
        "Start Page": [12., 12., None, None],
        "End Page": [32., 32., None, None],
        "Abstract": ["First abstract", "Second abstract", "Third abstract", "Fourth abstract"],
    }).set_index("Chronotome_ID")
    pairs = pd.DataFrame({
        "Pair ID": ["a", "b"], "Left ID": ["s1", "s1" if overlap else "s2"],
        "Right ID": ["w1", "w2"], "Primary ID": ["w1", "w2"],
        "Retained DOI": ["10.1/second", "10.1/first" if overlap else pd.NA],
        "Retained year": [2025., 2023.], "Reason": ["DOI differs", "Year differs"],
        "Abstract overlap": [0.945, 0.905],
    })
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from chronotome_ui.duplicate_review import render_duplicate_review\n"
        "st.session_state['output'] = render_duplicate_review("
        "st.session_state['review'], key=st.session_state['dataset'])",
        default_timeout=15,
    )
    app.session_state["review"] = {"papers": papers, "pairs": pairs, "automatic_count": 4}
    app.session_state["dataset"] = "run1"
    return app.run()


class DuplicateReviewUITests(unittest.TestCase):
    def test_comparison_progress_revisit_and_dataset_isolation(self):
        app = _app()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(app.session_state["output"], {})
        self.assertEqual([b.label for b in app.button], ["Merge records", "Keep separate"])
        text = "\n".join(element.value for element in app.text)
        for expected in ("Literal <b>title</b>", "Doe, Jane; Roe, Peter", "Roe P.", "Year: 2025",
                         "Citations: 0", "Pages: 12–32", "first.csv", "second.xls", "DOI differs",
                         "94.5%", "First abstract", "Second abstract", "Web of Science as primary"):
            self.assertIn(expected, text)
        app.button[0].click().run()
        self.assertEqual(app.session_state["output"], {"a": "Merge records"})
        self.assertEqual(app.selectbox[0].value, 1)
        self.assertTrue(any("Year differs" in element.value for element in app.text))
        app.button[1].click().run()
        self.assertEqual(app.session_state["output"], {"a": "Merge records", "b": "Keep separate"})
        app.selectbox[0].set_value(0).run()
        app.button[1].click().run()
        revised = {"a": "Keep separate", "b": "Keep separate"}
        self.assertEqual(app.session_state["output"], revised)
        app.session_state["dataset"] = "run2"
        app.run()
        self.assertEqual(app.session_state["output"], {})
        app.session_state["dataset"] = "run1"
        app.run()
        self.assertEqual(app.session_state["output"], revised)
        self.assertFalse(app.exception, [e.value for e in app.exception])

    def test_conflicting_merge_is_blocked_until_the_first_choice_changes(self):
        app = _app(overlap=True)
        app.selectbox[0].set_value(1).run()
        app.button[0].click().run()
        self.assertEqual(app.selectbox[0].value, 0)
        self.assertTrue(app.button[0].disabled)
        self.assertFalse(app.button[1].disabled)
        app.selectbox[0].set_value(1).run()
        app.button[1].click().run()
        self.assertFalse(app.button[0].disabled)
        app.button[0].click().run()
        self.assertEqual(app.session_state["output"], {"a": "Merge records", "b": "Keep separate"})
        self.assertFalse(app.exception, [e.value for e in app.exception])
