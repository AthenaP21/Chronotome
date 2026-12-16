"""Term-community matching, period boundaries, and link-level paper evidence."""

from io import BytesIO
import json
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.lineages import lineage_evidence, run_lineages
from chronotome_ui.lineages import _alluvial_svg


PERIODS = [(2000, 2000), (2001, 2001), (2002, 2002)]


def corpus():
    both = ["alpha beta gamma delta"] * 6
    return pd.DataFrame({
        "Chronotome_ID": range(19), "Publication Year": [2000] * 6 + [2001] * 6 + [2002] * 6 + [None],
        "Processed_Text": both + ["alpha beta"] * 3 + ["gamma delta"] * 3 + both + ["alpha beta"],
    }, index=[0] * 19)


class LineageTests(unittest.TestCase):
    def test_primary_required_even_when_secondary_cutoff_is_met(self):
        # 2 of 10 distinct terms overlap: between the two standard cutoffs.
        data = pd.DataFrame({
            "Publication Year": [2000] * 5 + [2001] * 10,
            "Processed_Text": (["alpha beta gamma delta sigma theta"] * 5
                               + ["alpha beta epsilon zeta eta kappa"] * 10),
        })
        standard = run_lineages(data, periods=PERIODS[:2])
        self.assertEqual(standard["metadata"]["matching_mode"], "standard")
        self.assertTrue(standard["transitions"].empty)
        candidate = standard["diagnostics"].iloc[0]
        self.assertAlmostEqual(candidate["Similarity"], .2)
        self.assertEqual(candidate["Terms"], ("alpha", "beta"))
        self.assertIn("Neither theme", candidate["Reason"])
        self.assertIn("2000 (5)", standard["warnings"][0])
        self.assertNotIn("2001", standard["warnings"][0])
        exploratory = run_lineages(data, periods=PERIODS[:2], matching_mode="exploratory")
        pd.testing.assert_frame_equal(standard["memberships"], exploratory["memberships"])
        self.assertEqual(exploratory["diagnostics"]["Decision"].tolist(), ["Primary"])
        self.assertEqual(len(exploratory["transitions"]), 1)

    def test_diagnostics_follow_assignment_without_changing_order_or_adding_links(self):
        result = run_lineages(pd.concat([corpus(), corpus()]), periods=PERIODS)
        self.assertEqual(result["warnings"], [])
        pairs = result["diagnostics"]
        self.assertTrue(pairs["Similarity"].is_monotonic_decreasing)
        for _, row in result["transitions"].iterrows():
            diagnostic = pairs[(pairs["From"] == row["From"]) & (pairs["To"] == row["To"])].iloc[0]
            self.assertEqual(diagnostic["Decision"], "Primary" if row["Primary"] else "Secondary")
            self.assertEqual(diagnostic["Terms"], row["Terms"])
            self.assertEqual(diagnostic["Similarity"], row["Similarity"])

    def test_split_merge_primary_versus_secondary_and_evidence(self):
        data = corpus()
        original = data.copy()
        result = run_lineages(data, periods=PERIODS)
        self.assertEqual(result["periods"]["Themes"].tolist(), [1, 2, 1])
        links, themes = result["transitions"], result["themes"]
        self.assertEqual(links["Relationship"].tolist(), ["Split", "Split", "Merge", "Merge"])
        self.assertEqual(links["Primary"].sum(), 2)
        self.assertEqual(links.loc[links["Primary"], "From"].nunique(), 2)
        self.assertEqual(links.loc[links["Primary"], "To"].nunique(), 2)
        self.assertTrue(themes.iloc[0]["Splitting"])
        self.assertTrue(themes.iloc[-1]["Merging"])
        edge = links.iloc[0]
        self.assertAlmostEqual(edge["Weighted Jaccard"], 1/3)
        self.assertAlmostEqual(edge["Cosine"], 2**-.5)
        self.assertAlmostEqual(edge["Jensen–Shannon divergence"], .311278124459)
        papers = lineage_evidence(data, result, edge["Transition"])
        self.assertEqual(papers["Side"].value_counts().to_dict(), {"From": 6, "To": 3})
        self.assertEqual(papers["Chronotome_ID"].nunique(), 9)
        self.assertTrue(all(terms == edge["Terms"] for terms in papers["Shared terms in paper"]))
        with self.assertRaisesRegex(ValueError, "transition"):
            lineage_evidence(data, result, "T9999")
        pd.testing.assert_frame_equal(data, original)

    def test_thresholding_and_metrics(self):
        for method in ("weighted_jaccard", "cosine", "jensen_shannon"):
            links = run_lineages(corpus(), periods=PERIODS, similarity=method, primary_threshold=.6)["transitions"]
            if method == "weighted_jaccard":
                self.assertTrue(links.empty)
            else:
                self.assertEqual(len(links), 4)
                row = links.iloc[0]
                expected = row["Cosine"] if method == "cosine" else 1 - row["Jensen–Shannon divergence"]
                self.assertAlmostEqual(row["Similarity"], expected)
        with self.assertRaisesRegex(ValueError, "threshold"):
            run_lineages(corpus(), periods=PERIODS, secondary_threshold=.6)
        with self.assertRaisesRegex(ValueError, "overlap"):
            run_lineages(corpus(), periods=[(2000, 2001), (2001, 2002)])

    def test_new_and_disappearing_themes_no_claims_across_missing_periods(self):
        data = pd.DataFrame({"Publication Year": [2000, 2000, 2002, 2002],
                             "Author Keywords": ["solar flare; sun"] * 2 + ["galaxy; dust"] * 2})
        original = run_lineages(data, periods=PERIODS[::2], entity="keywords")
        self.assertEqual(original["diagnostics"].at[0, "Similarity"], 0)
        self.assertIn("cannot create overlap", original["metadata"]["matching_summary"])
        self.assertTrue(original["themes"].iloc[0]["Disappearing"])
        self.assertTrue(original["themes"].iloc[1]["Emerging"])
        result = run_lineages(data, periods=PERIODS, entity="keywords")
        self.assertEqual(len(result["diagnostics"]), 2)
        self.assertTrue(result["diagnostics"]["Similarity"].isna().all())
        self.assertIn("No adjacent periods", result["metadata"]["matching_summary"])
        self.assertTrue(result["themes"][["Emerging", "Disappearing"]].isna().all().all())
        self.assertTrue(result["transitions"].empty)
        self.assertIn("solar flare", result["memberships"]["Term"].tolist())

    def test_interactive_svg_text_and_selection(self):
        data = corpus()
        data["Processed_Text"] = data["Processed_Text"].str.replace("alpha", "<script>")
        result = run_lineages(data, periods=PERIODS)
        svg = _alluvial_svg(result)
        self.assertNotIn(b"<script>", svg)
        ribbon_ids = [p.get("data-transition") for p in ET.fromstring(svg).findall("{*}path")]
        self.assertCountEqual(ribbon_ids, result["transitions"]["Transition"])

    def test_long_labels_wrap_without_clipping_or_covering_the_next_theme(self):
        result = run_lineages(corpus(), periods=PERIODS)
        names = [
            "artificial intelligence · ambient intelligence · social interaction",
            "calm technology · design and development · " + "W" * 75,
            "ubiquitous computing · machine learning · attention & information",
            "a digital system for continuous monitoring of ambient conditions",
        ]
        result["themes"]["Label"] = names
        root = ET.fromstring(_alluvial_svg(result))
        boxes = [r for r in root.findall("{*}rect") if r.get("fill") == "#f1f5f6"]
        labels = [t for t in root.findall("{*}text") if t.get("aria-label")]
        captions = [t for t in root.findall("{*}text") if t.get("font-size") == "11"]
        self.assertCountEqual([t.get("aria-label") for t in labels], names)
        bottom = {}
        for box, label, caption in zip(boxes, labels, captions, strict=True):
            x, y = float(box.get("x")), float(box.get("y"))
            self.assertGreater(y, bottom.get(x, 45))
            bottom[x] = y + float(box.get("height"))
            lines = label.findall("{*}tspan")
            self.assertGreater(len(lines), 1)
            self.assertGreater(float(lines[0].get("y")) - 12, y)
            self.assertLess(float(lines[-1].get("y")), float(caption.get("y")))
            self.assertLess(float(caption.get("y")) + 3, bottom[x])
            self.assertLessEqual(bottom[x], float(root.get("height")))
            visible = "".join(line.text for line in lines)
            self.assertEqual(visible.replace(" ", "").replace("·", ""),
                             label.get("aria-label").replace(" ", "").replace("·", ""))
            self.assertTrue(all(line.text.count("W") <= 16 for line in lines))
        self.assertCountEqual([p.get("data-transition") for p in root.findall("{*}path")],
                              result["transitions"]["Transition"])

    def test_disconnected_diagram_keeps_full_phrases_visible(self):
        result = run_lineages(corpus(), periods=PERIODS, primary_threshold=1, secondary_threshold=1)
        result["themes"].loc[0, "Label"] = "artificial intelligence · ubiquitous computing"
        root = ET.fromstring(_alluvial_svg(result))
        self.assertFalse(root.findall("{*}path"))
        label = root.find("{*}text[@aria-label]")
        self.assertEqual([t.text for t in label], ["artificial intelligence", "ubiquitous computing"])

    def test_guided_modes_hide_old_results_and_explain_excluded_links(self):
        app = AppTest.from_string(
            "import streamlit as st\nfrom chronotome_ui.lineages import render_lineages\n"
            "render_lineages(st.session_state['data'], key='trace')", default_timeout=15)
        app.session_state["data"] = pd.DataFrame({
            "Publication Year": [2000] * 3 + [2001] * 3,
            "Author Keywords": ["alpha; beta; gamma; delta"] * 3 + ["alpha; epsilon; zeta; eta"] * 3,
        })
        app.run()
        self.assertEqual(app.radio(key="trace-matching-mode").value, "standard")
        app.button(key="trace-run").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        _, _, result, _, archive = app.session_state["trace-result"]
        self.assertTrue(result["transitions"].empty)
        self.assertIn(result["metadata"]["matching_summary"], [m.value for m in app.info])
        self.assertIn(result["warnings"][0], [m.value for m in app.warning])
        comparisons = next(frame.value for frame in app.dataframe if "Decision" in frame.value)
        self.assertEqual(comparisons.iloc[0]["Decision"], "Excluded")
        self.assertEqual(comparisons.iloc[0]["Terms"], "alpha")
        self.assertEqual(result["diagnostics"].at[0, "Terms"], ("alpha",))
        self.assertAlmostEqual(comparisons.iloc[0]["Similarity"], 1 / 7)
        with ZipFile(BytesIO(archive)) as files:
            self.assertIn("diagnostics.csv", files.namelist())
            settings = json.loads(files.read("settings.json"))
            self.assertEqual(settings["matching_mode"], "standard")
            self.assertEqual(settings["notes"], result["warnings"])

        app.radio(key="trace-matching-mode").set_value("exploratory").run()
        self.assertFalse(app.get("download_button"))
        app.button(key="trace-run").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertEqual(len(app.session_state["trace-result"][2]["transitions"]), 1)
        app.radio(key="trace-matching-mode").set_value("custom").run()
        app.number_input(key="trace-primary").set_value(.12).run()
        self.assertTrue(any("threshold" in w.value.lower() for w in app.warning))
        self.assertFalse(app.get("download_button"))
        app.number_input(key="trace-secondary").set_value(.09).run()
        app.button(key="trace-run").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        settings = app.session_state["trace-result"][2]["metadata"]
        self.assertEqual(settings["matching_mode"], "custom")
        self.assertEqual((settings["primary_threshold"], settings["secondary_threshold"]), (.12, .09))

    def test_streamlit_click_shows_papers_and_exports(self):
        app = AppTest.from_string(
            "import streamlit as st\nfrom chronotome_ui.lineages import render_lineages\n"
            "render_lineages(st.session_state['data'], key='discovery-test')", default_timeout=15)
        app.session_state["data"] = corpus()
        app.run()
        self.assertFalse(app.get("download_button"))
        with patch("chronotome_ui.lineages._diagram", return_value="T0001"):
            app.button(key="discovery-test-run").click().run()
        self.assertFalse(app.exception, [e.value for e in app.exception])
        self.assertTrue(any("Shared terms in paper" in f.value for f in app.dataframe))
        self.assertEqual(len(app.get("download_button")), 2)
        with ZipFile(BytesIO(app.session_state["discovery-test-result"][-1])) as archive:
            self.assertIn("thematic_evolution.svg", archive.namelist())
            self.assertEqual(archive.read("thematic_evolution.svg"), app.session_state["discovery-test-result"][-2])
            self.assertIn("transitions.csv", archive.namelist())
