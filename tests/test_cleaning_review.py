"""Guided cleaning changes the handoff only after review and approval."""

import io
import json
import unittest
import zipfile

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.cleaning_review import (
    CleaningDecision, find_cleaning_values, preview_cleaning_decision,
)
from chronotome_core.preprocessing import select_author_text
from chronotome_core.runner import run_entity_resolution


_DATA = {
    "Title": ["First paper", "Second paper", "Third paper"],
    "DOI": ["10.1234/a", "10.1234/b", None],
    "Authors": ["Smith, A.", "SMITH, ALICE", "Smith, Alice Junior"],
    "Author Full Names": ["Alice Smith; Alice Jane Smith", pd.NA, pd.NA],
    "Affiliations": [
        "Northbridge University, France; Southbridge University, Belgium",
        "Southbridge University, Belgium",
        "New Northbridge University, France",
    ],
    "Author Keywords": ["ML; machine learning", None, "HTML"],
    "Keywords Plus": [None, "ML; statistics", "HTML"],
}


class CleaningReviewTests(unittest.TestCase):
    def test_preview_exact_match_and_replay_with_audit(self):
        data = pd.DataFrame(_DATA)
        baseline = run_entity_resolution(data, include_archive=False)
        author = CleaningDecision("Author", "Alice Smith", "Alice Jane Smith")
        abbreviated = CleaningDecision("Author", "Smith, Alice", "Alice Jane Smith")
        keyword = CleaningDecision("Keyword", "ml", "machine learning")
        count, preview = preview_cleaning_decision(baseline["article_summary"], keyword, limit=1)
        self.assertEqual(count, 2)
        self.assertEqual(preview["Title"].tolist(), ["First paper"])
        self.assertIn("ML; machine learning", preview["Before"].iat[0])
        self.assertEqual(preview["After"].iat[0], "Author Keywords: machine learning")

        revised = run_entity_resolution(data, cleaning_decisions=(author, abbreviated, keyword))
        output = revised["article_summary"]
        self.assertEqual(select_author_text(output).tolist(), [
            "Alice Jane Smith", "Alice Jane Smith", "Smith, Alice Junior",
        ])
        self.assertEqual(output["Keywords Plus"].iat[1], "machine learning; statistics")
        self.assertEqual(output["Author Keywords"].iat[2], "HTML")
        self.assertEqual(data["Author Keywords"].iat[0], "ML; machine learning")
        audit_file = revised["exports"]["cleaning_decisions.json"]
        audit = json.loads(audit_file)
        self.assertEqual([row["Affected articles"] for row in audit], [1, 1, 2])
        with zipfile.ZipFile(io.BytesIO(revised["exports"]["chronotome_entity_resolution_outputs.zip"])) as archive:
            self.assertEqual(archive.read("cleaning_decisions.json"), audit_file)
        undone = run_entity_resolution(data, include_archive=False, cleaning_decisions=(author, abbreviated))
        self.assertEqual(undone["article_summary"]["Author Keywords"].iat[0], "ML; machine learning")
        self.assertNotIn("Keyword", undone["cleaning_decisions"]["Field"].tolist())

    def test_institution_preview_updates_affiliation_and_article_tables(self):
        data = pd.DataFrame(_DATA)
        mapping = CleaningDecision("Institution", "northbridge university", "Southbridge University")
        resolved = run_entity_resolution(data, include_archive=False, cleaning_decisions=(mapping,))
        summary = resolved["article_summary"]
        self.assertEqual(summary["Institutions_Extracted"].iat[0], ["Southbridge University"])
        self.assertIn("Northbridge University", summary["Affiliations"].iat[0])
        self.assertEqual(summary["Countries_Extracted"].iat[0], ["Belgium", "France"])
        raw = resolved["affiliations"].set_index("Institution_Raw")
        self.assertEqual(raw.loc["Northbridge University", "Institution_Extracted"], "Southbridge University")
        self.assertNotIn("Northbridge University", resolved["audit"]["institution_frequencies"]["Institution"].tolist())

    def test_lookup_is_bounded_and_without_substring_replacement(self):
        frame = pd.DataFrame({"Author Keywords": ["machine learning; deep learning; deep neural learning"]})
        values, more = find_cleaning_values(frame, "Keyword", "LEARNING", limit=2)
        self.assertEqual(values, ["deep learning", "machine learning"])
        self.assertTrue(more)
        count, preview = preview_cleaning_decision(
            frame, CleaningDecision("Keyword", "learning", "computation"),
        )
        self.assertEqual(count, 0)
        self.assertTrue(preview.empty)

    def test_merge_adopts_chosen_target_spelling_in_every_affected_record(self):
        data = pd.DataFrame(_DATA)
        baseline = run_entity_resolution(data, include_archive=False)
        target = "SOUTHBRIDGE UNIVERSITY"
        mapping = CleaningDecision("Institution", "Northbridge University", target)
        count, preview = preview_cleaning_decision(baseline["article_summary"], mapping)
        self.assertEqual(count, 2)
        self.assertEqual(preview["After"].tolist(), [f"Institutions_Extracted: {target}"] * 2)
        revised = run_entity_resolution(data, include_archive=False, cleaning_decisions=(mapping,))
        self.assertEqual(revised["article_summary"]["Institutions_Extracted"].iloc[:2].tolist(), [[target], [target]])
        self.assertEqual(revised["affiliations"]["Institution_Extracted"].iloc[:3].tolist(), [target] * 3)
        self.assertEqual(revised["cleaning_decisions"]["Affected articles"].iat[0], count)
        missing = CleaningDecision("Institution", "Missing institution", target)
        self.assertEqual(preview_cleaning_decision(baseline["article_summary"], missing)[0], 0)

    def test_draft_alias_options_do_not_remove_applied_decisions(self):
        app = AppTest.from_string(f"""
import pandas as pd
import streamlit as st
from chronotome_ui.entity_resolution import render_entity_resolution
if "ingestion_results" not in st.session_state:
    st.session_state["ingestion_results"] = {{
        "processed_data": pd.DataFrame({{"Title": ["Example"], "Affiliations": ["Paris University, France"],
                                         "Author Keywords": ["ML; statistics"]}}),
    }}
render_entity_resolution()
""")
        app.run()
        self.assertFalse(app.exception)
        self.assertFalse(app.get("file_uploader"))
        app.button(key="run-entity-resolution").click().run()
        self.assertFalse(app.exception)
        app.selectbox(key="entity-cleaning-kind").set_value("Keyword").run()
        next(field for field in app.text_input if field.label == "Find an existing value").set_value("ML")
        next(button for button in app.button if button.label == "Find values").click().run()
        app.selectbox(key="entity-cleaning-value-match").set_value("ML").run()
        self.assertEqual(app.text_input(key="entity-cleaning-original").value, "ML")
        next(field for field in app.text_input if field.label == "Replace with").set_value("machine learning")
        next(button for button in app.button if button.label == "Preview affected articles").click().run()
        initial = app.session_state["entity_resolution_results"]
        self.assertEqual(initial["article_summary"]["Author Keywords"].iat[0], "ML; statistics")
        app.session_state["corpus_bibliometrics_results"] = {"data": initial["article_summary"]}
        app.button(key="entity-cleaning-apply").click().run()
        self.assertFalse(app.exception)
        self.assertNotIn("corpus_bibliometrics_results", app.session_state)
        reviewed = app.session_state["entity_resolution_results"]
        self.assertEqual(reviewed["article_summary"]["Author Keywords"].iat[0], "machine learning; statistics")

        app.radio(key="entity_alias_source").set_value("Upload an updated institutions.json").run()
        self.assertFalse(app.exception)
        self.assertIs(app.session_state["entity_resolution_results"], reviewed)
        self.assertTrue(app.button(key="run-entity-resolution").proto.disabled)
        app.button(key="entity-cleaning-undo").click().run()
        self.assertFalse(app.exception)
        current = app.session_state["entity_resolution_results"]
        self.assertEqual(current["article_summary"]["Author Keywords"].iat[0], "ML; statistics")
        self.assertTrue(current["cleaning_decisions"].empty)


if __name__ == "__main__":
    unittest.main()
