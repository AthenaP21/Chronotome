"""The same content-first review gates guided ingestion and the batch workflow."""

import io
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.import_review import mapping_template


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def upload(name, data):
    return name, data.encode(), "application/octet-stream"


def button(app, label):
    return next(b for b in app.button if b.label == label)


class SourceSelectorTests(unittest.TestCase):
    def page(self, name):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.button(key=f"workflow-nav-{name}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.file_uploader), 1)
        self.assertTrue(app.file_uploader[0].accept_multiple_files)
        self.assertFalse(app.file_uploader[0].allowed_type)
        self.assertTrue(button(app, "Inspect uploaded files").disabled)
        return app

    def inspect(self, app, uploads):
        app.file_uploader[0].set_value(uploads).run()
        button(app, "Inspect uploaded files").click().run()
        self.assertFalse(app.exception)

    def _duplicate_uploads(self, page):
        app = self.page(page)
        abstract = " ".join(f"term{n}" for n in range(25))
        self.inspect(app, [
            upload("s", "Title,Year,DOI,EID,Cited by,Abstract,Affiliations\n"
                   f'Article,2020,10.1000/a,2-s2.0-123,7,{abstract},"University of Oxford, UK"\n'),
            upload("w", "TI\tPY\tDI\tUT\tTC\tAB\tC1\n"
                   f"Article\t2020\t10.1000/b\tWOS:123\t2\t{abstract}\tUniversity of Oxford, UK\n"),
        ])
        next(c for c in app.checkbox if c.label.startswith("I confirm")).check().run()
        return app

    def test_guided_pair_must_be_reviewed_and_can_be_reconsidered(self):
        app = self._duplicate_uploads("Data ingestion")
        button(app, "Harmonize and deduplicate").click().run()
        self.assertFalse(app.exception)
        apply = "Apply decisions and finish ingestion"
        self.assertTrue(button(app, apply).disabled)
        self.assertNotIn("ingestion_results", app.session_state)
        button(app, "Merge records").click().run()
        button(app, apply).click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error, [e.value for e in app.error])
        first = app.session_state["ingestion_results"]
        self.assertEqual(len(first["processed_data"]), 1)
        self.assertEqual(first["prisma"]["removed_by_review"], 1)
        self.assertTrue(button(app, apply).disabled)
        button(app, "Keep separate").click().run()
        self.assertFalse(button(app, apply).disabled)
        self.assertEqual(len(app.session_state["ingestion_results"]["processed_data"]), 1)
        button(app, apply).click().run()
        self.assertEqual(len(app.session_state["ingestion_results"]["processed_data"]), 2)
        self.assertEqual(app.session_state["ingestion_results"]["prisma"]["kept_separate"], 1)
        self.assertFalse(app.exception)

    def test_full_workflow_waits_for_and_exports_duplicate_decisions(self):
        app = self._duplicate_uploads("Full workflow")
        app.button(key="full-clear-outputs").click().run()
        self.assertTrue(app.button(key="run-all-workflow").disabled)
        button(app, "Merge records").click().run()
        self.assertFalse(app.button(key="run-all-workflow").disabled)
        app.button(key="run-all-workflow").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error, [e.value for e in app.error])
        result = app.session_state["full_workflow_results"]
        self.assertEqual(result["metadata"]["documents"], 1)
        with zipfile.ZipFile(io.BytesIO(result["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
            data = pd.read_csv(archive.open("01_ingestion/potential_duplicates.csv"))
            self.assertEqual(data["Decision"].tolist(), ["Merge records"])
        button(app, "Keep separate").click().run()
        self.assertTrue(any("changed" in warning.value for warning in app.warning))

    def test_guided_renamed_export_and_replacement_with_same_name(self):
        app = self.page("Data ingestion")
        first = upload("scopus.txt", "PT J\nTI Example\nPY 2018\nUT https://openalex.org/W123\nER\nEF\n")
        self.inspect(app, [first])
        self.assertEqual(app.dataframe[0].value.loc[0, "Database"], "OpenAlex")
        self.assertEqual(app.dataframe[0].value.loc[0, "Detection"], "Confirmed")
        button(app, "Harmonize and deduplicate").click().run()
        self.assertFalse(app.exception)
        result = app.session_state["ingestion_results"]
        self.assertEqual(result["processed_data"].loc[0, "Primary Database"], "OpenAlex")
        self.assertEqual(result["processed_data"].loc[0, "Source Files"], ["scopus.txt"])
        self.assertEqual(result["import_manifest"].loc[0, "Selection method"], "Automatic")
        self.assertTrue(any("Dataset readiness" in block.value for block in app.markdown))

        second = upload("scopus.txt", "Title,Year,EID,Cited by\nSecond,2020,2-s2.0-123,8\n")
        app.file_uploader[0].set_value([second]).run()
        self.assertFalse(app.get("download_button"))
        self.assertFalse(any(b.label == "Harmonize and deduplicate" for b in app.button))
        button(app, "Inspect uploaded files").click().run()
        self.assertEqual(app.dataframe[0].value.loc[0, "Database"], "Scopus")
        app.file_uploader[0].clear().run()
        self.assertFalse(app.get("download_button"))
        self.assertFalse(any(b.label == "Harmonize and deduplicate" for b in app.button))
        next(t for t in app.toggle if t.label == "Show the last completed dataset and downloads").set_value(True).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.get("download_button"))
        self.assertEqual(app.session_state["ingestion_results"]["processed_data"].loc[0, "Primary Database"], "OpenAlex")

    def test_reopen_project_and_continue_to_resolution(self):
        app = self.page("Data ingestion")
        self.inspect(app, [upload("file", "PMID- 101\nTI  - Study\nMH  - Stars\nDP  - 2020\n")])
        button(app, "Harmonize and deduplicate").click().run()
        saved = app.session_state["ingestion_results"]["exports"]["chronotome_ingestion_outputs.zip"]
        second = self.page("Data ingestion")
        second.toggle(key="ingestion-open-project").set_value(True).run()
        second.file_uploader[0].set_value(("local.zip", saved, "application/zip")).run()
        button(second, "Open project").click().run()
        self.assertFalse(second.exception)
        self.assertFalse(second.error)
        linked = second.session_state["ingestion_results"]["linked_tables"]
        self.assertEqual(linked["classifications"].at[0, "Term"], "Stars")
        button(second, "Continue to entity resolution").click().run()
        self.assertFalse(second.exception)
        self.assertFalse(second.error)

    def test_grouping_and_order_must_be_confirmed_and_one_collection_selected(self):
        app = self.page("Data ingestion")
        header = "Title,Year,EID,Cited by\n"
        rows = "".join(f"Study {i},2019,2-s2.0-{i},0\n" for i in range(25))
        self.inspect(app, [
            upload("First", header + rows),
            upload("Next.xls", header + "Other,2018,2-s2.0-33,5\n"),
            upload("Copy.csv", header + rows),
        ])
        self.assertEqual([c.value for c in app.checkbox if c.label == "Include"], [True, True, False])
        confirm = next(c for c in app.checkbox if c.label.startswith("I confirm"))
        confirm.check().run()
        self.assertTrue(any(b.label == "Harmonize and deduplicate" for b in app.button))
        app.text_input[1].set_value("Dataset B").run()
        self.assertFalse(next(c for c in app.checkbox if c.label.startswith("I confirm")).value)
        next(s for s in app.selectbox if s.label == "Collection to analyze").select("Dataset A").run()
        next(c for c in app.checkbox if c.label.startswith("I confirm")).check().run()
        button(app, "Harmonize and deduplicate").click().run()
        self.assertFalse(app.exception)
        result = app.session_state["ingestion_results"]
        self.assertEqual(len(result["processed_data"]), 25)  # all records, not just the mapping sample
        self.assertEqual(len(result["import_manifest"]), 3)

    def test_custom_field_mapping_via_template(self):
        app = self.page("Data ingestion")
        self.inspect(app, [upload("file.unknown", "Column A,Column B\nUnexpected,2017\n")])
        self.assertEqual(app.dataframe[0].value.loc[0, "Detection"], "Generic")
        next(s for s in app.selectbox if s.label == "Database").select("Custom").run()
        template = mapping_template({"Column A": "Title", "Column B": "Publication Year"})
        app.file_uploader[1].set_value(("mapping.json", template, "application/json")).run()
        self.assertFalse(app.exception)
        button(app, "Harmonize and deduplicate").click().run()
        self.assertFalse(app.exception)
        result = app.session_state["ingestion_results"]
        self.assertEqual(result["import_manifest"].loc[0, "Selection method"], "Reviewed")
        data = result["processed_data"]
        self.assertEqual(data.loc[0, "Title"], "Unexpected")
        self.assertEqual(data.loc[0, "Publication Year"], 2017)

    def test_generic_ris_requires_an_explicit_source_even_with_title(self):
        app = self.page("Full workflow")
        self.inspect(app, [upload("scopus.csv", "TY  - JOUR\nTI  - Study\nPY  - 2020\nER  -\n")])
        self.assertEqual(app.dataframe[0].value.loc[0, "Detection"], "Generic")
        self.assertTrue(app.button(key="run-all-workflow").disabled)
        next(s for s in app.selectbox if s.label == "Database").select("Custom").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.button(key="run-all-workflow").disabled)

    def test_full_workflow_packages_the_reviewed_import(self):
        app = self.page("Full workflow")
        self.inspect(app, [upload(
            "renamed", "Title,Year,EID,Cited by,Affiliations\n"
            'Example,2019,2-s2.0-123,7,"University of Oxford, Oxford, United Kingdom"\n',
        )])
        app.button(key="full-clear-outputs").click().run()
        app.button(key="run-all-workflow").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error, [error.value for error in app.error])
        result = app.session_state["full_workflow_results"]
        self.assertTrue(result["metadata"]["ingestion"]["readiness"])
        package = result["exports"]["chronotome_complete_background_workflow.zip"]
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            manifest = archive.read("01_ingestion/import_manifest.csv")
            self.assertIn(b"renamed", manifest)
            self.assertIn(b"Scopus", manifest)
            self.assertIn("01_ingestion/dataset_readiness.csv", archive.namelist())

    def test_batch_ambiguous_source_blocks_run_until_resolved(self):
        app = self.page("Full workflow")
        self.assertTrue(app.button(key="run-all-workflow").disabled)
        self.inspect(app, [upload(
            "research", "Title,Year,EID,UT\nFirst,2020,2-s2.0-123,WOS:000001\n"
        )])
        self.assertEqual(app.dataframe[0].value.loc[0, "Detection"], "Ambiguous")
        self.assertTrue(app.button(key="run-all-workflow").disabled)
        next(s for s in app.selectbox if s.label == "Database").select("Scopus").run()
        self.assertFalse(app.button(key="run-all-workflow").disabled)
        result = {
            "warnings": [], "manifest": pd.DataFrame({"Stage": ["Data ingestion"], "Status": ["Complete"]}),
            "metadata": {"documents": 1, "packaged_files": 2, "final_rss_mb": 10},
            "exports": {"chronotome_complete_background_workflow.zip": b"zip",
                        "full_workflow_manifest.xlsx": b"excel"},
        }
        with patch("chronotome_ui.full_workflow.run_chronotome", return_value=result) as run:
            app.button(key="run-all-workflow").click().run()
            self.assertFalse(app.exception)
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs["import_plan"]["selected"][0]["database"], "Scopus")
            app.file_uploader[0].clear().run()
            self.assertFalse(app.get("download_button"))


if __name__ == "__main__":
    unittest.main()
