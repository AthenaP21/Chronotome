"""Dimensions profile enrichment and file-specific review notices."""

import io
from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome import inspect_imports, review_imports, run_ingestion
from chronotome_core.dimensions import combine_dimensions
from chronotome_core.io import InputError
from chronotome_core.preprocessing import harmonize


def upload(name, text):
    stream = io.BytesIO(text.encode())
    stream.name = name
    return stream


FULL = "Publication ID,Title,PubYear,DOI,Times cited,Abstract\n"
MAPPING = "Publication ID,Title,PubYear,DOI,Times cited,Cited references\n"


def together(files):
    inspection = inspect_imports(files)
    decisions = {item["id"]: {"collection": "Study"} for item in inspection["files"]}
    return inspection, decisions


def combine(files):
    plan = review_imports(*together(files), combine_dimensions=True)
    merged = harmonize(plan["selected"])[0]
    return combine_dimensions(merged, plan["selected"])


class DimensionsTests(unittest.TestCase):
    def test_choice_on_both_pages_resets_confirmation_and_respects_selection(self):
        files = [
            ("a", (FULL + "pub.1,First,2020,,3,A\n").encode(), "text/csv"),
            ("b", (MAPPING + "pub.1,First,2020,,4,Ref\n").encode(), "text/csv"),
        ]
        for page in ("Data ingestion", "Full workflow"):
            with self.subTest(page=page):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
                app.button(key=f"workflow-nav-{page}").click().run()
                app.file_uploader[0].set_value(files).run()
                next(b for b in app.button if b.label == "Inspect uploaded files").click().run()
                self.assertFalse(app.exception)
                mode = next(r for r in app.radio if r.label == "Dimensions exports")
                self.assertEqual(mode.value, "Combine by Publication ID")
                next(c for c in app.checkbox if c.label.startswith("I confirm")).check().run()
                next(r for r in app.radio if r.label == "Dimensions exports").set_value("Import independently").run()
                self.assertFalse(next(c for c in app.checkbox if c.label.startswith("I confirm")).value)
                next(c for c in app.checkbox if c.label == "Include").uncheck().run()
                self.assertFalse(app.exception)
                self.assertFalse(any(r.label == "Dimensions exports" for r in app.radio))

    def test_explicit_choice_and_collection_scope(self):
        inspection, decisions = together([
            upload("first", FULL + "pub.1,First,2020,,3,A\n"),
            upload("next", MAPPING + "pub.1,First,2020,,4,Ref\n"),
        ])
        self.assertFalse(review_imports(inspection, decisions)["combine_dimensions"])
        self.assertTrue(review_imports(inspection, decisions, combine_dimensions=True)["combine_dimensions"])
        with self.assertRaisesRegex(InputError, "boolean"):
            review_imports(inspection, decisions, combine_dimensions="False")
        decisions["FILE_0002"]["collection"] = "Other"
        with self.assertRaisesRegex(InputError, "both Dimensions profiles"):
            review_imports(inspection, decisions, "Study", combine_dimensions=True)
        decisions["FILE_0002"]["collection"] = "Study"
        decisions["FILE_0002"]["include"] = False
        with self.assertRaisesRegex(InputError, "both Dimensions profiles"):
            review_imports(inspection, decisions, combine_dimensions=True)

    def test_mapping_first_mixed_databases_split_exports_and_row_alignment(self):
        plan = review_imports(*together([
            upload("renamed", MAPPING + "PUB.2,Second,2020,10.123/a,9,A; B\npub.3,Third,2021,,2,C\n"),
            upload("other", "EID,Title,Year,Cited by\n2-s2.0-1,Extra,2021,3\n"),
            upload("one", FULL + "pub.1,First,2020,,3,A\n"),
            upload("two", FULL + "pub.2,Full title,2020,https://doi.org/10.123/A,7,B\n"),
        ]), combine_dimensions=True)
        merged = harmonize(plan["selected"])[0]
        original = merged.copy()
        enriched, crosswalk, report = combine_dimensions(merged, plan["selected"])
        pd.testing.assert_frame_equal(merged, original)
        self.assertEqual(list(enriched), list(merged))
        self.assertEqual(enriched.index.tolist(), [0, 1, 2, 3])
        self.assertEqual(crosswalk, [0, 1, 2, 3, 0])
        self.assertEqual(enriched["Title"].tolist(), ["Full title", "Third", "Extra", "First"])
        self.assertEqual(enriched.at[0, "Cited by"], 7)
        self.assertEqual(enriched.at[0, "Cited References Raw"], "A; B")
        self.assertEqual(enriched.at[0, "Cited Reference Count"], 2)
        self.assertEqual(enriched.at[0, "Source Files"], ["renamed", "two"])
        self.assertEqual(enriched.at[0, "Databases"], ["Dimensions"])
        self.assertEqual(report["Status"].tolist(), ["Matched", "Bibliometric mapping only", "Full record only"])
        self.assertEqual(report["Enriched row"].tolist(), [1, 2, 4])
        self.assertEqual(report.at[0, "Full record file ID"], "FILE_0004")
        self.assertEqual(report.at[0, "Bibliometric mapping file ID"], "FILE_0001")

    def test_ingestion_keeps_both_observations_without_counting_a_pair_twice(self):
        batch, choices = together([
            upload("main", FULL + "pub.1,First,2020,10.123/a,2,X\n"),
            upload("mapping", MAPPING + "pub.1,First,2020,,3,A; B\n"),
        ])
        independent = run_ingestion(import_plan=review_imports(batch, choices))
        self.assertEqual(len(independent["processed_data"]), 2)
        self.assertEqual(independent["metadata"]["dimensions_pairs"], 0)
        combined = run_ingestion(import_plan=review_imports(batch, choices, combine_dimensions=True))
        self.assertEqual(len(combined["processed_data"]), 1)
        self.assertEqual(combined["metadata"]["dimensions_pairs"], 1)
        self.assertIn("dimensions_enrichment.csv", combined["exports"])
        self.assertEqual(combined["import_manifest"]["Dimensions mode"].unique().tolist(),
                         ["Combine by Publication ID"])
        paper_id = combined["processed_data"].iloc[0]["Chronotome_ID"]
        self.assertEqual(combined["dimensions_enrichment"].at[0, "Chronotome_ID"], paper_id)
        provenance = combined["linked_tables"]["provenance"]
        self.assertEqual(provenance["Chronotome_ID"].tolist(), [paper_id, paper_id])
        self.assertEqual(provenance["File ID"].tolist(), ["FILE_0001", "FILE_0002"])

    def test_join_by_id_only_with_missing_or_invalid_ids_kept(self):
        enriched, crosswalk, report = combine([
            upload("main", FULL + "pub.1,First,2020,,0,Notes\n,Another,2020,,1,\n"),
            upload("map", MAPPING + "wrong,Another,2020,,3,X\npub.1,First,2020,10.12/b,4,A\n"),
        ])
        self.assertEqual(crosswalk, [0, 1, 2, 0])
        self.assertEqual(enriched.at[0, "DOI"], "10.12/b")
        self.assertEqual(enriched.at[0, "Cited by"], 0)
        self.assertEqual(enriched.at[0, "Source Files"], ["main", "map"])
        self.assertEqual(report["Status"].tolist().count("Missing or invalid ID"), 2)

    def test_duplicate_ids_and_doi_contradictions_rejected(self):
        for extra, message in [
            ("pub.1,First,2020,10.123/z,1,Ref\n", "Conflicting DOIs"),
            ("pub.1,First,2020,,1,X\nPUB.1,Another,2020,,2,Y\n", "Duplicate Dimensions"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(InputError, message):
                combine([upload("full", FULL + "pub.1,First,2020,10.123/a,2,X\n"),
                         upload("mapping", MAPPING + extra)])

    def test_missing_publication_id_column(self):
        with self.assertRaisesRegex(InputError, "one Publication ID"):
            combine([upload("full", FULL + "pub.1,First,2020,,2,Y\n"),
                     upload("map", "Database,Title,Cited references\nDimensions,First,Refs\n")])


class ImportNoticeTests(unittest.TestCase):
    def test_openalex_notices_use_detected_source_not_filename(self):
        records = "id,title,referenced_works\nW11,First," + "X" * 30_000 + "\nW11,Second,Y\n"
        entries = inspect_imports([
            upload("scopus-partial.csv", records),
            upload("full.csv", records),
            upload("openalex_partial.csv", "EID,Title,Cited by\n2-s2.0-23,Else,3\n"),
        ])["files"]
        warnings = " ".join(entries[0]["warnings"])
        self.assertEqual(entries[0]["database"], "OpenAlex")
        for expected in ["partial export", "30,000", "Repeated OpenAlex", "Missing standard", "authorship"]:
            self.assertIn(expected, warnings)
        self.assertNotIn("partial export", " ".join(entries[1]["warnings"]))
        self.assertFalse(entries[2]["warnings"])

    def test_pubmed_csv_has_actionable_notice(self):
        item = inspect_imports([upload(
            "other.txt", "PMID,Title,Citation,Journal/Book\n123,Paper,Journal 2024,Journal\n"
        )])["files"][0]
        self.assertEqual(item["database"], "PubMed")
        self.assertIn("NBIB", " ".join(item["warnings"]))
        self.assertNotIn("Citation", item["mapping"])

    def test_openalex_counts_and_identifier_aliases(self):
        item = inspect_imports([upload("test", (
            "id,url,title,authors,affiliations,authors_count,is_authors_truncated\n"
            "W1,https://openalex.org/W1,A,Alice,X,1,false\n"
            "W2,https://openalex.org/W2,B,Bob,X,2,false\n"
            "W3,https://openalex.org/W3,C,Cara,X,1,true\n"
        ))])["files"][0]
        self.assertIn("incomplete for 2 records", " ".join(item["warnings"]))
        self.assertNotIn("Repeated OpenAlex", " ".join(item["warnings"]))
