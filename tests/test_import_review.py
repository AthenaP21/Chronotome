"""The import contract across file readers, review, harmonization and export."""
import io
import unittest
import zipfile

import openpyxl
import pandas as pd

from chronotome import (
    inspect_imports, mapping_template, read_mapping_template, review_imports, run_ingestion,
)
from chronotome_core.io import InputError


def upload(text, name):
    stream = io.BytesIO(text.encode() if isinstance(text, str) else text)
    stream.name = name
    return stream


HEADER = "Title,Year,EID,Cited by,DOI,Abstract\n"
A = "Alpha,2020,2-s2.0-123,7,10.1000/a,\n"
B = "Beta,2021,2-s2.0-456,1,10.1000/b,\n"
C = "Gamma,2021,2-s2.0-789,1,10.1000/c,\n"


def together(inspection):
    return {entry["id"]: {"collection": "Research"} for entry in inspection["files"]}


class ImportReviewTests(unittest.TestCase):
    def test_extensions_do_not_drive_reading_or_fingerprints(self):
        book = io.BytesIO()
        pd.read_csv(io.StringIO(HEADER + A)).to_excel(book, index=False)
        files = [upload(book.getvalue(), "scopus.txt"), upload(HEADER + A, "pubmed.xls")]
        inspection = inspect_imports(files)
        self.assertEqual([(x["database"], x["format"]) for x in inspection["files"]],
                         [("Scopus", "XLSX"), ("Scopus", "CSV")])
        self.assertEqual(inspection["overlaps"].iloc[0]["Result"], "Equivalent records")

    def test_identical_reordered_and_overlapping_files(self):
        files = [upload(HEADER + data, name) for name, data in (
            ("a", A + B), ("copy", A + B), ("reordered", B + A),
            ("updated", (A + B).replace(",7,", ",8,")), ("overlap", A + C),
        )]
        inspection = inspect_imports(files)
        self.assertEqual([x["include"] for x in inspection["files"]], [True, False, True, True, True])
        first = inspection["overlaps"].iloc[:4]
        self.assertEqual(first["Result"].tolist(), [
            "Identical file", "Equivalent records", "Same identifiers · compare metadata",
            "Overlapping identifiers",
        ])
        self.assertEqual(first["Overlap (%)"].tolist(), [100, 100, 100, 33.33])
        self.assertEqual(first["Shared"].tolist(), [2, 2, 2, 1])

    def test_order_and_collection_decisions(self):
        batch = inspect_imports([upload(HEADER + row, name) for row, name in (
            (A, "first batch.csv"), (B, "final_final.txt"), (C, "extra"),
        )])
        with self.assertRaisesRegex(InputError, "Confirm the collection"):
            review_imports(batch)
        choices = together(batch)
        choices["FILE_0003"]["collection"] = "Second"
        with self.assertRaisesRegex(InputError, "one collection"):
            review_imports(batch, choices)
        choices["FILE_0001"]["order"] = 2
        with self.assertRaisesRegex(InputError, "different order"):
            review_imports(batch, choices, "Research")
        choices["FILE_0002"]["order"] = 1
        plan = review_imports(batch, choices, "Research")
        self.assertEqual([entry["id"] for entry in plan["selected"]], ["FILE_0002", "FILE_0001"])
        result = run_ingestion(import_plan=plan)
        self.assertEqual(result["metadata"]["collection"], "Research")
        self.assertEqual(set(result["processed_data"]["Title"]), {"Alpha", "Beta"})
        self.assertEqual(result["import_manifest"]["Included"].tolist(), [True, True, False])
        self.assertIn("stitched_scopus_export.xlsx", result["exports"])
        with zipfile.ZipFile(io.BytesIO(result["exports"]["chronotome_ingestion_outputs.zip"])) as bundle:
            self.assertTrue({"import_manifest.csv", "dataset_readiness.csv", "import_overlap.csv",
                             "additional_fields/FILE_0001.csv"} <= set(bundle.namelist()))

    def test_numbering_and_query_hints_do_not_confirm_a_collection(self):
        source = "Title,Year,Cited by,Search Query\nAlpha,2020,1,"
        result = inspect_imports([upload(source.replace("Alpha", name) + query, name) for query, name in (
            ("stars", "file_3"), ("stars", "file_1"), ("planets", "file_2"),
        )])
        self.assertEqual([x["collection"] for x in result["files"]], ["Query 1", "Query 1", "Query 2"])
        self.assertEqual([x["order"] for x in result["files"]], [2, 1, 3])
        self.assertIn("missing parts", result["warnings"][0])

    def test_cross_provider_fusion_keeps_enrichment_and_provenance(self):
        wos = "PT J\nTI Alpha\nPY 2020\nUT WOS:111\nTC 3\nDI https://doi.org/10.1000/A\nAB Enriched\nER\nEF\n"
        inspection = inspect_imports([upload(HEADER + A, "/private/path/wrong.xls"), upload(wos, "s.csv")])
        result = run_ingestion(import_plan=review_imports(inspection, together(inspection)))
        paper = result["processed_data"].iloc[0]
        self.assertEqual(paper["Databases"], ["Scopus", "Web of Science"])
        self.assertEqual(paper["Source Files"], ["wrong.xls", "s.csv"])
        self.assertEqual(paper["Primary Database"], "Scopus")
        self.assertEqual(paper["Abstract"], "Enriched")
        self.assertEqual(result["overlaps"].iloc[0]["Shared"], 1)
        self.assertNotIn(b"/private/path", result["exports"]["import_manifest.csv"])

    def test_no_silent_drops_and_explicit_exclusion(self):
        files = [upload(HEADER + A, "a"), upload("INVALID", "bad.txt")]
        with self.assertRaisesRegex(InputError, "bad.txt"):
            run_ingestion(files=files)
        plan = review_imports(inspect_imports(files), {"FILE_0002": {"include": False}})
        self.assertFalse(plan["manifest"].iloc[1]["Included"])
        self.assertEqual(plan["manifest"].iloc[1]["Detection"], "Invalid")
        self.assertTrue(plan["manifest"].iloc[1]["Warnings"])

    def test_database_like_basenames_are_never_translated(self):
        batch = inspect_imports([upload(HEADER + A, "WoS"), upload(HEADER + A + B, "NA")])
        result = run_ingestion(import_plan=review_imports(batch, together(batch)))
        self.assertEqual(result["processed_data"].iloc[0]["Source Files"], ["WoS", "NA"])
        self.assertEqual(result["processed_data"].iloc[0]["Databases"], ["Scopus"])

    def test_reviewed_mapping_updates_overlap_coverage_and_manifest(self):
        custom = "paper_name,code,details,publication_date\nAlpha,10.1000/a,Extra text,2020-03-01\n"
        batch = inspect_imports([upload(custom, "wos.csv"), upload(HEADER + A, "other")])
        mapping = {"paper_name": "Title", "code": "DOI", "details": "Abstract",
                   "publication_date": "Publication Year"}
        saved = mapping_template(mapping)
        self.assertNotIn(b"Extra text", saved)
        choices = together(batch)
        choices["FILE_0001"].update(database="Custom", mapping=read_mapping_template(
            saved, batch["files"][0]["frame"].columns))
        plan = review_imports(batch, choices)
        self.assertEqual(plan["selected"][0]["coverage"]["Abstract"], "100.0%")
        self.assertEqual(plan["overlaps"].iloc[0]["Overlap (%)"], 100)
        self.assertEqual(plan["manifest"].iloc[0]["Confirmed database"], "Custom")
        data = run_ingestion(import_plan=plan)["processed_data"]
        self.assertEqual(len(data), 1)
        self.assertEqual(data.iloc[0]["Abstract"], "Extra text")
        self.assertEqual(data.iloc[0]["Publication Year"], 2020)
        self.assertEqual(batch["files"][0]["coverage"]["Abstract"], "0.0%")

    def test_template_validation(self):
        for raw in (b'{"version":1,"mapping":{"name":"Title","name":"Title"}}',
                    b'{"version":1,"mapping":{"name":"Title","x":"Databases"}}',
                    b'{"version":1,"mapping":{"unknown":"Title"}}', b'{"version":2,"mapping":{}}'):
            with self.subTest(raw=raw), self.assertRaises(InputError):
                read_mapping_template(raw, ["name", "x"])

    def test_ambiguous_and_unknown_do_not_become_a_guessed_provider(self):
        for file in ("Title,EID,UT\nPaper,2-s2.0-1,WOS:99\n", "TY  - JOUR\nTI  - Study\nER  -\n"):
            batch = inspect_imports([upload(file, "scopus.csv")])
            with self.assertRaisesRegex(InputError, "Confirm the database"):
                review_imports(batch)
            plan = review_imports(batch, {"FILE_0001": {"database": "Custom"}})
            self.assertEqual(plan["selected"][0]["database"], "Custom")

    def test_pubmed_missing_citation_coverage_and_openalex_tagged(self):
        record = "PMID- 123\nTI  - Star search\nDP  - 2020 Jun\nFAU - Test, A\nMH  - Stars\n"
        result = run_ingestion(files=[upload(record, "scopus.txt")])
        self.assertEqual(result["processed_data"].iloc[0]["Primary Database"], "PubMed")
        self.assertEqual(result["readiness"].set_index("Analysis").loc["Citation counts", "Status"],
                         "Unavailable")
        record = "PT J\nTI Star search\nUT W456\nTC 3\nER\nEF\n"
        result = run_ingestion(files=[upload(record, "wos.txt")])
        self.assertEqual(result["processed_data"].iloc[0]["Primary Database"], "OpenAlex")
        self.assertEqual(result["processed_data"].iloc[0]["Cited by"], 3)

    def test_formulas_not_executed_and_invalid_counts_not_imported(self):
        csv = "Title,Year,EID,Cited by,Cited Reference Count,References\n=2+2,2020,2-s2.0-34,inf,10000000.1,X; Y\n"
        result = run_ingestion(files=[upload(csv, "a")])
        paper = result["processed_data"].iloc[0]
        self.assertEqual(paper["Cited Reference Count"], 2)
        self.assertTrue(pd.isna(paper["Cited by"]))
        book = openpyxl.load_workbook(io.BytesIO(result["exports"]["merged_bibliometric_dataset.xlsx"]))
        cell = next(cell for cell in book.active[2] if cell.value == "=2+2")
        self.assertEqual(cell.data_type, "s")
