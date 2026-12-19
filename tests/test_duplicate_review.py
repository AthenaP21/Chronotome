"""Review only explicit pairs and preserve the original source observations."""

import io
import unittest
from unittest.mock import patch

import pandas as pd

from chronotome import inspect_duplicates, inspect_imports, open_project, review_imports, run_ingestion


def upload(filename, text):
    item = io.BytesIO(text.encode())
    item.name = filename
    return item


def plan(*, right_doi="10.1000/w", left_doi="10.1000/s", second=False, citations=8):
    text = " ".join(f"concept{n}" for n in range(25))
    scopus = ("Title,Year,DOI,Abstract,Cited by,References,EID\n"
              f"Stars,2020,{left_doi},{text},3,Existing reference,2-s2.0-123\n")
    if second:
        scopus += f"A third paper,2020,10.1000/other,{text},5,,2-s2.0-125\n"
    wos = ("TI\tPY\tDI\tAB\tTC\tUT\n"
           f"Stars\t2019\t{right_doi}\t{text}\t{citations}\tWOS:123\n")
    inspected = inspect_imports([upload("s.csv", scopus), upload("w.txt", wos)])
    return review_imports(inspected, {item["id"]: {"collection": "Study"} for item in inspected["files"]})


class DuplicateReviewTests(unittest.TestCase):
    def test_return_to_collection_after_failed_switch_still_requires_review(self):
        from chronotome_ui.full_workflow import _raw_capabilities
        from chronotome_ui.import_review import ReviewedImport

        valid = ReviewedImport([], {}, "A", ("A",))
        invalid = ReviewedImport([], {}, "B", ("B",))
        old = plan()
        future = plan()
        for item in future["selected"]:
            item["frame"]["Year" if item["database"] == "Scopus" else "PY"] = 2099
        state = {"full-time-filter": True, "full-cutoff-year": 2025}
        with patch("streamlit.session_state", state), patch.object(valid, "plan", return_value=old), \
                patch.object(invalid, "plan", return_value=future):
            _raw_capabilities(valid)
            key, preview = valid.duplicate_preview("full")
            self.assertEqual(len(preview["pairs"]), 1)
            state[key + "-decisions"] = {"saved": "Keep separate"}
            with self.assertRaisesRegex(ValueError, "No papers remain"):
                _raw_capabilities(invalid)
            _raw_capabilities(valid)
            self.assertEqual(len(valid.duplicate_preview("full")[1]["pairs"]), 1)
            self.assertIn(key + "-decisions", state)

    def test_conflicting_dois_remain_independent_unless_approved(self):
        source = plan()
        review = inspect_duplicates(source)
        pair = review["pairs"].iloc[0]
        self.assertEqual(pair["Retained DOI"], "10.1000/w")
        self.assertEqual(pair["Retained year"], 2019)
        self.assertTrue(pd.isna(pair["Decision"]))
        automatic = run_ingestion(import_plan=source, include_archive=False)
        self.assertEqual(len(automatic["processed_data"]), 2)
        self.assertEqual(automatic["prisma"]["kept_separate"], 0)
        kept = run_ingestion(import_plan=source, duplicate_decisions={pair["Pair ID"]: "Keep separate"})
        pd.testing.assert_frame_equal(kept["processed_data"], automatic["processed_data"])
        self.assertEqual(kept["metadata"]["kept_separate"], 1)
        self.assertEqual(kept["prisma"]["removed_by_review"], 0)
        merged = run_ingestion(import_plan=source, duplicate_decisions={pair["Pair ID"]: "Merge records"})
        self.assertEqual(len(merged["processed_data"]), 1)
        paper = merged["processed_data"].iloc[0]
        self.assertEqual(paper["Primary Database"], "Web of Science")
        self.assertEqual(paper["DOI"], "10.1000/w")
        self.assertEqual(paper["Chronotome_ID"], pair["Right ID"])
        self.assertEqual(paper["Source Files"], ["s.csv", "w.txt"])
        self.assertEqual(paper["Cited by"], 8)
        self.assertEqual(paper["Cited References Raw"], "Existing reference")
        self.assertEqual(merged["prisma"]["removed_by_review"], 1)
        self.assertEqual(merged["prisma"]["removed_by_title_year"], 0)
        self.assertEqual(merged["prisma"]["removed_by_doi"], 0)
        self.assertIn("Passed.", merged["prisma_text"])
        log = pd.read_csv(io.BytesIO(merged["exports"]["potential_duplicates.csv"]))
        kept_log = pd.read_csv(io.BytesIO(kept["exports"]["potential_duplicates.csv"]))
        self.assertEqual(list(log), list(kept_log))
        self.assertTrue(kept_log["Merged ID"].isna().all())
        self.assertEqual(log["Decision"].tolist(), ["Merge records"])
        self.assertEqual(log.at[0, "Merged ID"], paper["Chronotome_ID"])
        saved = open_project(merged["exports"]["chronotome_ingestion_outputs.zip"])
        tables = saved["linked_tables"]
        self.assertEqual(len(tables["provenance"]), 2)
        identifiers = tables["publication_identifiers"]
        self.assertEqual(set(identifiers.loc[identifiers["Identifier type"] == "DOI", "Identifier"]),
                         {"10.1000/w", "10.1000/s"})
        self.assertEqual(tables["citation_observations"]["Cited by"].tolist(), [3, 8])
        self.assertEqual(tables["references"]["File ID"].tolist(), ["FILE_0001"])
        for table in tables.values():
            if not table.empty:
                self.assertEqual(set(table["Chronotome_ID"]), {paper["Chronotome_ID"]})

    def test_manual_merge_preserves_file_order_across_automatic_groups(self):
        abstract = " ".join(f"concept{n}" for n in range(25))
        def batch(name, count):
            return upload(name, "Title,Year,DOI,Abstract,Cited by,EID\n"
                          f"Stars,2020,10.1000/a,{abstract},{count},2-s2.0-123\n")

        wos = upload("w.txt", "TI\tPY\tDI\tAB\tTC\tUT\n"
                     f"Stars\t2019\t10.1000/b\t{abstract}\t5\tWOS:123\n")
        ins = inspect_imports([batch("first.csv", 1), wos, batch("last.csv", 6)])
        source = review_imports(ins, {item["id"]: {"collection": "Study"} for item in ins["files"]})
        pair = inspect_duplicates(source)["pairs"].iloc[0]
        result = run_ingestion(import_plan=source, duplicate_decisions={pair["Pair ID"]: "Merge records"})
        self.assertEqual(result["processed_data"].at[0, "Source Files"], ["first.csv", "w.txt", "last.csv"])
        self.assertEqual(result["prisma"]["removed_by_doi"], 1)
        self.assertEqual(result["prisma"]["removed_by_review"], 1)
        self.assertEqual(len(result["linked_tables"]["provenance"]), 3)

    def test_higher_cited_primary_acquires_other_doi_before_year_filter(self):
        source = plan(right_doi="")
        pair = inspect_duplicates(source)["pairs"].iloc[0]
        result = run_ingestion(import_plan=source, config={"enable_time_filter": True, "collection_year": 2020},
                               duplicate_decisions={pair["Pair ID"]: "Merge records"})
        self.assertEqual(result["prisma"]["excluded_by_time_filter"], 0)
        self.assertEqual(pair["Primary ID"], pair["Right ID"])
        self.assertEqual(pair["Retained DOI"], "10.1000/s")
        self.assertEqual(result["processed_data"].at[0, "Chronotome_ID"], pair["Left ID"])
        saved = open_project(result["exports"]["chronotome_ingestion_outputs.zip"])
        self.assertEqual(saved["processed_data"].at[0, "Publication Year"], 2019)
        self.assertEqual(len(saved["linked_tables"]["provenance"]), 2)

    def test_both_missing_doi_year_mismatch_uses_import_order_on_tie(self):
        source = plan(left_doi="", right_doi="", citations=3)
        pair = inspect_duplicates(source)["pairs"].iloc[0]
        result = run_ingestion(import_plan=source, duplicate_decisions={pair["Pair ID"]: "Merge records"})
        saved = open_project(result["exports"]["chronotome_ingestion_outputs.zip"])
        self.assertEqual(saved["processed_data"].at[0, "Publication Year"], 2020)
        self.assertEqual(saved["processed_data"].at[0, "Chronotome_ID"], pair["Left ID"])

    def test_reject_incomplete_stale_invalid_and_overlapping_choices(self):
        source = plan(second=True)
        a, b = inspect_duplicates(source)["pairs"]["Pair ID"]
        for decisions in ({a: "Merge records"}, {a: "unsure", b: "Keep separate"},
                          {a: "Merge records", b: "Merge records"}, {a: "Keep separate", "wrong": "Keep separate"}):
            with self.subTest(decisions=decisions), self.assertRaises(ValueError):
                run_ingestion(import_plan=source, duplicate_decisions=decisions)
        with self.assertRaisesRegex(ValueError, "out of date"):
            run_ingestion(import_plan=plan(second=True, citations=99),
                          duplicate_decisions={a: "Merge records", b: "Keep separate"})
