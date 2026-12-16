"""Scopus-specific metadata carried by notes and record links."""

import unittest

import pandas as pd

from chronotome_core.native_readers import _bibtex, _frame, _tagged
from chronotome_core.scopus_citation_formats import enrich_scopus_records


class ScopusCitationFormatsTest(unittest.TestCase):
    def test_scopus_ris_keeps_original_notes_and_combined_keywords(self):
        raw = _frame(_tagged(
            "TY  - CONF\nM3  - Conference paper\nDB  - Scopus\nTI  - Test\n"
            "KW  - One\nKW  - Two\nN1  - EID: 2-s2.0-123\n"
            "N1  - Export Date: 14 December 2026\nN1  - Cited By: 0\n"
            "N1  - Funding details: First Fund; Second Fund\nN1  - Funding text 1: Part A\n"
            "N1  - Funding text 2: Part B\nN1  - Correspondence Address: A; B\n"
            "N1  - Conference name: Conference, 2024\nN1  - Conference code: 404\nER  -\n",
            medline=False,
        ))
        note = raw.at[0, "N1"]
        row = enrich_scopus_records(raw, "RIS").iloc[0]
        self.assertEqual(row["N1"], note)
        self.assertEqual(row["KW"], "One; Two")
        self.assertNotIn("Author Keywords", row)
        self.assertEqual(row["Document Type"], "Conference paper")
        self.assertEqual(row["Cited by"], "0")
        self.assertEqual(row["Export date"], "14 December 2026")
        self.assertEqual(row["EID"], "2-s2.0-123")
        self.assertEqual(row["Funding Orgs"], "First Fund; Second Fund")
        self.assertEqual(row["Funding Text"], "Part A; Part B")
        self.assertEqual(row["Conference Title"], "Conference, 2024")

    def test_bibtex_real_type_link_and_note_boundaries(self):
        raw = _frame(_bibtex(
            "@ARTICLE{A, title={Test}, type={Conference paper}, source={Scopus}, "
            "url={https://www.scopus.com/pages/publications/12345?origin=resultslist}, "
            "note={Cited by: 1,234; Conference name: Spring Workshop; Conference sponsors: "
            "First; Second; Conference date: 1 May 2024; All Open Access; Gold Open Access}}\n"
            "@BOOK{B, title={Other}, url={https://scopus.com.example.org/pages/publications/999}, "
            "note={In this sample cited by: 100}}\n"
        ))
        frame = enrich_scopus_records(raw, "BibTeX")
        self.assertEqual(frame["Document Type"].tolist(), ["Conference paper", "book"])
        self.assertEqual(frame.at[0, "entry_type"], "article")
        self.assertEqual(frame.at[0, "Cited by"], "1234")
        self.assertEqual(frame.at[0, "EID"], "2-s2.0-12345")
        self.assertEqual(frame.at[0, "Conference Title"], "Spring Workshop")
        self.assertEqual(frame.at[0, "Conference Date"], "1 May 2024")
        self.assertTrue(pd.isna(frame.at[1, "EID"]))
        self.assertTrue(pd.isna(frame.at[1, "Cited by"]))

    def test_explicit_native_values_win_and_missing_is_not_zero(self):
        frame = pd.DataFrame([
            {"eid": "2-s2.0-11", "cited_by": "7", "note": "Cited by: 9; EID: 2-s2.0-12"},
            {"note": "Cited by: -1"},
            {"note": "Cited by: unknown"},
            {"title": "No note"},
        ])
        result = enrich_scopus_records(frame, "BibTeX")
        self.assertNotIn("EID", result)
        self.assertNotIn("Cited by", result)
        self.assertEqual(result.at[0, "eid"], "2-s2.0-11")
        self.assertEqual(result.at[0, "cited_by"], "7")
        self.assertTrue(result.loc[1:, "cited_by"].isna().all())
