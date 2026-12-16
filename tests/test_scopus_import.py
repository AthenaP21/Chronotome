"""Scopus exports enter the same review and ingestion path regardless of filename."""

import io
import unittest

import pandas as pd

from chronotome import inspect_imports, review_imports, run_ingestion


HEADER = "Scopus\nEXPORT DATE: 01 December 2026\n\n"
TEXT = HEADER + """Doe J.
AUTHOR FULL NAMES: Doe, Jane (1000)
1000
First paper
(2023) Journal, Series B, 3 (2), pp. 1 - 4, Cited 7 times.
DOI: 10.1000/a

AFFILIATIONS: Example University, London, United Kingdom
AUTHOR KEYWORDS: Signals
INDEX KEYWORDS: Networks
REFERENCES: First reference;
Second reference
SOURCE: Scopus
EID: 2-s2.0-123

Second paper
(2026) Next Journal, Cited 0 times.
SOURCE: Scopus
EID: 2-s2.0-456
"""
BIB = HEADER + """@ARTICLE{Doe2023, title={First paper}, author={Doe, Jane},
year={2023}, type={Conference paper}, doi={10.1000/a}, note={Cited by: 7},
url={https://www.scopus.com/pages/publications/123?origin=resultslist},
author_keywords={Signals}, keywords={Networks}, abbrev_source_title={J. Ser. B}}"""
RIS = """TY  - CONF
TI  - First paper
PY  - 2023
DO  - 10.1000/a
DB  - Scopus
M3  - Conference paper
SN  - 03029743 (ISSN); 978-303003061-2 (ISBN)
C7  - 0004
N1  - EID: 2-s2.0-123
N1  - Cited By: 7
KW  - Signals
KW  - Networks
ER  -
"""


def upload(text, name="renamed"):
    file = io.BytesIO(text.encode())
    file.name = name
    return file


class ScopusImportTests(unittest.TestCase):
    def test_renamed_inward_link_export_preserves_provenance(self):
        body = HEADER + """Planetary systems
(2023), pp. 1 - 4, Cited 7 times.
https://www.scopus.com/inward/record.uri?eid=2-s2.0-123&partnerID=40

AUTHOR KEYWORDS: Transit
INDEX KEYWORDS: Planets
DOCUMENT TYPE: Conference paper
PUBLICATION STAGE: Final
"""
        inspected = inspect_imports([upload(body, "renamed.bib")])
        entry, = inspected["files"]
        self.assertEqual((entry["status"], entry["database"], entry["format"], entry["records"]),
                         ("Confirmed", "Scopus", "Scopus plain text", 1))
        result = run_ingestion(import_plan=review_imports(inspected), include_archive=False)
        row = result["processed_data"].iloc[0]
        self.assertEqual(row["Source Files"], ["renamed.bib"])
        self.assertEqual(row["Cited by"], 7)
        self.assertTrue(pd.isna(row["Source Title"]))
        ids = result["linked_tables"]["publication_identifiers"]
        self.assertEqual(ids.loc[ids["Identifier type"] == "Scopus EID", "Identifier"].tolist(), ["2-s2.0-123"])

    def test_text_without_doi_and_across_year_filter(self):
        file = upload("\ufeff" + TEXT.replace("\n", "\r\n"), "papers.xls")
        inspection = inspect_imports([file])
        entry, = inspection["files"]
        self.assertEqual((entry["format"], entry["database"], entry["records"]),
                         ("Scopus plain text", "Scopus", 2))
        result = run_ingestion(import_plan=review_imports(inspection), config={"enable_time_filter": False})
        papers = result["processed_data"]
        self.assertEqual(papers["Cited by"].tolist(), [7, 0])
        self.assertTrue(pd.isna(papers.loc[1, "DOI"]))
        self.assertEqual(papers.loc[0, "Cited Reference Count"], 2)
        self.assertTrue(pd.isna(papers.loc[1, "Cited Reference Count"]))
        self.assertEqual(papers.loc[0, "Source Files"], ["papers.xls"])
        self.assertEqual(result["linked_tables"]["provenance"]["Retrieval Date"].unique().tolist(),
                         ["01 December 2026"])
        filtered = run_ingestion(scopus_files=[upload(TEXT)], config={"collection_year": 2026,
                                                                       "enable_time_filter": True})
        self.assertEqual(filtered["processed_data"]["Title"].tolist(), ["First paper"])

    def test_mixed_formats_keep_identifiers_and_keyword_ownership(self):
        inspection = inspect_imports([upload(BIB, "first.txt"), upload(RIS, "second.bib"), upload(TEXT)])
        self.assertEqual([x["format"] for x in inspection["files"]], ["BibTeX", "RIS", "Scopus plain text"])
        self.assertEqual([x["status"] for x in inspection["files"]], ["Confirmed"] * 3)
        decisions = {item["id"]: {"collection": "Study"} for item in inspection["files"]}
        result = run_ingestion(import_plan=review_imports(inspection, decisions), config={"enable_time_filter": False})
        self.assertEqual(len(result["processed_data"]), 2)
        paper = result["processed_data"].iloc[0]
        self.assertEqual(paper["Source Files"], ["first.txt", "second.bib", "renamed"])
        self.assertEqual(paper["Cited by"], 7)
        self.assertEqual(paper["Document Type"], "Conference paper")
        self.assertEqual(paper["Journal Abbreviation"], "J. Ser. B")
        self.assertEqual((paper["ISSN"], paper["ISBN"], paper["Article Number"]),
                         ("03029743", "978-303003061-2", "0004"))
        linked = result["linked_tables"]
        self.assertEqual(linked["citation_observations"]["Cited by"].tolist(), [7, 7, 7, 0])
        keyword_counts = linked["keywords"].groupby("Vocabulary").size().to_dict()
        self.assertEqual(keyword_counts, {"Author Keywords": 2, "Scopus Indexed Keywords": 2, "Other Keywords": 2})
        ids = linked["publication_identifiers"]
        self.assertEqual(ids.loc[ids["Identifier type"] == "Scopus EID", "Identifier"].tolist(),
                         ["2-s2.0-123"] * 3 + ["2-s2.0-456"])

    def test_csv_keeps_leading_zeros_and_blank_identifiers(self):
        data = "Title,Year,EID,Cited by,ISSN,Page start\nA,2023,2-s2.0-123,7,03029743,01\nB,2023,2-s2.0-456,0,,"
        frame = inspect_imports([upload(data, "scopus.txt")])["files"][0]["frame"]
        self.assertEqual(frame.at[0, "ISSN"], "03029743")
        self.assertEqual(frame.at[0, "Page start"], "01")
        self.assertTrue(pd.isna(frame.at[1, "ISSN"]))

    def test_truncation_and_conflicting_or_unattributed_files(self):
        for body in (HEADER, TEXT.rsplit("EID:", 1)[0], HEADER + "@article{oops,title={Broken}"):
            with self.subTest(body=body[-24:]):
                item = inspect_imports([upload(body)])["files"][0]
                self.assertEqual((item["status"], item["records"]), ("Invalid", 0))
        generic, conflict = inspect_imports([upload(RIS.replace("DB  - Scopus\n", ""), "Scopus.txt"),
                                              upload(BIB.replace("Doe2023", "WOS:123"))])["files"]
        self.assertEqual(generic["status"], "Generic")
        self.assertNotIn("Cited by", generic["mapping"].values())
        self.assertEqual(conflict["status"], "Ambiguous")
        self.assertNotIn("Cited by", conflict["mapping"].values())
