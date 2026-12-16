"""Synthetic fixtures for the two native Scopus plain-text layouts."""

import unittest

from chronotome_core.scopus_text import read_scopus_text


RECORD = """Smith J., Lin C.
AUTHOR FULL NAMES: Smith, Jane (12345); Lin, Chi (67890)
12345; 67890
TEST: A study of examples
(2023) Journal, Series B, 22 (3), art. no. 337, pp. 58 - 61, Cited 0 times.
DOI: 10.1000/example
https://www.scopus.com/pages/publications/123?origin=resultslist

AFFILIATIONS: University, Paris, France
ABSTRACT: A first sentence.
A second sentence.
AUTHOR KEYWORDS: A; B
INDEX KEYWORDS: C; D
FUNDING DETAILS: Research Council
FUNDING DETAILS: Foundation
FUNDING TEXT 1: A grant.
REFERENCES: Example J., Some article, (2020);
W3C: A specification;
ISO 1234:2019 Another reference
DOCUMENT TYPE: Article
SOURCE: Scopus
EID: 2-s2.0-123
"""


INWARD = """Lee, J.
AUTHOR FULL NAMES: Lee, Jane (100)
100
Atmospheric retrieval
(2024) Proceedings, Series B, Part F2852, art. no. AAS 19-137, Cited 1,023 times.
DOI: 10.1000/a
https://www.scopus.com/inward/record.uri?partnerID=40&eid=2-s2.0-123&doi=10.1000%2Fa

AFFILIATIONS: Example University, London, UK
ABSTRACT: An abstract.
REFERENCES: Smith, A. (2018);
https://www.scopus.com/inward/record.uri?eid=2-s2.0-999
DOCUMENT TYPE: Article
PUBLICATION STAGE: Final"""


class ScopusTextTests(unittest.TestCase):
    def test_inward_links_and_sourceless_proceedings(self):
        second = """Another paper
(2025), pp. 10 - 18, Cited 0 times.
https://www.scopus.com/inward/record.uri?eid=2-s2.0-456

DOCUMENT TYPE: Conference paper
PUBLICATION STAGE: Final
OPEN ACCESS: GOLD OPEN ACCESS"""
        one, two = read_scopus_text((INWARD + "\n\n" + second).replace("\n", "\r\n"))
        self.assertEqual(one["EID"], "2-s2.0-123")
        self.assertEqual(one["Source title"], "Proceedings, Series B")
        self.assertEqual(one["Volume"], "Part F2852")
        self.assertEqual(one["Art. No."], "AAS 19-137")
        self.assertEqual(one["Cited by"], "1023")
        self.assertEqual(one["DOI"], "10.1000/a")
        self.assertIn("eid=2-s2.0-123", one["Link"])
        self.assertIn("eid=2-s2.0-999", one["References"])
        self.assertEqual(two["EID"], "2-s2.0-456")
        self.assertNotIn("DOI", two)
        self.assertNotIn("Authors", two)
        self.assertNotIn("Source title", two)
        self.assertEqual((two["Page start"], two["Page end"], two["Cited by"]), ("10", "18", "0"))
        self.assertEqual(two["Open Access"], "GOLD OPEN ACCESS")

    def test_inward_url_validation_and_record_boundaries(self):
        for invalid in (
            INWARD.replace("www.scopus.com/", "www.scopus.com.example.org/", 1),
            INWARD.replace("inward/record.uri", "other/record.uri", 1),
            INWARD.replace("eid=2-s2.0-123", "id=2-s2.0-123"),
            INWARD.replace("eid=2-s2.0-123", "eid=bad"),
            INWARD.replace("eid=2-s2.0-123", "eid=2-s2.0-123&eid=2-s2.0-456"),
            INWARD.partition("\n\n")[0],
            INWARD + "\n\nAn incomplete second record",
            INWARD + "\nEID: 2-s2.0-456",
            INWARD + "\n\n" + RECORD,
        ):
            with self.subTest(invalid=invalid[:110]), self.assertRaises(ValueError):
                list(read_scopus_text(invalid))

    def test_sourceless_records_and_alphanumeric_volumes(self):
        for volume in ("S-17", "T130", "6272 I", "Part F97-AOMS 2018", "III"):
            record, = read_scopus_text(f"Test\n(2020), {volume}, Cited 7 times.\nEID: 2-s2.0-123")
            self.assertEqual(record["Volume"], volume)
            self.assertNotIn("Source title", record)
        record, = read_scopus_text("Test\n(2021), Cited 0 times.\nEID: 2-s2.0-123")
        self.assertNotIn("Source title", record)
        self.assertEqual(record["Cited by"], "0")

    def test_records_multiline_references_and_missing_doi(self):
        second = """Doe J.
Second example
(2024) Proceedings, Conf 2024, (Part F228), pp. 10 - 18, Cited 1 time.
SOURCE: Scopus
EID: 2-s2.0-456"""
        one, two = read_scopus_text((RECORD + "\n" + second).replace("\n", "\r\n"))
        self.assertEqual(one["Authors"], "Smith J., Lin C.")
        self.assertEqual(one["Author full names"], "Smith, Jane (12345); Lin, Chi (67890)")
        self.assertEqual(one["Author(s) ID"], "12345; 67890")
        self.assertEqual(one["Title"], "TEST: A study of examples")
        self.assertEqual(one["EID"], "2-s2.0-123")
        self.assertEqual(one["Source title"], "Journal, Series B")
        self.assertEqual((one["Year"], one["Volume"], one["Issue"]), ("2023", "22", "3"))
        self.assertEqual((one["Art. No."], one["Page start"], one["Page end"]), ("337", "58", "61"))
        self.assertEqual(one["Cited by"], "0")
        self.assertEqual(one["DOI"], "10.1000/example")
        self.assertEqual(one["Abstract"], "A first sentence. A second sentence.")
        self.assertEqual(one["Funding Details"], "Research Council; Foundation")
        self.assertEqual(one["Funding Texts"], "A grant.")
        self.assertEqual(one["References"], "Example J., Some article, (2020); W3C: A specification; "
                                            "ISO 1234:2019 Another reference")
        self.assertEqual(two["Source title"], "Proceedings, Conf 2024")
        self.assertEqual(two["Issue"], "Part F228")
        self.assertEqual(two["Cited by"], "1")
        self.assertNotIn("DOI", two)
        self.assertNotIn("References", two)

    def test_absent_count_stays_absent(self):
        row, = read_scopus_text("Title\n(2018) Lectures, 11249 LNCS, pp. 20 - 36\nEID: 2-s2.0-58")
        self.assertEqual(row["Volume"], "11249 LNCS")
        self.assertNotIn("Cited by", row)

    def test_incomplete_or_conflicting_records_are_rejected(self):
        for body in (
            RECORD.rsplit("EID:", 1)[0], RECORD + "\nAnother paper",
            RECORD.replace("EID: 2-s2.0-123", "") + RECORD,
            RECORD.replace("SOURCE: Scopus", "SOURCE: Other"),
            RECORD.replace("TEST: A study of examples\n", ""),
            RECORD.replace("Cited 0", "Cited ???"),
            "EID: 2-s2.0-1",
        ):
            with self.subTest(body=body[:40]), self.assertRaises(ValueError):
                list(read_scopus_text(body))
