"""Provider signatures are independent of file names and physical syntax."""

import unittest

import pandas as pd

from chronotome_core.import_profiles import detect_profile, suggest_mapping


class ImportProfileTests(unittest.TestCase):
    def test_native_profiles_and_evidence(self):
        examples = [
            ("Scopus", "CSV", {"Title": "A", "EID": "2-s2.0-123", "Cited by": 5,
                               "Author full names": "A", "PMID": 3}),
            ("WoS", "Tagged text", {"PT": "J", "TI": "A", "TC": 2, "UT": "WOS:000000123"}),
            ("PubMed", "MEDLINE", {"PMID": "123", "TI": "A", "MH": "Science"}),
            ("PubMed", "PubMed XML", {"PMID": "123", "TI": "A"}),
            ("PubMed", "CSV", {"PMID": "123", "Title": "A", "Journal/Book": "J",
                               "Citation": "J. 2022", "Publication Year": "2022"}),
            ("Dimensions", "XLSX", {"Title": "A", "Publication ID": "pub.123",
                                    "PubYear": 2020, "FCR": 1.2, "PMID": 5}),
            ("OpenAlex", "JSON", {"title": "A", "authorships": "[]", "primary_location": "{}",
                                  "referenced_works": "[]"}),
            ("Scopus", "RIS", {"TI": "A", "DB": "Scopus", "AU": "Doe", "TY": "JOUR"}),
            ("WoS", "BibTeX", {"title": "A", "UT": "WOS:001", "entry_type": "article"}),
        ]
        for expected, format_name, record in examples:
            with self.subTest(database=expected, format=format_name):
                result = detect_profile(pd.DataFrame([record]), format_name)
                self.assertEqual((result["database"], result["status"]), (expected, "Confirmed"))
                self.assertIn("Title", result["mapping"].values())
                self.assertTrue(result["evidence"])
                self.assertNotIn("Citation", result["mapping"])
                self.assertNotIn("PMID", result["mapping"])

    def test_openalex_wos_syntax_does_not_imply_wos_provenance(self):
        frame = pd.DataFrame({"PT": ["J", "J"], "UT": [None, "https://openalex.org/W123"],
                              "TI": ["A", "B"], "ID": ["a", "b"], "TC": [1, 2]})
        result = detect_profile(frame, "Tagged text")
        self.assertEqual(result["database"], "OpenAlex")
        self.assertEqual(result["mapping"]["TI"], "Title")
        self.assertEqual(result["mapping"]["TC"], "Cited by")
        self.assertNotIn("ID", result["mapping"])

    def test_keywords_and_user_citation_keys_are_not_provider_ids(self):
        tagged = pd.DataFrame([{"UT": "WOS:123", "TI": "A", "ID": "W987"}])
        self.assertEqual(detect_profile(tagged, "Tagged text")["database"], "WoS")
        for key, database in [("WOS:123", "WoS"), ("W2024", "Unknown")]:
            frame = pd.DataFrame([{"citation_key": key, "title": "B"}])
            self.assertEqual(detect_profile(frame, "BibTeX")["database"], database)
        frame = pd.DataFrame([{"DB": "Dimensions", "TI": "Test"}])
        self.assertEqual(detect_profile(frame, "RIS")["profile"], "RIS")

    def test_provider_preamble_and_accession_header(self):
        frame = pd.DataFrame([{"Title": "A"}])
        frame.attrs["preamble"] = "Data source: Dimensions"
        self.assertEqual(detect_profile(frame, "CSV")["database"], "Dimensions")
        frame["UT (Unique WOS ID)"] = "WOS:123"
        self.assertEqual(detect_profile(frame, "CSV")["status"], "Ambiguous")

    def test_conflicting_identifiers_require_review_regardless_of_order(self):
        frame = pd.DataFrame({"UT": ["WOS:123", *([None] * 100), "W987"], "TI": "Study"})
        for data in (frame, frame.iloc[::-1]):
            result = detect_profile(data, "Tagged text")
            self.assertEqual(result["status"], "Ambiguous")
            self.assertEqual(result["database"], "Unknown")
            self.assertIn("OpenAlex", " ".join(result["evidence"]))
            self.assertIn("WoS", " ".join(result["evidence"]))

    def test_generic_and_probable_are_separate(self):
        for fmt, row in [
            ("CSV", {"Title": "A", "PMID": 1234}),
            ("CSV", {"Title": "A", "DOI": "10.1000/a", "References": "WOS:123"}),
            ("RIS", {"TY": "JOUR", "AU": "Smith", "TI": "A", "KW": "Example"}),
            ("BibTeX", {"entry_type": "article", "title": "A", "author": "Smith", "address": "NY"}),
        ]:
            with self.subTest(record=row):
                result = detect_profile(pd.DataFrame([row]), fmt)
                self.assertEqual(result["database"], "Unknown")
                self.assertEqual(result["status"], "Generic")
                self.assertIn("Title", result["mapping"].values())
                self.assertNotIn("address", result["mapping"])
                self.assertNotIn("KW", result["mapping"])
        partial = detect_profile(pd.DataFrame([{"Title": "A", "Cited by": 0}]), "CSV")
        self.assertEqual((partial["database"], partial["status"]), ("Scopus", "Probable"))

    def test_dimensions_profiles_are_distinct_and_not_scopus(self):
        for expected, fields in [
            ("Full record", {"PubYear": 2018, "FCR": 1.1, "Authors (Raw Affiliation)": "Univ A"}),
            ("Bibliometric mapping", {"Cited references": "x; y", "Dimensions URL": "URL"}),
        ]:
            result = detect_profile(pd.DataFrame([{
                "Publication ID": "pub.123", "Title": "A", "Times cited": 2, **fields,
            }]), "CSV")
            self.assertEqual(result["database"], "Dimensions")
            self.assertEqual(result["profile"], expected)
            self.assertEqual(result["mapping"]["Times cited"], "Cited by")
            if expected == "Full record":
                self.assertEqual(result["mapping"]["Authors (Raw Affiliation)"], "Affiliations")
            else:
                self.assertEqual(result["mapping"]["Cited references"], "Cited References Raw")

    def test_openalex_reference_ids_are_not_raw_bibliography(self):
        result = detect_profile(pd.DataFrame([{
            "id": "https://openalex.org/W123", "display_name": "A", "cited_by_count": 4,
            "referenced_works": '["W12"]', "referenced_works_count": 1, "keywords": "test",
            "publication_year": 2024, "author_full_names": "N. Jones", "affiliations": "University",
        }]), "JSON Lines")
        self.assertEqual(result["database"], "OpenAlex")
        self.assertEqual(result["mapping"], {
            "display_name": "Title", "cited_by_count": "Cited by",
            "publication_year": "Publication Year", "author_full_names": "Author Full Names",
            "affiliations": "Affiliations",
        })

    def test_custom_mapping_suggests_only_supported_targets(self):
        frame = pd.DataFrame({
            "paper_name": ["Study", "Example"], "publication_date": ["2016-01-03", "2017-08-03"],
            "researchers": ["Brown", "Doe"], "organization": ["Uni", "School"],
            "citation_total": [4, 2], "digital_identifier": ["10.1000/a", "10.1000/b"],
            "summary": ["Text A", "Text B"], "categories": ["Field A", "Field B"],
            "Primary Database": ["Not provenance", "Not provenance"],
        })
        expected = {
            "paper_name": "Title", "publication_date": "Publication Year", "researchers": "Authors",
            "organization": "Affiliations", "citation_total": "Cited by", "digital_identifier": "DOI",
            "summary": "Abstract",
        }
        self.assertEqual(suggest_mapping(frame, "CSV", "Custom"), expected)
        frame = frame.rename(columns={"digital_identifier": "field1", "publication_date": "field2"})
        suggestions = suggest_mapping(frame, "CSV", "Unknown")
        self.assertEqual(suggestions["field1"], "DOI")
        self.assertEqual(suggestions["field2"], "Publication Year")

    def test_wos_citation_scope(self):
        frame = pd.DataFrame([{"Article Title": "A", "Times Cited, All Databases": 8}])
        self.assertEqual(suggest_mapping(frame, "CSV", "WoS")["Times Cited, All Databases"], "Cited by")
        frame["Times Cited, WoS Core"] = 4
        mapped = suggest_mapping(frame, "CSV", "WoS")
        self.assertEqual(mapped["Times Cited, WoS Core"], "Cited by")
        self.assertNotIn("Times Cited, All Databases", mapped)
