"""Verify record lineage, provider vocabularies and independent measurement histories."""

import io
import json
import unittest
from unittest.mock import patch

import pandas as pd

from chronotome import inspect_imports, review_imports, run_ingestion, open_project
from chronotome_core.cleaning_review import CleaningDecision
from chronotome_core.runner import run_entity_resolution


def file(name, text):
    stream = io.BytesIO(text.encode())
    stream.name = name
    return stream


def ingest(*uploads, cutoff=None, custom=False):
    inspection = inspect_imports(uploads)
    decisions = {entry["id"]: {"collection": "Study", **({"database": "Custom"} if custom else {})}
                 for entry in inspection["files"]}
    return run_ingestion(import_plan=review_imports(inspection, decisions),
                         config={"enable_time_filter": bool(cutoff), "collection_year": cutoff})


def identifiers(tables):
    table = tables["publication_identifiers"]
    return dict(zip(table["Identifier type"], table["Identifier"]))


class LinkedTablesTests(unittest.TestCase):
    def test_one_sided_doi_keeps_reference_and_citation_sources(self):
        scopus = ("Title,Year,DOI,References,Cited by,EID\n"
                  "Stellar winds,2020,https://doi.org/10.1000/A,Smith 10.1000/ref;Rao,4,2-s2.0-123\n")
        wos = "PT J\nTI STELLAR WINDS.\nPY 2020\nTC 10\nUT WOS:ABC\nER\n"
        result = ingest(file("first.csv", scopus), file("second.txt", wos))
        reverse = ingest(file("second.txt", wos), file("first.csv", scopus))
        self.assertEqual(len(result["processed_data"]), 1)
        paper = result["processed_data"].iloc[0]
        self.assertEqual(paper["Chronotome_ID"], reverse["processed_data"].at[0, "Chronotome_ID"])
        self.assertEqual(paper["Primary Database"], "Web of Science")
        self.assertEqual(paper["Source Files"], ["first.csv", "second.txt"])
        self.assertEqual(paper["DOI"], "10.1000/a")
        self.assertEqual(paper["Cited by"], 10)
        self.assertEqual(paper["Cited References Raw"], "Smith 10.1000/ref;Rao")
        self.assertEqual(paper["Cited Reference Count"], 2)
        self.assertEqual(result["prisma"]["removed_by_doi"], 0)
        self.assertEqual(result["prisma"]["removed_by_title_year"], 1)
        self.assertEqual(result["metadata"]["title_year_doi_matches"], 1)
        self.assertTrue(result["duplicate_doi_records"].empty)
        self.assertNotIn("duplicate_doi_records_review.csv", result["exports"])
        review = pd.read_csv(io.BytesIO(result["exports"]["title_year_review.csv"]))
        self.assertEqual(review["Matched DOI"].tolist(), ["10.1000/a"])
        self.assertEqual(review["Source database"].tolist(), ["Web of Science"])
        self.assertTrue(pd.isna(result["metadata_coverage"].at["DOI", "Web of Science"]))
        restored = open_project(result["exports"]["chronotome_ingestion_outputs.zip"])
        from chronotome_ui.ingestion import _linked_tables
        with patch("chronotome_ui.ingestion.st") as ui:
            ui.selectbox.return_value = "references"
            _linked_tables(restored)
            ui.caption.assert_any_call(
                "Reference lists supplied by: Scopus. A reference count alone does not provide a list."
            )
        for tables in (result["linked_tables"], restored["linked_tables"]):
            self.assertEqual(identifiers(tables), {
                "DOI": "10.1000/a", "Scopus EID": "2-s2.0-123", "WoS UID": "WOS:ABC",
            })
            self.assertEqual(tables["citation_observations"].set_index("Database")["Cited by"].to_dict(),
                             {"Scopus": 4, "Web of Science": 10})
            references = tables["references"].merge(tables["provenance"],
                                                    on=["Chronotome_ID", "File ID", "Source row"])
            self.assertEqual(references["Database"].tolist(), ["Scopus", "Scopus"])
            self.assertEqual(set(references["Chronotome_ID"]), {paper["Chronotome_ID"]})

    def test_conflicting_dois_are_not_joined_through_an_unidentified_record(self):
        scopus = ("Title,Year,DOI,Cited by,EID\n"
                  "Stars,2020,10.1000/a,4,2-s2.0-123\nStars,2020,10.1000/b,5,2-s2.0-124\n")
        wos = "TI\tPY\tTC\tUT\nStars\t2020\t6\tWOS:123\nStars\t2020\t7\tWOS:124\n"
        result = ingest(file("a", scopus), file("b", wos))
        self.assertEqual(len(result["processed_data"]), 3)
        self.assertEqual(set(result["processed_data"]["DOI"].dropna()), {"10.1000/a", "10.1000/b"})
        self.assertEqual(result["prisma"]["removed_by_title_year"], 1)
        self.assertEqual(result["metadata"]["ambiguous_title_year_records"], 2)
        self.assertEqual(result["metadata"]["title_year_doi_matches"], 0)
        self.assertTrue(any("more than one DOI" in w for w in result["warnings"]))
        review = result["deduplication_audit"]["title_year_review"]
        self.assertEqual(review["Distinct DOIs"].tolist(), [2, 2])
        self.assertTrue(review["Matched DOI"].isna().all())

    def test_multiple_databases_single_identity_independent_scores_and_terms(self):
        scopus = ("Title,Year,DOI,Author Keywords,Index Keywords,Cited by,EID\n"
                  "Stars,2020,10.1000/a,stellar,Scopus term,4,2-s2.0-123\n")
        wos = ("PT J\nTI Stars\nPY 2020\nDI DOI:10.1000/A\nID WoS term\n"
               "TC 10\nUT WOS:ABC\nER\n")
        first = ingest(file("a", scopus), file("b", wos))
        other = ingest(file("renamed.csv", wos), file("backup", scopus))
        self.assertEqual(len(first["processed_data"]), 1)
        paper = first["processed_data"].iloc[0]
        self.assertEqual(paper["Keywords Plus"], "WoS term")
        self.assertEqual(paper["Scopus Indexed Keywords"], "Scopus term")
        self.assertEqual(paper["Chronotome_ID"], other["processed_data"].at[0, "Chronotome_ID"])
        tables = first["linked_tables"]
        self.assertEqual(identifiers(tables), {"DOI": "10.1000/a", "Scopus EID": "2-s2.0-123", "WoS UID": "WOS:ABC"})
        self.assertEqual(set(tables["keywords"]["Vocabulary"]), {"Author Keywords", "Scopus Indexed Keywords", "Keywords Plus"})
        self.assertEqual(tables["citation_observations"]["Cited by"].tolist(), [4, 10])
        self.assertEqual(paper["Cited by"], 10)
        for table in tables.values():
            if len(table):
                self.assertEqual(set(table["Chronotome_ID"]), {paper["Chronotome_ID"]})

    def test_excluded_records_do_not_leave_orphans_or_change_ids(self):
        old = "Title,Year,EID,Cited by\nOld,2011,2-s2.0-123,1\n"
        data = ingest(file("years", old + "New,2024,2-s2.0-124,5\n"), cutoff=2024)
        self.assertEqual(data["processed_data"]["Chronotome_ID"].tolist(),
                         ingest(file("old", old))["processed_data"]["Chronotome_ID"].tolist())
        self.assertEqual(identifiers(data["linked_tables"]), {"Scopus EID": "2-s2.0-123"})
        restored = open_project(data["exports"]["chronotome_ingestion_outputs.zip"])
        self.assertEqual(identifiers(restored["linked_tables"]), identifiers(data["linked_tables"]))

    def test_incomplete_title_year_records_are_distinct_and_stable_when_reordered(self):
        header = "Title,EID,Cited by\n"
        a, b = "No year,2-s2.0-10,1\n", "No year,2-s2.0-11,1\n"
        def mapping(rows):
            table = ingest(file("test", header + rows))["linked_tables"]["publication_identifiers"]
            return dict(zip(table["Identifier"], table["Chronotome_ID"]))
        self.assertEqual(mapping(a+b), mapping(b+a))
        self.assertEqual(len(set(mapping(a+b).values())), 2)

    def test_pubmed_csv_has_no_artificial_citation_or_affiliation(self):
        text = ("PMID,Title,Authors,Citation,First Author,Journal/Book,Publication Year,Create Date,PMCID,NIHMS ID,DOI\n"
                "123,Study,Jane Smith,Journal 2021:123,Smith J,Journal,2021,2021-01-03,PMC12,NIH99,10.1000/p\n")
        result = ingest(file("Scopus", text))
        tables = result["linked_tables"]
        self.assertTrue(pd.isna(result["processed_data"].at[0, "Cited by"]))
        self.assertTrue(pd.isna(tables["citation_observations"].at[0, "Cited by"]))
        self.assertTrue(tables["affiliations"].empty)
        details = tables["publication_details"].iloc[0]
        self.assertEqual(details["Bibliographic citation string"], "Journal 2021:123")
        self.assertEqual(details["Database Entry Date"], "2021-01-03")
        self.assertEqual(details["NIHMS ID"], "NIH99")
        self.assertEqual(tables["provenance"].at[0, "Source URL"], "https://pubmed.ncbi.nlm.nih.gov/123/")

    def test_csv_author_initials_and_nested_work_identity(self):
        csv = ('PMID,Title,Authors,Citation,First Author,Journal/Book,Publication Year,Create Date,PMCID,NIHMS ID,DOI\n'
               '123,Study,"Smith JA, Rao A",Journal 2021:123,Smith JA,Journal,2021,,,,10.1000/a\n')
        work = {"ids": {"openalex": "https://openalex.org/W123", "doi": "https://doi.org/10.1000/a"},
                "display_name": "A study", "publication_year": 2021,
                "authorships": [{"raw_affiliation_strings": ["University, South Campus"]}]}
        data = ingest(file("renamed", csv), file("other", json.dumps(work)))
        self.assertEqual(len(data["processed_data"]), 1)
        self.assertEqual(data["processed_data"].at[0, "Authors"], "Smith JA; Rao A")
        tables = data["linked_tables"]
        self.assertEqual(tables["authors"]["Original name"].tolist()[:2], ["Smith JA", "Rao A"])
        self.assertEqual(identifiers(tables)["OpenAlex ID"], "W123")
        self.assertTrue(tables["affiliations"]["Institution Country"].isna().all())

    def test_reject_invalid_authorship_before_review(self):
        for field, value in [("is_corresponding", "false"), ("institutions", ["University"]),
                             ("raw_affiliation_strings", [123]), ("author", {"orcid": []})]:
            work = {"id": "W123", "title": "Sample", "authorships": [{field: value}]}
            result = inspect_imports([file("renamed", json.dumps(work))])
            self.assertEqual(result["files"][0]["status"], "Invalid")

    def test_pubmed_keywords_and_raw_dates(self):
        text = ("PMID- 77\nTI  - Discovery\nDP  - 2020 Jan\nDEP - 20191208\nFAU - Lin, A\n"
                "AUID- ORCID: 0000-0001-1111-2222\nAD  - University of X, Taiwan\n"
                "MH  - Stars\nOTO - NOTNLM\nOT  - Sky\nOTO - NASA\nOT  - Atmosphere\n"
                "PT  - Retracted Publication\nRIN - Article. PMID: 55\nGR  - 123/ABC/NASA/US\n")
        result = ingest(file("pubmed", text))
        tables = result["linked_tables"]
        details = tables["publication_details"].iloc[0]
        self.assertEqual(details["Publication Date"], "2020 Jan")
        self.assertEqual(details["Online Publication Date"], "20191208")
        self.assertEqual(details["Retraction Status"], "Retracted")
        self.assertEqual(details["ORCID"], "0000-0001-1111-2222")
        self.assertEqual(tables["correction_relationships"].iloc[0]["Related PMID"], "55")
        self.assertEqual(tables["funding"].iloc[0]["Grant Identifier"], "123")
        self.assertEqual(tables["keywords"]["Vocabulary"].tolist(), ["Author Keywords", "Other Keywords"])
        self.assertEqual(tables["classifications"].at[0, "Vocabulary"], "MeSH")
        self.assertTrue(tables["author_affiliations"].empty)
        self.assertEqual(tables["affiliations"].at[0, "Institution Country"], "Taiwan")

    def test_openalex_author_links_and_history_round_trip(self):
        work = {
            "id": "https://openalex.org/W123", "ids": {"pmid":"https://pubmed.ncbi.nlm.nih.gov/99/", "pmcid":"PMC9"},
            "title": "Planets", "publication_year": 2018, "publication_date": "2018-02-05",
            "authorships": [{"author": {"display_name":"Jane", "id":"A1","orcid":"https://orcid.org/0000-0001-1111-2222"},
              "is_corresponding": True, "institutions": [{"display_name":"University", "country_code":"TW",
                  "id":"I1", "ror":"https://ror.org/abc"}]}],
            "mesh": [{"descriptor_name":"Stars"}], "keywords":[{"display_name":"Planets"}],
            "topics":[{"display_name":"Space"}], "primary_topic":{"display_name":"Space"},
            "sustainable_development_goals":[{"display_name":"Education"}],
            "open_access":{"oa_status":"gold","oa_url":"https://example.org/o"},
            "awards":[{"funder_award_id":"G1"}], "fwci":2.3, "is_retracted": False,
            "counts_by_year":[{"year":2020,"cited_by_count":4}], "cited_by_count":6,
            "referenced_works":["W200","W201"], "referenced_works_count":2,
        }
        result = ingest(file("savedrecs.txt", json.dumps(work)))
        self.assertTrue(pd.isna(result["processed_data"].at[0, "Cited References Raw"]))
        restored = open_project(result["exports"]["chronotome_ingestion_outputs.zip"])
        for data in (result, restored):
            tables = data["linked_tables"]
            self.assertEqual(identifiers(tables), {"OpenAlex ID":"W123", "PMID":"99", "PMCID":"PMC9"})
            self.assertEqual(tables["references"]["Referenced Work ID"].tolist(), ["W200", "W201"])
            self.assertEqual(tables["publication_details"].at[0, "Linked Reference Count"], 2)
            self.assertEqual(tables["publication_details"].at[0, "Open Access Status"], "gold")
            self.assertEqual(tables["citation_observations"].at[0, "FWCI"], 2.3)
            self.assertEqual(tables["annual_citations"].at[0, "Cited by"], 4)
            self.assertEqual(tables["authors"].at[0,"Author Identifiers"], "A1")
            self.assertTrue(tables["authors"].at[0,"Corresponding"])
            self.assertEqual(tables["affiliations"].at[0,"Institution Identifier"], "I1")
            self.assertEqual(tables["affiliations"].at[0,"ROR"], "https://ror.org/abc")
            self.assertEqual(tables["author_affiliations"].at[0,"Affiliation ID"], 1)
            self.assertEqual(tables["funding"].at[0,"Grant Identifier"], "G1")
            self.assertEqual(set(tables["classifications"]["Vocabulary"]),
                             {"MeSH","OpenAlex Topics","Primary OpenAlex Topic","SDGs"})

    def test_cleaning_decisions_are_linked_to_affected_papers(self):
        data = ingest(file("a", "Title,Year,EID,Authors,Affiliations\nA,2020,2-s2.0-1,Jane,Example University; Laboratory\n"))
        result = run_entity_resolution(data["processed_data"], cleaning_decisions=(CleaningDecision("Author","Jane","Jean"),))
        key = data["processed_data"].at[0,"Chronotome_ID"]
        self.assertEqual(result["publication_decisions"].at[0,"Chronotome_ID"], key)
        self.assertEqual(result["article_summary"].at[0,"Authors"], "Jean")
        self.assertEqual(data["linked_tables"]["authors"].at[0,"Original name"], "Jane")
        self.assertIn("Chronotome_ID", result["affiliations"])
