"""Content, record boundaries, and failure cases for native bibliography readers."""

import json
import unittest

from chronotome_core.native_readers import read_native


class NativeRecordTests(unittest.TestCase):
    def test_tabular_and_wos_continue_to_existing_readers(self):
        for value in ("Title;Abstract\nOne;Two", "TI\tSO\tUT", "PMID,Title\n1,A",
                      "FN Clarivate\nPT J\nTI Test\nER", "TI Hello\nUT W123\nER"):
            with self.subTest(value=value):
                self.assertIsNone(read_native(value))

    def test_medline_wraps_repeated_fields_doi_and_keyword_owner(self):
        frame, fmt = read_native(
            "\ufeffPMID- 123\r\nTI  - A long\r\n      title\r\n"
            "FAU - Lin, A\nAD  - One\nFAU - Kim, B\nAD  - Two\n"
            "DP  - 2020 Apr 1\nAID - 8999 [pii]\nLID - 10.1/AB [doi]\n"
            "OTO - NASA\nOT  - Mission\nOTO - NOTNLM\nOT  - Exoplanets\nMH  - Stars\n"
            "\nPMID- 456\nTI  - Second publication\nAID - X [pii]\n"
        )
        self.assertEqual(fmt, "MEDLINE")
        self.assertEqual(frame["TI"].tolist(), ["A long title", "Second publication"])
        self.assertEqual(frame["DOI"].dropna().tolist(), ["10.1/AB"])
        self.assertEqual(frame.loc[0, "DP"], "2020")
        self.assertEqual(frame.loc[0, "FAU"], "Lin, A; Kim, B")
        self.assertEqual(frame.loc[0, "AD"], "One; Two")
        self.assertEqual(frame.loc[0, "OT"], "Exoplanets")
        self.assertEqual(frame.loc[0, "Other Terms"], "Mission")
        self.assertEqual(frame.loc[0, "MH"], "Stars")
        self.assertEqual(frame.loc[0, "DP raw"], "2020 Apr 1")
        self.assertEqual(json.loads(frame.loc[0, "keyword_details"]), [
            {"owner": "NASA", "term": "Mission"}, {"owner": "NOTNLM", "term": "Exoplanets"},
        ])
        self.assertNotIn("author_details", frame)

    def test_medline_retains_grant_identifiers_dates_and_corrections(self):
        frame, _ = read_native(
            "PMID- 1\nPMC - PMC12\nTI  - Study\nCN  - Group\n"
            "DP  - 20220314\nDEP - 20211103\nPG  - 414-418\n"
            "PT  - Journal Article\nPT  - Retracted Publication\nAID - 10.1/test [doi]\n"
            "GR  - A100/ABC/Funding Agency/Country\nGR  - Unstructured grant\n"
            "RIN - Journal. 2025. PMID: 321\n"
        )
        row = frame.iloc[0]
        self.assertEqual(row["CN"], "Group")
        self.assertEqual((row["DP"], row["DP raw"], row["DEP"]), ("2022", "20220314", "20211103"))
        self.assertEqual((row["first_page"], row["last_page"]), ("414", "418"))
        self.assertEqual(json.loads(row["publication_types"]), ["Journal Article", "Retracted Publication"])
        self.assertEqual(json.loads(row["article_ids"]), [
            {"source": "pubmed", "value": "1"}, {"source": "pmc", "value": "PMC12"},
            {"source": "doi", "value": "10.1/test"},
        ])
        first, second = json.loads(row["grant_details"])
        self.assertEqual(first["agency"], "Funding Agency")
        self.assertEqual(first["id"], "A100")
        self.assertEqual(second, {"raw": "Unstructured grant"})
        self.assertEqual(json.loads(row["correction_details"])[0]["pmid"], "321")
        self.assertEqual(row["Retraction Status"], "Retracted")

    def test_pubmed_xml_does_not_promote_reference_doi_to_publication(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMed//EN" "example.dtd">
            <PubmedArticleSet><PubmedArticle><MedlineCitation>
            <PMID>1</PMID><Article><ArticleTitle>Our <i>study</i></ArticleTitle>
            <AuthorList><Author><LastName>Kim</LastName><ForeName>Anna</ForeName>
            <Initials>A</Initials><AffiliationInfo><Affiliation>Research University</Affiliation>
            </AffiliationInfo></Author></AuthorList></Article>
            <KeywordList Owner="NOTNLM"><Keyword>Term</Keyword></KeywordList>
            </MedlineCitation><PubmedData><ReferenceList><Reference>
            <Citation>Cited paper</Citation><ArticleIdList>
            <ArticleId IdType="doi">10.1/cited</ArticleId></ArticleIdList>
            </Reference></ReferenceList></PubmedData></PubmedArticle>
            <PubmedArticle><MedlineCitation><PMID>2</PMID><Article>
            <ArticleTitle>Second</ArticleTitle></Article></MedlineCitation>
            <PubmedData><ArticleIdList><ArticleId IdType="doi">10.2/actual</ArticleId>
            </ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>"""
        frame, fmt = read_native(xml)
        self.assertEqual(fmt, "PubMed XML")
        self.assertEqual(frame["TI"].tolist(), ["Our study", "Second"])
        self.assertEqual(frame["DOI"].dropna().tolist(), ["10.2/actual"])
        self.assertEqual(frame.loc[0, "FAU"], "Kim, Anna")
        self.assertEqual(frame.loc[0, "AD"], "Research University")
        self.assertEqual(frame.loc[0, "CR"], "Cited paper")
        self.assertEqual(frame.loc[0, "RF"], "1")
        self.assertEqual(frame.loc[0, "OT"], "Term")
        self.assertEqual(json.loads(frame.loc[0, "reference_details"])[0]["doi"], "10.1/cited")

    def test_xml_author_links_funding_dates_and_typed_ids_remain_scoped(self):
        frame, _ = read_native("""<PubmedArticle><MedlineCitation>
            <PMID>7</PMID><Article>
            <Journal><JournalIssue CitedMedium="Print">
            <PubDate><Year>2022</Year><Month>Jun</Month></PubDate></JournalIssue></Journal>
            <ArticleTitle>Study</ArticleTitle>
            <ELocationID EIdType="doi" ValidYN="N">10.1/old</ELocationID>
            <ArticleDate DateType="Electronic"><Year>2021</Year><Month>12</Month></ArticleDate>
            <AuthorList><Author>
            <LastName>Garcia</LastName><ForeName>Anna</ForeName><Initials>A</Initials>
            <Identifier Source="ORCID">0000-0000-0000-0001</Identifier>
            <AffiliationInfo><Affiliation>Research University</Affiliation>
            <Identifier Source="ROR">https://ror.org/org</Identifier><Country>Spain</Country>
            </AffiliationInfo>
            <AffiliationInfo><Affiliation>Research Centre</Affiliation></AffiliationInfo>
            </Author><Author><CollectiveName>Test Group</CollectiveName></Author></AuthorList>
            <GrantList><Grant><GrantID>G1</GrantID><Agency>ABC</Agency><Country>US</Country>
            <Acronym>A</Acronym></Grant></GrantList>
            <PublicationTypeList><PublicationType>Journal Article</PublicationType>
            <PublicationType>Retraction of Publication</PublicationType></PublicationTypeList>
            </Article><KeywordList Owner="NASA"><Keyword>Mission</Keyword></KeywordList>
            <MeshHeadingList><MeshHeading><DescriptorName>Stars</DescriptorName></MeshHeading></MeshHeadingList>
            <CommentsCorrectionsList><CommentsCorrections RefType="RetractionOf"><PMID>10</PMID>
            <RefSource>Journal 2020</RefSource></CommentsCorrections></CommentsCorrectionsList>
            </MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="pmc">PMC7</ArticleId>
            </ArticleIdList><ReferenceList><Reference><ArticleIdList>
            <ArticleId IdType="pubmed">8</ArticleId></ArticleIdList></Reference>
            </ReferenceList></PubmedData></PubmedArticle>""")
        row = frame.iloc[0]
        self.assertEqual((row["DP"], row["Print Date"], row["DEP"]), ("2022", "2022 Jun", "2021 12"))
        self.assertEqual((row["PMID"], row["PMC"], row["MH"]), ("7", "PMC7", "Stars"))
        self.assertNotIn("DOI", frame)
        self.assertNotIn("OT", frame)
        self.assertEqual(row["Other Terms"], "Mission")
        first, second = json.loads(row["author_details"])
        self.assertEqual((first["position"], first["name"], first["raw_name"]), (1, "Garcia, Anna", "Garcia, A"))
        self.assertEqual(first["orcid"], "0000-0000-0000-0001")
        address, extra = first["affiliations"]
        self.assertEqual((address["ror"], address["country"]), ("https://ror.org/org", "Spain"))
        self.assertIsNone(extra["country"])
        self.assertNotIn("is_corresponding", first)
        self.assertEqual((second["name"], second["affiliations"]), ("Test Group", []))
        self.assertTrue(second["collective"])
        self.assertEqual(row["CN"], "Test Group")
        self.assertEqual(json.loads(row["grant_details"])[0]["id"], "G1")
        self.assertEqual(json.loads(row["reference_details"])[0]["pmid"], "8")
        self.assertEqual(json.loads(row["correction_details"])[0]["pmid"], "10")
        self.assertEqual(row["Retraction Status"], "Retraction notice")

    def test_serial_numbers_and_bibtex_ranges_are_not_guessed(self):
        frame, _ = read_native(
            "TY  - JOUR\nSN  - 1234-567X (Print)\nSN  - ISBN: 978-3-16-148410-0\nER  -\n"
            "TY  - BOOK\nSN  - ISBN 1234-567X\nER  -"
        )
        self.assertEqual(frame["ISSN"].dropna().tolist(), ["1234-567X"])
        self.assertEqual(frame["ISBN"].dropna().tolist(), ["978-3-16-148410-0"])
        self.assertEqual(frame.loc[1, "SN"], "ISBN 1234-567X")
        frame, _ = read_native("@article{a,pages={101--108}} @article{b,pages={e0142}} @article{c,pages={211-6}}")
        self.assertEqual(frame["first_page"].dropna().tolist(), ["101"])
        self.assertEqual(frame["last_page"].dropna().tolist(), ["108"])
        self.assertEqual(frame["pages"].tolist(), ["101--108", "e0142", "211-6"])

    def test_ris_distinguishes_records_and_keeps_source_evidence(self):
        frame, fmt = read_native(
            "TY  - JOUR\nAU  - Doe, A\nAU  - Kim, B\nTI  - First\n"
            "PY  - 2001/01/01\nDB  - Scopus\nAN  - 2-s2.0-123\nER  -\n\n"
            "TY  - BOOK\nTI  - Second\nAB  - A long\n      abstract\nER  -"
        )
        self.assertEqual(fmt, "RIS")
        self.assertEqual(frame["TI"].tolist(), ["First", "Second"])
        self.assertEqual(frame.loc[0, "AU"], "Doe, A; Kim, B")
        self.assertEqual(frame.loc[0, "PY"], "2001")
        self.assertEqual(frame.loc[0, "AN"], "2-s2.0-123")
        self.assertEqual(frame.loc[1, "AB"], "A long abstract")

    def test_bibtex_preserves_nested_entries_and_collective_authors(self):
        frame, fmt = read_native(
            '% Export\n@comment{Details}\n@article{WOS:123, title = {New {NASA} findings}, '
            'author = {Doe, A and {Stars and Planets Group} and Kim, B}, '
            'abstract = "First, chunk " # {and a second}, year = 2020, DOI = {10.1/X},}\n'
            '@inproceedings(other, title="Conference paper", year="2021")'
        )
        self.assertEqual(fmt, "BibTeX")
        self.assertEqual(frame["entry_type"].tolist(), ["article", "inproceedings"])
        self.assertEqual(frame.loc[0, "citation_key"], "WOS:123")
        self.assertEqual(frame.loc[0, "author"], "Doe, A; Stars and Planets Group; Kim, B")
        self.assertEqual(frame.loc[0, "abstract"], "First, chunk and a second")
        self.assertEqual(frame.loc[0, "doi"], "10.1/X")
        self.assertEqual(frame.loc[0, "year"], "2020")

    def test_json_openalex_preserves_ids_and_reconstructs_abstract(self):
        work = {
            "id": "https://openalex.org/W123", "display_name": "A study", "publication_year": 2020,
            "authorships": [{"raw_author_name": "Doe, A", "author": {"display_name": "Alex Doe"},
                             "raw_affiliation_strings": ["Alpha", "Beta"]}],
            "primary_location": {"source": {"display_name": "Science"}},
            "abstract_inverted_index": {"star": [1, 2], "A": [0]},
            "referenced_works": ["https://openalex.org/W456"],
            "funders": [{"id": "https://openalex.org/F1", "display_name": "Research Fund"}],
            "grants": [{"funder": "https://openalex.org/F1", "award_id": "ABC"}],
        }
        frame, fmt = read_native(json.dumps({"meta": {"count": 1}, "results": [work]}, indent=2))
        self.assertEqual(fmt, "JSON")
        self.assertEqual(frame.loc[0, "id"], work["id"])
        self.assertEqual(frame.loc[0, "source_title"], "Science")
        self.assertEqual(frame.loc[0, "abstract"], "A star star")
        self.assertEqual(frame.loc[0, "affiliations"], "Alpha; Beta")
        self.assertEqual(frame.loc[0, "authors"], "Doe, A")
        self.assertEqual(frame.loc[0, "author_full_names"], "Alex Doe")
        self.assertEqual(frame.loc[0, "title"], "A study")
        self.assertEqual(frame.loc[0, "funders"], "Research Fund")
        self.assertEqual(json.loads(frame.loc[0, "funder_details"]), work["funders"])
        self.assertEqual(json.loads(frame.loc[0, "grants"]), work["grants"])
        self.assertEqual(json.loads(frame.loc[0, "authorships"]), work["authorships"])
        self.assertNotIn("CR", frame)

    def test_flat_json_and_lines(self):
        rows = [{"paper": "One"}, {"paper": "Two"}, {"paper": "Three"}]
        for raw, expected in ((json.dumps(rows), "JSON"),
                              ("\r\n".join(map(json.dumps, rows)), "JSON Lines")):
            frame, fmt = read_native(raw)
            self.assertEqual(fmt, expected)
            self.assertEqual(frame.to_dict("records"), rows)

    def test_inverted_index_is_bounded_even_for_large_offsets_and_repeated_words(self):
        frame, _ = read_native('{"abstract_inverted_index":{"test":[9900000000]}}')
        self.assertEqual(frame.loc[0, "abstract"], "test")
        with self.assertRaisesRegex(ValueError, "million characters"):
            read_native(json.dumps({"abstract_inverted_index": {"A" * 1000: list(range(1000))}}))

    def test_malformed_records_are_not_silently_truncated(self):
        invalid = [
            "PMID- 42\nTI  - Valid\nPMID- invalid", "TY  - JOUR\nTI  - No end",
            "TY  - JOUR\nTY  - JOUR\nER  -", "@book{k, title={Unclosed}",
            "@book{k, title={Good}, title={Conflict}}", "@article{n, title={OK}} trailing garbage",
            "<html>Unrecognized</html>", "<PubmedArticleSet><PubmedArticle/></PubmedArticleSet>",
            '<!DOCTYPE x [<!ENTITY x SYSTEM "file:///untrusted">]><PubmedArticle>&x;</PubmedArticle>',
            '{"title": "Good"}\n{bad}', '{"x":1} {"x":2}', '{"x":1,"x":2}', '[]',
            '{"abstract_inverted_index":{"a":[1],"b":[1]}}', '{"title":NaN}',
            '{"value":1e309}', r'{"title":"\ud800"}', "TY  - JOUR\nTI  - A\x00B\nER  -",
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                read_native(value)
