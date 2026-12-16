"""Reopen prepared data only, including raw text that resembles missing values."""

import hashlib
import io
import json
import unittest
import warnings
import zipfile

import pandas as pd

from chronotome_core.project import open_project
from chronotome_core.runner import run_chronotome, run_ingestion


_XML = """<PubmedArticleSet>
<PubmedArticle><MedlineCitation>
<PMID>7</PMID><Article>
<Journal><JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue></Journal>
<ArticleTitle>Stars</ArticleTitle>
<Abstract><AbstractText>NA</AbstractText></Abstract>
<AuthorList><Author>
<LastName>Garcia</LastName><ForeName>Anna</ForeName><Initials>A</Initials>
<AffiliationInfo><Affiliation>Research University, Spain</Affiliation></AffiliationInfo>
</Author></AuthorList>
</Article><KeywordList Owner="NOTNLM"><Keyword>Mission</Keyword></KeywordList>
<MeshHeadingList><MeshHeading><DescriptorName>Stars</DescriptorName></MeshHeading></MeshHeadingList>
</MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1234/DOI</ArticleId>
</ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>"""


def _ingest(raw, name="renamed"):
    source = io.BytesIO(raw.encode())
    source.name = name
    return run_ingestion(files=[source])


def _bundle(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    return buffer.getvalue()


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ingestion = _ingest(_XML)
        cls.content = cls.ingestion["exports"]["chronotome_ingestion_outputs.zip"]
        with zipfile.ZipFile(io.BytesIO(cls.content)) as archive:
            cls.entries = {path: archive.read(path) for path in archive.namelist()}

    def test_round_trip_and_resume_without_forwarding_other_members(self):
        project = open_project(self.content)
        self.assertEqual(project["metadata"], self.ingestion["metadata"])
        self.assertEqual(project["config"], self.ingestion["config"])
        pd.testing.assert_frame_equal(project["readiness"], self.ingestion["readiness"])
        pd.testing.assert_frame_equal(project["metadata_coverage"], self.ingestion["metadata_coverage"])
        row = project["processed_data"].iloc[0]
        self.assertEqual(row["Abstract"], "NA")
        self.assertEqual(row["Databases"], ["PubMed"])
        self.assertEqual(row["Source Files"], ["renamed"])
        self.assertTrue(pd.isna(row["Cited References Raw"]))
        self.assertTrue(pd.isna(row["Cited Reference Count"]))
        links = project["linked_tables"]
        self.assertNotIn("source_metadata", links)
        self.assertEqual(links["keywords"].at[0, "Term"], "Mission")
        self.assertEqual(links["author_affiliations"].at[0, "Affiliation ID"], 1)
        self.assertTrue(links["funding"].empty)
        self.assertEqual(set(links), set(self.ingestion["linked_tables"]))
        self.assertNotIn("merged_bibliometric_dataset.xlsx", project["exports"])
        self.assertNotIn("import_manifest.csv", project["exports"])
        reopened = open_project(_bundle(project["exports"]))
        result = run_chronotome(ingestion_result=reopened, config={
            "run_corpus": False, "run_geographic": False, "advanced_analyses": (),
            "run_thematic_preprocessing": False, "run_topic_models": False,
            "run_advanced_thematic": False, "run_topic_institutional": False,
            "institutional_networks": (), "run_communities": False,
        })
        self.assertEqual(result["processed_data"]["Chronotome_ID"].tolist(), [row["Chronotome_ID"]])
        self.assertEqual(result["metadata"]["ingestion"], project["metadata"])

    def test_coverage_and_readiness_rebuilt_without_trusting_uploaded_media(self):
        uploaded = {**self.entries, "dataset_readiness.xlsx": b"not a workbook",
                    "metadata_coverage.csv": b"invalid data", "metadata_coverage.svg": b"not an image"}
        doc = json.loads(uploaded["project.json"])
        doc["metadata"]["readiness"] = [{"Analysis": "invalid"}]
        uploaded["project.json"] = json.dumps(doc)
        project = open_project(_bundle(uploaded))
        self.assertEqual(project["metadata"]["readiness"], self.ingestion["metadata"]["readiness"])
        self.assertTrue(project["exports"]["dataset_readiness.xlsx"].startswith(b"PK"))
        self.assertIn(b"<svg", project["exports"]["metadata_coverage.svg"])
        self.assertIn(b"After fusion", project["exports"]["metadata_coverage.csv"])
        for field in ("coverage_percentages", "coverage_records"):
            del doc["metadata"][field]
        uploaded["project.json"] = json.dumps(doc)
        earlier = open_project(_bundle(uploaded))
        self.assertTrue(earlier["metadata_coverage"].empty)
        self.assertNotIn("metadata_coverage.svg", earlier["exports"])
        self.assertIn("dataset_readiness.csv", earlier["exports"])

    def test_plot_labels_counts_and_percentages_are_validated(self):
        for key in ("columns", "index", "dimensions", "negative", "percentage", "nan", "label", "count"):
            doc = json.loads(self.entries["project.json"])
            values = doc["metadata"]["coverage_percentages"]
            if key == "count":
                doc["metadata"]["coverage_records"]["PubMed"] += 1
            elif key in ("columns", "index"):
                values[key][0] = "Unknown"
            elif key == "dimensions":
                values["data"].append([None, 42])
            else:
                values["data"][0][0] = {"negative": -1, "percentage": 101, "nan": float("nan"),
                                         "label": "Unknown"}[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "metadata coverage"):
                open_project(_bundle({**self.entries, "project.json": json.dumps(doc)}))

    def test_blank_reference_export_and_non_ascii_filename(self):
        result = _ingest("Title,Year,EID,Cited by,DOI,References\nAlpha,2020,2-s2.0-123,0,10.1000/a,\n",
                         "Cercetări.csv")
        row = open_project(result["exports"]["chronotome_ingestion_outputs.zip"])["processed_data"].iloc[0]
        self.assertEqual(row["Source Files"], ["Cercetări.csv"])
        self.assertEqual((row["Cited References Raw"], row["Cited Reference Count"]), ("", 0))
        self.assertEqual(row["Cited by"], 0)

    def test_two_sources_contributing_to_one_paper(self):
        first = io.BytesIO(b"Title,Year,EID,Cited by,DOI,Abstract\nAlpha,2020,2-s2.0-123,7,10.1000/a,Stars\n")
        second = io.BytesIO(b"Article Title\tPublication Year\tUT\tTimes Cited, WoS Core\tDOI\n"
                            b"Alpha\t2020\tWOS:123\t9\t10.1000/a\n")
        first.name, second.name = "renamed.csv", "other.txt"
        result = run_ingestion(scopus_files=[first], wos_files=[second])
        project = open_project(result["exports"]["chronotome_ingestion_outputs.zip"])
        self.assertEqual(len(project["processed_data"]), 1)
        row = project["processed_data"].iloc[0]
        self.assertEqual(row["Primary Database"], "Web of Science")
        self.assertEqual(row["Databases"], ["Scopus", "Web of Science"])
        self.assertEqual(row["Source Files"], [first.name, second.name])
        self.assertEqual(project["linked_tables"]["citation_observations"]["Cited by"].tolist(), [7, 9])
        before = project["linked_tables"]["source_metadata"]
        self.assertEqual(before["Chronotome_ID"].tolist(), [row["Chronotome_ID"]] * 2)
        self.assertEqual(before["File ID"].tolist(), ["FILE_0001", "FILE_0002"])
        self.assertEqual(before["Abstract"].iloc[0], row["Abstract"])
        self.assertTrue(pd.isna(before["Abstract"].iloc[1]))
        self.assertNotIn("Cited References Raw", before)

    def test_categories_and_small_scores_in_large_table(self):
        result = _ingest(json.dumps({
            "id": "https://openalex.org/W123", "title": "Observations", "publication_year": 2018,
            "authorships": [], "keywords": [
                {"display_name": f"Term {i}", "score": 2.5e-14} for i in range(501)
            ],
        }))
        project = open_project(result["exports"]["chronotome_ingestion_outputs.zip"])
        terms = project["linked_tables"]["keywords"]
        self.assertEqual(len(terms), 501)
        self.assertIsInstance(terms["Vocabulary"].dtype, pd.CategoricalDtype)
        self.assertEqual(terms.at[0, "Score"], 2.5e-14)

    def test_unsafe_duplicate_and_missing_members(self):
        for name in ("../project.json", "/tmp/file.csv", "linked_tables/unknown.csv", "other.pkl", "other.svg"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                open_project(_bundle({**self.entries, name: b"bad"}))
        with self.assertRaises(ValueError):
            open_project(_bundle({}))
        with self.assertRaises(ValueError):
            open_project(self.content[:-1])
        duplicate = io.BytesIO(self.content)
        with warnings.catch_warnings(), zipfile.ZipFile(duplicate, "a") as archive:
            warnings.simplefilter("ignore", UserWarning)
            archive.writestr("project.json", b"{}")
        with self.assertRaises(ValueError):
            open_project(duplicate.getvalue())

    def test_version_schema_size_and_fingerprints_are_checked(self):
        for field in ("version", "columns", "rows", "sha256"):
            doc = json.loads(self.entries["project.json"])
            if field == "version":
                doc[field] = 2
            else:
                doc["tables"]["processed_data"][field] = {
                    "columns": ["Other"], "rows": 10**12, "sha256": "incorrect",
                }[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                open_project(_bundle({**self.entries, "project.json": json.dumps(doc)}))

    def test_even_matching_checksums_cannot_bypass_join_validation(self):
        uid = self.ingestion["processed_data"].at[0, "Chronotome_ID"].encode()
        for table, path, old, new in (
            ("processed_data", "merged_bibliometric_dataset.csv", b"10.1234/doi", b"10.1234/other"),
            ("keywords", "linked_tables/keywords.csv", uid, b"CT-" + b"0" * 32),
            ("authors", "linked_tables/authors.csv", b"FILE_0001", b"FILE_0002"),
            ("author_affiliations", "linked_tables/author_affiliations.csv", b",1,1,1", b",1,2,1"),
        ):
            doc = json.loads(self.entries["project.json"])
            data = self.entries[path].replace(old, new)
            self.assertNotEqual(data, self.entries[path])
            doc["tables"][table]["sha256"] = hashlib.sha256(data).hexdigest()
            with self.subTest(table=table), self.assertRaises(ValueError):
                open_project(_bundle({**self.entries, "project.json": json.dumps(doc), path: data}))
