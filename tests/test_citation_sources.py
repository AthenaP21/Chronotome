"""Retain each observation and project citation sources onto one fixed bibliography."""

import io
import unittest
import zipfile

import pandas as pd

from chronotome import inspect_imports, review_imports, run_ingestion, run_chronotome, resolve_config
from chronotome_core.citation_sources import citation_view, compare_citation_sources
from chronotome_core.descriptive_bibliometrics import add_internal_mncs
from chronotome_core.readiness import dataset_readiness


def export(name, data):
    raw = io.BytesIO(data.encode())
    raw.name = name
    return raw


class CitationSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = [
            export("renamed", "Title,Year,EID,Cited by,DOI\nA,2020,2-s2.0-1,125,10.1000/a\nB,2020,2-s2.0-2,25,10.1000/b\n"),
            export("third", "TI\tPY\tUT\tTC\tDI\nA\t2020\tWOS:345\t118\t10.1000/a\n"),
            export("research", "Publication ID,Title,PubYear,DOI,Times cited,FCR\npub.1,A,2020,10.1000/a,141,2.1\n"),
            export("again", "id,title,publication_year,doi,cited_by_count\nW500,A,2020,10.1000/a,154\nW510,C,2020,10.1000/c,0\n"),
            export("pub", "PMID- 77\nTI  - A\nDP  - 2020\nAID - 10.1000/a [doi]\n"),
        ]
        batch = inspect_imports(files)
        plan = review_imports(batch, {f["id"]: {"collection": "Test"} for f in batch["files"]})
        cls.result = run_ingestion(import_plan=plan, include_archive=False)
        cls.obs = cls.result["linked_tables"]["citation_observations"]
        cls.papers = cls.result["processed_data"]

    def test_primary_and_each_provider_reference_set(self):
        self.assertEqual(len(self.papers), 3)
        row = self.papers.loc[self.papers.Title == "A"].iloc[0]
        self.assertEqual(row["Primary Database"], "OpenAlex")
        self.assertEqual(row["Cited by"], 154)
        counts = self.obs[self.obs["Chronotome_ID"] == row["Chronotome_ID"]].set_index("Database")["Cited by"]
        self.assertEqual(counts.dropna().to_dict(), {"Scopus": 125, "Web of Science": 118,
                                                     "Dimensions": 141, "OpenAlex": 154})
        self.assertTrue(pd.isna(counts["PubMed"]))
        original = self.papers.copy(deep=True)
        comparison, summary = compare_citation_sources(self.papers.iloc[::-1], self.obs)
        table = comparison.set_index("Title")
        self.assertEqual(table.at["A", "Maximum observed · Citations"], 154)
        self.assertEqual(table.at["A", "Scopus · Year mean"], 75)
        self.assertAlmostEqual(table.at["A", "Scopus · MNCS"], 125/75)
        self.assertEqual(table.at["A", "OpenAlex · MNCS"], 2)
        self.assertEqual(table.at["C", "OpenAlex · MNCS"], 0)
        self.assertEqual(table.at["A", "Web of Science · MNCS"], 1)
        self.assertEqual(table.at["A", "Dimensions · Reference papers"], 1)
        self.assertTrue(table["PubMed · MNCS"].isna().all())
        self.assertTrue(pd.isna(table.at["C", "Scopus · MNCS"]))
        self.assertAlmostEqual(summary.set_index("Source").at["Scopus", "Citation coverage (%)"], 200/3)
        pd.testing.assert_frame_equal(original, self.papers)

    def test_repeated_observations_and_stale_mncs(self):
        existing, _, _ = add_internal_mncs(self.papers)
        extra = self.obs[self.obs["Database"] == "Scopus"].assign(**{"Cited by": 130})
        obs = pd.concat([extra, self.obs], ignore_index=True)
        new = citation_view(existing, obs, "Scopus")
        self.assertEqual(new["Cited by"].max(), 130)
        self.assertNotIn("MNCS", new)
        self.assertIn("MNCS", existing)
        missing = citation_view(existing, obs, "PubMed")
        self.assertTrue(missing["Cited by"].isna().all())
        self.assertEqual(len(missing), 3)
        with self.assertRaisesRegex(ValueError, "citation_source"):
            resolve_config({"citation_source": "sum"})

    def test_full_workflow_projection_and_comparison_archive(self):
        config = {
            "run_corpus": False, "run_geographic": False, "advanced_analyses": (),
            "run_thematic_preprocessing": False, "run_topic_models": False,
            "run_advanced_thematic": False, "run_topic_institutional": False,
            "institutional_networks": (), "run_communities": False,
        }
        for source in ("comparison", "Scopus"):
            run = run_chronotome(ingestion_result=self.result, config={**config, "citation_source": source})
            with zipfile.ZipFile(io.BytesIO(run["exports"]["chronotome_complete_background_workflow.zip"])) as archive:
                self.assertEqual("01_ingestion/citation_comparison.xlsx" in archive.namelist(), source == "comparison")
                self.assertIn("01_ingestion/metadata_coverage.pdf", archive.namelist())
            self.assertEqual(run["processed_data"]["Cited by"].max(), 125 if source == "Scopus" else 154)
            self.assertEqual(self.papers["Cited by"].max(), 154)

    def test_readiness_distinguishes_counts_from_links(self):
        frame = self.papers.assign(**{"Cited Reference Count": 8, "Cited by": [20, 10, None]})
        table = dataset_readiness(frame, self.result["linked_tables"]).set_index("Analysis")
        self.assertEqual(table.at["Citation counts", "Status"], "Partial coverage")
        self.assertEqual(table.at["Citation counts", "Coverage (%)"], 66.67)
        self.assertEqual(table.at["Bibliographic coupling", "Status"], "Unavailable")
        self.assertEqual(table.at["Funding analysis", "Status"], "Unavailable")
