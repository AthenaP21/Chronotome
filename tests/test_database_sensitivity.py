"""Database sensitivity compares original observations, not copies of fused metadata."""

from collections import Counter
import io
from itertools import combinations
import unittest
import zipfile

import pandas as pd
from streamlit.testing.v1 import AppTest

from chronotome_core.database_sensitivity import (
    _local_records, _membership, _overlap, _rank_agreement, _resolvers, _vocabulary_divergence, database_sensitivity,
)
from chronotome_core.entity_resolution import resolve_entities
from chronotome_core.export import raster_export_policy
from chronotome_core.runner import run_ingestion


_WOS = "Web of Science"


class DatabaseSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        one = io.BytesIO(
            b"Title,Year,EID,Cited by,DOI,Author Keywords,Affiliations,Abstract\n"
            b'Alpha,2020,2-s2.0-123,7,10.1000/a,lab; lab,"University of Oxford, UK; Harvard University, USA",Sky\n'
            b'Beta,2021,2-s2.0-456,0,10.1000/b,lab,"Harvard University, USA",\n'
        )
        two = io.BytesIO(
            b"Article Title\tPublication Year\tUT\tTimes Cited, WoS Core\tDOI\tAuthor Keywords\tAddresses\n"
            b"Alpha\t2020\tWOS:123\t9\t10.1000/a\ttransit\tNational Taiwan University, Taiwan\n"
            b"Gamma\t2020\tWOS:456\t2\t10.1000/c\tdeep\tUniversity of Oxford, UK; Harvard University, USA\n"
        )
        one.name, two.name = "first.csv", "second.txt"
        with raster_export_policy(max_dpi=150):
            cls.ingestion = run_ingestion(scopus_files=[one], wos_files=[two], include_archive=False)
            resolved = resolve_entities(cls.ingestion["processed_data"])
            cls.data = resolved["article_summary"]
            cls.report = database_sensitivity(cls.data, ingestion=cls.ingestion,
                                              term_source="Author keywords", resolution=resolved)

    def test_source_rankings_use_the_same_campus_and_country_as_entity_resolution(self):
        addresses = [
            "Univ Engn & Technol, Taxila 47080, Pakistan",
            "Univ Engn & Technol, Islamabad, Pakistan",
            "Univ Danang, Univ Sci & Technol, Danang, Vietnam",
            "Natl Univ Sci & Technol, Politehn Bucharest, Bucharest, Romania",
            "Natl Inst Technol, Raipur 492010, Chhattisgarh, India",
        ]
        resolved = resolve_entities(pd.DataFrame({"Affiliations": addresses}))
        identify, _ = _resolvers(resolved)
        for address, row in zip(addresses, resolved["article_summary"].itertuples()):
            with self.subTest(address=address):
                self.assertEqual(identify(address), (set(row.Countries_Extracted),
                                                     set(row.Institutions_Extracted),
                                                     set(row.Institutions_Network_Eligible)))

    def test_agreement_does_not_assign_primary_metadata_to_secondary_sources(self):
        tables = self.report["tables"]
        summary = tables["summary"].set_index("Database")
        self.assertEqual(summary["Publications"].tolist(), [2, 2, 3])
        self.assertEqual(summary["Unique publications"].tolist(), [1, 1, 2])
        self.assertEqual(summary["International papers"].tolist(), [1, 1, 1])
        self.assertAlmostEqual(summary.at["Combined", "International collaboration (%)"], 100 / 3)
        ranks = tables["institution_rank_changes"].set_index("Institution")
        self.assertTrue(pd.isna(ranks.at["National Taiwan University", "Scopus"]))
        self.assertEqual(ranks.at["National Taiwan University", "Gain from Web of Science"], -1)
        self.assertEqual(summary.at["Scopus", "Most prevalent term"], "lab")
        self.assertEqual(summary.at["Scopus", "Top-ranked country"], "United States")
        self.assertEqual(summary.at["Scopus", "Top-ranked institution"], "Harvard University")
        coverage = tables["metadata_coverage"].set_index("Field")
        self.assertEqual(coverage.at["Abstract", _WOS], 0)
        self.assertEqual(coverage.at["Abstract", "Scopus"], 50)
        self.assertEqual(coverage.at["Cited by", "Scopus"], 100)
        self.assertAlmostEqual(coverage.at["Abstract", "Combined"], 100 / 3)
        self.assertAlmostEqual(tables["vocabulary_divergence"].iat[0, -1], 1)
        self.assertAlmostEqual(tables["publication_overlap"].at[0, "Jaccard"], 1 / 3)
        self.assertEqual(tables["edge_retention"].at[0, "Shared edges"], 1)
        self.assertEqual(tables["edge_retention"].at[0, "A retained in B (%)"], 100)
        self.assertEqual(tables["intersections"]["Papers"].sum(), 3)

    def test_distinct_intersections_and_inclusive_pairs_for_five_sources(self):
        sources = ("Scopus", _WOS, "Dimensions", "OpenAlex", "PubMed")
        groups = [group for k in range(1, 6) for group in combinations(sources, k)]
        sizes, exact, pairs = _overlap(dict(enumerate(groups)))
        self.assertEqual(set(sizes.values()), {16})
        self.assertEqual(len(exact), 31)
        self.assertTrue(exact["Papers"].eq(1).all())
        self.assertEqual(pairs.at[0, "Shared"], 8)
        self.assertEqual(pairs.at[0, "Union"], 24)

    def test_correlations_ties_and_short_lists(self):
        ascending = Counter({str(i): i + 1 for i in range(60)})
        descending = Counter({str(i): 60 - i for i in range(60)})
        result = _rank_agreement(ascending, descending, list(reversed(ascending)), list(descending))
        self.assertAlmostEqual(result["Spearman rho"], -1)
        self.assertAlmostEqual(result["Kendall tau-b"], -1)
        self.assertEqual(result["Top 10 shared"], 0)
        self.assertEqual(result["Top 50 shared"], 40)
        self.assertEqual(result["Top 50 overlap (%)"], 80)
        tied = Counter({"0": 1, "1": 1})
        result = _rank_agreement(tied, descending, list(tied), list(descending))
        self.assertIsNone(result["Spearman rho"])
        self.assertIsNone(result["Kendall tau-b"])
        self.assertEqual(result["Top 50 compared"], 2)
        self.assertEqual(result["Top 50 overlap (%)"], 100)
        self.assertIsNone(_vocabulary_divergence(tied, Counter()))
        self.assertEqual(_vocabulary_divergence(tied, tied), 0)

    def test_repeated_observations_collapse_by_source_and_use_explicit_row_keys(self):
        linked = dict(self.ingestion["linked_tables"])
        for name in ("source_metadata", "citation_observations"):
            table = linked[name]
            row = table.iloc[[0]].copy()
            row["Source row"] = 99
            if name == "source_metadata":
                row["Abstract"] = None
                row["Title"] = "New title"
            else:
                row["Cited by"] = 55
            linked[name] = pd.concat([table, row], ignore_index=True)
        linked["citation_observations"] = linked["citation_observations"].iloc[::-1]
        result = _local_records(linked, _membership(self.data))
        self.assertEqual(len(result), 4)
        latest = result.loc[result["Title"] == "New title"].iloc[0]
        self.assertEqual(latest["Cited by"], 55)
        self.assertEqual(latest["Abstract"], "Sky")
        self.assertEqual(latest["Database"], "Scopus")

    def test_membership_only_is_explicit_and_never_uses_fused_counts(self):
        with raster_export_policy(max_dpi=150):
            report = database_sensitivity(self.data, ingestion={})
        self.assertTrue(report["metadata"]["membership_only"])
        self.assertTrue(report["warnings"])
        self.assertNotIn("rank_agreement", report["tables"])
        self.assertNotIn("Most prevalent term", report["tables"]["summary"])
        with self.assertRaisesRegex(ValueError, "at least two"):
            database_sensitivity(self.data.loc[self.data["Title"] == "Beta"], ingestion={})

    def test_exports_and_on_demand_ui(self):
        archive = self.report["exports"]["chronotome_database_sensitivity.zip"]
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            self.assertTrue(bundle.read("Plots/database_overlap.png").startswith(b"\x89PNG"))
            self.assertIn(b"<svg", bundle.read("Plots/database_overlap.svg"))
            self.assertTrue(bundle.read("Plots/database_overlap.pdf").startswith(b"%PDF"))
            self.assertIn("Results/institution_rank_changes.csv", bundle.namelist())
            tables = pd.read_excel(io.BytesIO(bundle.read("Results/database_sensitivity.xlsx")), sheet_name=None)
            self.assertEqual(set(tables), set(self.report["tables"]))
        app = AppTest.from_string(
            "import streamlit as st\n"
            "from chronotome_ui.database_sensitivity import render_database_sensitivity\n"
            "render_database_sensitivity(st.session_state.data, ingestion=st.session_state.ingestion, "
            "key='discovery-databases')", default_timeout=20,
        )
        app.session_state["data"] = self.data
        app.session_state["ingestion"] = self.ingestion
        app.run()
        self.assertNotIn("discovery-databases-result", app.session_state)
        app.button(key="discovery-databases-run").click().run()
        self.assertFalse(app.exception)
        self.assertIn("discovery-databases-result", app.session_state)
        self.assertTrue(app.dataframe)
        app.selectbox(key="discovery-databases-terms").select("Title").run()
        self.assertFalse(app.dataframe)
