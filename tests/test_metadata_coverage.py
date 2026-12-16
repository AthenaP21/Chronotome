"""The missing-data matrix counts retained source records and distinct fused papers."""

import io
import json
import unittest

import matplotlib.pyplot as plt
import pandas as pd

from chronotome_core.export import raster_export_policy
from chronotome_core.metadata_coverage import coverage_exports, metadata_coverage
from chronotome_core.preprocessing import apply_time_filter, deduplicate, harmonize


def _file(source, data, mapping, number):
    return {"database": source, "frame": pd.DataFrame(data), "mapping": mapping,
            "id": f"FILE_{number:04d}", "name": f"{number}.csv"}


class CoverageTests(unittest.TestCase):
    def test_retained_rows_approved_mapping_and_distinct_publications(self):
        selected = [
            _file("Scopus", {
                "Name": ["A", "B", "Excluded"], "Year": [2000, 2001, 2029],
                "DOI": ["doi:10.1/A", "N/A", "10.1/c"], "Abstract": [" ", None, "Long text"],
                "Authors": ["Doe J.", "", ""], "Author full names": ["", "Roe, Jill", ""],
                "Affiliations": ["University", "University", "University"],
                "Cited by": [3, 0, 1], "References": [None, "", "Reference"],
            }, {
                "Name": "Title", "Year": "Publication Year", "DOI": "DOI", "Abstract": "Abstract",
                "Authors": "Authors", "Author full names": "Author Full Names",
                "Cited by": "Cited by", "References": "Cited References Raw",
            }, 1),
            _file("WoS", {"TI": ["A"], "PY": [2000], "DI": ["10.1/a"], "AB": ["Abstract."], "NR": [4]},
                  {"TI": "Title", "PY": "Publication Year", "DI": "DOI", "AB": "Abstract",
                   "NR": "Cited Reference Count"}, 2),
        ]
        merged, report, _ = harmonize(selected)
        final, _, audit = deduplicate(merged, report, include_audit=True)
        final = apply_time_filter(final, enabled=True, collection_year=2025)
        table = metadata_coverage(merged, final, selected, row_ids=audit["row_ids"])
        self.assertEqual(table.index.name, "Field")
        self.assertEqual(table.attrs["records"], {"Scopus": 2, "Web of Science": 1, "After fusion": 2})
        self.assertEqual(table.loc["Abstract"].tolist(), [0, 100, 50])
        self.assertEqual(table.loc["DOI"].tolist(), [50, 100, 50])
        self.assertEqual(table.loc["Authors", "Scopus"], 100)
        self.assertEqual(table.loc["Cited by", "Scopus"], 100)
        self.assertEqual(table.loc["References"].tolist(), [0, 100, 50])
        self.assertTrue(table.loc["Affiliations"].isna().all())
        self.assertTrue(pd.isna(table.loc["Cited by", "Web of Science"]))
        pd.testing.assert_frame_equal(metadata_coverage(merged, final, selected), table)

    def test_structured_fields_are_counted_once_per_paper_after_fusion(self):
        selected = [
            _file("PubMed", {"TI": ["One"], "DP": [2020], "MH": ["Stars"]},
                  {"TI": "Title", "DP": "Publication Year"}, 1),
            _file("OpenAlex", {
                "title": ["One", "Two", "Three", "Four"],
                "year": [2020] * 4, "referenced_works": ['["W1","W2"]', "[]", None, "[]"],
                "referenced_works_count": [None, 0, 9, -1],
                "keywords": [json.dumps([{"display_name": "Stars"}]), "[]", None, "[]"],
                "primary_topic": ['{"display_name":"Earth"}', None, "{}", "{}"],
                "open_access": ['{"is_oa":false}', '{"oa_status":"gold"}', "{}", None],
            }, {"title": "Title", "year": "Publication Year"}, 2),
        ]
        merged, report, _ = harmonize(selected)
        final, _, audit = deduplicate(merged, report, include_audit=True)
        table = metadata_coverage(merged, final, selected, row_ids=audit["row_ids"])
        self.assertEqual(table.loc["References", "OpenAlex"], 50)
        self.assertEqual(table.loc["References", "After fusion"], 50)
        self.assertEqual(table.loc["OpenAlex Keywords", "After fusion"], 25)
        self.assertEqual(table.loc["OpenAlex Topics", "After fusion"], 25)
        self.assertEqual(table.loc["Open Access", "After fusion"], 50)
        self.assertEqual(table.loc["MeSH", "PubMed"], 100)
        self.assertEqual(table.loc["MeSH", "After fusion"], 25)
        self.assertTrue(pd.isna(table.loc["References", "PubMed"]))

    def test_complementary_files_preserve_input_denominator(self):
        selected = [
            _file("Dimensions", {"name": ["Paper"], "summary": ["Long abstract"]},
                  {"name": "Title", "summary": "Abstract"}, 1),
            _file("Dimensions", {"name": ["Paper"], "references": ["Smith 2022"]},
                  {"name": "Title", "references": "Cited References Raw"}, 2),
        ]
        merged, _, _ = harmonize(selected)
        final = merged.iloc[[0]].copy()
        final["Chronotome_ID"] = "paper"
        final["Cited References Raw"] = "Smith 2022"
        table = metadata_coverage(merged, final, selected, row_ids=["paper"], crosswalk=[0, 0])
        self.assertEqual(table.attrs["records"], {"Dimensions": 2, "After fusion": 1})
        self.assertEqual(table.loc["References"].tolist(), [50, 100])
        self.assertEqual(table.loc["Abstract"].tolist(), [50, 100])

    def test_exports_contain_numeric_coverage_and_no_open_plot(self):
        selected = [_file("Custom", {"name": ["A"], "year": [2021], "summary": [None]},
                          {"name": "Title", "year": "Publication Year", "summary": "Abstract"}, 1)]
        merged, report, _ = harmonize(selected)
        final, _ = deduplicate(merged, report)
        table = metadata_coverage(merged, final, selected)
        opened = plt.get_fignums()
        with raster_export_policy(max_dpi=150):
            exported = coverage_exports(table)
        self.assertEqual(plt.get_fignums(), opened)
        self.assertTrue(exported["metadata_coverage.png"].startswith(b"\x89PNG"))
        self.assertTrue(exported["metadata_coverage.pdf"].startswith(b"%PDF"))
        self.assertIn(b"<svg", exported["metadata_coverage.svg"])
        for extension, reader in (("csv", pd.read_csv), ("xlsx", pd.read_excel)):
            data = reader(io.BytesIO(exported[f"metadata_coverage.{extension}"]), index_col="Field")
            pd.testing.assert_frame_equal(data, table, check_dtype=False)
