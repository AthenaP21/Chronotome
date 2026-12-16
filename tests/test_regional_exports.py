"""Regional export packages include scope, institution networks, and printable figures."""

import io
import unittest
import zipfile

import networkx as nx
import pandas as pd
from openpyxl import load_workbook

from chronotome_core import run_regional_analysis
from chronotome_core.export import raster_export_policy


class RegionalExportTests(unittest.TestCase):
    def test_archive_includes_scope_and_institution_only_network(self):
        affiliations = pd.DataFrame([
            (0, "Ministry of Science", "France", "=Research notes", 2024, "10.1234/paper"),
            (0, "Example Optics Ltd", "United Kingdom", "=Research notes", 2024, "10.1234/paper"),
        ], columns=["Article_Index", "Institution_Extracted", "Country_Standardized",
                    "Title", "Publication Year", "DOI"])
        with raster_export_policy(max_dpi=150):
            result = run_regional_analysis(
                affiliations, ["France"], region_label="France",
                region_definition="France only", region_source_url="https://example.org/members",
                include_external=True, publication_type="MCP",
            )
        exports = result["exports"]
        with zipfile.ZipFile(io.BytesIO(exports["chronotome_regional_analysis.zip"])) as archive:
            self.assertIn("Results/region_settings.csv", archive.namelist())
            settings = archive.read("Results/region_settings.csv").decode("utf-8-sig")
            self.assertIn("Membership source,https://example.org/members", settings)
            self.assertIn("Publication scope,MCP", settings)
            self.assertNotIn("snapshot", settings.lower())
            network = nx.parse_graphml(archive.read("Results/regional_network.graphml").decode("utf-8"))
            self.assertEqual(network.number_of_edges(), 1)
            self.assertEqual(next(iter(network.edges(data=True)))[2]["weight"], 1)
            for _, node in network.nodes(data=True):
                self.assertEqual(set(node), {"institution", "in_region", "publications"})
            for figure in ("regional_institution_ranking", "regional_collaboration_network"):
                self.assertTrue(archive.read(f"Plots/{figure}.png").startswith(b"\x89PNG"))
                self.assertIn(b"<svg", archive.read(f"Plots/{figure}.svg"))
                self.assertTrue(archive.read(f"Plots/{figure}.pdf").startswith(b"%PDF"))

        workbook = load_workbook(io.BytesIO(exports["Results/regional_analysis_tables.xlsx"]), read_only=True)
        try:
            self.assertEqual(list(workbook["region_members"].values), [("Country",), ("France",)])
            self.assertEqual(
                list(workbook["network_nodes"].values)[0],
                ("Node ID", "Institution", "In region", "Publications"),
            )
        finally:
            workbook.close()


if __name__ == "__main__":
    unittest.main()
